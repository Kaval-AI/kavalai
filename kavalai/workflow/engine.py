"""
Copyright 2026 OÜ KAVAL AI (registry code 17393877)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

``DEFAULT_RAG_SERVICE`` is the name a ``rag_query`` node resolves to when
neither it nor the workflow names a service. It matches ``BaseRagService``'s
own default collection and source identifiers, so the simple case never has to
name anything.
"""

import asyncio
import importlib
import inspect
import itertools
import json
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import Any, Optional, Union
from uuid import UUID, uuid4

import yaml
from loguru import logger
from pydantic import BaseModel, ValidationError

from kavalai.schema_parser import SchemaParser
from kavalai.run_context import RunContext
from kavalai.utils import to_plain
from kavalai.agent import Agent
from kavalai.workflow import clients as client_factory_module
from kavalai.workflow.expressions import evaluate_bool, evaluate_value
from kavalai.workflow.models import (
    AgentNode,
    EndNode,
    FunctionNode,
    IfNode,
    LLMNode,
    Node,
    ParallelNode,
    RagQueryNode,
    StartNode,
    SwitchNode,
    WorkflowException,
    WorkflowGraph,
    WorkflowStreamEvent,
    WorkflowTimeoutError,
)
from kavalai.agent_service import AgentService
from kavalai.answer_cache import (
    BaseAnswerCache,
    CachedAnswer,
    CacheRequest,
    CacheScope,
    DatabaseAnswerCache,
    answer_cache_key,
    fingerprint,
    resolve_scope,
)
from kavalai.telemetry import Telemetry
from kavalai.workflow.state import WorkflowState
from kavalai.workflow.tasklog.base import TaskLogger, TokenAccumulator
from kavalai.functionkernel import FunctionKernel, pythontool
from kavalai.llm_clients.base_client import BaseLlmClient, ChatHistory, ChatMessage
from kavalai.llm_clients.common import safe_parse_json
from kavalai.llm_clients.streamer import StreamContent

ClientFactory = Callable[..., BaseLlmClient]

DEFAULT_RAG_SERVICE = "default"

DEFAULT_MAX_NODE_VISITS = 1000

# The task a run served from the answer cache records in place of its nodes.
CACHE_TASK_NAME = "cache"


@dataclass(frozen=True)
class BranchDecision:
    """Why an ``if`` or ``switch`` node routed where it did.

    Returned by :meth:`WorkflowEngine._next_node` so the routing itself stays a
    pure function and the recording happens at its single call site.

    ``expr`` is the condition or expression verbatim, as written in the YAML —
    kept as text so an old recorded run stays interpretable after the graph
    changes. ``value`` is what it evaluated to: a bool for ``if``, the switched
    value for ``switch``. This is the diagnostic — a mis-route is usually an
    upstream classifier emitting ``"Refund"`` where the graph expects
    ``"refund"``. ``taken`` is the node routed to, or ``None`` when nothing
    matched. ``matched`` says, for a ``switch``, whether an explicit case
    matched; ``False`` means the value fell through to ``default`` — almost
    always an upstream bug.
    """

    expr: str
    value: Any
    taken: Optional[str]
    matched: bool

    def as_inputs(self) -> dict:
        return {"expr": self.expr, "value": to_plain(self.value)}

    def as_output(self) -> dict:
        return {"taken": self.taken, "matched": self.matched}


class _VisitBudget:
    """Shared node-visit counter for one run.

    A run may walk several paths at once (``parallel`` branches), so the loop
    guard has to be counted per run rather than per walk — otherwise N branches
    each get the full budget.
    """

    __slots__ = ("limit", "used")

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def spend(self) -> None:
        self.used += 1
        if self.used > self.limit:
            raise WorkflowException(
                f"Exceeded max node visits ({self.limit}); "
                "the workflow may contain an infinite loop."
            )


def _tool_short_name(tool_uri: str) -> str:
    """``python://mail.send`` -> ``mail.send``; the readable half of a URI."""
    _, _, rest = tool_uri.partition("://")
    return rest or tool_uri


def _accepts_keyword(func: Callable, name: str) -> bool:
    """Whether ``func`` takes ``name`` as a keyword argument.

    A ``rag_query`` node hands the run's stats receiver to the services that
    take one. A service written against the older interface keeps working; its
    embedding calls are simply not attributed to the run.
    """
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins only
        return False
    return name in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def _hit_summary(hit: Any) -> dict:
    """A retrieved hit as recorded on the task row and the node event."""
    return {
        "id": str(hit.id),
        "source_id": hit.source_id,
        "similarity": hit.similarity,
        "metadata": to_plain(hit.rag_metadata),
    }


async def _within_deadline(
    events: AsyncGenerator[WorkflowStreamEvent, None], seconds: Optional[float]
) -> AsyncGenerator[WorkflowStreamEvent, None]:
    """Relay ``events``, cancelling them once ``seconds`` have passed.

    The walk runs in a task of its own so that the cancellation is confined to
    it. A timeout scope around the ``yield`` points of an async generator would
    instead fire inside whatever the consumer happens to be doing between two
    events.
    """
    if seconds is None:
        async for event in events:
            yield event
        return

    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    queue: asyncio.Queue = asyncio.Queue()
    finished = object()

    async def pump() -> None:
        try:
            async for event in events:
                queue.put_nowait(event)
        finally:
            queue.put_nowait(finished)

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                item = await asyncio.wait_for(
                    queue.get(), max(deadline - loop.time(), 0)
                )
            except asyncio.TimeoutError:
                raise WorkflowTimeoutError(
                    f"The run exceeded its time limit of {seconds:g} s."
                ) from None
            if item is finished:
                break
            yield item
        # Re-raises whatever ended the walk early.
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def make_prompt(prompt: str, input_data: dict) -> str:
    """Combine a rendered prompt with resolved input data into a system message."""
    pieces = [prompt]
    if input_data:
        pieces.append("INPUT DATA:")
        for key, value in input_data.items():
            if isinstance(value, BaseModel):
                value = value.model_dump_json()
            pieces.append(f"{key}:{value}")
    return "\n".join(pieces)


class WorkflowEngine:
    """Executes a v2 :class:`WorkflowGraph` as a DAG / state machine.

    The engine walks the graph from the start node, following transitions and
    evaluating branch nodes, until it reaches an end node. Each node's result
    is stored in the run context; per-node debug data flows to ``task_logger``.

    Parameters
    ==========
    graph: WorkflowGraph
        The parsed workflow definition.
    agent_service: Optional[AgentService]
        Persistence for agents/sessions/runs/chat history. ``None`` runs the
        workflow without any persistence (no chat memory across turns).
    task_logger: Optional[TaskLogger]
        Backend for per-node debug data and model statistics.
    client_factory: Optional[ClientFactory]
        Factory ``(model, parameters, stats_receiver) -> BaseLlmClient`` used to
        build LLM clients. Defaults to the provider factory; inject a fake for
        offline testing.
    rag_services: Optional[BaseRagService | dict[str, BaseRagService]]
        Services available to ``rag_query`` nodes. A bare service is registered
        under ``"default"``, which is what a node resolves to when neither it
        nor the workflow names one. Anything not passed here is looked up among
        the services registered with
        :func:`~kavalai.register_rag_service`, so a workflow served by
        ``python -m kavalai.server`` --- where nobody constructs the engine ---
        still works.
    max_node_visits: int
        Safety cap on total node executions to guard against infinite loops.
    default_llm_model: Optional[str]
        Model used when neither a node nor the graph names one, as
        ``provider/model``. The engine reads no environment variable for it:
        ``python -m kavalai.server`` passes ``KAVALAI_DEFAULT_LLM_MODEL`` here.
    default_llm_parameters: Optional[dict]
        Fleet-wide ``llm_kwargs`` applied to every model call, below the
        graph's and the node's own: node > graph > these > provider defaults.
        ``python -m kavalai.server`` fills it from the ``KAVALAI_LLM_*``
        variables.
    record_context: bool
        Whether ``runs.context`` keeps every node's data (the default) or only
        the run's input and output. The full context is what makes a run
        explainable afterwards; it is also a second copy of everything the
        run saw, which a deployer bound by data-protection rules may not want
        to keep. Off is an explicit choice, never a silent one.
    run_timeout: Optional[float]
        Seconds after which a run is cancelled and recorded as failed, unless
        ``run_stream(timeout=...)`` says otherwise. ``None`` (the default)
        sets no limit. ``python -m kavalai.server`` fills it from
        ``KAVALAI_AGENT_RUN_TIMEOUT_SECONDS``.
    telemetry: Optional[Telemetry]
        Where runs, nodes, tool calls and model calls are reported as spans,
        beside what ``agent_service`` and ``task_logger`` record. ``None``
        (the default) reports nothing. Pass
        :class:`kavalai.otel.OtelTelemetry` to export to OpenTelemetry. It is
        engine-level state: one instance serves every concurrent run.
    answer_cache: Optional[BaseAnswerCache]
        Where the answers of runs with ``store_cache`` are kept and those
        with ``use_cache`` look. ``None`` (the default) keeps them in the
        agent database, through ``agent_service``; an engine with neither
        refuses the cache arguments of a run. Engine-level state, opened and
        released by :meth:`connect` and :meth:`aclose`.
    cache_ttl: Optional[float]
        Seconds a cached answer lives when the run that stores it names no
        ``cache_ttl`` of its own. There is no built-in lifetime: storing
        with neither is refused.
    """

    def __init__(
        self,
        graph: WorkflowGraph,
        *,
        agent_service: Optional[AgentService] = None,
        task_logger: Optional[TaskLogger] = None,
        client_factory: Optional[ClientFactory] = None,
        data_models: Optional[dict[str, type[BaseModel]]] = None,
        rag_services: Optional[Union[Any, dict[str, Any]]] = None,
        max_node_visits: int = DEFAULT_MAX_NODE_VISITS,
        default_llm_model: Optional[str] = None,
        default_llm_parameters: Optional[dict] = None,
        record_context: bool = True,
        run_timeout: Optional[float] = None,
        telemetry: Optional[Telemetry] = None,
        answer_cache: Optional[BaseAnswerCache] = None,
        cache_ttl: Optional[float] = None,
    ) -> None:
        self.graph = graph
        self.answer_cache = answer_cache
        self.cache_ttl = cache_ttl
        self._graph_fingerprint: Optional[str] = None
        self.telemetry = telemetry or Telemetry()
        self.agent_service = agent_service
        self.task_logger = task_logger
        self.client_factory = client_factory or client_factory_module.make_client
        self.max_node_visits = max_node_visits
        self.default_llm_model = default_llm_model
        self.default_llm_parameters = dict(default_llm_parameters or {})
        self.record_context = record_context
        self.run_timeout = run_timeout
        # Registered services are built once and kept, like the kernel: a
        # service's registry and collection caches are only worth anything if
        # they outlive a single query.
        self._registered_rag_services: dict[str, Any] = {}

        # A single service is stored under "default", so the common case --- one
        # index, one collection --- names nothing at all in the YAML.
        if rag_services is None:
            self.rag_services: dict[str, Any] = {}
        elif isinstance(rag_services, dict):
            self.rag_services = dict(rag_services)
        else:
            self.rag_services = {DEFAULT_RAG_SERVICE: rag_services}

        # Data types are usually JSON-schema fragments compiled to Pydantic models
        # by the SchemaParser. ``data_models`` lets callers (e.g. the
        # WorkflowBuilder's ``data_model``) supply ready-made Pydantic models
        # directly; those names are used as-is and skip the parser.
        overrides = data_models or {}
        to_parse = {k: v for k, v in graph.data_types.items() if k not in overrides}
        self.parser = SchemaParser(to_parse)
        self.models = self.parser.parse_all()
        self.models.update(overrides)
        self.node_map = graph.node_map

        # Resolve every rag_query node's service name now, so a typo fails here
        # rather than the first time that branch is taken. Existence only ---
        # the service itself is built on first use.
        self._validate_rag_services()

        # The kernel is engine state: registered once, shared by every run.
        self.kernel = FunctionKernel(telemetry=self.telemetry)
        for server in graph.rest_servers:
            self.kernel.register_rest_server(server)
        for server in graph.mcp_servers:
            self.kernel.register_mcp_server(server)
        for func_config in graph.python_functions:
            module_path, func_name = func_config.path.rsplit(".", 1)
            module = importlib.import_module(module_path)
            func = getattr(module, func_name)
            if not getattr(func, "_is_kavalai_tool", False):
                func = pythontool(func)
            self.kernel.register_python_tool(func_config.name, func)

    @classmethod
    def from_yaml(cls, yaml_string: str, **kwargs: Any) -> "WorkflowEngine":
        """Build an engine from a YAML workflow definition string."""
        data = yaml.load(yaml_string, Loader=yaml.SafeLoader)  # nosec B506
        return cls.from_dict(data, **kwargs)

    @classmethod
    def from_yaml_path(cls, yaml_path: str, **kwargs: Any) -> "WorkflowEngine":
        """Build an engine from a YAML workflow definition file."""
        with open(yaml_path, "r") as f:
            return cls.from_yaml(f.read(), **kwargs)

    @classmethod
    def from_dict(cls, data: dict, **kwargs: Any) -> "WorkflowEngine":
        """Build an engine from a parsed workflow definition dict."""
        try:
            graph = WorkflowGraph(**data)
        except ValidationError as e:
            raise WorkflowException(f"Workflow validation failed: {e}") from e
        return cls(graph, **kwargs)

    async def connect(self) -> "WorkflowEngine":
        """Open the connections the workflow's tool servers need.

        Only MCP servers need this: they are separate processes (or HTTP
        endpoints) whose tool lists are discovered on connect. Calling it up
        front means a misconfigured server fails before any tokens are spent,
        and — more importantly — that an agent node is told about the MCP tools
        it has, instead of being handed an empty list because nothing has called
        one yet.

        Safe to call more than once; already-connected servers are skipped. The
        engine still connects lazily on first use if you never call this, so it
        is an optimisation and a fail-fast check rather than a requirement.

        Returns:
            The engine, so it can be used as ``engine = await
            WorkflowEngine.from_yaml_path(...).connect()``.
        """
        await self.kernel.connect_mcp_servers()
        if self.answer_cache:
            await self.answer_cache.connect()
        return self

    async def aclose(self) -> None:
        """Release the tool servers this engine owns.

        Call once when the engine is discarded — from a FastAPI lifespan, or at
        the end of a script. Runs must not do this: the kernel is engine state,
        shared by every run, so closing it mid-flight would tear down MCP
        sessions other runs are still using.
        """
        await self.kernel.close()
        if self.answer_cache:
            await self.answer_cache.aclose()

    async def __aenter__(self) -> "WorkflowEngine":
        return await self.connect()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def get_data_type(self, name: Optional[str]) -> Optional[type[BaseModel]]:
        return self.models.get(name) if name else None

    def _resolve_model(self, node_model: Optional[str]) -> str:
        model = node_model or self.graph.llm_model or self.default_llm_model
        if not model:
            raise WorkflowException(
                "No LLM model configured (set node.llm_model, graph.llm_model "
                "or the engine's default_llm_model)."
            )
        return model

    def _validate_rag_services(self) -> None:
        """Fail at load if a ``rag_query`` node names an unavailable service."""
        from kavalai.llm_clients import registry

        for node in self.graph.nodes:
            if not isinstance(node, RagQueryNode):
                continue
            name = node.service or self.graph.rag_service or DEFAULT_RAG_SERVICE
            if name in self.rag_services:
                continue
            if registry.rag_services.lookup(name) is not None:
                continue
            passed = sorted(self.rag_services) or "(none)"
            raise WorkflowException(
                f"Node '{node.name}' needs RAG service '{name}', which is "
                f"neither passed to the engine (rag_services={passed}) nor "
                f"registered ({registry.registered_rag_services()}). Pass it "
                "as rag_services=, or call register_rag_service() before the "
                "workflow is loaded."
            )

    def _resolve_rag_service(self, node_service: Optional[str]) -> Any:
        """Find the RAG service a ``rag_query`` node should use.

        Mirrors :meth:`_resolve_model`: the node wins, then the workflow's
        ``rag_service``, then ``"default"``. Services passed to the engine take
        precedence over registered ones, so a test can hand in a fake without
        touching global state. A registered service is built on first use and
        then kept for the engine's lifetime.
        """
        name = node_service or self.graph.rag_service or DEFAULT_RAG_SERVICE
        service = self.rag_services.get(name) or self._registered_rag_services.get(name)
        if service is not None:
            return service

        from kavalai.llm_clients.registry import RegistryError, make_rag_service

        try:
            service = make_rag_service(name)
        except RegistryError as error:
            passed = sorted(self.rag_services) or "(none)"
            raise WorkflowException(
                f"No RAG service '{name}'. Passed to the engine: {passed}. {error}"
            ) from error
        self._registered_rag_services[name] = service
        return service

    def _make_llm_client(
        self, node: Union[LLMNode, AgentNode], run_context: RunContext
    ) -> BaseLlmClient:
        """The client for one visit of a model node.

        Its parameters are the node's ``llm_kwargs`` over the graph's over the
        engine's defaults. When they ask for prompt caching, the calls of
        this node are given a cache key of their own, so that a provider
        which routes by key keeps one node's prompts together.
        """
        model = self._resolve_model(node.llm_model)
        merged = {
            **self.default_llm_parameters,
            **self.graph.llm_kwargs,
            **(node.llm_kwargs or {}),
        }
        if merged.get("prompt_cache") in ("short", "long"):
            merged.setdefault(
                "prompt_cache_key",
                client_factory_module.node_cache_key(self.graph.name, node.name),
            )
        parameters = client_factory_module.build_parameters(merged)
        # The accumulator belongs to the run, not the engine: one engine serves
        # many concurrent runs (see ``kavalai.server``), and a shared counter
        # would report each run's tokens against whichever run finished next.
        # It tallies the whole run and forwards each call to the task logger.
        return self.client_factory(model, parameters, run_context.token_stats)

    @staticmethod
    def _scoped_event(node: Node, chunk: StreamContent) -> WorkflowStreamEvent:
        """Rename a client stream chunk to node scope.

        The main ``response`` stream takes the node's name; any other stream
        (e.g. Gemini ``thought``, agent ``instructions``/``step<N>``) is
        prefixed with it.
        """
        name = node.name if chunk.name == "response" else f"{node.name}_{chunk.name}"
        return WorkflowStreamEvent(type=chunk.type, name=name, value=chunk.value)

    @staticmethod
    def _parse_streamed_output(
        output_type: Optional[type[BaseModel]], raw: Optional[str], *, raw_text: bool
    ) -> Any:
        """Parse a completed stream's value into the node's output type.

        ``raw_text`` marks a delta-mode buffer of raw model text (safe-parsed
        before validation); otherwise ``raw`` is the streamer's already
        safe-parsed complete value.
        """
        if raw is None:
            return None
        if not output_type:
            return raw
        if raw_text:
            return output_type.model_validate(safe_parse_json(raw))
        return output_type.model_validate_json(raw)

    async def _run_llm_node(
        self, node: LLMNode, run_context: RunContext
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        input_data = await run_context.prepare_tool_inputs(node)
        rendered_prompt = await run_context.render_prompt(node.prompt)
        text = make_prompt(rendered_prompt, input_data)

        messages = [ChatMessage(role="system", content=text)]
        messages.extend(await self._chat_history(node, run_context))

        client = self._make_llm_client(node, run_context)
        output_type = self.get_data_type(node.output)

        start = time.perf_counter()
        streamer = await client.stream_chat_completions(
            chat_history=ChatHistory(messages=messages),
            response_model=output_type,
            stream_delta=node.stream_delta,
        )

        buffer = ""
        response_value: Optional[str] = None
        async for chunk in streamer:
            if chunk.type == "restart":
                buffer = ""
                # A restart tells a client to discard partial output; a node
                # that streams nothing has none to discard.
                if node.stream_output:
                    yield self._scoped_event(node, chunk)
                continue
            if chunk.name == "response":
                if chunk.type == "partial" and node.stream_delta:
                    buffer += chunk.value or ""
                elif chunk.type == "complete":
                    response_value = buffer if node.stream_delta else chunk.value
            if node.stream_output:
                yield self._scoped_event(node, chunk)
        duration = time.perf_counter() - start

        response = self._parse_streamed_output(
            output_type, response_value, raw_text=node.stream_delta
        )
        self._store_output(
            run_context,
            node,
            response,
            inputs=input_data,
            prompt=text,
            duration=duration,
        )

    async def _chat_history(
        self,
        node: Union[LLMNode, AgentNode],
        run_context: RunContext,
        *,
        exclude_current_run: bool = False,
    ) -> list[ChatMessage]:
        """The session's chat history as the node's settings window it.

        Empty when the node has ``use_history`` off or the run is not recorded
        (no ``AgentService`` or no session). ``exclude_current_run`` leaves out
        the user message the engine recorded for this run, for a node whose
        prompt already carries it.
        """
        if not (node.use_history and self.agent_service and run_context.session_id):
            return []
        history = await self.agent_service.get_chat_history(
            run_context.session_id,
            limit=node.history_limit,
            max_chars=node.history_max_chars,
            exclude_run_id=run_context.run_id if exclude_current_run else None,
        )
        return [ChatMessage(role=msg.role, content=msg.content) for msg in history]

    async def _run_agent_node(
        self, node: AgentNode, run_context: RunContext
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        input_data = await run_context.prepare_tool_inputs(node)
        rendered_prompt = await run_context.render_prompt(node.prompt)
        # The agent's prompt is the current turn, so the history stops before
        # this run's user message; the LLM node sends it as the last message
        # because its prompt is a system message alone.
        history = await self._chat_history(node, run_context, exclude_current_run=True)
        client = self._make_llm_client(node, run_context)
        output_type = self.get_data_type(node.output)

        agent = Agent(
            llm_client=client,
            kernel=self.kernel,
            run_context=run_context,
            # Passed through verbatim: absent means every tool, ``[]`` means
            # none, exactly as in the Python API.
            allowed_tools=node.allowed_tools,
            # Turns the agent's internal tool calls into task rows. An observer
            # rather than a stream event on purpose: chunks this node does not
            # recognise are forwarded to SSE consumers, so a new event type
            # would leak agent internals onto the public streaming contract.
            on_step=self._make_step_logger(node, run_context),
        )
        streams_anything = (
            node.stream_output or node.stream_instructions or node.stream_partials
        )
        start = time.perf_counter()
        result_value: Optional[str] = None
        async for chunk in agent.prompt_stream(
            prompt=rendered_prompt,
            response_model=output_type,
            max_steps=node.max_steps,
            stream_output=node.stream_output,
            stream_instructions=node.stream_instructions,
            stream_partials=node.stream_partials,
            stream_delta=node.stream_delta,
            history=history,
            # The node's declared inputs are the agent's context variables —
            # not the whole run context, which holds every earlier output.
            inputs=input_data,
            # The history ends on the previous turn: the step message states the
            # current one, as the LLM node sends it as the last message.
            request=run_context.user_message,
        ):
            if chunk.name == "response" and chunk.type == "complete":
                result_value = chunk.value
                if node.stream_output:
                    yield self._scoped_event(node, chunk)
            elif chunk.type == "restart" and not streams_anything:
                continue
            else:
                # The agent already gates its progress streams by the flags.
                yield self._scoped_event(node, chunk)
        duration = time.perf_counter() - start

        result = self._parse_streamed_output(output_type, result_value, raw_text=False)
        self._store_output(
            run_context,
            node,
            result,
            inputs=input_data,
            prompt=rendered_prompt,
            duration=duration,
        )

    def _make_step_logger(
        self, node: AgentNode, run_context: RunContext
    ) -> Optional[Callable[[dict], None]]:
        """Build the ``on_step`` observer that records an agent's tool calls.

        One ``tool_call`` row per call the agent made, naming the node that
        made it. The agent step is a field on the row rather than a level of
        nesting: it is only ever read as a number, and keeping the tree one
        level deep is what lets ``parent_task_name`` be the join key.
        """
        if not (run_context.task_logger or self.task_logger):
            return None

        def log_step(step_record: dict) -> None:
            for call in step_record.get("tool_calls") or []:
                self._log_task(
                    run_context,
                    name=_tool_short_name(call.get("name") or ""),
                    node_type="tool_call",
                    inputs={
                        "args": call.get("args"),
                        "step": step_record.get("index"),
                        "call_id": call.get("call_id"),
                    },
                    output=call.get("output"),
                    duration=call.get("duration_seconds") or 0.0,
                    seq=run_context.next_seq(),
                    parent_task_name=node.name,
                    tool_uri=call.get("name"),
                )

        return log_step

    async def _run_function_node(
        self, node: FunctionNode, run_context: RunContext
    ) -> None:
        inputs = await run_context.prepare_tool_inputs(node)
        output_type = self.get_data_type(node.output)

        call_kwargs: dict[str, Any] = {}
        if node.tool.startswith("rest://"):
            call_kwargs["method"] = node.method

        start = time.perf_counter()
        result = await self.kernel.call_tool(
            tool_uri=node.tool,
            arguments=inputs,
            output_type=output_type,
            **call_kwargs,
        )
        duration = time.perf_counter() - start

        # ``tool_uri`` on a function node's own row is what makes one predicate
        # find every call to a tool, whether a human wired it into the YAML or
        # an agent chose it at step 3.
        self._store_output(
            run_context,
            node,
            result,
            inputs=inputs,
            duration=duration,
            tool_uri=node.tool,
        )

    async def _run_rag_query_node(
        self, node: RagQueryNode, run_context: RunContext, event_data: dict
    ) -> None:
        """Query a RAG service and store the hits in the run context.

        Read-only: ``query`` is the only method this reaches for. The query
        embedding is reported to the run's token accumulator, so it is
        attributed to the agent, session and run like any other model call.
        ``min_similarity`` is applied here rather than left to the service, so
        it means the same on a backend that predates it. ``match`` is passed
        only when the node sets one, and then as ``match=`` whatever the
        service: a backend that cannot filter fails the call rather than
        answering from the whole collection.
        """
        service = self._resolve_rag_service(node.service)
        query = await run_context.render_prompt(node.query)
        collection = node.collection or self.graph.rag_collection
        match = await self._render_match(node.match, run_context)

        arguments: dict[str, Any] = {
            "text": query,
            "top_k": node.top_k,
            "collection_name": collection,
            "source_ids": node.source_ids,
            "keep_best": node.keep_best,
            "include_content": True,
        }
        if match is not None:
            arguments["match"] = match
        if run_context.token_stats is not None and _accepts_keyword(
            service.query, "stats_receiver"
        ):
            arguments["stats_receiver"] = run_context.token_stats

        start = time.perf_counter()
        hits = await service.query(**arguments)
        duration = time.perf_counter() - start
        if node.min_similarity is not None:
            hits = [hit for hit in hits if hit.similarity >= node.min_similarity]
        summary = [_hit_summary(hit) for hit in hits]
        event_data["hits"] = summary

        # "results" keeps scores and metadata reachable for routing; "content"
        # is what a following llm node's prompt usually wants, without the
        # UUIDs and timestamps a serialised result list would carry into it.
        if node.store == "content":
            value = "\n\n".join(hit.content or "" for hit in hits)
            recorded = {"content": value, "hits": summary}
        else:
            value = hits
            recorded = value

        self._store_output(
            run_context,
            node,
            value,
            inputs={
                "query": query,
                "collection": collection,
                "top_k": node.top_k,
                "source_ids": node.source_ids,
                "match": match,
                "min_similarity": node.min_similarity,
            },
            duration=duration,
            recorded_output=recorded,
        )

    @staticmethod
    async def _render_match(
        match: Optional[dict], run_context: RunContext
    ) -> Optional[dict]:
        """Render a ``rag_query`` node's metadata filter for this run.

        String values are templates rendered with
        :meth:`~kavalai.run_context.RunContext.render_value`, so a value that
        is one placeholder keeps the type of what it references; numbers and
        booleans written in the document are passed as they are.
        """
        if match is None:
            return None
        return {
            key: await run_context.render_value(value)
            if isinstance(value, str)
            else value
            for key, value in match.items()
        }

    def _store_output(
        self,
        run_context: RunContext,
        node: Union[LLMNode, AgentNode, FunctionNode, RagQueryNode],
        value: Any,
        *,
        inputs: Optional[dict],
        prompt: Optional[str] = None,
        duration: float,
        tool_uri: Optional[str] = None,
        recorded_output: Any = None,
    ) -> None:
        """Store a node's result under ``node.output`` and write its task row.

        ``recorded_output`` replaces ``value`` on the task row when the row
        should say more than the context holds — a ``rag_query`` node storing
        only text still records which hits the text came from.
        """
        run_context.data[node.output] = value
        self._log_node(
            run_context,
            node,
            inputs=inputs,
            output=value if recorded_output is None else recorded_output,
            prompt=prompt,
            duration=duration,
            tool_uri=tool_uri,
        )

    def _log_task(
        self,
        run_context: RunContext,
        *,
        name: str,
        node_type: str,
        inputs: Optional[dict],
        output: Any,
        prompt: Optional[str] = None,
        duration: float,
        errors: Optional[list[str]] = None,
        seq: Optional[int] = None,
        parent_task_name: Optional[str] = None,
        tool_uri: Optional[str] = None,
    ) -> None:
        """Write one task row.

        ``seq`` defaults to the sequence number the walk loop reserved for the
        node currently executing in this context. Child rows (an agent's tool
        calls) pass their own, drawn from the run counter as they happen, so
        they sort after their parent and before the next node.
        """
        logger_for_run = run_context.task_logger or self.task_logger
        if not logger_for_run:
            return
        logger_for_run.log_node(
            run_id=str(run_context.run_id) if run_context.run_id else None,
            session_id=str(run_context.session_id) if run_context.session_id else None,
            agent_id=str(run_context.agent_id) if run_context.agent_id else None,
            node_name=name,
            node_type=node_type,
            inputs=to_plain(inputs) if inputs else inputs,
            output=to_plain(output) if output is not None else None,
            prompt=prompt,
            duration=duration,
            errors=errors,
            seq=run_context.current_seq if seq is None else seq,
            parent_task_name=parent_task_name,
            tool_uri=tool_uri,
        )

    def _log_node(
        self,
        run_context: RunContext,
        node: Node,
        *,
        inputs: Optional[dict],
        output: Any,
        prompt: Optional[str] = None,
        duration: float = 0.0,
        tool_uri: Optional[str] = None,
    ) -> None:
        """Write the task row for one visit to ``node``."""
        self._log_task(
            run_context,
            name=node.name,
            node_type=node.type,
            inputs=inputs,
            output=output,
            prompt=prompt,
            duration=duration,
            tool_uri=tool_uri,
        )

    def _log_branch(
        self, run_context: RunContext, node: Node, decision: BranchDecision
    ) -> None:
        """Record which arm a branch node took, and on what value."""
        if not decision.matched:
            logger.warning(
                f"Switch node '{node.name}' found no case for "
                f"{decision.expr}={decision.value!r}; falling back to "
                f"'{decision.taken}'."
            )
        self._log_task(
            run_context,
            name=node.name,
            node_type=node.type,
            inputs=decision.as_inputs(),
            output=decision.as_output(),
            duration=0.0,
        )

    def _next_node(
        self, node: Node, run_context: RunContext
    ) -> tuple[Optional[str], Optional[BranchDecision]]:
        """Return the next node's name and, for a branch node, why.

        Pure: the decision is returned as data and recorded by the caller, so
        this stays testable without a logger, a database or an event loop.
        """
        if isinstance(node, EndNode):
            return None, None
        if isinstance(node, IfNode):
            value = evaluate_bool(node.condition, run_context.data)
            taken = node.then if value else node.else_
            return taken, BranchDecision(node.condition, value, taken, matched=True)
        if isinstance(node, SwitchNode):
            value = evaluate_value(node.expr, run_context.data)
            taken = node.cases.get(value, node.default)
            return taken, BranchDecision(
                node.expr, value, taken, matched=value in node.cases
            )
        return node.next, None

    async def _execute_node(
        self,
        node: Node,
        run_context: RunContext,
        state: WorkflowState,
        budget: _VisitBudget,
        event_data: dict,
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        """Run a side-effecting node (branch nodes are pure routing).

        ``event_data`` is filled by nodes that report something on their
        ``node_completed`` event; today that is a ``rag_query`` node's hits.
        """
        if isinstance(node, LLMNode):
            async for event in self._run_llm_node(node, run_context):
                yield event
        elif isinstance(node, AgentNode):
            async for event in self._run_agent_node(node, run_context):
                yield event
        elif isinstance(node, FunctionNode):
            await self._run_function_node(node, run_context)
        elif isinstance(node, RagQueryNode):
            await self._run_rag_query_node(node, run_context, event_data)
        elif isinstance(node, ParallelNode):
            async for event in self._run_parallel_node(
                node, run_context, state, budget
            ):
                yield event
        elif isinstance(node, (StartNode, EndNode)):
            # No side effect, but a row all the same: the invariant is that one
            # visit writes one row, so ``ORDER BY seq`` is the executed path
            # rather than the subset of it that happened to do something.
            self._log_node(run_context, node, inputs=None, output=None)
        # if / switch nodes are recorded from their decision, in the walk loop.

    @staticmethod
    def _branch_context(parent: RunContext) -> RunContext:
        """A private context for one branch, seeded with the parent's data.

        The copy is shallow: branches read the same input objects but write
        their own keys, so nothing they produce is visible to a sibling until
        :meth:`_merge_branch_contexts` runs at the join.
        """
        return RunContext(
            agent_id=parent.agent_id,
            session_id=parent.session_id,
            run_id=parent.run_id,
            data=dict(parent.data),
            templates=parent.templates,
            template_overrides=parent.template_overrides,
            agent_service=parent.agent_service,
            # Shared on purpose: branches are part of one run, so their model
            # calls belong in the same total, and their task rows draw from one
            # sequence — which is what makes the interleaving readable.
            token_stats=parent.token_stats,
            seq_counter=parent.seq_counter,
            task_logger=parent.task_logger,
            started_at=parent.started_at,
            user_message=parent.user_message,
        )

    @staticmethod
    def _merge_branch_contexts(
        parent: RunContext, branch_contexts: list[RunContext]
    ) -> None:
        """Copy each branch's writes back into the parent context.

        Only entries a branch actually replaced are copied — everything else is
        still the identical object the branch was seeded with. The graph
        validator guarantees no two branches write the same key, so the merge
        order cannot matter.
        """
        for context in branch_contexts:
            for key, value in context.data.items():
                if key not in parent.data or parent.data[key] is not value:
                    parent.data[key] = value

    async def _run_parallel_node(
        self,
        node: ParallelNode,
        run_context: RunContext,
        state: WorkflowState,
        budget: _VisitBudget,
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        """Walk every branch concurrently and rejoin at ``node.next``.

        Events from all branches are interleaved onto one stream as they are
        produced; each carries its own node name, so a client can tell them
        apart. Node traces are kept per branch and appended in branch order, so
        ``state.trace`` stays deterministic even though execution is not.
        """
        contexts = [self._branch_context(run_context) for _ in node.branches]
        traces: list[list[str]] = [[] for _ in node.branches]
        queue: asyncio.Queue = asyncio.Queue()
        limit = (
            asyncio.Semaphore(node.max_concurrency)
            if node.max_concurrency is not None
            else None
        )

        async def walk_branch(index: int, entry: str) -> None:
            try:
                if limit is not None:
                    await limit.acquire()
                try:
                    async for event in self._walk_from(
                        entry,
                        contexts[index],
                        state,
                        budget,
                        trace=traces[index],
                        stop_at=node.next,
                        record_state=False,
                    ):
                        queue.put_nowait(("event", event))
                finally:
                    if limit is not None:
                        limit.release()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # surfaced to the driver below
                queue.put_nowait(("error", exc))
            else:
                queue.put_nowait(("done", None))

        tasks = [
            asyncio.create_task(walk_branch(i, entry), name=f"{node.name}:{entry}")
            for i, entry in enumerate(node.branches)
        ]
        # Recorded before the fan-out so the row sorts ahead of everything the
        # branches write, which is what makes an interleaved sequence readable.
        self._log_node(
            run_context, node, inputs=None, output={"branches": list(node.branches)}
        )
        logger.debug(
            f"Parallel node '{node.name}' fanning out to {len(tasks)} branch(es): "
            f"{', '.join(node.branches)}"
        )
        try:
            remaining = len(tasks)
            while remaining:
                kind, payload = await queue.get()
                if kind == "event":
                    yield payload
                elif kind == "done":
                    remaining -= 1
                else:
                    raise payload
        finally:
            # Also the failure path: the siblings of a failed branch are
            # cancelled before the error propagates, so a long-running branch
            # cannot outlive the run.
            await self._cancel_all(tasks)

        for trace in traces:
            state.trace.extend(trace)
        self._merge_branch_contexts(run_context, contexts)

    @staticmethod
    async def _cancel_all(tasks: list[asyncio.Task]) -> None:
        """Cancel any still-running branch tasks and wait for them to unwind."""
        pending = [t for t in tasks if not t.done()]
        if not pending:
            return
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    async def run(
        self,
        input_data: dict,
        *,
        session_id: Optional[str] = None,
        external_id: Optional[str] = None,
        task_logger: Optional[TaskLogger] = None,
        templates: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        use_cache: bool = False,
        store_cache: bool = False,
        cache_ttl: Optional[float] = None,
        cache_scope: Optional[CacheScope] = None,
        cache_key: Any = None,
    ) -> WorkflowState:
        """Execute the workflow for ``input_data`` and return the final state.

        Drains :meth:`run_stream` — the single execution path.

        Args:
            task_logger: Records this run only, instead of the engine's own
                logger. Pass a
                :class:`~kavalai.workflow.tasklog.MemoryTaskLogger` to get the
                run's trajectory back without a database — this is what the
                evaluation runner does, and what makes one engine safe to share
                across concurrent runs that each want their own trace.
            templates: Template values for this run only. See
                :meth:`run_stream`.
            timeout: Seconds before the run is cancelled. See
                :meth:`run_stream`.
            use_cache: Look the answer up in the answer cache before walking
                the workflow, and serve an unexpired entry instead. See
                :meth:`run_stream`.
            store_cache: Store the output of a successful run in the answer
                cache, replacing the entry there.
            cache_ttl: Seconds an entry written by this run lives.
            cache_scope: Whose entries the run reads and writes.
            cache_key: A value that stands in for the input in the cache key.
        """
        state = WorkflowState(workflow_name=self.graph.name)
        async for _ in self.run_stream(
            input_data,
            session_id=session_id,
            external_id=external_id,
            state=state,
            task_logger=task_logger,
            templates=templates,
            timeout=timeout,
            use_cache=use_cache,
            store_cache=store_cache,
            cache_ttl=cache_ttl,
            cache_scope=cache_scope,
            cache_key=cache_key,
        ):
            pass
        return state

    def _merge_templates(self, overrides: Optional[dict[str, str]]) -> dict[str, str]:
        """The graph's templates with this run's values applied.

        Only templates the document declares may be overridden: the document
        then still lists every template a prompt can reference, and a
        misspelt name fails instead of being ignored.
        """
        merged = {t.name: t.value for t in self.graph.templates}
        if not overrides:
            return merged
        unknown = sorted(set(overrides) - set(merged))
        if unknown:
            raise WorkflowException(
                f"Template(s) {unknown} are not declared by workflow "
                f"'{self.graph.name}' (declared: {sorted(merged) or 'none'}). "
                "Declare a template in the document before passing a value "
                "for it."
            )
        not_text = sorted(k for k, v in overrides.items() if not isinstance(v, str))
        if not_text:
            raise WorkflowException(f"Template value(s) {not_text} are not strings.")
        merged.update(overrides)
        return merged

    def _new_run_context(
        self,
        input_data: dict,
        templates: Optional[dict[str, str]],
        run_logger: Optional[TaskLogger],
    ) -> RunContext:
        """The context of one run: its validated input, templates and counters.

        Raises before anything is recorded when the input does not validate or
        a template value is not one the workflow declares.
        """
        run_templates = self._merge_templates(templates)
        parsed_input = self.get_data_type("input")(**input_data)

        run_context = RunContext()
        run_context.started_at = time.perf_counter()
        # One aggregator per run, carried on the run context, so concurrent runs
        # on the same engine never see each other's tokens.
        run_context.token_stats = TokenAccumulator(run_logger, telemetry=self.telemetry)
        # One sequence per run, shared with every parallel branch. The event
        # loop is single-threaded, so allocation order is execution order.
        run_context.seq_counter = itertools.count()
        run_context.task_logger = run_logger
        run_context.data["input"] = parsed_input
        run_context.user_message = getattr(
            parsed_input, "user_message", str(input_data)
        )
        run_context.templates = run_templates
        run_context.template_overrides = dict(templates or {})
        return run_context

    async def _begin_recording(
        self,
        run_context: RunContext,
        state: WorkflowState,
        *,
        session_id: Optional[str],
        external_id: Optional[str],
    ) -> None:
        """Create the run row and its user message, and note their ids.

        The agent, session and run ids go onto the run context, the state and
        the token accumulator, so every later record of the run carries them.
        """
        agent, session, run = await self.agent_service.initialize_workflow_run(
            agent_name=self.graph.name,
            agent_description=self.graph.description,
            input_schema=self.graph.data_types.get("input"),
            output_schema=self.graph.data_types.get(self.graph.output_type),
            workflow=self.graph.model_dump(),
            session_id=UUID(session_id) if session_id else None,
            external_id=external_id,
            input_data=state.input_data,
        )
        run_context.agent_id = agent.id
        run_context.session_id = session.id
        run_context.run_id = run.id
        # Lets ``history:`` inputs resolve values from previous runs.
        run_context.agent_service = self.agent_service
        # The accumulator is not shared with any other run, so setting these
        # once is safe.
        token_stats = run_context.token_stats
        token_stats.agent_id = str(agent.id)
        token_stats.session_id = str(session.id)
        token_stats.run_id = str(run.id)
        state.agent_id = str(agent.id)
        state.session_id = str(session.id)
        state.run_id = str(run.id)

        await self.agent_service.add_chat_message(
            agent_id=agent.id,
            session_id=session.id,
            run_id=run.id,
            role="user",
            content=run_context.user_message,
        )

    async def run_stream(
        self,
        input_data: dict,
        *,
        session_id: Optional[str] = None,
        external_id: Optional[str] = None,
        state: Optional[WorkflowState] = None,
        task_logger: Optional[TaskLogger] = None,
        templates: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        use_cache: bool = False,
        store_cache: bool = False,
        cache_ttl: Optional[float] = None,
        cache_scope: Optional[CacheScope] = None,
        cache_key: Any = None,
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        """Execute the workflow, yielding :class:`WorkflowStreamEvent` events.

        Lifecycle events (``workflow_started``, ``node_started`` /
        ``node_completed``, ``workflow_completed`` / ``workflow_failed``)
        frame the run; nodes with streaming enabled contribute ``partial`` /
        ``complete`` / ``restart`` content events in between.

        Closing the generator early (e.g. the SSE client disconnected) aborts
        the run; the abort is recorded on the run row, best-effort. On failure
        a ``workflow_failed`` event is yielded before the
        :class:`WorkflowException` is raised to the caller.

        Args:
            input_data: The workflow input.
            session_id: Optional session to continue.
            external_id: Optional caller-supplied session key.
            state: Optional :class:`WorkflowState` instance populated in
                place, so blocking callers can read the final state after
                draining the stream.
            task_logger: Records this run only, instead of the engine's own
                logger. See :meth:`run`.
            templates: Values for templates the workflow declares, for this
                run only. They are rendered in one pass like every template
                value, so text passed here is never interpreted as template
                syntax, and they are recorded with the run. This is a Python
                argument and deliberately not a field of the HTTP request: a
                request field would let a caller rewrite the author's
                instructions.
            timeout: Seconds after which the run is cancelled — parallel
                branches included — and recorded as failed with a
                :class:`~kavalai.workflow.models.WorkflowTimeoutError`.
                Defaults to the engine's ``run_timeout``.
            use_cache: Look the answer up in the answer cache first. An
                unexpired entry is served as this run's output: the workflow
                is not walked, no node runs and no model is called, and
                ``workflow_completed`` carries ``cached=True``. The run is
                still recorded, with ids of its own, as a run of one
                ``cache`` task. On a miss the workflow runs as usual.
            store_cache: Store the output of a successful run in the answer
                cache, replacing any entry under the same key. A failed,
                timed-out or truncated run stores nothing. Without
                ``use_cache`` the workflow always runs, which is what a
                script that precomputes or refreshes answers wants; with it,
                answers are cached as they are first asked for.
            cache_ttl: Seconds an entry written by this run lives. Defaults
                to the engine's ``cache_ttl``; storing with neither is
                refused.
            cache_scope: Whose entries the run reads and writes: an
                ``external_id``, or :data:`~kavalai.GLOBAL_SCOPE` for entries
                every caller of the agent shares. Defaults to the run's
                ``external_id``; a run with neither is refused.
            cache_key: A JSON-serialisable value that stands in for the input
                in the cache key — narrower than the input, to leave out a
                field the answer does not depend on, or wider, to include
                something outside the input that it does. The agent, the
                workflow and the scope stay part of the key.

        Raises:
            WorkflowException: The run failed, or its arguments were refused
                before anything was recorded — an undeclared template, or
                cache arguments without a store, a scope or a lifetime.
        """
        invocation_id = uuid4().hex[:8]
        run_logger = task_logger or self.task_logger
        run_timeout = timeout if timeout is not None else self.run_timeout
        run_context = self._new_run_context(input_data, templates, run_logger)
        token_stats = run_context.token_stats
        cache = self._cache_request(
            run_context,
            external_id=external_id,
            use_cache=use_cache,
            store_cache=store_cache,
            cache_ttl=cache_ttl,
            cache_scope=cache_scope,
            cache_key=cache_key,
        )

        if state is None:
            state = WorkflowState(workflow_name=self.graph.name)
        state.status = "running"
        state.input_data = to_plain(input_data)
        state.invocation_id = invocation_id

        # Bind the invocation id onto every log record emitted during the run —
        # the engine, the agent loop and the LLM clients — so an entire
        # invocation can be grepped out of the logs by its id.
        with logger.contextualize(invocation_id=invocation_id):
            logger.info(f"[{invocation_id}] Starting workflow '{self.graph.name}'")

            if self.agent_service:
                await self._begin_recording(
                    run_context, state, session_id=session_id, external_id=external_id
                )

            # Started from the context current here, so a host's request span
            # becomes the run's parent.
            run_span = self.telemetry.start_run(
                workflow=self.graph.name,
                agent_id=state.agent_id,
                session_id=state.session_id,
                run_id=state.run_id,
                external_id=external_id,
                invocation_id=invocation_id,
            )
            try:
                yield self._run_event("workflow_started", state)
                cached_answer = await self._cached_answer(cache, state)
                if cached_answer:
                    await self._serve_cached(cached_answer, cache, run_context, state)
                else:
                    walk = self._walk_from(
                        self.graph.start,
                        run_context,
                        state,
                        _VisitBudget(self.max_node_visits),
                        trace=state.trace,
                    )
                    async for event in self.telemetry.within(
                        run_span, _within_deadline(walk, run_timeout)
                    ):
                        yield event
                    await self._store_answer(cache, run_context, state)
                state.token_usage = token_stats.summary()
                yield self._run_event(
                    "workflow_completed",
                    state,
                    output_data=state.output_data,
                    token_usage=state.token_usage,
                    cached=state.cached,
                )
            except (GeneratorExit, asyncio.CancelledError):
                # The consumer went away (client disconnect / task cancel):
                # abort the run and record it — no events may be yielded here,
                # and the recording is best-effort during teardown.
                state.status = "failed"
                state.error = "aborted: client disconnected"
                try:
                    await self._record_failure(run_context, state)
                except BaseException:
                    logger.warning(
                        f"[{invocation_id}] Could not record aborted run "
                        f"{run_context.run_id}"
                    )
                raise
            except WorkflowException as e:
                state.status = "failed"
                state.error = str(e)
                await self._record_failure(run_context, state)
                yield self._run_event("workflow_failed", state, value=state.error)
                raise
            except Exception as e:
                state.status = "failed"
                state.error = str(e)
                await self._record_failure(run_context, state)
                yield self._run_event("workflow_failed", state, value=state.error)
                raise WorkflowException(e) from e
            finally:
                # The kernel is deliberately not closed here: it is engine
                # state, released by :meth:`aclose`, and other runs may still be
                # using its MCP sessions.
                state.token_usage = token_stats.summary()
                self.telemetry.end_run(
                    run_span,
                    status=state.status,
                    error=state.error,
                    token_usage=state.token_usage,
                    duration_seconds=state.duration_seconds,
                )
                if run_logger:
                    await run_logger.flush()
                self._log_token_usage(invocation_id, token_stats)

    def check_cache_arguments(
        self,
        *,
        external_id: Optional[str] = None,
        use_cache: bool = False,
        store_cache: bool = False,
        cache_ttl: Optional[float] = None,
        cache_scope: Optional[CacheScope] = None,
        cache_key: Any = None,
    ) -> None:
        """Refuse answer-cache arguments a run could not honour.

        What :meth:`run_stream` checks before it records anything, for a host
        that wants to answer a bad request before it starts a stream.

        Raises:
            WorkflowException: The arguments name no scope, no lifetime to
                store under, or a key that is not JSON-serialisable; the
                engine has nowhere to keep answers; or cache arguments are
                given without ``use_cache`` or ``store_cache``.
        """
        self._resolved_cache_arguments(
            external_id=external_id,
            use_cache=use_cache,
            store_cache=store_cache,
            cache_ttl=cache_ttl,
            cache_scope=cache_scope,
            cache_key=cache_key,
        )

    def _resolved_cache_arguments(
        self,
        *,
        external_id: Optional[str],
        use_cache: bool,
        store_cache: bool,
        cache_ttl: Optional[float],
        cache_scope: Optional[CacheScope],
        cache_key: Any,
    ) -> Optional[tuple[BaseAnswerCache, Optional[str], Optional[float]]]:
        """The store, scope and lifetime of a run's cache use, or ``None``.

        Every refusal is raised here, before the run is recorded: a cache
        argument that was silently ignored would be a run the caller believes
        was cached.
        """
        if not (use_cache or store_cache):
            ignored = [
                name
                for name, value in (
                    ("cache_ttl", cache_ttl),
                    ("cache_scope", cache_scope),
                    ("cache_key", cache_key),
                )
                if value is not None
            ]
            if ignored:
                raise WorkflowException(
                    f"{', '.join(ignored)} has no effect without use_cache or "
                    "store_cache."
                )
            return None

        ttl = cache_ttl if cache_ttl is not None else self.cache_ttl
        if store_cache and ttl is None:
            raise WorkflowException(
                "store_cache needs a lifetime: pass cache_ttl= to the run or "
                "to the engine. There is no built-in one, because no single "
                "lifetime suits both data that changes hourly and data that "
                "changes monthly."
            )
        if ttl is not None and ttl <= 0:
            raise WorkflowException(f"cache_ttl must be positive, got {ttl}.")
        try:
            scope = resolve_scope(cache_scope, external_id)
            if cache_key is not None:
                fingerprint(cache_key)
        except ValueError as error:
            raise WorkflowException(
                str(error).replace("The value", "cache_key")
            ) from error
        return self._answer_cache(), scope, ttl

    def _cache_request(
        self,
        run_context: RunContext,
        *,
        use_cache: bool,
        store_cache: bool,
        cache_key: Any,
        **arguments: Any,
    ) -> Optional[CacheRequest]:
        """What this run asked of the answer cache, or ``None`` for nothing."""
        resolved = self._resolved_cache_arguments(
            use_cache=use_cache,
            store_cache=store_cache,
            cache_key=cache_key,
            **arguments,
        )
        if resolved is None:
            return None
        store, scope, ttl = resolved
        workflow = self._workflow_fingerprint(run_context.template_overrides)
        asked = (
            run_context.data["input"].model_dump(mode="json")
            if cache_key is None
            else cache_key
        )
        return CacheRequest(
            store=store,
            key=answer_cache_key(
                agent_name=self.graph.name,
                workflow_fingerprint=workflow,
                scope=scope,
                value=asked,
            ),
            scope=scope,
            workflow_fingerprint=workflow,
            read=use_cache,
            write=store_cache,
            ttl=ttl,
        )

    def _answer_cache(self) -> BaseAnswerCache:
        """The engine's answer cache, built over the agent database if unset."""
        if self.answer_cache is None:
            if not self.agent_service:
                raise WorkflowException(
                    "use_cache and store_cache need somewhere to keep the "
                    "answers: pass answer_cache= to the engine, or an "
                    "agent_service, whose database then holds them."
                )
            self.answer_cache = DatabaseAnswerCache(self.agent_service)
        return self.answer_cache

    def _workflow_fingerprint(self, template_overrides: dict[str, str]) -> str:
        """Identifies everything that shapes an answer besides its input.

        The workflow document, the engine's model defaults and this run's
        template values. An entry written under another fingerprint has
        another key, so a changed prompt or model is never answered from an
        old entry.
        """
        if self._graph_fingerprint is None:
            self._graph_fingerprint = fingerprint(
                {
                    "workflow": self.graph.model_dump(mode="json"),
                    "default_llm_model": self.default_llm_model,
                    "default_llm_parameters": self.default_llm_parameters,
                }
            )
        if not template_overrides:
            return self._graph_fingerprint
        return fingerprint(
            {"engine": self._graph_fingerprint, "templates": template_overrides}
        )

    async def _cached_answer(
        self, cache: Optional[CacheRequest], state: WorkflowState
    ) -> Optional[CachedAnswer]:
        """The stored answer this run is served, if it asked and there is one.

        A store that fails is a miss: a cache outage costs latency, not the
        run.
        """
        if cache is None:
            return None
        try:
            return await cache.lookup()
        except Exception as error:
            logger.warning(
                f"[{state.invocation_id}] Answer cache lookup failed, running "
                f"the workflow: {error}"
            )
            return None

    async def _serve_cached(
        self,
        entry: CachedAnswer,
        cache: CacheRequest,
        run_context: RunContext,
        state: WorkflowState,
    ) -> None:
        """Complete the run with a stored answer instead of walking the graph.

        The run is recorded like any other — its own run row, the assistant
        message, the duration — plus one ``cache`` task that says where the
        answer came from, so the task debugger shows a run of one step.
        """
        state.cached = True
        served_from = {
            "key": cache.key,
            "scope": "global" if cache.scope is None else cache.scope,
            "source_run_id": str(entry.source_run_id) if entry.source_run_id else None,
            "created_at": entry.created_at.isoformat(),
            "expires_at": entry.expires_at.isoformat(),
        }
        self._log_task(
            run_context,
            name=CACHE_TASK_NAME,
            node_type="cache",
            inputs={**served_from, "stored_input": entry.input_data},
            output=entry.output_data,
            duration=self._elapsed(run_context) or 0.0,
            seq=next(run_context.seq_counter),
        )
        await self._record_completion(
            run_context,
            state,
            entry.output_data,
            context=lambda: {
                "input": to_plain(run_context.data.get("input")),
                "cache": served_from,
            },
            served=entry,
        )

    async def _store_answer(
        self,
        cache: Optional[CacheRequest],
        run_context: RunContext,
        state: WorkflowState,
    ) -> None:
        """Store a completed run's output, if the run asked for that.

        Reached only after a successful walk, so a failed, timed-out or
        truncated run stores nothing. A store that fails loses the entry, not
        the run.
        """
        if not (cache and cache.write and isinstance(state.output_data, dict)):
            return
        try:
            await cache.store_answer(
                agent_name=self.graph.name,
                input_data=state.input_data,
                output_data=state.output_data,
                source_run_id=run_context.run_id,
            )
        except Exception as error:
            logger.warning(
                f"[{state.invocation_id}] Answer cache store failed, the answer "
                f"is not cached: {error}"
            )

    def _run_event(
        self, event_type: str, state: WorkflowState, **fields: Any
    ) -> WorkflowStreamEvent:
        """A lifecycle event of the run ``state`` describes."""
        return WorkflowStreamEvent(
            type=event_type,
            name=self.graph.name,
            session_id=state.session_id,
            run_id=state.run_id,
            **fields,
        )

    def _log_token_usage(self, invocation_id: str, s: TokenAccumulator) -> None:
        """Log the aggregate model token usage for the run."""
        logger.info(
            f"[{invocation_id}] Workflow '{self.graph.name}' token usage: "
            f"{s.model_calls} model call(s), {s.total_tokens} tokens "
            f"(prompt={s.prompt_tokens}, completion={s.completion_tokens})"
        )

    async def _walk_from(
        self,
        start: str,
        run_context: RunContext,
        state: WorkflowState,
        budget: _VisitBudget,
        *,
        trace: list[str],
        stop_at: Optional[str] = None,
        record_state: bool = True,
    ) -> AsyncGenerator[WorkflowStreamEvent, None]:
        """Walk the graph from ``start`` until an end node — or ``stop_at``.

        The main path walks with ``stop_at=None`` and ``record_state=True``;
        a ``parallel`` branch walks its own subgraph with ``stop_at`` set to the
        join node and ``record_state`` off, so concurrent branches do not
        overwrite each other's view of ``state.current_node`` / ``state.data``.

        Args:
            start: Node to begin at.
            run_context: Context the walked nodes read and write.
            state: Run state; lifecycle fields are only touched when
                ``record_state`` is set.
            budget: Run-wide node-visit guard, shared by every concurrent walk.
            trace: List each executed node name is appended to.
            stop_at: Node name to stop *before* (the join of a parallel node).
            record_state: Whether to publish progress onto ``state``.
        """
        current: Optional[str] = start

        while current is not None:
            if current == stop_at:
                return
            node = self.node_map[current]
            budget.spend()
            # Reserved before the node runs, so a node that logs on completion
            # (an agent, an llm) still sorts ahead of the rows it produced
            # while running.
            run_context.current_seq = run_context.next_seq()

            if record_state:
                state.current_node = node.name
            span = self.telemetry.start_node(
                name=node.name, node_type=node.type, seq=run_context.current_seq
            )
            failure: Optional[Exception] = None
            span_attributes: Optional[dict[str, Any]] = None
            try:
                yield WorkflowStreamEvent(type="node_started", name=node.name)
                event_data: dict = {}
                async for event in self.telemetry.within(
                    span,
                    self._execute_node(node, run_context, state, budget, event_data),
                ):
                    yield event
                trace.append(node.name)
                if record_state:
                    state.data = to_plain(run_context.data)
                yield WorkflowStreamEvent(
                    type="node_completed",
                    name=node.name,
                    output_data=event_data or None,
                )

                if isinstance(node, EndNode):
                    if not record_state:
                        # The graph validator rejects end nodes inside a
                        # parallel branch; this is the belt-and-braces version.
                        raise WorkflowException(
                            f"End node '{node.name}' was reached inside a "
                            "parallel branch; only the main path may end a run."
                        )
                    await self._finish(node, run_context, state)
                    return

                current, decision = self._next_node(node, run_context)
                if decision is not None:
                    self._log_branch(run_context, node, decision)
                    # ``value`` is left out: it is model output.
                    span_attributes = decision.as_output()
            except Exception as error:
                failure = error
                raise
            finally:
                self.telemetry.end_node(span, error=failure, attributes=span_attributes)

        # A non-end node with no outgoing transition (switch with no default match).
        raise WorkflowException(
            f"Workflow halted at node '{node.name}' with no next node "
            "and without reaching an end node."
        )

    async def _finish(
        self, node: EndNode, run_context: RunContext, state: WorkflowState
    ) -> None:
        output_value = run_context.data.get(node.output)
        output_data = to_plain(output_value) if output_value is not None else None
        await self._record_completion(
            run_context,
            state,
            output_data,
            context=lambda: self._recorded_context(run_context, node.output),
        )

    async def _record_completion(
        self,
        run_context: RunContext,
        state: WorkflowState,
        output_data: Optional[dict],
        *,
        context: Callable[[], dict],
        served: Optional[CachedAnswer] = None,
    ) -> None:
        """Record a run's output: on the state, the run row and the chat history.

        ``context`` builds what ``runs.context`` keeps and is called only when
        the run is recorded. ``served`` is the cached answer the output came
        from, which marks the run as served from the cache.
        """
        state.output_data = output_data
        state.status = "completed"
        state.duration_seconds = self._elapsed(run_context)

        if self.agent_service and run_context.run_id:
            await self.agent_service.update_run(
                run_context.run_id,
                output_data=output_data,
                context=context(),
                duration_seconds=state.duration_seconds,
                cached=True if served else None,
                cache_source_run_id=served.source_run_id if served else None,
            )
            # Chat-shaped workflows answer in `agent_response`; for any other
            # output type record the data itself, so the chat history is never
            # blank (mirrors the `user_message` fallback on the input side).
            agent_response = (
                output_data.get("agent_response")
                if isinstance(output_data, dict)
                else None
            )
            if agent_response is None:
                agent_response = (
                    json.dumps(output_data) if output_data is not None else ""
                )
            await self.agent_service.add_chat_message(
                agent_id=run_context.agent_id,
                session_id=run_context.session_id,
                run_id=run_context.run_id,
                role="assistant",
                content=agent_response,
            )
        logger.info(
            f"[{state.invocation_id}] Workflow '{self.graph.name}' completed "
            f"(session={state.session_id})"
        )

    def _recorded_context(self, run_context: RunContext, output_key: str) -> dict:
        """What ``runs.context`` keeps for a completed run.

        Everything the run held, unless the engine was built with
        ``record_context=False``, in which case only the input and the output.
        Per-run template values are recorded either way: they are part of the
        prompt, and a run cannot be explained without them.
        """
        if self.record_context:
            context = to_plain(run_context.data)
        else:
            context = {
                "input": to_plain(run_context.data.get("input")),
                output_key: to_plain(run_context.data.get(output_key)),
            }
        if run_context.template_overrides:
            context["run_templates"] = dict(run_context.template_overrides)
        return context

    @staticmethod
    def _elapsed(run_context: RunContext) -> Optional[float]:
        """Seconds since the run started, or ``None`` for a context that was
        never started by :meth:`run_stream` (a node executed on its own)."""
        if run_context.started_at is None:
            return None
        return time.perf_counter() - run_context.started_at

    async def _record_failure(
        self, run_context: RunContext, state: WorkflowState
    ) -> None:
        """Persist a failed run's error and partial data so it shows up in the
        backoffice; best-effort, since the failure may be the database itself."""
        state.duration_seconds = self._elapsed(run_context)
        if not (self.agent_service and run_context.run_id):
            return
        context: dict[str, Any] = {"status": state.status, "error": state.error}
        if self.record_context:
            context["data"] = state.data
        if run_context.template_overrides:
            context["run_templates"] = dict(run_context.template_overrides)
        try:
            await self.agent_service.update_run(
                run_context.run_id,
                context=context,
                duration_seconds=state.duration_seconds,
            )
        except Exception:
            logger.warning(
                f"[{state.invocation_id}] Could not persist failure state "
                f"for run {run_context.run_id}"
            )
