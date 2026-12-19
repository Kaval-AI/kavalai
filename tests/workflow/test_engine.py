import asyncio
import contextlib
import json
import typing
from uuid import UUID

import pytest
from sqlalchemy import select

from kavalai.agent_service import AgentService
from kavalai.db import DatabaseManager, Run
from kavalai.workflow import WorkflowEngine, SqliteTaskLogger
from kavalai.workflow.models import WorkflowException
from kavalai.functionkernel import pythontool
from kavalai.telemetry import Telemetry
from kavalai.llm_clients.base_client import BaseLlmClient, ModelCallStat
from pydantic import BaseModel


def make_agent_service() -> AgentService:
    """AgentService over a private in-memory SQLite database, through the
    greenlet-free compat shim — the same stack the browser playground uses."""
    return AgentService(DatabaseManager().get_sqlite_compat_sessionmaker())


def _default_for(annotation):
    if annotation is str:
        return "x"
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    if annotation is bool:
        return False
    return None


def _build(model, value_map):
    kwargs = {}
    for name, field in model.model_fields.items():
        ann = field.annotation
        if name == "tool_calls":
            kwargs[name] = []
        elif name == "output":
            inner = [a for a in typing.get_args(ann) if a is not type(None)]
            kwargs[name] = _build(inner[0], value_map) if inner else None
        elif name == "instructions":
            kwargs[name] = "done"
        elif name in value_map:
            kwargs[name] = value_map[name]
        else:
            kwargs[name] = _default_for(ann)
    return model(**kwargs)


class FakeLLMClient(BaseLlmClient):
    """Deterministic streaming client: fills response models from a value map,
    streams the JSON in two chunks through the real Streamer machinery, and
    emits one ModelCallStat per call (so the StatsBridge path is exercised)."""

    def __init__(self, model, parameters=None, stats_receiver=None, value_map=None):
        super().__init__(parameters, stats_receiver)
        self.value_map = value_map or {}
        self.calls = []

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        self.calls.append(chat_history)
        if self.model_stats_receiver is not None:
            self.model_stats_receiver.receive_model_stats(
                ModelCallStat(
                    call_type="llm",
                    model="fake",
                    total_tokens=1,
                    duration_seconds=0.0,
                )
            )
        value_streamer = streamer.get_value_streamer(
            "response", response_model=response_model
        )
        if response_model is not None:
            text = _build(response_model, self.value_map).model_dump_json()
            mid = max(1, len(text) // 2)
            await value_streamer.stream_partial(text[:mid])
            await value_streamer.stream_partial(text[mid:])
        await value_streamer.stream_complete()


def make_factory(value_map=None, raises=False):
    created = []

    def factory(model, parameters=None, stats_receiver=None):
        if raises:
            client = _RaisingClient(model, parameters, stats_receiver)
        else:
            client = FakeLLMClient(
                model, parameters, stats_receiver, value_map=value_map
            )
        created.append(client)
        return client

    factory.created = created
    return factory


class _RaisingClient(BaseLlmClient):
    def __init__(self, model, parameters=None, stats_receiver=None):
        super().__init__(parameters, stats_receiver)

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        raise RuntimeError("llm boom")


DATA_TYPES = {
    "input": {"type": "object", "properties": {"user_message": {"type": "string"}}},
    "classification": {
        "type": "object",
        "properties": {"intent": {"type": "string"}},
    },
    "output": {
        "type": "object",
        "properties": {"agent_response": {"type": "string"}},
    },
}


def graph_dict(nodes, **extra):
    return {
        "name": "wf",
        "description": "test workflow",
        "llm_model": "openai/fake",
        "data_types": dict(DATA_TYPES),
        "nodes": nodes,
        **extra,
    }


async def test_linear_llm_workflow_persists_everything():
    nodes = [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "respond to {{ context.input.user_message }}",
            "inputs": {"input": {"type": "context", "value": "input"}},
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    service = make_agent_service()
    tlog = SqliteTaskLogger()
    factory = make_factory({"agent_response": "hi there"})
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        agent_service=service,
        task_logger=tlog,
        client_factory=factory,
    )
    state = await engine.run({"user_message": "hello"})

    assert state.status == "completed"
    assert state.trace == ["s", "answer", "e"]
    assert state.output_data == {"agent_response": "hi there"}

    # A short invocation id is assigned and token usage is aggregated.
    assert state.invocation_id and len(state.invocation_id) == 8
    assert state.token_usage == {
        "model_calls": 1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 1,
    }

    # The run row holds the output and the resolved run context.
    async with service.session_maker() as db:
        run = (await db.execute(select(Run))).scalars().one()
    assert str(run.id) == state.run_id
    assert run.output_data == {"agent_response": "hi there"}
    assert run.context["output"] == {"agent_response": "hi there"}
    # The run's wall-clock time is recorded on the row and on the state.
    assert state.duration_seconds is not None and state.duration_seconds > 0
    assert float(run.duration_seconds) == pytest.approx(state.duration_seconds)

    # Chat history captured both turns.
    history = await service.get_chat_history(UUID(state.session_id))
    assert [(m.role, m.content) for m in history] == [
        ("user", "hello"),
        ("assistant", "hi there"),
    ]

    # Every node visit wrote a row, and ``ORDER BY seq`` is the executed path.
    await tlog.flush()
    conn = await tlog._connect()
    async with conn.execute(
        "SELECT name, node_type, seq FROM tasks ORDER BY seq"
    ) as cur:
        tasks = [tuple(r) for r in await cur.fetchall()]
    assert tasks == [("s", "start", 0), ("answer", "llm", 1), ("e", "end", 2)]
    assert [t[0] for t in tasks] == state.trace
    async with conn.execute("SELECT count(*) FROM model_call_stats") as cur:
        assert (await cur.fetchone())[0] == 1

    await tlog.close()


@pytest.mark.parametrize(
    "message,expected_branch",
    [("hi", "yes_node"), ("bye", "no_node")],
)
async def test_if_branch_routing(message, expected_branch):
    nodes = [
        {"name": "s", "type": "start", "next": "branch"},
        {
            "name": "branch",
            "type": "if",
            "condition": "input.user_message == 'hi'",
            "then": "yes_node",
            "else": "no_node",
        },
        {
            "name": "yes_node",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {
            "name": "no_node",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    state = await engine.run({"user_message": message})
    assert expected_branch in state.trace
    assert state.status == "completed"


async def test_switch_routing_and_default():
    nodes = [
        {"name": "s", "type": "start", "next": "classify"},
        {
            "name": "classify",
            "type": "llm",
            "prompt": "p",
            "output": "classification",
            "next": "route",
        },
        {
            "name": "route",
            "type": "switch",
            "expr": "classification.intent",
            "cases": {"news": "news_node"},
            "default": "chat_node",
        },
        {
            "name": "news_node",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {
            "name": "chat_node",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    # intent == news -> news_node
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=make_factory({"intent": "news", "agent_response": "r"}),
    )
    state = await engine.run({"user_message": "x"})
    assert "news_node" in state.trace and "chat_node" not in state.trace

    # unknown intent -> default chat_node
    engine2 = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=make_factory({"intent": "weather", "agent_response": "r"}),
    )
    state2 = await engine2.run({"user_message": "x"})
    assert "chat_node" in state2.trace and "news_node" not in state2.trace


async def test_function_node_executes_tool():
    class Greeting(BaseModel):
        agent_response: str

    @pythontool
    def greet(name: str) -> Greeting:
        return Greeting(agent_response=f"hi {name}")

    nodes = [
        {"name": "s", "type": "start", "next": "call"},
        {
            "name": "call",
            "type": "function",
            "tool": "python://greet",
            "inputs": {"name": {"type": "literal", "value": "Sam"}},
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=make_factory())
    engine.kernel.register_python_tool("greet", greet)
    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    assert state.output_data == {"agent_response": "hi Sam"}
    assert state.trace == ["s", "call", "e"]


async def test_agent_node():
    nodes = [
        {"name": "s", "type": "start", "next": "do"},
        {
            "name": "do",
            "type": "agent",
            "prompt": "do the thing",
            "output": "output",
            "max_steps": 3,
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=make_factory({"agent_response": "agent did it"}),
    )
    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    assert state.output_data == {"agent_response": "agent did it"}


def _agent_node_graph(allowed_tools=None):
    node = {
        "name": "do",
        "type": "agent",
        "prompt": "do the thing",
        "output": "output",
        "next": "e",
    }
    if allowed_tools is not None:
        node["allowed_tools"] = allowed_tools
    return graph_dict(
        [
            {"name": "s", "type": "start", "next": "do"},
            node,
            {"name": "e", "type": "end", "output": "output"},
        ]
    )


async def _run_and_capture_allowed_tools(graph):
    """Run the graph, returning the allow-list the agent asked the kernel for."""
    engine = WorkflowEngine.from_dict(
        graph, client_factory=make_factory({"agent_response": "done"})
    )
    seen = {}
    original = engine.kernel.get_tool_descriptions

    async def spy(allowed_tools=None):
        seen["allowed_tools"] = allowed_tools
        return await original(allowed_tools)

    engine.kernel.get_tool_descriptions = spy
    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    return seen["allowed_tools"]


async def test_non_chat_output_is_still_recorded_in_the_chat_history():
    """Without an ``agent_response`` field the output data is recorded instead."""
    service = make_agent_service()
    nodes = [
        {"name": "s", "type": "start", "next": "do"},
        {
            "name": "do",
            "type": "llm",
            "prompt": "extract",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    graph = graph_dict(nodes)
    graph["data_types"]["output"] = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }
    engine = WorkflowEngine.from_dict(
        graph, agent_service=service, client_factory=make_factory({"city": "Tallinn"})
    )

    state = await engine.run({"user_message": "where?"})

    assert state.output_data == {"city": "Tallinn"}
    messages = await service.get_chat_history(UUID(state.session_id))
    assert [m.role for m in messages] == ["user", "assistant"]
    assert json.loads(messages[1].content) == {"city": "Tallinn"}


async def test_agent_node_forwards_allowed_tools():
    """A node's ``allowed_tools`` restricts the tools its agent may use."""
    allowed = await _run_and_capture_allowed_tools(
        _agent_node_graph(["python://web.crawl"])
    )
    assert allowed == ["python://web.crawl"]


async def test_agent_node_allowed_tools_reach_the_agent_unchanged():
    """Omitted means every tool; ``[]`` means none — the same as in Python."""
    assert await _run_and_capture_allowed_tools(_agent_node_graph()) is None
    assert await _run_and_capture_allowed_tools(_agent_node_graph([])) == []
    assert await _run_and_capture_allowed_tools(_agent_node_graph(["*"])) == ["*"]


async def test_invocation_id_is_unique_per_run_and_tokens_aggregate():
    nodes = [
        {"name": "s", "type": "start", "next": "a"},
        {"name": "a", "type": "llm", "prompt": "p", "output": "output", "next": "b"},
        {"name": "b", "type": "llm", "prompt": "p", "output": "output", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    s1 = await engine.run({"user_message": "x"})
    s2 = await engine.run({"user_message": "y"})

    # Two llm nodes -> two model calls aggregated per run.
    assert s1.token_usage["model_calls"] == 2
    assert s1.token_usage["total_tokens"] == 2
    # Each run gets its own id.
    assert s1.invocation_id != s2.invocation_id
    # Totals do not leak across runs.
    assert s2.token_usage["model_calls"] == 2


async def test_no_persistence_or_logger_still_runs():
    nodes = [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    assert state.run_id is None  # no agent_service -> no ids


async def test_cycle_guard():
    # if-node that always loops back to itself never reaches the end.
    nodes = [
        {"name": "s", "type": "start", "next": "loop"},
        {
            "name": "loop",
            "type": "if",
            "condition": "True",
            "then": "loop",
            "else": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory(), max_node_visits=10
    )
    with pytest.raises(WorkflowException, match="max node visits"):
        await engine.run({"user_message": "x"})


async def test_switch_no_match_no_default_halts():
    nodes = [
        {"name": "s", "type": "start", "next": "route"},
        {
            "name": "route",
            "type": "switch",
            "expr": "input.user_message",
            "cases": {"hi": "e"},
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=make_factory())
    with pytest.raises(WorkflowException, match="no next node"):
        await engine.run({"user_message": "bye"})


async def test_failure_marks_state_failed_and_persists():
    nodes = [
        {"name": "s", "type": "start", "next": "boom"},
        {
            "name": "boom",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    service = make_agent_service()
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        agent_service=service,
        client_factory=make_factory(raises=True),
    )
    with pytest.raises(WorkflowException, match="llm boom"):
        await engine.run({"user_message": "x"})

    # The failure was recorded on the run row, with the time it took.
    async with service.session_maker() as db:
        run = (await db.execute(select(Run))).scalars().one()
    assert run.context["status"] == "failed"
    assert "llm boom" in run.context["error"]
    assert run.duration_seconds is not None and float(run.duration_seconds) > 0


async def test_from_yaml_invalid_raises():
    bad_yaml = """
name: bad
data_types:
  input:
    type: object
nodes:
  - {name: s, type: start, next: ghost}
  - {name: e, type: end}
"""
    with pytest.raises(WorkflowException, match="validation failed"):
        WorkflowEngine.from_yaml(bad_yaml)


def test_resolve_model_missing_raises():
    nodes = [
        {"name": "s", "type": "start", "next": "n"},
        {"name": "n", "type": "llm", "prompt": "p", "output": "output", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    g = dict(graph_dict(nodes))
    g.pop("llm_model")
    engine = WorkflowEngine.from_dict(g, client_factory=make_factory())
    with pytest.raises(WorkflowException, match="No LLM model configured"):
        engine._resolve_model(None)


def test_resolve_model_falls_back_to_the_engine_default():
    """The engine reads no environment variable; the server passes the default."""
    nodes = [
        {"name": "s", "type": "start", "next": "n"},
        {"name": "n", "type": "llm", "prompt": "p", "output": "output", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    g = dict(graph_dict(nodes))
    g.pop("llm_model")
    engine = WorkflowEngine.from_dict(
        g, client_factory=make_factory(), default_llm_model="openai/fleet"
    )
    assert engine._resolve_model(None) == "openai/fleet"
    assert engine._resolve_model("openai/node") == "openai/node"


@pytest.mark.parametrize(
    "llm_kwargs, cache_key",
    [
        ({"prompt_cache": "short"}, "wf:n"),
        ({"prompt_cache": "long", "prompt_cache_key": "mine"}, "mine"),
        ({"prompt_cache": "none"}, None),
        ({}, None),
    ],
)
def test_a_node_that_asks_for_prompt_caching_gets_a_cache_key(llm_kwargs, cache_key):
    """The key is the agent and node name, unless the author gave one."""
    from kavalai.run_context import RunContext

    seen = {}

    def factory(model, parameters, stats_receiver):
        seen["parameters"] = parameters
        return make_factory()(model, parameters, stats_receiver)

    nodes = [
        {"name": "s", "type": "start", "next": "n"},
        {
            "name": "n",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
            "llm_kwargs": llm_kwargs,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=factory)

    engine._make_llm_client(engine.node_map["n"], RunContext())

    assert seen["parameters"].prompt_cache_key == cache_key


def test_an_unknown_prompt_cache_value_fails_when_the_workflow_loads():
    nodes = [
        {"name": "s", "type": "start", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    with pytest.raises(WorkflowException, match="prompt_cache"):
        WorkflowEngine.from_dict(
            graph_dict(nodes, llm_kwargs={"prompt_cache": "sometimes"})
        )


def test_default_llm_parameters_sit_below_graph_and_node():
    """node > graph > engine defaults > provider defaults."""
    from kavalai.run_context import RunContext

    seen = {}

    def factory(model, parameters, stats_receiver):
        seen["parameters"] = parameters
        return make_factory()(model, parameters, stats_receiver)

    nodes = [
        {"name": "s", "type": "start", "next": "n"},
        {
            "name": "n",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
            "llm_kwargs": {"top_p": 0.1},
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    g = dict(graph_dict(nodes))
    g["llm_kwargs"] = {"temperature": 0.5}
    engine = WorkflowEngine.from_dict(
        g,
        client_factory=factory,
        default_llm_parameters={
            "temperature": 0.9,
            "top_p": 0.9,
            "timeout_seconds": 7.0,
        },
    )
    node = engine.node_map["n"]
    engine._make_llm_client(node, RunContext())
    parameters = seen["parameters"]
    assert parameters.temperature == 0.5  # graph beats the engine default
    assert parameters.top_p == 0.1  # node beats both
    assert parameters.timeout_seconds == 7.0  # nobody else set it


async def test_use_history_includes_prior_messages():
    nodes = [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
            "use_history": True,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), agent_service=service, client_factory=factory
    )
    # Seed a session with a prior message, then run on the same session.
    agent, session, run = await service.initialize_workflow_run(agent_name="wf")
    await service.add_chat_message(
        agent_id=agent.id,
        session_id=session.id,
        run_id=run.id,
        role="user",
        content="earlier",
    )
    await engine.run({"user_message": "now"}, session_id=str(session.id))

    # The LLM client received the seeded history in its chat_history.
    client = factory.created[0]
    contents = [m.content for m in client.calls[0].messages]
    assert any(c == "earlier" for c in contents)


# The exact workflow the standalone chat-playground.html builds, with the
# in-browser model swapped for the test fake (browser/... only runs in Pyodide).
CHAT_WORKFLOW_YAML = """
name: Browser chat
description: A friendly assistant that remembers the conversation.
llm_model: openai/fake

data_types:
  input:
    type: object
    properties:
      user_message:
        type: string
  output:
    type: object
    properties:
      agent_response:
        type: string

nodes:
  - name: begin
    type: start
    next: reply
  - name: reply
    type: llm
    use_history: true
    prompt: >
      You are a warm, concise assistant chatting with a user. Answer their
      latest message and put your reply in the agent_response field.
    inputs:
      input:
        type: context
        value: input
    output: output
    next: done
  - name: done
    type: end
    output: output
"""


async def test_chat_workflow_remembers_history_in_memory():
    """End-to-end chat-playground scenario over in-memory SQLite via the
    greenlet-free compat shim: a stable client-supplied external id pins the
    session, so each turn's LLM call sees the whole prior conversation
    (no seeding — the engine accumulates it).
    """
    service = make_agent_service()
    factory = make_factory({"agent_response": "ack"})
    engine = WorkflowEngine.from_yaml(
        CHAT_WORKFLOW_YAML, agent_service=service, client_factory=factory
    )
    chat_id = "chat-1"

    session_ids = set()
    for msg in ["hello", "what did I say?", "and before that?"]:
        state = await engine.run({"user_message": msg}, external_id=chat_id)
        assert state.status == "completed"
        assert state.output_data == {"agent_response": "ack"}
        session_ids.add(state.session_id)

    # Every turn ran under the same session, pinned by the external id.
    assert len(session_ids) == 1

    # Turn 3's LLM call must include every earlier user + assistant message.
    third_call = factory.created[2].calls[0]
    contents = [m.content for m in third_call.messages]
    assert "hello" in contents
    assert "what did I say?" in contents
    assert contents.count("ack") == 2  # the two prior assistant replies

    # Persisted history holds all six messages, oldest first.
    history = await service.get_chat_history(UUID(session_ids.pop()))
    assert [(m.role, m.content) for m in history] == [
        ("user", "hello"),
        ("assistant", "ack"),
        ("user", "what did I say?"),
        ("assistant", "ack"),
        ("user", "and before that?"),
        ("assistant", "ack"),
    ]


def test_servers_and_unmarked_python_function_registration():
    # Covers rest/mcp server registration and the pythontool() wrap of an
    # undecorated function in WorkflowEngine.__init__.
    nodes = [
        {"name": "s", "type": "start", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    g = graph_dict(
        nodes,
        rest_servers=[{"name": "api", "url": "http://localhost:9999"}],
        mcp_servers=[{"name": "m", "command": "echo"}],
        python_functions=[
            # clean_text is NOT decorated with @pythontool -> exercises the wrap.
            {"name": "clean_text", "path": "kavalai.utils.clean_text"}
        ],
    )
    engine = WorkflowEngine.from_dict(g, client_factory=make_factory())
    assert "clean_text" in engine.kernel.python_tools
    assert "api" in engine.kernel.rest_servers
    assert "m" in engine.kernel.mcp_servers


def test_make_prompt_with_basemodel():
    from kavalai.workflow.engine import make_prompt

    class Payload(BaseModel):
        v: int

    text = make_prompt("base", {"p": Payload(v=1), "q": "lit"})
    assert "INPUT DATA:" in text
    assert '"v":1' in text  # BaseModel serialized as JSON
    assert "q:lit" in text


def test_get_data_type_none():
    nodes = [
        {"name": "s", "type": "start", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=make_factory())
    assert engine.get_data_type(None) is None
    assert engine.get_data_type("output") is not None


def test_next_node_end_returns_none():
    from kavalai.run_context import RunContext

    nodes = [
        {"name": "s", "type": "start", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=make_factory())
    end_node = engine.node_map["e"]
    assert engine._next_node(end_node, RunContext()) == (None, None)


def test_from_yaml_and_from_yaml_path(tmp_path):
    yaml_text = """
name: yamlwf
description: y
llm_model: openai/fake
data_types:
  input:
    type: object
    properties:
      user_message: {type: string}
  output:
    type: object
    properties:
      agent_response: {type: string}
nodes:
  - {name: s, type: start, next: e}
  - {name: e, type: end, output: output}
"""
    engine = WorkflowEngine.from_yaml(yaml_text, client_factory=make_factory())
    assert engine.graph.name == "yamlwf"

    path = tmp_path / "wf.yaml"
    path.write_text(yaml_text)
    engine2 = WorkflowEngine.from_yaml_path(str(path), client_factory=make_factory())
    assert engine2.graph.name == "yamlwf"


def test_from_dict_invalid_raises():
    bad = {
        "name": "bad",
        "data_types": {"input": {"type": "object"}},
        "nodes": [
            {"name": "s", "type": "start", "next": "ghost"},
            {"name": "e", "type": "end"},
        ],
    }
    with pytest.raises(WorkflowException, match="validation failed"):
        WorkflowEngine.from_dict(bad)


async def test_rest_function_node_passes_method():
    from unittest.mock import AsyncMock

    nodes = [
        {"name": "s", "type": "start", "next": "call"},
        {
            "name": "call",
            "type": "function",
            "tool": "rest://api.do",
            "output": "output",
            "method": "post",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    g = graph_dict(nodes, rest_servers=[{"name": "api", "url": "http://localhost"}])
    engine = WorkflowEngine.from_dict(g, client_factory=make_factory())
    out_model = engine.get_data_type("output")
    engine.kernel.call_tool = AsyncMock(return_value=out_model(agent_response="ok"))

    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    # The REST method was forwarded to the kernel call.
    _, kwargs = engine.kernel.call_tool.call_args
    assert kwargs["method"] == "post"
    assert kwargs["tool_uri"] == "rest://api.do"


async def test_engine_data_models_override_parsed_types():
    """data_models supplies ready-made Pydantic models that the engine uses
    verbatim, skipping the SchemaParser for those names while still parsing the
    rest."""
    from pydantic import BaseModel

    class Output(BaseModel):
        agent_response: str

    nodes = [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "p",
            "inputs": {"input": {"type": "context", "value": "input"}},
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=make_factory({"agent_response": "hi"}),
        data_models={"output": Output},
    )
    # The provided model is used as-is; "input" is still parser-compiled.
    assert engine.get_data_type("output") is Output
    assert engine.get_data_type("input").__name__ == "input"

    state = await engine.run({"user_message": "hello"})
    assert state.output_data == {"agent_response": "hi"}


STREAM_NODES = [
    {"name": "s", "type": "start", "next": "answer"},
    {
        "name": "answer",
        "type": "llm",
        "prompt": "p",
        "inputs": {"input": {"type": "context", "value": "input"}},
        "output": "output",
        "next": "e",
        "stream_output": True,
    },
    {"name": "e", "type": "end", "output": "output"},
]


async def collect_stream(engine, input_data):
    events = []
    async for event in engine.run_stream(input_data):
        events.append(event)
    return events


async def test_run_stream_llm_event_sequence():
    service = make_agent_service()
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        agent_service=service,
        client_factory=make_factory({"agent_response": "hi there"}),
    )
    events = await collect_stream(engine, {"user_message": "hello"})

    types = [(e.type, e.name) for e in events]
    assert types == [
        ("workflow_started", "wf"),
        ("node_started", "s"),
        ("node_completed", "s"),
        ("node_started", "answer"),
        ("partial", "answer"),
        ("partial", "answer"),
        ("complete", "answer"),
        ("node_completed", "answer"),
        ("node_started", "e"),
        ("node_completed", "e"),
        ("workflow_completed", "wf"),
    ]
    # Lifecycle payloads.
    started = events[0]
    assert started.session_id and started.run_id
    completed = events[-1]
    assert completed.output_data == {"agent_response": "hi there"}
    assert completed.token_usage["model_calls"] == 1
    assert completed.session_id == started.session_id
    # Full-buffer mode: the complete event carries the full JSON.
    assert events[6].value == '{"agent_response": "hi there"}'


async def test_run_stream_without_stream_output_has_no_content_events():
    nodes = [dict(n) for n in STREAM_NODES]
    nodes[1] = {**nodes[1], "stream_output": False}
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    events = await collect_stream(engine, {"user_message": "x"})
    assert all(e.type not in ("partial", "complete") for e in events)
    assert events[-1].type == "workflow_completed"
    assert events[-1].output_data == {"agent_response": "r"}


async def test_run_stream_delta_mode_emits_deltas():
    nodes = [dict(n) for n in STREAM_NODES]
    nodes[1] = {**nodes[1], "stream_delta": True}
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "hi"})
    )
    events = await collect_stream(engine, {"user_message": "x"})
    partials = [e for e in events if e.type == "partial"]
    # Deltas reassemble to the full JSON; the complete chunk carries no value.
    assert "".join(p.value for p in partials) == '{"agent_response":"hi"}'
    completes = [e for e in events if e.type == "complete"]
    assert completes[0].value is None
    # The engine still parsed the output from its own delta buffer.
    assert events[-1].output_data == {"agent_response": "hi"}


class _RestartingClient(BaseLlmClient):
    """Streams garbage, signals a restart (as a retry would), then re-streams."""

    def __init__(self, model=None, parameters=None, stats_receiver=None):
        super().__init__(parameters, stats_receiver)

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        vs = streamer.get_value_streamer("response", response_model=response_model)
        await vs.stream_partial('{"agent_response": "jun')
        streamer.reset_active()
        await streamer.stream_restart("attempt 1: transient")
        vs2 = streamer.get_value_streamer("response", response_model=response_model)
        await vs2.stream_partial('{"agent_response": "ok"}')
        await vs2.stream_complete()


async def test_run_stream_restart_resets_delta_buffer():
    nodes = [dict(n) for n in STREAM_NODES]
    nodes[1] = {**nodes[1], "stream_delta": True}
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=lambda *a, **k: _RestartingClient()
    )
    events = await collect_stream(engine, {"user_message": "x"})
    restarts = [e for e in events if e.type == "restart"]
    assert [e.name for e in restarts] == ["answer"]
    assert "attempt 1" in restarts[0].value
    # The pre-restart garbage was discarded; only the re-sent value survives.
    assert events[-1].output_data == {"agent_response": "ok"}


async def test_run_stream_failure_yields_workflow_failed_then_raises():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory(raises=True)
    )
    events = []
    with pytest.raises(WorkflowException, match="llm boom"):
        async for event in engine.run_stream({"user_message": "x"}):
            events.append(event)
    assert events[-1].type == "workflow_failed"
    assert "llm boom" in events[-1].value


async def test_run_stream_agent_node_streams_instructions_and_output():
    nodes = [
        {"name": "s", "type": "start", "next": "do"},
        {
            "name": "do",
            "type": "agent",
            "prompt": "do the thing",
            "output": "output",
            "max_steps": 3,
            "next": "e",
            "stream_output": True,
            "stream_instructions": True,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=make_factory({"agent_response": "agent did it"}),
    )
    events = await collect_stream(engine, {"user_message": "x"})

    # Instructions stream under <node>_instructions and complete per step.
    instr = [e for e in events if e.name == "do_instructions"]
    assert instr and instr[-1].type == "complete"
    assert instr[-1].value == "done"
    # The output field streams under the node name; complete is authoritative.
    out = [e for e in events if e.name == "do" and e.type in ("partial", "complete")]
    assert any(e.type == "partial" for e in out)
    assert out[-1].type == "complete"
    assert events[-1].output_data == {"agent_response": "agent did it"}


async def test_run_stream_abort_records_failure():
    service = make_agent_service()
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        agent_service=service,
        client_factory=make_factory({"agent_response": "r"}),
    )
    stream = engine.run_stream({"user_message": "x"})
    started = await stream.__anext__()
    assert started.type == "workflow_started"
    # Simulate the SSE client disconnecting mid-run.
    await stream.aclose()

    async with service.session_maker() as db:
        run = (await db.execute(select(Run))).scalars().one()
    assert run.context["status"] == "failed"
    assert "aborted" in run.context["error"]
    assert run.duration_seconds is not None and float(run.duration_seconds) > 0


def test_parse_streamed_output_edge_cases():
    assert WorkflowEngine._parse_streamed_output(None, None, raw_text=False) is None
    assert WorkflowEngine._parse_streamed_output(None, "raw", raw_text=False) == "raw"

    class Out(BaseModel):
        agent_response: str

    parsed = WorkflowEngine._parse_streamed_output(
        Out, '{"agent_response": "x"}', raw_text=True
    )
    assert parsed.agent_response == "x"


async def test_run_stream_abort_survives_recording_failure(monkeypatch):
    """A failing abort-recording is logged, not raised, during teardown."""
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        agent_service=make_agent_service(),
        client_factory=make_factory({"agent_response": "r"}),
    )

    async def boom(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(engine, "_record_failure", boom)
    stream = engine.run_stream({"user_message": "x"})
    assert (await stream.__anext__()).type == "workflow_started"
    await stream.aclose()  # must not raise


async def test_run_matches_run_stream_result():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory({"agent_response": "r"})
    )
    state = await engine.run({"user_message": "x"})
    assert state.status == "completed"
    assert state.output_data == {"agent_response": "r"}
    assert state.trace == ["s", "answer", "e"]


async def test_concurrent_runs_report_their_own_token_usage():
    """One engine, four overlapping runs: each reports only its own model call.

    The accumulator used to live on the engine and be reset per run, so runs
    that overlapped shared a counter and each reported whatever total happened
    to be there when it finished. ``kavalai.server`` serves one engine to every
    request, so this was the normal case under load, not an edge case.
    """
    import asyncio

    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory({"agent_response": "r"})
    )
    states = await asyncio.gather(
        *(engine.run({"user_message": f"m{i}"}) for i in range(4))
    )

    assert [s.status for s in states] == ["completed"] * 4
    for state in states:
        assert state.token_usage["model_calls"] == 1
        assert state.token_usage["total_tokens"] == 1


async def test_parallel_branches_share_one_run_total():
    """Branches of a parallel node are one run, so their calls land in one total."""
    nodes = [
        {"name": "s", "type": "start", "next": "fan"},
        {
            "name": "fan",
            "type": "parallel",
            "branches": ["a", "b"],
            "next": "e",
        },
        {
            "name": "a",
            "type": "llm",
            "prompt": "a",
            "output": "classification",
            "next": "e",
        },
        {
            "name": "b",
            "type": "llm",
            "prompt": "b",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    state = await engine.run({"user_message": "x"})

    assert state.status == "completed"
    assert state.token_usage["model_calls"] == 2


async def test_kernel_survives_a_run_and_closes_with_the_engine():
    """Tool servers belong to the engine: a finished run must not close them."""
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory({"agent_response": "r"})
    )
    closed = []

    async def record_close():
        closed.append(True)

    engine.kernel.close = record_close

    await engine.run({"user_message": "x"})
    assert closed == []

    await engine.aclose()
    assert closed == [True]


async def test_engine_connect_opens_mcp_servers():
    """``connect()`` reaches the kernel so tools are known before the first run."""
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory({"agent_response": "r"})
    )
    connected = []

    async def record_connect():
        connected.append(True)

    engine.kernel.connect_mcp_servers = record_connect

    async with engine:
        assert connected == [True]


async def test_agent_node_allowed_tools_are_passed_through_verbatim():
    """`[]` means no tools in YAML too — it used to mean "all of them".

    The node default was an empty list and the engine turned a falsy value into
    ``None``, so a YAML author had no way to say "this node gets no tools" and
    the same value meant opposite things in YAML and Python.
    """
    from kavalai.workflow.models import AgentNode

    node_default = AgentNode(name="a", prompt="p", output="output", next="e")
    assert node_default.allowed_tools is None

    node_none = AgentNode(
        name="a", prompt="p", output="output", next="e", allowed_tools=[]
    )
    assert node_none.allowed_tools == []


def test_tool_allow_list_understands_the_wildcard():
    from kavalai.functionkernel import _is_tool_allowed

    assert _is_tool_allowed("python://anything", ["*"])
    assert _is_tool_allowed("mcp://github.create_issue", ["mcp://github.*"])
    assert _is_tool_allowed("python://exact", ["python://exact"])
    assert not _is_tool_allowed("python://anything", [])
    assert _is_tool_allowed("python://anything", None)


class RecordingRagService:
    """A stand-in that records calls and refuses anything but ``query``.

    ``rag_query`` is read-only by construction, so the write side is defined
    here to explode rather than being merely absent: the test then proves the
    node never reaches for it, instead of the attribute quietly not existing.
    """

    def __init__(self, hits=None):
        self.hits = hits if hits is not None else []
        self.calls = []

    async def query(self, **kwargs):
        self.calls.append(kwargs)
        return self.hits

    def _forbidden(self, *args, **kwargs):
        raise AssertionError("rag_query must only ever call query()")

    index = index_batch = delete = delete_by_source_id = _forbidden


def rag_hit(content, source_id="s", similarity=0.9):
    from kavalai.rag import RagServiceResult

    return RagServiceResult(
        id=UUID(int=abs(hash(content)) % (2**128)),
        model="fake/embedding",
        collection_name="default",
        source_id=source_id,
        content=content,
        embedding_size=4,
        rag_metadata={},
        similarity=similarity,
    )


def rag_graph(**node_extra):
    """The four-line case: a rag_query node that names nothing."""
    nodes = [
        {"name": "s", "type": "start", "next": "retrieve"},
        {
            "name": "retrieve",
            "type": "rag_query",
            "query": "{{ context.input.user_message }}",
            "output": "docs",
            "next": "e",
            **node_extra,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    return graph_dict(nodes)


async def test_rag_query_needs_no_configuration_when_there_is_one_service():
    service = RecordingRagService([rag_hit("Green Village has 104 residents.")])
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    state = await engine.run({"user_message": "How many residents?"})

    assert service.calls[0]["text"] == "How many residents?"
    # state.data is to_plain(run_context.data), so hits arrive as dicts here
    # while nodes downstream still see RagServiceResult models.
    assert state.data["docs"][0]["content"] == "Green Village has 104 residents."


async def test_rag_query_output_need_not_be_declared_in_data_types():
    # 'docs' is nowhere in DATA_TYPES; the node owns its own output shape.
    assert "docs" not in DATA_TYPES
    WorkflowEngine.from_dict(rag_graph(), rag_services=RecordingRagService())


async def test_rag_query_only_ever_calls_query():
    service = RecordingRagService([rag_hit("a fact")])
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    await engine.run({"user_message": "q"})

    assert len(service.calls) == 1


async def test_rag_query_passes_its_parameters_through():
    service = RecordingRagService()
    engine = WorkflowEngine.from_dict(
        rag_graph(top_k=3, source_ids=["policies"], keep_best=True),
        rag_services=service,
    )

    await engine.run({"user_message": "q"})

    call = service.calls[0]
    assert call["top_k"] == 3
    assert call["source_ids"] == ["policies"]
    assert call["keep_best"] is True


async def test_rag_query_without_a_match_passes_none_to_the_service():
    """A node that sets no filter calls the pre-``match`` signature exactly."""
    service = RecordingRagService()
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    await engine.run({"user_message": "q"})

    assert "match" not in service.calls[0]


async def test_rag_query_renders_its_match_and_keeps_the_referenced_types():
    """One placeholder keeps its value's type; mixed text renders as text."""
    service = RecordingRagService()
    graph = rag_graph(
        match={
            "category": "{{ context.input.category }}",
            "size": "{{ context.input.size }}",
            "in_stock": "{{ context.input.in_stock }}",
            "label": "size {{ context.input.size }}",
            "shop": "main",
            "tier": 2,
        }
    )
    graph["data_types"]["input"] = {
        "type": "object",
        "properties": {
            "user_message": {"type": "string"},
            "category": {"type": "string"},
            "size": {"type": "integer"},
            "in_stock": {"type": "boolean"},
        },
    }
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    await engine.run(
        {"user_message": "q", "category": "boots", "size": 42, "in_stock": True}
    )

    assert service.calls[0]["match"] == {
        "category": "boots",
        "size": 42,
        "in_stock": True,
        "label": "size 42",
        "shop": "main",
        "tier": 2,
    }


async def test_rag_query_with_a_match_fails_when_the_value_is_missing():
    """A filter silently missing a value would widen the search."""
    service = RecordingRagService()
    graph = rag_graph(match={"category": "{{ context.intent.category }}"})
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    with pytest.raises(Exception, match="Could not resolve context.intent.category"):
        await engine.run({"user_message": "q"})
    assert service.calls == []


async def test_rag_query_records_its_rendered_match_on_the_task_row():
    service = RecordingRagService([rag_hit("a fact")])
    graph = rag_graph(match={"topic": "{{ context.input.user_message }}"})
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    _, records = await _trajectory(engine, {"user_message": "pond"})

    row = next(r for r in records if r.name == "retrieve")
    assert row.inputs["match"] == {"topic": "pond"}


async def test_rag_query_renders_templates_in_the_query():
    service = RecordingRagService()
    graph = rag_graph()
    graph["templates"] = [{"name": "suffix", "value": "in Green Village"}]
    graph["nodes"][1]["query"] = (
        "{{ context.input.user_message }} {{ templates.suffix }}"
    )
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    await engine.run({"user_message": "the bakery"})

    assert service.calls[0]["text"] == "the bakery in Green Village"


async def test_store_content_joins_the_hit_texts():
    service = RecordingRagService([rag_hit("fact one"), rag_hit("fact two")])
    engine = WorkflowEngine.from_dict(rag_graph(store="content"), rag_services=service)

    state = await engine.run({"user_message": "q"})

    assert state.data["docs"] == "fact one\n\nfact two"


async def test_store_results_keeps_scores_reachable():
    service = RecordingRagService([rag_hit("fact", similarity=0.42)])
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    state = await engine.run({"user_message": "q"})

    assert state.data["docs"][0]["similarity"] == 0.42


async def test_retrieved_content_reaches_a_following_prompt():
    """The point of the node: hits land in the next node's prompt."""
    service = RecordingRagService([rag_hit("Lake Miller is 1.2 meters deep.")])
    nodes = [
        {"name": "s", "type": "start", "next": "retrieve"},
        {
            "name": "retrieve",
            "type": "rag_query",
            "query": "{{ context.input.user_message }}",
            "output": "docs",
            "next": "answer",
            "store": "content",
        },
        {
            "name": "answer",
            "type": "llm",
            "prompt": "Facts:\n{{ context.docs }}",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    seen = {}

    class CapturingClient(BaseLlmClient):
        async def _run_chat_completions(self, chat_history, response_model, streamer):
            seen["prompt"] = chat_history.messages[0].content
            vs = streamer.get_value_streamer("response", response_model=response_model)
            await vs.stream_partial('{"agent_response": "ok"}')
            await vs.stream_complete()

    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=lambda *a, **k: CapturingClient(),
        rag_services=service,
    )
    await engine.run({"user_message": "how deep is the pond"})

    assert "Lake Miller is 1.2 meters deep." in seen["prompt"]


async def test_node_service_beats_workflow_default():
    node_service, workflow_service = RecordingRagService(), RecordingRagService()
    graph = rag_graph(service="special")
    graph["rag_service"] = "wide"
    engine = WorkflowEngine.from_dict(
        graph, rag_services={"special": node_service, "wide": workflow_service}
    )

    await engine.run({"user_message": "q"})

    assert node_service.calls and not workflow_service.calls


async def test_workflow_service_beats_default():
    named, fallback = RecordingRagService(), RecordingRagService()
    graph = rag_graph()
    graph["rag_service"] = "wide"
    engine = WorkflowEngine.from_dict(
        graph, rag_services={"wide": named, "default": fallback}
    )

    await engine.run({"user_message": "q"})

    assert named.calls and not fallback.calls


async def test_collection_precedence_matches_service_precedence():
    service = RecordingRagService()
    graph = rag_graph(collection="handbook")
    graph["rag_collection"] = "wide"
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    await engine.run({"user_message": "q"})

    assert service.calls[0]["collection_name"] == "handbook"


async def test_workflow_collection_is_used_when_the_node_is_silent():
    service = RecordingRagService()
    graph = rag_graph()
    graph["rag_collection"] = "handbook"
    engine = WorkflowEngine.from_dict(graph, rag_services=service)

    await engine.run({"user_message": "q"})

    assert service.calls[0]["collection_name"] == "handbook"


async def test_passed_service_beats_a_registered_one_of_the_same_name():
    from kavalai.llm_clients import registry

    registered = RecordingRagService()
    registry.register_rag_service("default", lambda: registered)
    try:
        passed = RecordingRagService()
        engine = WorkflowEngine.from_dict(rag_graph(), rag_services=passed)
        await engine.run({"user_message": "q"})

        assert passed.calls and not registered.calls
    finally:
        registry.rag_services.unregister("default")


async def test_a_registered_service_is_found_when_none_is_passed():
    """The deployment path: nobody constructs the engine, so nothing is passed."""
    from kavalai.llm_clients import registry

    service = RecordingRagService([rag_hit("registered")])
    registry.register_rag_service("default", lambda: service)
    try:
        engine = WorkflowEngine.from_dict(rag_graph())
        state = await engine.run({"user_message": "q"})

        assert state.data["docs"][0]["content"] == "registered"
    finally:
        registry.rag_services.unregister("default")


async def test_unknown_service_fails_at_load_not_at_execution():
    with pytest.raises(WorkflowException) as error:
        WorkflowEngine.from_dict(rag_graph(service="nosuch"))

    message = str(error.value)
    assert "nosuch" in message
    assert "register_rag_service()" in message


async def _trajectory(engine, input_data=None):
    """Run once with a private in-memory logger and return its records."""
    from kavalai.workflow.tasklog import MemoryTaskLogger

    tlog = MemoryTaskLogger()
    state = await engine.run(input_data or {"user_message": "hi"}, task_logger=tlog)
    return state, tlog.records


async def test_every_node_visit_writes_one_row_in_order():
    """``ORDER BY seq`` is the executed path, not the subset that did something."""
    nodes = [
        {"name": "s", "type": "start", "next": "branch"},
        {
            "name": "branch",
            "type": "if",
            "condition": "input.user_message == 'hi'",
            "then": "yes_node",
            "else": "no_node",
        },
        {
            "name": "yes_node",
            "type": "llm",
            "prompt": "y",
            "output": "output",
            "next": "e",
        },
        {
            "name": "no_node",
            "type": "llm",
            "prompt": "n",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    state, records = await _trajectory(engine)

    assert [r.name for r in records] == ["s", "branch", "yes_node", "e"]
    assert [r.seq for r in records] == [0, 1, 2, 3]
    # The trace the state reports and the rows the run wrote agree.
    assert [r.name for r in records] == state.trace


async def test_if_branch_records_the_value_it_routed_on():
    nodes = [
        {"name": "s", "type": "start", "next": "branch"},
        {
            "name": "branch",
            "type": "if",
            "condition": "input.user_message == 'hi'",
            "then": "yes_node",
            "else": "no_node",
        },
        {
            "name": "yes_node",
            "type": "llm",
            "prompt": "y",
            "output": "output",
            "next": "e",
        },
        {
            "name": "no_node",
            "type": "llm",
            "prompt": "n",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    _, records = await _trajectory(engine, {"user_message": "bye"})

    branch = next(r for r in records if r.name == "branch")
    assert branch.node_type == "if"
    assert branch.inputs == {"expr": "input.user_message == 'hi'", "value": False}
    assert branch.output == {"taken": "no_node", "matched": True}


async def test_switch_records_the_unmatched_label_that_fell_to_default(caplog):
    """A model returning a label outside the enum is the usual mis-route cause."""
    nodes = [
        {"name": "s", "type": "start", "next": "route"},
        {
            "name": "route",
            "type": "switch",
            "expr": "input.user_message",
            "cases": {"order": "handle"},
            "default": "handle",
        },
        {
            "name": "handle",
            "type": "llm",
            "prompt": "h",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    _, records = await _trajectory(engine, {"user_message": "Order "})

    route = next(r for r in records if r.name == "route")
    assert route.inputs == {"expr": "input.user_message", "value": "Order "}
    assert route.output == {"taken": "handle", "matched": False}


async def test_function_node_row_carries_its_tool_uri():
    @pythontool
    def echo(text: str) -> str:
        """Echo."""
        return text

    nodes = [
        {"name": "s", "type": "start", "next": "call"},
        {
            "name": "call",
            "type": "function",
            "tool": "python://echo",
            "inputs": {"text": {"type": "literal", "value": "hi"}},
            "output": "classification",
            "next": "answer",
        },
        {
            "name": "answer",
            "type": "llm",
            "prompt": "a",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    engine.kernel.register_python_tool("echo", echo)
    _, records = await _trajectory(engine)

    call = next(r for r in records if r.name == "call")
    assert call.tool_uri == "python://echo"


async def test_parallel_branches_draw_from_one_sequence():
    """One counter per run, so the interleaving is recorded rather than lost."""
    nodes = [
        {"name": "s", "type": "start", "next": "fan"},
        {"name": "fan", "type": "parallel", "branches": ["a", "b"], "next": "e"},
        {
            "name": "a",
            "type": "llm",
            "prompt": "a",
            "output": "classification",
            "next": "e",
        },
        {"name": "b", "type": "llm", "prompt": "b", "output": "output", "next": "e"},
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    _, records = await _trajectory(engine)

    assert {r.name for r in records} == {"s", "fan", "a", "b", "e"}
    # A gapless permutation: every visit took exactly one number.
    assert sorted(r.seq for r in records) == list(range(len(records)))
    fan = next(r for r in records if r.name == "fan")
    assert fan.output == {"branches": ["a", "b"]}
    # The fan row sorts ahead of everything its branches wrote.
    assert fan.seq < min(r.seq for r in records if r.name in {"a", "b"})


async def test_agent_tool_calls_become_child_rows():
    """The gap this closes: what the agent chose, not just what it answered."""
    from kavalai.llm_clients.streamer import StreamContent

    @pythontool
    def lookup(order_id: str) -> str:
        """Look an order up."""
        return "found"

    class ToolCallingClient(BaseLlmClient):
        """Calls ``lookup`` on step 0, answers on step 1."""

        def __init__(self, model, parameters=None, stats_receiver=None):
            super().__init__(parameters, stats_receiver)
            self.step = 0

        async def stream_chat_completions(
            self, chat_history, response_model=None, **kw
        ):
            if self.step == 0:
                payload = {
                    "instructions": "look it up",
                    "tool_calls": [
                        {
                            "name": "python://lookup",
                            "call_id": "c1",
                            "args": {"order_id": "4471"},
                        }
                    ],
                    "output": None,
                }
            else:
                payload = {
                    "instructions": "answer",
                    "tool_calls": [],
                    "output": {"agent_response": "found it"},
                }
            self.step += 1

            async def gen():
                yield StreamContent(
                    type="partial", name="response", value=json.dumps(payload)
                )
                yield StreamContent(type="complete", name="response", value=None)

            return gen()

    nodes = [
        {"name": "s", "type": "start", "next": "research"},
        {
            "name": "research",
            "type": "agent",
            "prompt": "find order 4471",
            "output": "output",
            "max_steps": 3,
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes),
        client_factory=lambda model, params=None, stats=None: ToolCallingClient(
            model, params, stats
        ),
    )
    engine.kernel.register_python_tool("lookup", lookup)
    _, records = await _trajectory(engine)

    assert [r.name for r in records] == ["s", "research", "lookup", "e"]
    call = next(r for r in records if r.node_type == "tool_call")
    assert call.tool_uri == "python://lookup"
    assert call.parent_task_name == "research"
    assert call.inputs["args"] == {"order_id": "4471"}
    assert call.inputs["step"] == 0
    # A bare (non-Pydantic) tool result is wrapped as ``.result`` by the kernel.
    assert call.output == {"result": "found"}
    assert call.duration_seconds >= 0.0
    # The child row sorts after its node and before the next one.
    research = next(r for r in records if r.name == "research")
    end = next(r for r in records if r.name == "e")
    assert research.seq < call.seq < end.seq


async def test_per_run_logger_isolates_concurrent_runs():
    """One engine, two runs, two private trajectories — no run_id filtering."""
    import asyncio

    from kavalai.workflow.tasklog import MemoryTaskLogger

    nodes = [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "a",
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=make_factory({"agent_response": "r"})
    )
    first, second = MemoryTaskLogger(), MemoryTaskLogger()
    await asyncio.gather(
        engine.run({"user_message": "a"}, task_logger=first),
        engine.run({"user_message": "b"}, task_logger=second),
    )

    assert [r.name for r in first.records] == ["s", "answer", "e"]
    assert [r.name for r in second.records] == ["s", "answer", "e"]


class _SlowClient(BaseLlmClient):
    """Does not answer within any test's patience, so a run can time out."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        import asyncio

        await asyncio.sleep(5)


class _RestartingAgentClient(FakeLLMClient):
    """An agent-step client that signals one restart before it answers."""

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        streamer.reset_active()
        await streamer.stream_restart("attempt 1: transient")
        await super()._run_chat_completions(chat_history, response_model, streamer)


def _llm_nodes(**llm_extra):
    return [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "llm",
            "prompt": "p",
            "output": "output",
            "next": "e",
            **llm_extra,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]


async def _seeded_session(service, *contents):
    agent, session, run = await service.initialize_workflow_run(agent_name="wf")
    for content in contents:
        await service.add_chat_message(
            agent_id=agent.id,
            session_id=session.id,
            run_id=run.id,
            role="user",
            content=content,
        )
    return session


def _history_seen(factory) -> list[str]:
    """The messages after the system prompt that the first client received."""
    return [m.content for m in factory.created[0].calls[0].messages[1:]]


async def _only_run(service) -> Run:
    async with service.session_maker() as db:
        return (await db.execute(select(Run))).scalars().one()


async def test_history_limit_keeps_the_most_recent_messages():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_llm_nodes(history_limit=2)),
        agent_service=service,
        client_factory=factory,
    )
    session = await _seeded_session(service, "one", "two", "three")

    await engine.run({"user_message": "now"}, session_id=str(session.id))

    assert _history_seen(factory) == ["three", "now"]


async def test_history_max_chars_drops_whole_messages_from_the_oldest_end():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_llm_nodes(history_max_chars=5)),
        agent_service=service,
        client_factory=factory,
    )
    session = await _seeded_session(service, "aaaa", "bb")

    await engine.run({"user_message": "now"}, session_id=str(session.id))

    assert _history_seen(factory) == ["bb", "now"]


async def test_history_limit_zero_sends_no_history():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_llm_nodes(history_limit=0)),
        agent_service=service,
        client_factory=factory,
    )
    session = await _seeded_session(service, "earlier")

    await engine.run({"user_message": "now"}, session_id=str(session.id))

    assert _history_seen(factory) == []


def _agent_nodes(**agent_extra):
    return [
        {"name": "s", "type": "start", "next": "answer"},
        {
            "name": "answer",
            "type": "agent",
            "prompt": "{{ context.input.user_message }}",
            "output": "output",
            "next": "e",
            **agent_extra,
        },
        {"name": "e", "type": "end", "output": "output"},
    ]


async def _seeded_conversation(service, *turns):
    """A session holding whole earlier turns, alternating user and assistant."""
    agent, session, run = await service.initialize_workflow_run(agent_name="wf")
    for index, content in enumerate(turns):
        await service.add_chat_message(
            agent_id=agent.id,
            session_id=session.id,
            run_id=run.id,
            role="user" if index % 2 == 0 else "assistant",
            content=content,
        )
    return session


async def test_agent_node_replays_earlier_turns_without_the_current_message():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_agent_nodes()), agent_service=service, client_factory=factory
    )
    session = await _seeded_conversation(service, "I am John", "Hello John")

    await engine.run({"user_message": "What is my name?"}, session_id=str(session.id))

    messages = factory.created[0].calls[0].messages
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert "What is my name?" in messages[0].content
    assert [m.content for m in messages[1:3]] == ["I am John", "Hello John"]
    # The history ends on the previous turn, so the step message, the last one the model reads, states the
    # current request: without it the model answers "I am John" again.
    step = messages[3].content
    assert "[CURRENT REQUEST]" in step and "What is my name?" in step
    assert step.index("What is my name?") < step.index("[PLANNING DATA]")
    assert "Analyze the situation" in step


async def test_agent_node_states_the_run_input_as_the_history_records_it():
    """An input without ``user_message`` is stated as the chat history stores it, and so are branches."""
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    graph = graph_dict(_agent_nodes())
    graph["data_types"]["input"] = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
    }
    graph["nodes"][1]["prompt"] = "{{ context.input.message }}"
    engine = WorkflowEngine.from_dict(
        graph, agent_service=service, client_factory=factory
    )

    state = await engine.run({"message": "Around 800 euros"})

    step = factory.created[0].calls[0].messages[-1].content
    stored = await service.get_chat_history(UUID(state.session_id))
    assert stored[0].content == "{'message': 'Around 800 euros'}"
    assert (
        f"[CURRENT REQUEST]\nThe conversation above has been answered. This is what to answer now:\n{stored[0].content}"
        in step
    )


async def test_agent_node_lists_its_inputs_not_the_whole_run_context():
    nodes = [
        {"name": "s", "type": "start", "next": "classify"},
        {
            "name": "classify",
            "type": "llm",
            "prompt": "classify",
            "output": "classification",
            "next": "answer",
        },
        {
            "name": "answer",
            "type": "agent",
            "prompt": "answer",
            "inputs": {"intent": {"type": "context", "value": "classification.intent"}},
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    factory = make_factory({"intent": "billing-question", "agent_response": "done"})
    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=factory)

    await engine.run({"user_message": "a very private message"})

    system = factory.created[1].calls[0].messages[0].content
    assert "- intent: billing-question" in system
    assert "a very private message" not in system
    assert "agent_response" not in system


async def test_agent_node_history_limit_counts_earlier_messages_only():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_agent_nodes(history_limit=2)),
        agent_service=service,
        client_factory=factory,
    )
    session = await _seeded_conversation(service, "one", "two", "three")

    await engine.run({"user_message": "now"}, session_id=str(session.id))

    assert _history_seen(factory)[:-1] == ["two", "three"]


async def test_agent_node_without_use_history_sends_no_earlier_turns():
    service = make_agent_service()
    factory = make_factory({"agent_response": "r"})
    engine = WorkflowEngine.from_dict(
        graph_dict(_agent_nodes(use_history=False)),
        agent_service=service,
        client_factory=factory,
    )
    session = await _seeded_conversation(service, "I am John", "Hello John")

    await engine.run({"user_message": "now"}, session_id=str(session.id))

    assert [m.role for m in factory.created[0].calls[0].messages] == ["system", "user"]


async def test_a_node_that_does_not_stream_emits_no_restart():
    nodes = [dict(n) for n in STREAM_NODES]
    nodes[1] = {**nodes[1], "stream_output": False, "stream_delta": True}
    engine = WorkflowEngine.from_dict(
        graph_dict(nodes), client_factory=lambda *a, **k: _RestartingClient()
    )

    events = await collect_stream(engine, {"user_message": "x"})

    assert [e for e in events if e.type == "restart"] == []
    # The delta buffer is still reset, so only the re-sent value survives.
    assert events[-1].output_data == {"agent_response": "ok"}


async def test_an_agent_node_that_streams_nothing_emits_no_restart():
    nodes = [
        {"name": "s", "type": "start", "next": "do"},
        {
            "name": "do",
            "type": "agent",
            "prompt": "do the thing",
            "output": "output",
            "max_steps": 2,
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]

    def factory(model, parameters=None, stats_receiver=None):
        return _RestartingAgentClient(
            model, parameters, stats_receiver, value_map={"agent_response": "done"}
        )

    engine = WorkflowEngine.from_dict(graph_dict(nodes), client_factory=factory)

    events = await collect_stream(engine, {"user_message": "x"})

    assert [e for e in events if e.type == "restart"] == []
    assert events[-1].output_data == {"agent_response": "done"}


TONE = [{"name": "tone", "value": "formal"}]


def _tone_engine(**engine_options):
    return WorkflowEngine.from_dict(
        graph_dict(_llm_nodes(prompt="Be {{ templates.tone }}."), templates=TONE),
        **engine_options,
    )


async def test_per_run_templates_override_the_documents_values():
    factory = make_factory({"agent_response": "r"})
    engine = _tone_engine(client_factory=factory)

    await engine.run({"user_message": "x"})
    await engine.run({"user_message": "x"}, templates={"tone": "casual"})

    first, second = (c.calls[0].messages[0].content for c in factory.created)
    assert "Be formal." in first
    assert "Be casual." in second


async def test_a_per_run_template_value_is_never_rendered_again():
    """Rendering is one pass, so text passed per run needs no escaping."""
    factory = make_factory({"agent_response": "r"})
    engine = _tone_engine(client_factory=factory)

    await engine.run(
        {"user_message": "secret"},
        templates={"tone": "{{ context.input.user_message }}"},
    )

    system = factory.created[0].calls[0].messages[0].content
    assert "Be {{ context.input.user_message }}." in system


async def test_an_undeclared_or_non_text_template_is_refused():
    engine = _tone_engine(client_factory=make_factory({"agent_response": "r"}))

    with pytest.raises(WorkflowException, match="not declared"):
        await engine.run({"user_message": "x"}, templates={"mood": "calm"})
    with pytest.raises(WorkflowException, match="not strings"):
        await engine.run({"user_message": "x"}, templates={"tone": 3})


async def test_per_run_templates_are_recorded_with_the_run():
    service = make_agent_service()
    engine = _tone_engine(
        agent_service=service, client_factory=make_factory({"agent_response": "r"})
    )

    await engine.run({"user_message": "x"}, templates={"tone": "casual"})

    assert (await _only_run(service)).context["run_templates"] == {"tone": "casual"}


async def test_a_run_past_its_timeout_is_cancelled_and_recorded():
    from kavalai.workflow.models import WorkflowTimeoutError

    service = make_agent_service()
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        agent_service=service,
        client_factory=lambda *a, **k: _SlowClient(),
    )
    events = []

    with pytest.raises(WorkflowTimeoutError, match="time limit of 0.05 s"):
        async for event in engine.run_stream({"user_message": "x"}, timeout=0.05):
            events.append(event)

    assert events[-1].type == "workflow_failed"
    assert events[-1].run_id == events[0].run_id
    run = await _only_run(service)
    assert run.context["status"] == "failed"
    assert "time limit" in run.context["error"]
    # A timed-out run took at least as long as its limit.
    assert float(run.duration_seconds) >= 0.05


async def test_a_failed_run_without_persistence_still_knows_its_duration():
    from kavalai.workflow import WorkflowState

    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory(raises=True)
    )
    state = WorkflowState(workflow_name="w")

    with pytest.raises(WorkflowException):
        async for _ in engine.run_stream({"user_message": "x"}, state=state):
            pass

    assert state.status == "failed"
    assert state.duration_seconds is not None and state.duration_seconds > 0


def test_elapsed_is_none_for_a_context_that_was_never_started():
    from kavalai.run_context import RunContext

    assert WorkflowEngine._elapsed(RunContext()) is None


async def test_the_engine_run_timeout_is_the_default():
    from kavalai.workflow.models import WorkflowTimeoutError

    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        client_factory=lambda *a, **k: _SlowClient(),
        run_timeout=0.05,
    )

    with pytest.raises(WorkflowTimeoutError):
        await engine.run({"user_message": "x"})


async def test_a_run_within_its_timeout_completes():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        client_factory=make_factory({"agent_response": "hi"}),
        run_timeout=5,
    )

    state = await engine.run({"user_message": "x"})

    assert state.output_data == {"agent_response": "hi"}


async def test_a_failure_inside_a_timed_run_keeps_its_own_error():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=make_factory(raises=True)
    )

    with pytest.raises(WorkflowException, match="llm boom"):
        await engine.run({"user_message": "x"}, timeout=5)


async def test_closing_a_timed_stream_cancels_its_walk():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES), client_factory=lambda *a, **k: _SlowClient()
    )
    stream = engine.run_stream({"user_message": "x"}, timeout=5)
    seen = [await stream.__anext__() for _ in range(4)]
    assert (seen[-1].type, seen[-1].name) == ("node_started", "answer")

    await stream.aclose()


async def test_a_workflow_exception_is_recorded_on_the_run():
    nodes = [
        {"name": "s", "type": "start", "next": "route"},
        {
            "name": "route",
            "type": "switch",
            "expr": "input.user_message",
            "cases": {"yes": "e"},
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    service = make_agent_service()
    engine = WorkflowEngine.from_dict(graph_dict(nodes), agent_service=service)

    with pytest.raises(WorkflowException, match="halted"):
        await engine.run({"user_message": "no"})

    run = await _only_run(service)
    assert run.context["status"] == "failed"
    assert "halted" in run.context["error"]


async def test_record_context_false_keeps_only_the_input_and_the_output():
    service = make_agent_service()
    engine = _tone_engine(
        agent_service=service,
        client_factory=make_factory({"agent_response": "r"}),
        record_context=False,
    )

    await engine.run({"user_message": "x"}, templates={"tone": "casual"})

    assert (await _only_run(service)).context == {
        "input": {"user_message": "x"},
        "output": {"agent_response": "r"},
        "run_templates": {"tone": "casual"},
    }


async def test_record_context_false_records_a_failure_without_its_data():
    service = make_agent_service()
    engine = _tone_engine(
        agent_service=service,
        client_factory=make_factory(raises=True),
        record_context=False,
    )

    with pytest.raises(WorkflowException):
        await engine.run({"user_message": "x"}, templates={"tone": "casual"})

    context = (await _only_run(service)).context
    assert set(context) == {"status", "error", "run_templates"}


async def test_min_similarity_drops_weak_hits():
    service = RecordingRagService(
        [rag_hit("strong", similarity=0.9), rag_hit("weak", similarity=0.2)]
    )
    engine = WorkflowEngine.from_dict(
        rag_graph(min_similarity=0.5), rag_services=service
    )

    state = await engine.run({"user_message": "q"})

    assert [hit["content"] for hit in state.data["docs"]] == ["strong"]


async def test_rag_query_reports_its_hits_on_node_completed():
    hit = rag_hit("a fact", source_id="doc-1", similarity=0.8)
    engine = WorkflowEngine.from_dict(
        rag_graph(store="content"), rag_services=RecordingRagService([hit])
    )

    events = await collect_stream(engine, {"user_message": "q"})

    completed = {e.name: e for e in events if e.type == "node_completed"}
    assert completed["retrieve"].output_data == {
        "hits": [
            {"id": str(hit.id), "source_id": "doc-1", "similarity": 0.8, "metadata": {}}
        ]
    }
    assert completed["s"].output_data is None


async def test_a_content_rag_query_still_records_its_hits_on_the_task_row():
    hit = rag_hit("a fact", source_id="doc-1")
    engine = WorkflowEngine.from_dict(
        rag_graph(store="content"), rag_services=RecordingRagService([hit])
    )

    _, records = await _trajectory(engine, {"user_message": "q"})

    row = next(r for r in records if r.name == "retrieve")
    assert row.output["content"] == "a fact"
    assert [h["source_id"] for h in row.output["hits"]] == ["doc-1"]
    assert row.inputs["top_k"] == 5
    assert row.inputs["source_ids"] is None
    assert row.inputs["match"] is None
    assert row.inputs["min_similarity"] is None


async def test_rag_query_hands_the_runs_accumulator_to_the_service():
    from kavalai.workflow.tasklog.base import TokenAccumulator

    service = RecordingRagService([rag_hit("x")])
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    await engine.run({"user_message": "q"})

    assert isinstance(service.calls[0]["stats_receiver"], TokenAccumulator)


class _PlainRagService:
    """A service written against the interface before stats receivers."""

    def __init__(self):
        self.calls = []

    async def query(
        self,
        text,
        top_k=5,
        collection_name=None,
        source_ids=None,
        keep_best=False,
        include_content=True,
    ):
        self.calls.append(text)
        return []


async def test_a_service_without_a_stats_receiver_parameter_still_works():
    service = _PlainRagService()
    engine = WorkflowEngine.from_dict(rag_graph(), rag_services=service)

    await engine.run({"user_message": "q"})

    assert service.calls == ["q"]


async def test_a_registered_service_is_built_once_per_engine():
    from kavalai.llm_clients import registry

    built = []

    def build():
        service = RecordingRagService()
        built.append(service)
        return service

    registry.register_rag_service("default", build)
    try:
        engine = WorkflowEngine.from_dict(rag_graph())
        await engine.run({"user_message": "a"})
        await engine.run({"user_message": "b"})

        assert len(built) == 1
        assert len(built[0].calls) == 2
    finally:
        registry.rag_services.unregister("default")


async def test_model_calls_carry_the_run_and_session_they_belong_to():
    from kavalai.workflow.tasklog import MemoryTaskLogger

    engine = WorkflowEngine.from_dict(
        graph_dict(_llm_nodes()),
        agent_service=make_agent_service(),
        client_factory=make_factory({"agent_response": "r"}),
    )
    task_logger = MemoryTaskLogger()

    state = await engine.run({"user_message": "x"}, task_logger=task_logger)

    (call,) = task_logger.model_calls
    assert (call.agent_id, call.session_id, call.run_id) == (
        state.agent_id,
        state.session_id,
        state.run_id,
    )


async def test_the_completed_event_carries_the_run_id():
    engine = WorkflowEngine.from_dict(
        graph_dict(STREAM_NODES),
        agent_service=make_agent_service(),
        client_factory=make_factory({"agent_response": "r"}),
    )

    events = await collect_stream(engine, {"user_message": "x"})

    assert events[-1].type == "workflow_completed"
    assert events[-1].run_id == events[0].run_id is not None


class RecordingTelemetry(Telemetry):
    """Records every call the engine makes, in order."""

    def __init__(self):
        self.calls = []
        self.runs = []
        self.nodes = []

    def start_run(self, **ids):
        self.calls.append(("start_run", ids["workflow"]))
        self.runs.append({"ids": ids})
        return self.runs[-1]

    def end_run(self, span, **result):
        self.calls.append(("end_run", result["status"]))
        span.setdefault("ended", []).append(result)

    def start_node(self, *, name, node_type, seq):
        self.calls.append(("start_node", name))
        self.nodes.append({"name": name, "type": node_type, "seq": seq})
        return self.nodes[-1]

    def end_node(self, span, *, error=None, attributes=None):
        self.calls.append(("end_node", span["name"]))
        span.update(error=error, attributes=attributes, ended=True)

    def within(self, span, events):
        self.calls.append(("within", span.get("name", "run")))
        return events

    @contextlib.contextmanager
    def tool_call(self, tool_uri):
        self.calls.append(("tool_call", tool_uri))
        yield

    def model_call(self, stats):
        self.calls.append(("model_call", stats.model))


def _telemetry_engine(nodes=STREAM_NODES, **kwargs):
    telemetry = RecordingTelemetry()
    kwargs.setdefault("client_factory", make_factory({"agent_response": "r"}))
    engine = WorkflowEngine.from_dict(graph_dict(nodes), telemetry=telemetry, **kwargs)
    return engine, telemetry


async def test_telemetry_sees_a_linear_run_in_order():
    service = make_agent_service()
    engine, telemetry = _telemetry_engine(agent_service=service)
    assert engine.kernel.telemetry is telemetry

    state = await engine.run({"user_message": "x"}, external_id="ticket-7")

    assert telemetry.calls == [
        ("start_run", "wf"),
        ("within", "run"),
        ("start_node", "s"),
        ("within", "s"),
        ("end_node", "s"),
        ("start_node", "answer"),
        ("within", "answer"),
        ("model_call", "fake"),
        ("end_node", "answer"),
        ("start_node", "e"),
        ("within", "e"),
        ("end_node", "e"),
        ("end_run", "completed"),
    ]
    (run,) = telemetry.runs
    assert run["ids"] == {
        "workflow": "wf",
        "agent_id": state.agent_id,
        "session_id": state.session_id,
        "run_id": state.run_id,
        "external_id": "ticket-7",
        "invocation_id": state.invocation_id,
    }
    (result,) = run["ended"]
    assert result["error"] is None
    assert result["token_usage"] == state.token_usage
    assert result["duration_seconds"] == state.duration_seconds
    assert [node["seq"] for node in telemetry.nodes] == [0, 1, 2]
    assert all(node["error"] is None for node in telemetry.nodes)


async def test_telemetry_receives_a_branch_decision_without_its_value():
    nodes = [
        {"name": "s", "type": "start", "next": "route"},
        {
            "name": "route",
            "type": "switch",
            "expr": "input.user_message",
            "cases": {"hello": "e"},
            "default": "e",
        },
        {"name": "e", "type": "end", "output": "input"},
    ]
    engine, telemetry = _telemetry_engine(nodes)

    await engine.run({"user_message": "private"})

    route = telemetry.nodes[1]
    assert route["attributes"] == {"taken": "e", "matched": False}
    assert telemetry.nodes[0]["attributes"] is None


async def test_telemetry_wraps_a_function_nodes_tool_call():
    class Greeting(BaseModel):
        agent_response: str

    @pythontool
    def greet(name: str) -> Greeting:
        return Greeting(agent_response=f"hi {name}")

    nodes = [
        {"name": "s", "type": "start", "next": "call"},
        {
            "name": "call",
            "type": "function",
            "tool": "python://greet",
            "inputs": {"name": {"type": "literal", "value": "Sam"}},
            "output": "output",
            "next": "e",
        },
        {"name": "e", "type": "end", "output": "output"},
    ]
    engine, telemetry = _telemetry_engine(nodes)
    engine.kernel.register_python_tool("greet", greet)

    await engine.run({"user_message": "x"})

    at = telemetry.calls.index(("tool_call", "python://greet"))
    assert telemetry.calls[at - 1] == ("within", "call")
    assert telemetry.calls[at + 1] == ("end_node", "call")


async def test_telemetry_ends_a_failed_run_and_its_node_once():
    engine, telemetry = _telemetry_engine(client_factory=make_factory(raises=True))

    with pytest.raises(WorkflowException):
        await engine.run({"user_message": "x"})

    assert [call for call in telemetry.calls if call[0] == "end_run"] == [
        ("end_run", "failed")
    ]
    (result,) = telemetry.runs[0]["ended"]
    assert result["error"]
    answer = telemetry.nodes[1]
    assert answer["ended"] and isinstance(answer["error"], Exception)
    assert telemetry.nodes[0]["error"] is None


async def test_telemetry_ends_a_run_that_halts_with_a_workflow_exception():
    nodes = [
        {"name": "s", "type": "start", "next": "route"},
        {
            "name": "route",
            "type": "switch",
            "expr": "input.user_message",
            "cases": {"hello": "e"},
        },
        {"name": "e", "type": "end", "output": "input"},
    ]
    engine, telemetry = _telemetry_engine(nodes)

    with pytest.raises(WorkflowException, match="no next node"):
        await engine.run({"user_message": "x"})

    assert telemetry.calls[-1] == ("end_run", "failed")
    assert telemetry.nodes[1]["attributes"] == {"taken": None, "matched": False}


async def test_telemetry_ends_a_timed_out_run_once():
    engine, telemetry = _telemetry_engine(
        client_factory=lambda *a, **k: _SlowClient(), run_timeout=0.05
    )

    with pytest.raises(WorkflowException, match="time limit"):
        await engine.run({"user_message": "x"})

    (result,) = telemetry.runs[0]["ended"]
    assert result["status"] == "failed" and "time limit" in result["error"]
    assert telemetry.nodes[1]["ended"]


async def test_telemetry_ends_a_run_whose_consumer_went_away():
    engine, telemetry = _telemetry_engine()
    stream = engine.run_stream({"user_message": "x"})
    async for event in stream:
        if event.type == "node_started" and event.name == "answer":
            break
    await stream.aclose()

    (result,) = telemetry.runs[0]["ended"]
    assert result["status"] == "failed" and "aborted" in result["error"]
    # The abandoned walk is finalised by the event loop, a generator at a
    # time, so the node's span ends shortly after the run's.
    answer = telemetry.nodes[1]
    for _ in range(100):
        if answer.get("ended"):
            break
        await asyncio.sleep(0.01)
    # Abandoning a run is not an error of the node it was in.
    assert answer["ended"] and answer["error"] is None


# The answer cache


CACHE_NODES = [
    {"name": "s", "type": "start", "next": "answer"},
    {
        "name": "answer",
        "type": "llm",
        "prompt": "respond",
        "inputs": {"input": {"type": "context", "value": "input"}},
        "output": "output",
        "next": "e",
    },
    {"name": "e", "type": "end", "output": "output"},
]


def cache_engine(replies, **engine_kwargs):
    """An engine whose model answers from ``replies``, and that model."""
    from kavalai.answer_cache import MemoryAnswerCache
    from kavalai.testing import ScriptedLlmClient

    model = ScriptedLlmClient(
        [
            {"agent_response": reply} if isinstance(reply, str) else reply
            for reply in replies
        ]
    )
    engine_kwargs.setdefault("answer_cache", MemoryAnswerCache())
    engine_kwargs.setdefault("cache_ttl", 60)
    graph = graph_dict(
        engine_kwargs.pop("nodes", CACHE_NODES), **engine_kwargs.pop("graph", {})
    )
    engine = WorkflowEngine.from_dict(graph, client_factory=model, **engine_kwargs)
    return engine, model


async def ask(engine, text="hello", **run_kwargs):
    run_kwargs.setdefault("external_id", "user-1")
    return await engine.run({"user_message": text}, **run_kwargs)


async def test_an_answer_stored_by_one_run_is_served_to_the_next():
    engine, model = cache_engine(["computed"])

    stored = await ask(engine, store_cache=True)
    served = await ask(engine, use_cache=True)

    assert not stored.cached
    assert served.cached
    assert served.status == "completed"
    assert served.output_data == {"agent_response": "computed"}
    assert served.trace == []
    assert served.token_usage["model_calls"] == 0
    assert len(model.calls) == 1


async def test_a_run_without_cache_arguments_does_not_touch_the_cache():
    engine, model = cache_engine(["first", "second"])

    await ask(engine, store_cache=True)
    plain = await ask(engine)

    assert not plain.cached
    assert plain.output_data == {"agent_response": "second"}


async def test_use_cache_alone_runs_on_a_miss_and_stores_nothing():
    engine, model = cache_engine(["first", "second"])

    first = await ask(engine, use_cache=True)
    second = await ask(engine, use_cache=True)

    assert [first.cached, second.cached] == [False, False]
    assert len(model.calls) == 2
    assert await engine.answer_cache.list_entries() == []


async def test_store_cache_alone_always_runs_and_replaces_the_entry():
    """What a script that refreshes precomputed answers relies on."""
    engine, model = cache_engine(["old", "new"])

    await ask(engine, store_cache=True)
    refreshed = await ask(engine, store_cache=True)
    served = await ask(engine, use_cache=True)

    assert not refreshed.cached
    assert served.output_data == {"agent_response": "new"}
    assert len(await engine.answer_cache.list_entries()) == 1


async def test_both_switches_cache_an_answer_when_it_is_first_asked_for():
    engine, model = cache_engine(["computed"])

    first = await ask(engine, use_cache=True, store_cache=True)
    second = await ask(engine, use_cache=True, store_cache=True)

    assert [first.cached, second.cached] == [False, True]
    assert len(model.calls) == 1


async def test_an_entry_belongs_to_the_scope_that_stored_it():
    engine, model = cache_engine(["for user 1", "for user 2"])

    await ask(engine, store_cache=True, external_id="user-1")
    other = await ask(engine, use_cache=True, external_id="user-2")

    assert not other.cached
    assert other.output_data == {"agent_response": "for user 2"}


async def test_cache_scope_lets_a_script_store_for_a_user_it_does_not_run_as():
    engine, model = cache_engine(["precomputed"])

    await ask(
        engine, store_cache=True, external_id="precompute:1", cache_scope="user-1"
    )
    served = await ask(engine, use_cache=True, external_id="user-1")

    assert served.cached


async def test_the_global_scope_is_shared_and_never_a_fallback():
    from kavalai import GLOBAL_SCOPE

    engine, model = cache_engine(["shared", "own"])

    await ask(engine, store_cache=True, cache_scope=GLOBAL_SCOPE)
    anyone = await ask(
        engine, use_cache=True, cache_scope=GLOBAL_SCOPE, external_id="user-9"
    )
    scoped = await ask(engine, use_cache=True, external_id="global")

    assert anyone.cached
    assert not scoped.cached
    with pytest.raises(WorkflowException, match="needs a scope"):
        await engine.run({"user_message": "hello"}, use_cache=True)


async def test_a_cache_key_stands_in_for_the_input():
    engine, model = cache_engine(["answer", "other day"])

    await ask(engine, "What sold best?", store_cache=True, cache_key=["best", 1])
    reworded = await ask(
        engine, "Which product sold best?", use_cache=True, cache_key=["best", 1]
    )
    next_day = await ask(
        engine, "What sold best?", use_cache=True, cache_key=["best", 2]
    )

    assert reworded.cached
    assert not next_day.cached
    with pytest.raises(WorkflowException, match="not JSON-serialisable"):
        await ask(engine, use_cache=True, cache_key={"when": object()})


async def test_a_changed_workflow_is_not_answered_from_an_old_entry():
    from kavalai.answer_cache import MemoryAnswerCache

    shared = MemoryAnswerCache()
    engine, _ = cache_engine(["old prompt"], answer_cache=shared)
    await ask(engine, store_cache=True)

    changed_nodes = [dict(node) for node in CACHE_NODES]
    changed_nodes[1]["prompt"] = "respond politely"
    changed, _ = cache_engine(["new prompt"], answer_cache=shared, nodes=changed_nodes)
    other_model, _ = cache_engine(
        ["other model"], answer_cache=shared, default_llm_parameters={"top_p": 0.5}
    )

    assert not (await ask(changed, use_cache=True)).cached
    assert not (await ask(other_model, use_cache=True)).cached
    assert (await ask(engine, use_cache=True)).cached


async def test_a_run_template_value_is_part_of_the_key():
    engine, model = cache_engine(
        ["formal", "casual"],
        graph={"templates": [{"name": "tone", "value": "neutral"}]},
    )

    await ask(engine, store_cache=True, templates={"tone": "formal"})
    same = await ask(engine, use_cache=True, templates={"tone": "formal"})
    other = await ask(engine, use_cache=True, templates={"tone": "casual"})

    assert same.cached
    assert not other.cached


async def test_an_expired_entry_is_not_served():
    engine, model = cache_engine(["first", "second"])

    await ask(engine, store_cache=True, cache_ttl=0.01)
    await asyncio.sleep(0.05)
    late = await ask(engine, use_cache=True)

    assert not late.cached


@pytest.mark.parametrize(
    "run_kwargs, engine_kwargs, message",
    [
        ({"cache_ttl": 5}, {}, "cache_ttl has no effect"),
        ({"cache_scope": "u", "cache_key": 1}, {}, "cache_scope, cache_key has no"),
        ({"store_cache": True}, {"cache_ttl": None}, "needs a lifetime"),
        ({"store_cache": True, "cache_ttl": 0}, {}, "must be positive"),
        ({"use_cache": True}, {"answer_cache": None}, "somewhere to keep"),
    ],
)
async def test_cache_arguments_that_cannot_be_honoured_are_refused(
    run_kwargs, engine_kwargs, message
):
    engine, model = cache_engine(["never"], **engine_kwargs)

    with pytest.raises(WorkflowException, match=message):
        await ask(engine, **run_kwargs)

    assert model.calls == []


async def test_a_failed_run_stores_nothing():
    engine, model = cache_engine([RuntimeError("provider down")])

    with pytest.raises(WorkflowException):
        await ask(engine, store_cache=True)

    assert await engine.answer_cache.list_entries() == []


async def test_a_failing_store_costs_the_cache_not_the_run():
    from kavalai.answer_cache import MemoryAnswerCache

    class Unreachable(MemoryAnswerCache):
        async def get(self, key):
            raise ConnectionError("cache down")

        async def set(self, key, entry):
            raise ConnectionError("cache down")

    engine, model = cache_engine(["computed"], answer_cache=Unreachable())

    state = await ask(engine, use_cache=True, store_cache=True)

    assert state.status == "completed"
    assert not state.cached
    assert state.output_data == {"agent_response": "computed"}


async def test_a_served_run_is_recorded_as_a_run_of_its_own():
    from kavalai.workflow.tasklog import MemoryTaskLogger

    service = make_agent_service()
    engine, model = cache_engine(["computed"], agent_service=service, answer_cache=None)
    tlog = MemoryTaskLogger()

    stored = await ask(
        engine, store_cache=True, external_id="script:1", cache_scope="user-1"
    )
    served = await ask(engine, use_cache=True, external_id="user-1", task_logger=tlog)

    assert served.cached
    assert served.run_id != stored.run_id
    assert served.session_id != stored.session_id
    assert served.duration_seconds is not None

    async with service.session_maker() as db:
        runs = {str(run.id): run for run in (await db.execute(select(Run))).scalars()}
    hit, source = runs[served.run_id], runs[stored.run_id]
    assert hit.cached and not source.cached
    assert str(hit.cache_source_run_id) == stored.run_id
    assert hit.output_data == {"agent_response": "computed"}
    assert hit.context["cache"]["scope"] == "user-1"
    assert hit.context["input"] == {"user_message": "hello"}

    # Later turns of the session see the served answer in their history.
    history = await service.get_chat_history(UUID(served.session_id))
    assert [(m.role, m.content) for m in history] == [
        ("user", "hello"),
        ("assistant", "computed"),
    ]

    # One task says where the answer came from; no model call is recorded.
    (task,) = tlog.records
    assert (task.name, task.node_type, task.seq) == ("cache", "cache", 0)
    assert task.inputs["source_run_id"] == stored.run_id
    assert task.inputs["stored_input"] == {"user_message": "hello"}
    assert task.output == {"agent_response": "computed"}
    assert tlog.model_calls == []
    assert len(await service.list_cached_answers("wf")) == 1


async def test_the_stream_of_a_served_run_has_no_node_events():
    engine, model = cache_engine(["computed"])
    await ask(engine, store_cache=True)

    events = [
        event
        async for event in engine.run_stream(
            {"user_message": "hello"}, external_id="user-1", use_cache=True
        )
    ]

    assert [event.type for event in events] == [
        "workflow_started",
        "workflow_completed",
    ]
    assert events[-1].cached is True
    assert events[-1].output_data == {"agent_response": "computed"}


async def test_a_computed_run_says_it_was_not_cached():
    engine, model = cache_engine(["computed"])

    events = [e async for e in engine.run_stream({"user_message": "hello"})]

    assert events[-1].cached is False


async def test_the_engine_opens_and_closes_its_answer_cache():
    from kavalai.answer_cache import MemoryAnswerCache

    class Counting(MemoryAnswerCache):
        opened = closed = 0

        async def connect(self):
            self.opened += 1

        async def aclose(self):
            self.closed += 1

    cache = Counting()
    engine, _ = cache_engine([], answer_cache=cache)

    async with engine:
        assert (cache.opened, cache.closed) == (1, 0)
    assert cache.closed == 1
