"""Shared plumbing for the evaluators: one agent call, one result.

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
"""

import time
from typing import Any, Optional, Protocol

import httpx
from pydantic import BaseModel

from kavalai.client import AgentClient


class EvalResult(BaseModel):
    """The verdict on a single case, and what its run cost.

    Attributes:
        name: Name of the case, for reporting.
        passed: Whether the agent's answer satisfied the expectation.
        reason: Why it failed; empty when it passed.
        inputs: What was sent to the agent.
        output: What the agent answered, or ``None`` if the run never got
            that far (a connection error, an input that does not fit the
            agent's input type).
        variant: The variant the case ran on, when the run compares several
            (see :func:`~kavalai.eval.eval_runner.run_experiment`).
        duration_seconds: Wall-clock time of the agent run, without the time
            the judge took. ``None`` when the run failed.
        first_event_seconds: Time until the first streamed content, which is
            how long a user looks at nothing. ``None`` when the target does
            not stream, or the workflow streams nothing.
        model_calls: Model calls the run made. The token counts and this are
            ``None`` when the target cannot see them, as an agent server
            cannot.
        prompt_tokens: Input tokens of those calls.
        completion_tokens: Output tokens of those calls.
    """

    name: str
    passed: bool
    reason: str = ""
    inputs: dict[str, Any] = {}
    output: Optional[dict[str, Any]] = None
    variant: Optional[str] = None
    duration_seconds: Optional[float] = None
    first_event_seconds: Optional[float] = None
    model_calls: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    def __bool__(self) -> bool:
        return self.passed


class TargetRun(BaseModel):
    """One run of a target: the answer, and what the target measured.

    Attributes:
        output: What the agent answered.
        duration_seconds: Wall-clock time of the run.
        first_event_seconds: Time until the first streamed content, if any.
        model_calls: Model calls made, if the target can see them.
        prompt_tokens: Input tokens of those calls.
        completion_tokens: Output tokens of those calls.
    """

    output: dict[str, Any]
    duration_seconds: float
    first_event_seconds: Optional[float] = None
    model_calls: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class EvalTarget(Protocol):
    """What an evaluator grades: anything that answers one input.

    An application whose agent sits behind an API of its own implements this
    to have that API graded; the two targets below cover a Kaval.AI agent
    server and a workflow engine.
    """

    async def run(
        self, inputs: dict[str, Any], external_id: Optional[str] = None
    ) -> TargetRun:
        """Answer one input in a fresh session, or raise."""
        ...


class AgentServerTarget:
    """A *running* agent server, called over HTTP.

    It owns one :class:`~kavalai.client.AgentClient`, which discovers the
    agent's input and output types from the server's OpenAPI spec on first
    use. The run is timed from outside, as a caller experiences it; a server
    reports no token counts.

    Args:
        base_url: Where the agent server listens.
        username: HTTP Basic Auth user, if the server requires one.
        password: HTTP Basic Auth password.
        timeout: Seconds to wait for one agent run.
        transport: Optional httpx transport — in tests, this serves the
            requests without a network.
    """

    def __init__(
        self,
        base_url: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
        timeout: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = base_url
        self.client = AgentClient(
            base_url,
            username=username,
            password=password,
            timeout=timeout,
            transport=transport,
        )

    async def run_agent(
        self, inputs: dict[str, Any], external_id: Optional[str] = None
    ) -> BaseModel:
        """Send one input to the agent and return its typed output.

        Each call starts a fresh session, so cases cannot leak conversation
        history into each other. ``inputs`` is validated against the agent's
        own input type before it is sent, which turns a mistyped field into a
        clear error instead of a puzzling answer.
        """
        if self.client.input_schema is None or self.client.output_schema is None:
            await self.client.discover_schemas()
        data = self.client.input_schema(**inputs)
        self.client.session_id = None
        return await self.client.run_agent(data, external_id=external_id)

    async def run(
        self, inputs: dict[str, Any], external_id: Optional[str] = None
    ) -> TargetRun:
        """Answer one input over HTTP and time the round trip."""
        started = time.perf_counter()
        output = await self.run_agent(inputs, external_id=external_id)
        return TargetRun(
            output=output.model_dump(),
            duration_seconds=time.perf_counter() - started,
        )


class EngineTarget:
    """A workflow engine, run in this process.

    No server and no port: the engine's own ``run_stream`` is drained, which
    is what lets one script grade several versions of a workflow — another
    model, other parameters, another prompt, another graph — on the same
    cases, one engine per version. The engine's events carry what a server
    keeps to itself, so a run also reports its model calls and tokens.

    Args:
        engine: A :class:`~kavalai.WorkflowEngine`. Its tools must already be
            usable; this class opens and closes nothing.
        timeout: Seconds before one run is cancelled. ``None`` leaves the
            run to the engine's own limits.
    """

    def __init__(self, engine: Any, timeout: Optional[float] = None) -> None:
        self.engine = engine
        self.timeout = timeout

    async def run(
        self, inputs: dict[str, Any], external_id: Optional[str] = None
    ) -> TargetRun:
        """Run the workflow once and measure it."""
        started = time.perf_counter()
        first_event_seconds = None
        output: Optional[dict] = None
        usage: dict = {}
        async for event in self.engine.run_stream(
            inputs, external_id=external_id, timeout=self.timeout
        ):
            if first_event_seconds is None and event.type in ("partial", "complete"):
                first_event_seconds = time.perf_counter() - started
            if event.type == "workflow_completed":
                output = event.output_data
                usage = event.token_usage or {}
        if output is None:
            raise RuntimeError("the workflow ended without an output")
        return TargetRun(
            output=output,
            duration_seconds=time.perf_counter() - started,
            first_event_seconds=first_event_seconds,
            model_calls=usage.get("model_calls"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class AgentEvaluator:
    """Base class for evaluators: run one case on a target, then grade it.

    Subclasses only have to decide whether an answer is good.

    Args:
        base_url: Where the agent server listens, when no ``target`` is
            given. There is no default: the agent under evaluation is named
            on the command line, never in a case file, so a suite cannot
            quietly grade the wrong server.
        username: HTTP Basic Auth user, if the server requires one.
        password: HTTP Basic Auth password.
        timeout: Seconds to wait for one agent run.
        tag: Names this evaluation run inside the ``external_id`` each case
            is recorded under — a model version, a prompt variant, a build.
            It is what tells one run's sessions from another's afterwards.
        transport: Optional httpx transport — in tests, this serves the
            requests without a network.
        target: What to grade instead of the server at ``base_url``: an
            :class:`EngineTarget`, or an :class:`EvalTarget` of your own.

    Raises:
        ValueError: Neither ``base_url`` nor ``target`` was given.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        timeout: float = 120.0,
        tag: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        target: Optional[EvalTarget] = None,
    ) -> None:
        if target is None:
            if base_url is None:
                raise ValueError(
                    "An evaluator needs the base_url of an agent server, or a target."
                )
            target = AgentServerTarget(
                base_url,
                username=username,
                password=password,
                timeout=timeout,
                transport=transport,
            )
        self.base_url = base_url
        self.tag = tag
        self.target = target

    @property
    def client(self) -> AgentClient:
        """The HTTP client of the agent server under evaluation."""
        return self.target.client

    def external_id(self, name: str) -> str:
        """The identifier one case's session is recorded under.

        ``eval:`` is the reserved prefix the backoffice sessions page filters
        on; the tag, when there is one, separates this run's sessions from
        the next run's, which is what makes two variants comparable after the
        fact.
        """
        return ":".join(part for part in ("eval", self.tag, name) if part)

    async def run_agent(
        self, inputs: dict[str, Any], external_id: Optional[str] = None
    ) -> BaseModel:
        """Send one input to the agent server and return its typed output.

        See :meth:`AgentServerTarget.run_agent`. Only an agent server has a
        typed output to return.
        """
        return await self.target.run_agent(inputs, external_id=external_id)

    async def run_case(self, inputs: dict[str, Any], name: str) -> TargetRun:
        """Run one case on the target, recorded under the case's name."""
        return await self.target.run(inputs, external_id=self.external_id(name))

    def failed_run(
        self, name: str, inputs: dict[str, Any], error: Exception
    ) -> EvalResult:
        """The result of a case whose run never produced an answer."""
        return EvalResult(
            name=name,
            passed=False,
            reason=f"the agent run failed: {error}",
            inputs=inputs,
        )

    def graded(
        self,
        name: str,
        inputs: dict[str, Any],
        run: TargetRun,
        passed: bool,
        reason: str = "",
    ) -> EvalResult:
        """The result of a case that was answered: the verdict and the run's measurements."""
        return EvalResult(
            name=name,
            passed=passed,
            reason=reason,
            inputs=inputs,
            **run.model_dump(),
        )

    async def evaluate(
        self,
        inputs: dict[str, Any],
        expected: Any = None,
        name: str = "case",
    ) -> EvalResult:
        """Run one case and judge the answer."""
        raise NotImplementedError
