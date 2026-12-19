import asyncio
import base64
import json
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from fastapi import HTTPException
from fastapi.security import HTTPBasicCredentials
from sqlalchemy.ext.asyncio import async_sessionmaker

import kavalai.server as server_module
from kavalai.agent_service import AgentService
from kavalai.db import DatabaseManager
from kavalai.feedback import FeedbackSettings
from kavalai.settings import LLM_PARAMETER_VARIABLES
from kavalai.server import (
    create_agent_app,
    create_app_from_env_conf,
    run_agent_server,
    format_sse_event,
    mask_db_uri,
    session_scope,
    stream_sse_events,
    validate_auth,
)
from kavalai.workflow import WorkflowEngine
from kavalai.workflow.models import WorkflowException, WorkflowStreamEvent
from kavalai.llm_clients.base_client import BaseLlmClient

YAML = """
name: srv
description: test server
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
  - {name: start, type: start, next: reply}
  - name: reply
    type: llm
    prompt: hi
    inputs: {input: {type: context, value: input}}
    output: output
    next: end
    stream_output: true
  - {name: end, type: end, output: output}
"""


class FakeClient(BaseLlmClient):
    def __init__(self, *args, **kwargs):
        super().__init__()

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        value_streamer = streamer.get_value_streamer(
            "response", response_model=response_model
        )
        text = json.dumps({name: "hello" for name in response_model.model_fields})
        mid = len(text) // 2
        await value_streamer.stream_partial(text[:mid])
        await value_streamer.stream_partial(text[mid:])
        await value_streamer.stream_complete()


class BoomClient(BaseLlmClient):
    def __init__(self, *args, **kwargs):
        super().__init__()

    async def _run_chat_completions(self, chat_history, response_model, streamer):
        raise RuntimeError("llm boom")


def _factory(model, parameters=None, stats_receiver=None):
    return FakeClient()


def make_client_app(client_factory=_factory, auth_dependency=lambda: None):
    engine = WorkflowEngine.from_yaml(YAML, client_factory=client_factory)
    app = create_agent_app(engine=engine, auth_dependency=auth_dependency)
    return TestClient(app)


def parse_sse(body: str) -> list[dict]:
    """Parse SSE frames into event payload dicts (skipping comment pings)."""
    events = []
    for frame in body.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def test_run_agent_returns_output():
    client = make_client_app()
    resp = client.post("/run_agent", json={"data": {"user_message": "hi"}})
    assert resp.status_code == 200
    assert resp.json()["data"]["agent_response"] == "hello"


def test_get_workflow_returns_v2_graph():
    client = make_client_app()
    resp = client.get("/workflow")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "srv"
    assert any(n["type"] == "llm" for n in body["nodes"])


def test_liveness():
    client = make_client_app()
    assert client.get("/liveness").json() == {"status": "ok"}


def test_stream_agent_event_sequence():
    client = make_client_app()
    resp = client.post("/stream_agent", json={"data": {"user_message": "hi"}})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(resp.text)
    types = [e["type"] for e in events]
    assert types[0] == "workflow_started"
    assert types[-1] == "workflow_completed"
    assert "partial" in types and "complete" in types

    # The node's content events are named after the node.
    partials = [e for e in events if e["type"] == "partial"]
    assert all(e["name"] == "reply" for e in partials)
    completed = events[-1]
    assert completed["output_data"] == {"agent_response": "hello"}


def test_stream_agent_failure_emits_workflow_failed():
    client = make_client_app(client_factory=lambda *a, **k: BoomClient())
    resp = client.post("/stream_agent", json={"data": {"user_message": "hi"}})
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert events[-1]["type"] == "workflow_failed"
    assert "llm boom" in events[-1]["value"]


def test_stream_agent_requires_auth(monkeypatch):
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "u")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "p")
    client = make_client_app(auth_dependency=None)  # default basic auth

    resp = client.post("/stream_agent", json={"data": {"user_message": "hi"}})
    assert resp.status_code == 401

    resp = client.post(
        "/stream_agent", json={"data": {"user_message": "hi"}}, auth=("u", "p")
    )
    assert resp.status_code == 200
    assert parse_sse(resp.text)[-1]["type"] == "workflow_completed"


def test_format_sse_event():
    frame = format_sse_event(WorkflowStreamEvent(type="partial", name="n", value="v"))
    assert (
        frame == 'event: partial\ndata: {"type":"partial","name":"n","value":"v"}\n\n'
    )


@pytest.mark.asyncio
async def test_stream_sse_events_pings_during_silence():
    async def slow_events():
        yield WorkflowStreamEvent(type="node_started", name="a")
        await asyncio.sleep(0.1)
        yield WorkflowStreamEvent(type="node_completed", name="a")

    frames = []
    async for frame in stream_sse_events(slow_events(), ping_interval=0.02):
        frames.append(frame)

    assert any(f == ": ping\n\n" for f in frames)
    data_frames = [f for f in frames if f.startswith("event: ")]
    assert len(data_frames) == 2


@pytest.mark.asyncio
async def test_stream_sse_events_ends_quietly_on_workflow_exception():
    async def failing_events():
        yield WorkflowStreamEvent(type="workflow_failed", name="wf", value="boom")
        raise WorkflowException("boom")

    frames = [f async for f in stream_sse_events(failing_events(), ping_interval=1)]
    assert len(frames) == 1
    assert "workflow_failed" in frames[0]


@pytest.mark.asyncio
async def test_stream_sse_events_logs_unexpected_error_and_ends():
    async def broken_events():
        yield WorkflowStreamEvent(type="node_started", name="a")
        raise ValueError("unexpected")

    frames = [f async for f in stream_sse_events(broken_events(), ping_interval=1)]
    assert len(frames) == 1


@pytest.mark.asyncio
async def test_stream_sse_events_early_close_aborts_source():
    """Closing the SSE generator (client disconnect) cancels the event pump,
    which closes the source generator."""
    closed = asyncio.Event()

    async def endless_events():
        try:
            while True:
                yield WorkflowStreamEvent(type="node_started", name="a")
                await asyncio.sleep(0.01)
        finally:
            closed.set()

    gen = stream_sse_events(endless_events(), ping_interval=1)
    first = await gen.__anext__()
    assert first.startswith("event: node_started")
    await gen.aclose()
    await asyncio.wait_for(closed.wait(), timeout=1)


# Auth


def test_validate_auth_allows_everything_when_unconfigured(monkeypatch):
    monkeypatch.delenv("KAVALAI_AGENT_BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", raising=False)
    assert validate_auth(None) is True


def test_validate_auth_accepts_matching_credentials(monkeypatch):
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "u")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "p")
    credentials = HTTPBasicCredentials(username="u", password="p")
    assert validate_auth(credentials) is True


def test_validate_auth_rejects_missing_credentials(monkeypatch):
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "u")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "p")
    with pytest.raises(HTTPException) as exc:
        validate_auth(None)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Authentication required"


def test_validate_auth_rejects_wrong_credentials(monkeypatch):
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "u")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "p")
    with pytest.raises(HTTPException) as exc:
        validate_auth(HTTPBasicCredentials(username="u", password="nope"))
    assert exc.value.detail == "Incorrect username/password"


# session_scope


class FakeSession:
    def __init__(self):
        self.executed = []
        self.closed = False

    async def execute(self, statement):
        self.executed.append(statement)

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.close()
        return False


@pytest.mark.asyncio
async def test_session_scope_opens_a_session_from_a_factory():
    session = FakeSession()

    class FakeFactory(async_sessionmaker):
        def __call__(self, **kwargs):
            return session

    factory = FakeFactory.__new__(FakeFactory)

    async with session_scope(factory) as scoped:
        assert scoped is session
    assert session.closed is True


@pytest.mark.asyncio
async def test_session_scope_yields_an_existing_session():
    session = FakeSession()
    async with session_scope(session) as scoped:
        assert scoped is session
    # A borrowed session is not closed by the scope.
    assert session.closed is False


# health / mask_db_uri


def test_health_reports_a_connected_database():
    engine = WorkflowEngine.from_yaml(YAML, client_factory=_factory)
    session = FakeSession()
    app = create_agent_app(
        engine=engine, session_provider=session, auth_dependency=lambda: None
    )

    resp = TestClient(app).get("/health")

    assert resp.json() == {"status": "ok", "database": "connected"}


def test_health_reports_a_broken_database():
    class BrokenSession(FakeSession):
        async def execute(self, statement):
            raise RuntimeError("db down")

    engine = WorkflowEngine.from_yaml(YAML, client_factory=_factory)
    app = create_agent_app(
        engine=engine, session_provider=BrokenSession(), auth_dependency=lambda: None
    )

    resp = TestClient(app, raise_server_exceptions=False).get("/health")

    assert resp.status_code == 503


def test_mask_db_uri_hides_the_password():
    masked = mask_db_uri("postgresql+asyncpg://user:secret@localhost:5432/db")
    assert masked == "postgresql+asyncpg://user:***@localhost:5432/db"


def test_mask_db_uri_passes_through_uris_without_credentials():
    assert mask_db_uri("sqlite+aiosqlite:///local.db") == "sqlite+aiosqlite:///local.db"


def test_mask_db_uri_masks_everything_it_cannot_parse():
    assert mask_db_uri("weird@uri") == "***"


def test_mask_db_uri_keeps_a_credential_free_authority():
    # An authority with a user but no password has nothing to mask.
    assert (
        mask_db_uri("postgresql+asyncpg://user@localhost:5432/db")
        == "postgresql+asyncpg://user@localhost:5432/db"
    )


@pytest.fixture
def env_configured_agent(tmp_path, monkeypatch):
    """Environment describing a runnable agent server (no database contact)."""
    workflow_path = tmp_path / "workflow.yaml"
    workflow_path.write_text(YAML, encoding="utf-8")

    monkeypatch.setenv("KAVALAI_AGENT_WORKFLOW_PATH", str(workflow_path))
    monkeypatch.setenv(
        "KAVALAI_DB_URI", "postgresql+asyncpg://user:secret@localhost:5432/db"
    )
    monkeypatch.setenv("KAVALAI_DB_SCHEMA", "agents")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "u")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "p")
    # A developer's .env may set fleet defaults; the tests decide their own.
    # ``environs`` falls back to the .env file it read at import, so that
    # copy has to go as well.
    monkeypatch.setattr(server_module.env, "_environ", {})
    for name in (
        "KAVALAI_DEFAULT_LLM_MODEL",
        "KAVALAI_EMBEDDING_NORMALIZER_YAML",
        *LLM_PARAMETER_VARIABLES,
    ):
        monkeypatch.delenv(name, raising=False)
    return workflow_path


def test_create_app_from_env_conf_builds_the_agent(env_configured_agent):
    app = create_app_from_env_conf()

    assert app.state.engine.graph.name == "srv"


def test_create_app_from_env_conf_passes_the_llm_defaults_to_the_engine(
    env_configured_agent, monkeypatch
):
    """The engine reads no environment variable; the server hands them over."""
    monkeypatch.setenv("KAVALAI_DEFAULT_LLM_MODEL", "openai/fleet-default")
    monkeypatch.setenv("KAVALAI_LLM_TEMPERATURE", "0.1")
    monkeypatch.setenv("KAVALAI_LLM_TIMEOUT_SECONDS", "12")

    app = create_app_from_env_conf()

    engine = app.state.engine
    assert engine.default_llm_model == "openai/fleet-default"
    assert engine.default_llm_parameters == {
        "temperature": 0.1,
        "timeout_seconds": 12.0,
    }


def test_create_app_from_env_conf_without_llm_defaults(env_configured_agent):
    app = create_app_from_env_conf()

    assert app.state.engine.default_llm_model is None
    assert app.state.engine.default_llm_parameters == {}


def test_create_app_from_env_conf_installs_the_normalizer(
    env_configured_agent, monkeypatch, tmp_path
):
    import kavalai.normalizer
    from kavalai.normalizer import Normalizer, get_default_normalizer

    path = tmp_path / "normalizer.yaml"
    Normalizer(l1=True, l2=False).save_to_yaml(str(path))
    monkeypatch.setenv("KAVALAI_EMBEDDING_NORMALIZER_YAML", str(path))
    monkeypatch.setattr(kavalai.normalizer, "_default_normalizer", None)

    create_app_from_env_conf()

    assert get_default_normalizer().l1 is True


def test_create_app_from_env_conf_arguments_override_the_environment(
    env_configured_agent, monkeypatch
):
    monkeypatch.delenv("KAVALAI_AGENT_BASIC_AUTH_USER", raising=False)
    monkeypatch.delenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", raising=False)

    app = create_app_from_env_conf(
        workflow_path=str(env_configured_agent),
        db_uri="postgresql+asyncpg://user:secret@localhost:5432/other",
        db_schema="public",
        pool_size=1,
        max_overflow=2,
        sql_echo=True,
    )

    assert app.state.engine.graph.name == "srv"


def test_run_agent_server_serves_the_configured_app(env_configured_agent, monkeypatch):
    served = {}

    def fake_run(app, host, port):
        served.update(app=app, host=host, port=port)

    monkeypatch.setattr(server_module.uvicorn, "run", fake_run)
    monkeypatch.setenv("KAVALAI_AGENT_HOST", "127.0.0.1")
    monkeypatch.setenv("KAVALAI_AGENT_PORT", "1234")

    run_agent_server()

    assert served["host"] == "127.0.0.1"
    assert served["port"] == 1234
    assert served["app"].state.engine.graph.name == "srv"


def test_get_workflow_redacts_mcp_server_secrets():
    """`env` is where an API key for a stdio MCP server ends up.

    The endpoint sits behind the same authentication as everything else, which
    means public when none is configured — so the values must not be in the
    payload at all. The keys stay: which variables a server needs is useful,
    what they are set to is not.
    """
    yaml_with_secret = YAML.replace(
        "nodes:",
        """mcp_servers:
  - name: github
    command: mcp-github
    env:
      GITHUB_TOKEN: ghp_supersecret
nodes:""",
        1,
    )
    engine = WorkflowEngine.from_yaml(yaml_with_secret, client_factory=_factory)
    client = TestClient(create_agent_app(engine=engine, auth_dependency=lambda: None))

    resp = client.get("/workflow")
    assert resp.status_code == 200
    assert "ghp_supersecret" not in resp.text

    (server,) = resp.json()["mcp_servers"]
    assert server["env"] == {"GITHUB_TOKEN": "***"}
    assert server["command"] == "mcp-github"


def test_load_provider_modules_imports_named_modules():
    from kavalai.server import load_provider_modules

    assert load_provider_modules("json, os") == ["json", "os"]


def test_load_provider_modules_ignores_blanks():
    from kavalai.server import load_provider_modules

    assert load_provider_modules("") == []
    assert load_provider_modules(" , ") == []


def test_load_provider_modules_fails_loudly_on_a_missing_module():
    from kavalai.server import load_provider_modules

    with pytest.raises(ImportError):
        load_provider_modules("kavalai_no_such_provider_module")


def test_load_provider_modules_verifies_registrations(monkeypatch):
    """A mistyped dotted path fails at start-up, not at the first request."""
    from kavalai.llm_clients import registry
    from kavalai.server import load_provider_modules

    registry.register_llm_provider("broken-at-boot", "no.such.module.Client")
    try:
        with pytest.raises(registry.RegistryError, match="broken-at-boot"):
            load_provider_modules("")
    finally:
        registry.llm_providers.unregister("broken-at-boot")


def test_create_app_from_env_conf_registers_the_default_rag_service(
    env_configured_agent, monkeypatch, tmp_path
):
    """KAVALAI_RAG_MODEL registers ``default`` over KAVALAI_RAG_URI — here a
    SQLite file, so no database is contacted — without a setup module."""
    from kavalai.llm_clients.registry import make_rag_service, rag_services
    from kavalai.rag import SqliteRagService

    monkeypatch.setenv("KAVALAI_RAG_MODEL", "fastembed/model")
    monkeypatch.setenv("KAVALAI_RAG_URI", f"sqlite:///{tmp_path}/site.rag.db")
    try:
        create_app_from_env_conf()
        service = make_rag_service("default")
        assert isinstance(service, SqliteRagService)
        assert service.model == "fastembed/model"
    finally:
        rag_services.unregister("default")


def test_create_app_from_env_conf_registers_nothing_without_a_rag_model(
    env_configured_agent, monkeypatch
):
    from kavalai.llm_clients.registry import rag_services

    monkeypatch.delenv("KAVALAI_RAG_MODEL", raising=False)
    create_app_from_env_conf()
    assert "default" not in rag_services.names()


def test_create_app_from_env_conf_requires_the_rag_uri_with_the_model(
    env_configured_agent, monkeypatch
):
    """The index is never assumed to live in the agent database: a model
    without KAVALAI_RAG_URI is a configuration error, not a fallback."""
    from environs import EnvError

    monkeypatch.setenv("KAVALAI_RAG_MODEL", "fastembed/model")
    monkeypatch.delenv("KAVALAI_RAG_URI", raising=False)
    with pytest.raises(EnvError):
        create_app_from_env_conf()


def test_public_events_withholds_what_only_the_operator_should_see():
    from kavalai.server import PUBLIC_FAILURE_MESSAGE, public_events

    assert public_events(WorkflowStreamEvent(type="node_started", name="n")) is None
    assert public_events(WorkflowStreamEvent(type="node_completed", name="n")) is None

    failed = public_events(
        WorkflowStreamEvent(
            type="workflow_failed", name="wf", run_id="r-1", value="provider: bad key"
        )
    )
    assert failed.value == f"{PUBLIC_FAILURE_MESSAGE} Reference: r-1."
    anonymous = public_events(
        WorkflowStreamEvent(type="workflow_failed", name="wf", value="boom")
    )
    assert anonymous.value == PUBLIC_FAILURE_MESSAGE

    restart = public_events(
        WorkflowStreamEvent(type="restart", name="reply", value="attempt 1: 429")
    )
    assert restart.value is None

    completed = public_events(
        WorkflowStreamEvent(
            type="workflow_completed",
            name="wf",
            output_data={"agent_response": "hi"},
            token_usage={"total_tokens": 9},
        )
    )
    assert completed.token_usage is None
    assert completed.output_data == {"agent_response": "hi"}

    partial = WorkflowStreamEvent(type="partial", name="reply", value="hel")
    assert public_events(partial) is partial


def make_public_client(client_factory=_factory):
    from kavalai.server import public_events

    engine = WorkflowEngine.from_yaml(YAML, client_factory=client_factory)
    app = create_agent_app(
        engine=engine, auth_dependency=lambda: None, event_filter=public_events
    )
    return TestClient(app)


def test_stream_agent_applies_the_event_filter():
    client = make_public_client()

    response = client.post("/stream_agent", json={"data": {"user_message": "hi"}})

    events = parse_sse(response.text)
    types = [event["type"] for event in events]
    assert "node_started" not in types and "node_completed" not in types
    assert (types[0], types[-1]) == ("workflow_started", "workflow_completed")
    assert "token_usage" not in events[-1]
    assert events[-1]["output_data"] == {"agent_response": "hello"}


def test_a_failed_public_stream_carries_no_error_text():
    from kavalai.server import PUBLIC_FAILURE_MESSAGE

    client = make_public_client(client_factory=lambda *a, **k: BoomClient())

    response = client.post("/stream_agent", json={"data": {"user_message": "hi"}})

    events = parse_sse(response.text)
    assert events[-1]["type"] == "workflow_failed"
    assert events[-1]["value"] == PUBLIC_FAILURE_MESSAGE
    assert "boom" not in response.text


def test_sse_response_adds_headers_to_the_sse_defaults():
    from fastapi import FastAPI

    from kavalai.server import SSE_HEADERS, sse_response

    engine = WorkflowEngine.from_yaml(YAML, client_factory=_factory)
    app = FastAPI()

    @app.post("/chat")
    async def chat():
        return sse_response(
            engine.run_stream({"user_message": "hi"}),
            headers={"X-Conversation": "c-1"},
        )

    response = TestClient(app).post("/chat")

    assert response.headers["x-conversation"] == "c-1"
    for name, value in SSE_HEADERS.items():
        assert response.headers[name] == value
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text)[-1]["type"] == "workflow_completed"


def test_agent_request_types_a_hosts_own_route():
    from pydantic import BaseModel

    from kavalai.server import AgentRequest

    class Question(BaseModel):
        user_message: str

    request = AgentRequest[Question].model_validate(
        {"external_id": "c-1", "data": {"user_message": "hi"}}
    )

    assert request.data.user_message == "hi"
    assert (request.session_id, request.external_id) == (None, "c-1")


def test_the_request_schema_keeps_its_name():
    """Clients discover the input type from the OpenAPI schema by this name."""
    spec = make_client_app().get("/openapi.json").json()

    assert "InputType" in spec["components"]["schemas"]


def _capture_create_agent_app(monkeypatch) -> dict:
    captured = {}
    real = server_module.create_agent_app

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(server_module, "create_agent_app", spy)
    return captured


def test_create_app_from_env_conf_applies_public_events_and_the_run_timeout(
    env_configured_agent, monkeypatch
):
    from kavalai.server import public_events

    captured = _capture_create_agent_app(monkeypatch)
    monkeypatch.setenv("KAVALAI_AGENT_PUBLIC_EVENTS", "true")
    monkeypatch.setenv("KAVALAI_AGENT_RUN_TIMEOUT_SECONDS", "45")

    app = create_app_from_env_conf()

    assert captured["event_filter"] is public_events
    assert app.state.engine.run_timeout == 45.0


def test_create_app_from_env_conf_streams_everything_without_a_limit_by_default(
    env_configured_agent, monkeypatch
):
    captured = _capture_create_agent_app(monkeypatch)
    monkeypatch.delenv("KAVALAI_AGENT_PUBLIC_EVENTS", raising=False)
    monkeypatch.delenv("KAVALAI_AGENT_RUN_TIMEOUT_SECONDS", raising=False)

    app = create_app_from_env_conf()

    assert captured["event_filter"] is None
    assert app.state.engine.run_timeout is None


def test_create_app_from_env_conf_exports_to_opentelemetry_when_asked(
    env_configured_agent, monkeypatch
):
    import kavalai.otel as otel

    configured = []
    monkeypatch.setattr(
        otel, "configure_sdk", lambda **kwargs: configured.append(kwargs)
    )
    monkeypatch.setenv("KAVALAI_AGENT_OTEL", "true")
    monkeypatch.setenv("KAVALAI_AGENT_OTEL_CAPTURE_CONTENT", "true")

    app = create_app_from_env_conf()

    engine = app.state.engine
    assert isinstance(engine.telemetry, otel.OtelTelemetry)
    assert engine.telemetry.capture_content is True
    assert engine.kernel.telemetry is engine.telemetry
    assert configured == [{"service_name": engine.graph.name}]


def test_create_app_from_env_conf_exports_nothing_by_default(
    env_configured_agent, monkeypatch
):
    import kavalai.otel as otel
    from kavalai.telemetry import Telemetry

    configured = []
    monkeypatch.setattr(
        otel, "configure_sdk", lambda **kwargs: configured.append(kwargs)
    )
    monkeypatch.delenv("KAVALAI_AGENT_OTEL", raising=False)

    app = create_app_from_env_conf()

    assert type(app.state.engine.telemetry) is Telemetry
    assert configured == []


def test_opentelemetry_content_capture_is_off_unless_asked(
    env_configured_agent, monkeypatch
):
    import kavalai.otel as otel

    monkeypatch.setattr(otel, "configure_sdk", lambda **kwargs: None)
    monkeypatch.setenv("KAVALAI_AGENT_OTEL", "true")
    monkeypatch.delenv("KAVALAI_AGENT_OTEL_CAPTURE_CONTENT", raising=False)

    app = create_app_from_env_conf()

    assert app.state.engine.telemetry.capture_content is False


# POST /feedback

PNG_URL = (
    "data:image/png;base64,"
    + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8).decode()
)


@pytest.fixture
def feedback_app(tmp_path):
    """Serve the workflow over a SQLite agent database; yield a client factory.

    The app records through the async engine; ``reader`` reads the same file
    through the synchronous one, outside the app's event loop.
    """
    path = str(tmp_path / "agents.db")
    reader = AgentService(
        DatabaseManager().get_sqlite_compat_sessionmaker(db_path=path)
    )
    opened = []

    def build(feedback=None, auth_dependency=lambda: None):
        service = AgentService(DatabaseManager().get_sqlite_sessionmaker(db_path=path))
        engine = WorkflowEngine.from_yaml(
            YAML, client_factory=_factory, agent_service=service
        )
        app = create_agent_app(
            engine=engine, auth_dependency=auth_dependency, feedback=feedback
        )
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client, reader

    yield build
    for client in opened:
        client.__exit__(None, None, None)


def test_run_agent_returns_the_run_id_to_rate(feedback_app):
    client, _ = feedback_app()

    body = client.post("/run_agent", json={"data": {"user_message": "hi"}}).json()

    assert body["run_id"] and body["session_id"]


def test_feedback_is_recorded_on_the_run(feedback_app):
    client, service = feedback_app()
    run_id = client.post("/run_agent", json={"data": {"user_message": "hi"}}).json()[
        "run_id"
    ]

    resp = client.post(
        "/feedback", json={"run_id": run_id, "vote": "down", "comment": "No"}
    )

    assert resp.status_code == 200
    page = asyncio.run(service.list_feedback())
    assert [(str(r.run_id), r.vote, r.comment) for r in page.items] == [
        (run_id, "down", "No")
    ]
    assert page.items[0].id == UUID(resp.json()["feedback_id"])


def test_feedback_on_an_unknown_run_is_not_found(feedback_app):
    client, _ = feedback_app()

    resp = client.post("/feedback", json={"run_id": str(uuid4()), "vote": "up"})

    assert resp.status_code == 404
    assert resp.json()["detail"] == "no such run"


def test_an_invalid_report_is_refused(feedback_app):
    client, _ = feedback_app()

    assert client.post("/feedback", json={"vote": "up"}).status_code == 422
    resp = client.post("/feedback", json={"run_id": str(uuid4()), "rating": 9})
    assert resp.status_code == 422


def test_attachments_are_refused_by_default(feedback_app):
    client, _ = feedback_app()
    run_id = client.post("/run_agent", json={"data": {"user_message": "hi"}}).json()[
        "run_id"
    ]

    resp = client.post(
        "/feedback",
        json={"run_id": run_id, "attachments": [{"data_url": PNG_URL}]},
    )

    assert resp.status_code == 422
    assert resp.json()["detail"] == "attachments are not accepted here"


def test_attachments_are_accepted_when_enabled(feedback_app):
    client, service = feedback_app(FeedbackSettings(attachments=True))
    run_id = client.post("/run_agent", json={"data": {"user_message": "hi"}}).json()[
        "run_id"
    ]

    resp = client.post(
        "/feedback",
        json={"run_id": run_id, "attachments": [{"data_url": PNG_URL}]},
    )

    assert resp.status_code == 200
    (record,) = asyncio.run(service.list_feedback()).items
    assert [a.media_type for a in record.attachments] == ["image/png"]


def test_feedback_can_be_switched_off(feedback_app):
    client, _ = feedback_app(FeedbackSettings(enabled=False))

    resp = client.post("/feedback", json={"run_id": str(uuid4()), "vote": "up"})

    assert resp.status_code == 404
    assert "/feedback" not in client.get("/openapi.json").json()["paths"]


def test_feedback_needs_an_agent_database():
    client = make_client_app()

    assert "/feedback" not in client.get("/openapi.json").json()["paths"]


def test_feedback_is_behind_the_same_auth(feedback_app, monkeypatch):
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_USER", "user")
    monkeypatch.setenv("KAVALAI_AGENT_BASIC_AUTH_PASSWORD", "pass")
    client, _ = feedback_app(auth_dependency=None)

    resp = client.post("/feedback", json={"run_id": str(uuid4()), "vote": "up"})

    assert resp.status_code == 401


def test_create_app_from_env_conf_accepts_attachments_when_asked(
    env_configured_agent, monkeypatch
):
    captured = _capture_create_agent_app(monkeypatch)
    monkeypatch.setenv("KAVALAI_AGENT_FEEDBACK_ATTACHMENTS", "true")

    create_app_from_env_conf()

    assert captured["feedback"].attachments is True


def test_create_app_from_env_conf_refuses_attachments_by_default(
    env_configured_agent, monkeypatch
):
    captured = _capture_create_agent_app(monkeypatch)
    monkeypatch.delenv("KAVALAI_AGENT_FEEDBACK_ATTACHMENTS", raising=False)

    create_app_from_env_conf()

    assert captured["feedback"].attachments is False


# The answer cache over HTTP


def make_cache_client(cache_controls):
    from kavalai.answer_cache import MemoryAnswerCache

    engine = WorkflowEngine.from_yaml(
        YAML, client_factory=_factory, answer_cache=MemoryAnswerCache(), cache_ttl=60
    )
    app = create_agent_app(
        engine=engine, auth_dependency=lambda: None, cache_controls=cache_controls
    )
    return TestClient(app)


def ask_over_http(client, route="/run_agent", **fields):
    body = {"data": {"user_message": "hi"}, "external_id": "user-1", **fields}
    return client.post(route, json=body)


def test_a_request_may_use_the_cache_where_the_host_allows_it():
    client = make_cache_client(cache_controls=True)

    stored = ask_over_http(client, store_cache=True).json()
    served = ask_over_http(client, use_cache=True).json()

    assert (stored["cached"], served["cached"]) == (False, True)
    assert served["data"] == stored["data"]


def test_a_streamed_answer_says_it_came_from_the_cache():
    client = make_cache_client(cache_controls=True)
    ask_over_http(client, store_cache=True, cache_global=True)

    response = ask_over_http(
        client, "/stream_agent", use_cache=True, cache_global=True, external_id="other"
    )

    events = parse_sse(response.text)
    assert [event["type"] for event in events] == [
        "workflow_started",
        "workflow_completed",
    ]
    assert events[-1]["cached"] is True


@pytest.mark.parametrize("route", ["/run_agent", "/stream_agent"])
def test_cache_fields_are_refused_unless_the_host_allows_them(route):
    client = make_cache_client(cache_controls=False)

    refused = ask_over_http(client, route, store_cache=True, cache_ttl=5)

    assert refused.status_code == 403
    assert "cache_ttl, store_cache" in refused.json()["detail"]
    assert ask_over_http(client, route).status_code == 200


def test_a_request_cannot_name_a_scope_and_ask_for_the_global_one():
    client = make_cache_client(cache_controls=True)

    response = ask_over_http(client, use_cache=True, cache_scope="u", cache_global=True)

    assert response.status_code == 422


def test_public_events_keep_the_cached_flag():
    event = WorkflowStreamEvent(
        type="workflow_completed", name="srv", cached=True, token_usage={"a": 1}
    )

    public = server_module.public_events(event)

    assert public.cached is True
    assert public.token_usage is None


def test_create_app_from_env_conf_configures_the_answer_cache(
    env_configured_agent, monkeypatch
):
    from kavalai.answer_cache import MemoryAnswerCache

    monkeypatch.setenv("KAVALAI_AGENT_ANSWER_CACHE", "memory")
    monkeypatch.setenv("KAVALAI_AGENT_CACHE_TTL_SECONDS", "3600")
    monkeypatch.setenv("KAVALAI_AGENT_CACHE_CONTROLS", "true")

    app = create_app_from_env_conf()

    engine = app.state.engine
    assert isinstance(engine.answer_cache, MemoryAnswerCache)
    assert engine.cache_ttl == 3600.0
    with TestClient(app) as client:
        response = client.post(
            "/run_agent",
            json={"data": {"user_message": "hi"}, "use_cache": True},
            auth=("u", "p"),
        )
    # Past the host's gate, and refused by the engine: it names no scope.
    assert response.status_code == 422
    assert "needs a scope" in response.json()["detail"]


def test_create_app_from_env_conf_keeps_answers_in_the_database_by_default(
    env_configured_agent,
):
    app = create_app_from_env_conf()

    assert app.state.engine.answer_cache is None
    assert app.state.engine.cache_ttl is None
