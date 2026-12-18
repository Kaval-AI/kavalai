---
name: kavalai-serving
description: Serve, deploy, persist and monitor a Kaval.AI workflow — the agent server and its endpoints, SSE streaming, `AgentClient`, mounting in an existing FastAPI app, environment variables, Alembic migrations, sessions and run statistics. Use when deploying a workflow, calling an agent over HTTP, consuming the event stream, or when runs are missing from the backoffice.
---

# Serving and deploying a Kaval.AI workflow

The agent server turns any `WorkflowEngine` into a FastAPI service whose request
and response schemas **are** the workflow's own `input` and `output` data types
— the API is generated from the graph, not maintained beside it.

Every environment variable: `references/config.md`.

## Start one

```bash
export KAVALAI_AGENT_WORKFLOW_PATH=support_agent.yaml
export KAVALAI_AGENT_SETUP_MODULE=myapp/agent_setup.py   # registers python:// tools, RAG services
export KAVALAI_DB_URI=postgresql://user:pass@localhost:5432/kavalai
export KAVALAI_DB_SCHEMA=agents
# One RAG index needs no setup module: these two register the `default` service.
export KAVALAI_RAG_URI=sqlite:///site.rag.db
export KAVALAI_RAG_MODEL=fastembed/BAAI/bge-small-en-v1.5
export OPENAI_API_KEY=sk-...

python -m kavalai.server
```

**Migrate the database first** (see below) — the server does not create tables.

| Endpoint | What it does |
|---|---|
| `POST /run_agent` | Runs the workflow, returns the final output in one response |
| `POST /stream_agent` | Runs it and streams progress as Server-Sent Events |
| `GET /workflow` | The workflow graph (the backoffice renders it from this) |
| `GET /liveness` | Is the process up? |
| `GET /health` | Is the process up **and** the database reachable? |

Use `/liveness` for a liveness probe and `/health` for readiness. Pointing both
at `/health` makes a database blip restart healthy pods.

## The request envelope

```bash
curl -s -X POST localhost:10000/run_agent \
    -H 'Content-Type: application/json' \
    -d '{"data": {"user_message": "The bell is stuck."},
         "external_id": "villager-42"}'
```

The workflow input goes in `data`. Beside it: `session_id` continues an
existing conversation, `external_id` keys a session by an identifier from your
own system (a user, ticket or thread id). The response mirrors the request —
your `output` type under `data`, plus the `session_id` the run belongs to. Send
that id back, or reuse the same `external_id`, and the next call continues the
conversation, with history replayed into every `llm` and `agent` node that
has `use_history` on (the default).

Because the schemas come from the graph, `/docs` describes your actual types and
a malformed request is rejected before the model is ever called.

## Streaming — three properties of the endpoint

```bash
curl -N -X POST localhost:10000/stream_agent -H 'Content-Type: application/json' \
     -d '{"data": {"user_message": "…"}}'
```

1. **A failed run still returns 200.** A response cannot change its status code
   after the headers are sent, so a failure ends the stream with a
   `workflow_failed` event. **Clients must treat the event, not the status
   code, as the failure signal.**
2. **Disconnecting aborts the run.** Closing the stream cancels the engine
   generator, and the abort is recorded on the run row.
3. **Browsers cannot use `EventSource`** — it supports neither a request body
   nor auth headers, and this is a `POST`. Use `fetch()` with a streaming
   reader.

A `: ping` comment frame is sent during silent stretches (a long tool call) so
proxies do not drop the connection.

Lifecycle events (`workflow_started`, `node_started`, `node_completed`,
`workflow_completed` / `workflow_failed`) always arrive. Token-by-token content
only comes from nodes that opted in with `stream_output` — see
`kavalai-workflows`.

**The stream carries the operator's view by default:** a failed run's error
text (which can quote a provider's message), token usage and every node's name.
For a server that people other than the operator reach, serve it through
`kavalai.server.public_events` — `create_agent_router(engine, ...,
event_filter=public_events)`, or `KAVALAI_AGENT_PUBLIC_EVENTS=true` under
`python -m kavalai.server`. It drops node events, token usage and restart
reasons, and replaces a failure's text with a fixed message quoting the run
id. Which nodes stream content is still the workflow's `stream_output`.
`KAVALAI_AGENT_RUN_TIMEOUT_SECONDS` bounds a run's duration.

**OpenTelemetry export is off unless asked, and exports no content when on.**
`KAVALAI_AGENT_OTEL=true` (or `WorkflowEngine(..., telemetry=OtelTelemetry())`,
from `kavalai.otel`, extra `kavalai[otel]`) sends one trace per run plus token
and latency histograms over OTLP/HTTP; the destination is the OpenTelemetry
SDK's own `OTEL_EXPORTER_OTLP_*` variables. Spans carry names, timings, token
counts and error types — no prompt or answer — unless
`KAVALAI_AGENT_OTEL_CAPTURE_CONTENT=true` / `capture_content=True`. That is
the opposite default from the task logger. A host with OpenTelemetry already
configured passes `telemetry=OtelTelemetry()` and sets neither variable.

**Feedback goes to the agent server, never to the backoffice.** The backoffice
reads a project's database read-only, so `POST /feedback` on the agent server
is where a chat UI reports a thumb, a 1–5 rating or a comment. It is mounted
whenever the engine has an `AgentService`, behind the same auth as
`/stream_agent`:

```json
{"run_id": "…", "client_key": "answer-1", "vote": "up", "rating": 4,
 "comment": "markdown", "correction": "what it should have said",
 "tags": ["wrong-price"], "source": "qa-tool", "author": "opaque-user-id"}
```

`run_id` comes from the `workflow_started` event (or the `run_id` of a
`/run_agent` response); `session_id` instead rates the whole conversation. A
report repeated under the same `client_key` **updates** the earlier one — send
the vote, then later the comment, under one key. An unknown run, or another
agent's, answers 404. Attachments (`"attachments": [{"data_url":
"data:image/png;base64,…"}]`) are refused unless
`create_agent_router(..., feedback=FeedbackSettings(attachments=True))` or
`KAVALAI_AGENT_FEEDBACK_ATTACHMENTS=true`. The chat widget's
`agentConnector(...).sendFeedback` speaks this already — pass it as the
widget's `onFeedback`.

## The answer cache — reuse a whole run's output

Off unless a run asks. They are **arguments of a run, never YAML keys**:

```python
state = await engine.run(
    {"user_message": "Why is the sea salty?"},
    external_id="visitor-7",
    use_cache=True,      # be served a stored answer, if there is one
    store_cache=True,    # store this run's output, if it executed
    cache_ttl=3600,      # seconds; or WorkflowEngine(cache_ttl=…)
)
state.cached             # True when no node ran
```

- `store_cache` alone always executes and replaces the entry (a script that
  precomputes answers); `use_cache` alone never stores (requests served from
  them). Both together cache an answer when it is first asked for.
- **A scope is required.** It is the run's `external_id`, or `cache_scope=`.
  Answers shared by every caller need `cache_scope=GLOBAL_SCOPE` (from
  `kavalai`) — never a fallback, and a run with neither is refused.
- **No default lifetime**: storing without a `cache_ttl` on the run or the
  engine is refused.
- The key is agent + workflow fingerprint + scope + input. `cache_key=` (any
  JSON value) replaces the input, for a normalised question or a data version.
- **A hit executes no node**: no tool or function side effect, and the
  conversation history is not part of the key. Use it for requests that stand
  on their own.
- A hit is a recorded run of its own (`runs.cached`, one `cache` task) and
  **is not streamed**: `workflow_started`, then `workflow_completed` with
  `cached: true` and the whole `output_data`.
- Answers are kept in the agent database by default (table `cached_answers`),
  or `WorkflowEngine(answer_cache=MemoryAnswerCache())`, or your own
  `BaseAnswerCache` subclass (`get` / `set` / `delete`; check it with
  `kavalai.testing.check_answer_cache`).
- Over HTTP the same names are request fields beside `data` (`cache_global:
  true` for the global scope), honoured only with
  `create_agent_router(..., cache_controls=True)` /
  `KAVALAI_AGENT_CACHE_CONTROLS=true` — otherwise **403**. `/run_agent`
  answers with `cached`.

## Calling it from Python

```python
from kavalai.client import AgentClient

client = AgentClient("http://localhost:10000")     # username=, password= for basic auth
await client.discover_schemas()                     # rebuilds the models from the OpenAPI spec
print(list(client.input_schema.model_fields))       # ['user_message']

reply = await client.run_agent(
    client.input_schema(user_message="Is the pub open on Sundays?"),
    external_id="villager-7",
)
print(reply.agent_response)

async for chunk in client.stream_agent(client.input_schema(user_message="…")):
    print(chunk)                                    # one event payload per chunk, as JSON
```

Two things are easy to miss: `run_agent` / `stream_agent` take an **instance of
the input model**, not a dict — build it from `client.input_schema`. And the
client stores the `session_id` from each response and sends it with the next
call, so **one `AgentClient` is one continuous conversation**. Use a fresh
client, or an `external_id` per user, when you need separate ones.

## Mounting in your own app

`create_agent_router` returns a plain `APIRouter`, so workflows can live inside
an existing service, several side by side, with your own auth:

```python
from fastapi import FastAPI
from kavalai import WorkflowEngine
from kavalai.agent_service import AgentService
from kavalai.db import db_manager
from kavalai.server import create_agent_router

app = FastAPI()
session_maker = db_manager.get_sessionmaker(uri="postgresql://…/kavalai", schema="agents")
service = AgentService(session_maker)

support = WorkflowEngine.from_yaml_path("support_agent.yaml", agent_service=service)
app.include_router(create_agent_router(support, session_maker), prefix="/agents/support")

triage = WorkflowEngine.from_yaml_path("triage.yaml", agent_service=service)
app.include_router(
    create_agent_router(triage, session_maker, auth_dependency=lambda: None),
    prefix="/agents/triage",
)
```

Build engines **once** at startup and `await engine.connect()` / `aclose()` in
the lifespan hook — one engine serves many concurrent runs. `create_agent_app`
does the same for a standalone app; `create_app_from_env_conf` is what
`python -m kavalai.server` calls.

A route of your own — with admission checks the router cannot know — returns
`sse_response(engine.run_stream(...), event_filter=..., headers=...)` and types
its body as `AgentRequest[MyInput]`, both from `kavalai.server`, so the frames,
keepalive and headers stay the SDK's. There is no per-request engine resolver:
the router's typed schema comes from one engine's graph, and `AgentClient` /
`kavalai-eval` discover it from OpenAPI.

## Authentication

Basic auth is enabled by setting **both** `KAVALAI_AGENT_BASIC_AUTH_USER` and
`KAVALAI_AGENT_BASIC_AUTH_PASSWORD`. With neither set the endpoints are open —
fine behind an internal gateway, not fine on the public internet. For OAuth, an
API-key header or per-tenant rules, build the router yourself and pass your own
dependency.

## Configuration is read at entry points only

**Library code never reads environment variables** — only `main()`s (the
server, `kavalai.migrate_db`, the backoffice) and the client constructors'
key fallback do. Anything you build passes values explicitly, which is what
keeps it testable. Do not add `os.getenv` inside library-shaped code; take a
parameter.

In development keep them in `.env` and `dotenv.load_dotenv()`. A `.env` holds
credentials: keep it out of source control, and prefer your platform's secret
store in production. The workflow YAML has `url_env` / `command_env` /
`username_env` / `password_env` for exactly this reason.

## Migrations

Alembic, in two independent sets. **Run them on every deploy, before the
service that uses them** — both are idempotent.

```bash
python -m kavalai.migrate_db agents       # runtime tables: KAVALAI_DB_URI, KAVALAI_DB_SCHEMA
python -m kavalai.migrate_db backoffice   # backoffice tables: KAVALAI_BO_DB_URI, KAVALAI_BO_DB_SCHEMA
```

The two schemas are independent and may share a Postgres instance (`agents` and
`backoffice` by convention) or live apart.

They run over the runtime's own async driver — `postgresql://` on asyncpg,
`sqlite://` on aiosqlite — so `kavalai[runtime]` is all a migration step needs.
**psycopg2 is not a dependency**; do not add it for migrations. A URI that
names a sync driver (`postgresql+psycopg2://`) is still run on that driver if
it is installed.

To apply the sets inside an application's own migration step, pass the open
connection instead of a URI. The set joins that connection's transaction and
the caller commits it:

```python
from kavalai.migrate_db import migrate, migrate_async

with engine.begin() as connection:                 # sync Connection
    migrate("agents", connection=connection, schema="agents")

async with async_engine.begin() as connection:     # inside an event loop
    await migrate_async("agents", connection=connection, schema="agents")
```

`migrate()` refuses to run inside a running event loop; await `migrate_async`
there (it also takes `uri=`).

If you extend the schema yourself, three rules matter:

- The ORM models are the single source of truth; autogenerate revisions from
  them against an empty scratch database.
- **Models are schema-less.** The schema is applied per engine via
  `schema_translate_map` (`db_manager.get_sessionmaker(..., schema=...)`).
- **Raw SQL and reflection bypass `schema_translate_map`.** Qualify the schema
  explicitly, and pass it to `op.batch_alter_table` — which reflects before
  altering, so without it the ALTER looks in `public`.

## What a run records, and why it might not

Two pieces, handed to the engine:

```python
engine = WorkflowEngine.from_yaml_path(path, agent_service=service, task_logger=logger)
```

- **`AgentService`** — agents, sessions, runs, chat history. In-memory SQLite
  locally (`AgentService(db_manager.get_sqlite_sessionmaker())`), Postgres in
  production; the same tables either way.
- **`TaskLogger`** — per-node task rows and model-call stats. `SqliteTaskLogger`
  locally, `PostgresTaskLogger` in production (drain it in the lifespan hook).
  This is what fills the backoffice task debugger, so a run can be stepped
  through node by node.

**Nothing is recorded without them.** "The backoffice is empty" almost always
means the server was built without an `AgentService`, or the task logger was
never wired, or the project points at a different database or schema.

A run's own `WorkflowState` carries `trace` (the exact path through the graph),
`token_usage`, and `run_id` / `session_id` / `invocation_id`. The 8-character
`invocation_id` prefixes every log line of the run, so one run's logs isolate
with a single search.

Attempts that never produced a response are recorded too, with the provider's
status code and error text in place of token counts — a rate-limit storm leaves
a trace instead of a suspiciously healthy table.

**`model_call_stats` records tokens only and has no cost column, deliberately.**
Providers return tokens, not money, and cached input is priced differently
enough that a derived total would be wrong rather than merely stale. Do not add
one; compute cost outside, from the token columns
(`cached_prompt_tokens`, `cache_write_prompt_tokens` and `reasoning_tokens`
are there; the first two are parts of `prompt_tokens`, which is the whole
input on every provider).

**Every model call row carries `agent_id`, `session_id` and `run_id`** —
indexed, without foreign keys — so cost per run or per conversation is a
`GROUP BY` over `model_call_stats`, or
`service.get_model_call_stats(run_id=…)` / `session_id=…`. The ids come from
the run's `TokenAccumulator`. A client or RAG service used *outside* a run
records nothing unless it is given
`StatsBridge(task_logger, agent_id, session_id=…, run_id=…)` as its stats
receiver.

**Recording less is an explicit option, never a silent default.** Every task
logger takes `record_nodes=False` (no `tasks` rows; model calls still recorded)
and `record_payloads=False` (no node `inputs`/`output`/`prompt`, no call
`request_data`/`response_data`; names, timings, errors and tokens stay).
`max_payload_bytes` (256 KiB) caps node *and* model-call payloads.
`WorkflowEngine(..., record_context=False)` keeps only the input and the output
in `runs.context`. A call's `request_data` is the whole prompt — history and
retrieved passages — a second copy of the transcript.

```python
tasklog = PostgresTaskLogger(service, record_payloads=False)
engine = WorkflowEngine.from_yaml_path(
    path, agent_service=service, task_logger=tasklog, record_context=False
)
```

**A custom logger implements `write_node` and `write_model_call`** (they were
`_log_node_impl` / `_log_model_call_impl`; the old names are gone). To keep the
database rows as well, compose — `TeeTaskLogger(PostgresTaskLogger(service),
meter)` — rather than subclass `PostgresTaskLogger`.

**Retention is `purge_sessions`.** `sessions.updated_at` is the time of the
last run, and

```python
async for ids in service.purge_sessions(cutoff, agent_ids=None, batch_size=1000):
    ...  # delete your own rows keyed by these session ids
```

deletes sessions idle since before `cutoff`, one transaction per batch. Runs,
tasks and chat messages go by cascade; model calls stay with their token counts
and their payloads set to NULL. `agent_ids=[]` purges nothing.
`service.list_sessions(agent_ids, …)` is the matching reader (most recently
active first, with counts and first/last message).

## Docker

```bash
docker compose up postgres_db backoffice-migrations backoffice   # UI on :8000
```

`docker-compose.yml` defines `postgres_db` (pgvector), `backoffice-migrations`,
`backoffice`, and the optional `ollama` (11434), `crawl4ai` (11235) and
`torproxy` services. The agent server is not in it: build
`dockerfiles/agent.Dockerfile` and run the image with the entrypoint mode
`agent-migrations` (needs `KAVALAI_DB_URI`, `KAVALAI_DB_SCHEMA`) and then
`agent-server` (additionally `KAVALAI_AGENT_WORKFLOW_PATH`). The agent image
installs `kavalai[runtime]` only; a workflow that embeds locally or uses the
bundled web tools needs `--build-arg EXTRAS=runtime,fastembed` (or
`webtools`). The backoffice image (`dockerfiles/backoffice.Dockerfile`)
installs `runtime,backoffice`, takes `backoffice-migrations` and
`backoffice-server` the same way, and needs `KAVALAI_BO_DB_URI` and
`KAVALAI_BO_DB_SCHEMA`.

The backoffice reaches an agent database through a **project** — a project row
carries the host, port, database and schema — so one UI can watch local,
staging and production separately.
