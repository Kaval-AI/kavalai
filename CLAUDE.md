# Kaval.AI — Claude Code Guide

`AGENTS.md` at the repository root carries the same conventions in the
tool-agnostic form other coding agents read. Keep the two in step.

Before making a structural change, read `docs/tutorials/architecture.rst` — it
states the design commitments, the invariants that follow, and where each kind
of change belongs.

## Project Overview

Kaval.AI is a YAML-based AI agent framework with two main components:
- **kavalai**: Core SDK/runtime running on client infrastructure (agent logic, workflows, own DB); the runtime modules (`agent.py`, `db.py`, `server.py`, …) live directly in the top-level package.
- **kavalai.backoffice**: Management UI for configuring and monitoring agents.

Uses `loguru` for all logging and prefers f-strings for formatting.

## Working Copy & Git Workflow

- **Never use git worktrees.** Do not run `git worktree add`, do not use `EnterWorktree`,
  and do not launch agents or workflows with `isolation: "worktree"`. Worktree branches are
  invisible in the normal PyCharm window, which makes diffs impossible to review.
- Make all edits directly in the checked-out branch of `/home/timo/projects/kaval.ai`.
- Leave changes **uncommitted** so they can be reviewed in PyCharm's Local Changes view;
  never commit, branch, or push without asking first.
- This rule holds for background jobs too. `.claude/settings.json` sets
  `"worktree": {"bgIsolation": "none"}`, which switches off the harness guard that would
  otherwise force background sessions into a worktree — do not remove it.
- If a tool still insists on worktree isolation, do not leave the work there: copy the
  changed files back into `/home/timo/projects/kaval.ai` (or export and apply the diff),
  then remove the worktree. The working copy must end up holding the changes.

## Running code and tests.

Use the `uv` and `.venv` virtual environments to run code and tests — the
project `.venv` is the same interpreter PyCharm/Junie use by default
(`.venv/bin/python -m pytest ...`).

PyCharm/Junie run configurations also load the project `.env` file (via the
EnvFile/built-in dotenv support), which supplies secrets and config such as
`OPENAI_API_KEY`, `GEMINI_API_KEY`, and the `KAVALAI_*` DB
settings. `conftest.py` does **not** auto-load `.env`, so when running from the
shell you must load it yourself to match the PyCharm environment — otherwise
integration tests gated on these keys silently skip:

```bash
# Run tests with .env loaded, using the project venv (mirrors PyCharm/Junie)
.venv/bin/dotenv run -- .venv/bin/python -m pytest

# Equivalently, with uv:
uv run --env-file .env pytest
```

Avoid `set -a && source .env && set +a` — changing shell option state defeats
Claude Code's static command analysis and forces a manual permission prompt.

`.env.example` is the committed template and must list every variable the code
reads, and nothing else — `tests/test_config_drift.py` checks both directions,
so adding a `getenv` without documenting it fails the suite.

## Packaging & Extras

`pyproject.toml` keeps the base install small and pyodide-compatible (no
greenlet, no native extensions beyond the prebuilt pyodide packages). The
optional packages are grouped by weight, not by provider — substituting a
provider stays a change of one string, never a reinstall:

- `runtime` — what a workflow needs to run and be served: the provider SDKs,
  MCP, FastAPI, asyncpg (agent database, pgvector RAG and the migrations),
  `sqlalchemy[asyncio]` (greenlet — SQLAlchemy 2.1 no longer installs it by
  default, and the async engine needs it) and sqlite-vector. The agent image
  installs only this.
- `webtools` — crawl4ai (with Playwright, patchright and litellm), behind
  `crawl_url` / `web_search`.
- `fastembed` — local embedding models (with onnxruntime).
- `backoffice` — Authlib, itsdangerous, scikit-learn (the embedding projector
  only) and sse-starlette. The backoffice also needs `runtime`; its image
  installs `runtime,backoffice`.
- `otel` — `opentelemetry-sdk` and the OTLP exporter over HTTP (no `grpcio`),
  behind `kavalai/otel.py`. The agent image installs `runtime,otel`.
- `common` — `kavalai[runtime,webtools,fastembed,backoffice,otel]`, the normal install.
- `common_web` — what the core additionally needs under Pyodide/WebLLM
  (`pyodide-http`).
- `gpu` — `fastembed-gpu`, for local embedding on an NVIDIA GPU. Deliberately
  *not* in `common`: it is the same import name as `fastembed` built against
  `onnxruntime-gpu`, so the two cannot coexist and it is installed by replacing
  the CPU package. No code change is needed — FastEmbed defaults to
  `cuda=Device.AUTO` and picks the CUDA execution provider when there is one.
- `test` — test tooling (hypothesis, mypy and its stubs included, for checking
  annotations by hand); pulls in `kavalai[common]`, so CI is `uv sync --extra test`.
- `docs` — Sphinx, the theme and the notebook kernel.

No install contains psycopg2: migrations run Alembic over asyncpg / aiosqlite.
Install hints name the narrowest extra (`pip install "kavalai[runtime]"`).
`tests/test_packaging.py` checks that every `kavalai[…]` in the code, docs and
skills names a real extra, that `common` is the union of the five, that every
third-party package the code imports is declared, and that the wheel carries
every file under `kavalai/` (a new data file needs a
`[tool.setuptools.package-data]` glob, or an entry in its `SOURCE_ONLY`). Its
`integration` smoke test serves a workflow from a fresh `kavalai[runtime]`
venv. Run `uv lock` after editing dependencies.

## Key Directories

| Path | Purpose |
|------|---------|
| `kavalai/` (top level) | Core SDK/runtime modules: `agent.py`, `agent_service.py`, `db.py`, `server.py`, `run_context.py`, `functionkernel.py`, … |
| `kavalai/eval/` | Evaluation against a **running** agent server: `base.py` (`AgentEvaluator`, `EvalResult`), `simple_evaluator.py` (literal matchers), `judge_evaluator.py` (a model grades a plain-language criterion), `eval_runner.py` (YAML cases + the `kavalai-eval` console script) |
| `kavalai/rag/` | RAG services: `BaseRagService` interface; `collections.py` holds `CollectionRagService`, the storage model both SQL backends share (`rag_collections` registry, whose model is authoritative, + one table per collection) and its statement hooks; `PostgresRagService` (pgvector, `vector`/`halfvec`, iterative scans for filtered queries) and `SqliteRagService` (sqlite-vector file) implement only the SQL; `rag_service_from_uri` picks one from a URI scheme and forwards options |
| `kavalai/llm_clients/` | Native LLM clients (OpenAI, Gemini, Anthropic, Scaleway, Ollama, in-browser WebGPU) behind one streaming interface; `scaleway_client.py` holds the chat client (Chat Completions over the `openai` SDK) and the key/endpoint helpers `scaleway_api_key` / `scaleway_base_url` (the only readers of `SCW_SECRET_KEY` / `SCW_DEFAULT_PROJECT_ID`; a missing key is refused rather than letting the SDK fall back to `OPENAI_API_KEY`), which `ScalewayEmbeddingClient` in `embeddings.py` imports inside its constructor; `registry.py` holds the name→backend registries that make that set extensible |
| `kavalai/tools/` | Utility tools (browser, web search, HTTP); `webtools/crawl4ai.py` provides both `crawl_url` and a key-free `web_search` (scrapes the DuckDuckGo HTML endpoint) |
| `kavalai/migrations/` | Alembic migration sets: `agents` (runtime + history tables) and `backoffice`; autogenerated from the ORM models (single source of truth) |
| `kavalai/workflow/` | Workflow engine v2: `engine.py`, `models.py`, `builder.py`, `expressions.py`, write-behind `tasklog/` backends; persistence goes through `AgentService` (`agent_service=` engine param) |
| `backoffice/` | FastAPI backoffice API + DB + project service |
| `frontend/` | Angular UI, the backoffice, in the design of the kavalapp console: `src/app/ui` (the component library — buttons, cards, tables, badges, alerts, fields, dialogs, menus, the sidebar's nav items, `app-bar-chart`; its `README.md` lists them and holds the page, consistency and testing rules), `src/app/layout/shell.*` (top bar, user menu, sidebar with the project switcher — the one place the active project changes), `src/app/core` (`http-error.ts` `errorMessage`, which reads FastAPI's `detail`; `format.ts` `formatDuration` / `shortId`; `daily-stats.ts`, `GET /agents/stats` as chart data; `feedback-stats.ts`, votes per day), `ui-markdown` renders user-written markdown (feedback comments) as a parsed tree — never `innerHTML`, links only `http(s)`/`mailto`, images shown as their alt text, `components/feedback-item` is one feedback report as the Feedback page and the conversation page show it, `src/app/components` (pages, by feature), `src/app/services` (API/state), `src/app/models` (interfaces), `src/styles.css` (the design tokens and element defaults), `src/testing.ts` (spec fixtures, excluded from the build). Tailwind for layout utilities; Font Awesome from npm for icons |
| `tests/` | Pytest backend test suite for the **library**; an example's tests live in its own folder under `examples/` |
| `examples/` | Runnable usage examples; `green_village/` is the RAG evaluation example — the chatbot served on port 25000 by `green_village_support_in_memory.py`, with its 64 cases in `eval_cases.yaml`; `bakery/` is the YAML-workflow example — `assistant.yaml` is the graph, `bakery.py` the catalogue/models/tools it calls (English only; the parse step maps the customer's words onto the underscored `CATALOGUE` keys, so there is no alias table in Python, and the order book is always an in-memory list), and `bakery_in_memory.py` (port 25100) / `bakery_real_db.py` (port 25101) differ in where the agent's *sessions* are recorded and how much is recorded — the Postgres one also wires a `PostgresTaskLogger` (per-node task rows + model-call stats, so a run can be stepped through in the backoffice task debugger), drained in its lifespan hook — each carries its own `build_engine`/`create_app` — with 26 cases in `eval_cases.yaml`; `chat_client/` is the terminal chat client for any agent server speaking `user_message` → `agent_response` (other reply fields shown as truncated JSON; tested by `test_chat_client.py` beside it); `business_info_agent/` is the web-research example — `business_info.py` is the workflow (DuckDuckGo search → crawling agent → summary), `business_info_in_memory.py` (port 25200) serves it for the 10 cases in `eval_cases.yaml`, and `research_companies.py` runs a company list through it from the terminal (`--no-db` to record nothing); both record into in-memory SQLite only — this example has no real-database variant; `ragindex/` is the standalone RAG indexing example — no agent, no workflow: `index_csv.py` streams any CSV into a RAG collection (you choose the text and metadata columns) and `query_index.py` searches it, both taking `--index` as a database URI or a SQLite file path (default `songs.db`); `songs.csv` is 100 invented songs with the same columns as a lyrics dump, so the collection can be browsed in the backoffice RAG explorer without shipping anyone's copyrighted lyrics; `support_agent/support_agent.yaml` is the branching-DAG example the docs and the agent-server tutorial load |
| `docs/` | Sphinx documentation (`sphinx_immaterial`): `tutorials/` (incl. notebook symlinks into `notebooks/`, plus `architecture.rst`), `guides/` (concepts, incl. `data_model.rst` and `caching.rst`), `reference/` (YAML, bundled tools, `providers.rst` for the model/embedding/RAG provider registries and their model catalogues, env vars), `cookbook/`, `deploy/`, `ui/`, `versions.rst` (per-release change list, under the Project caption — extend it on every release) (the backoffice guide and its screenshots, cropped to the app viewport; `projectinfopage.png` is also embedded by `README.md` and the main `index.rst`) and autogenerated `api/`. `_ext/` holds build-time generators (`workflow_svgs.py`, `architecture_svg.py`); `_extra/` is copied to the site root and holds `llms.txt` |
| `notebooks/` | Jupyter notebooks for documentation and tutorials — the **source of truth** for the LLM clients, agents, workflows, RAG and streaming tutorials |
| `dockerfiles/` | Docker images + entrypoints for agent server and backoffice |
| `tools/` (repository root, distinct from `kavalai/tools/`) | Standalone product tooling that is not part of the wheel; `zerocostchatbot/` turns a website into a RAG index: `scrape.py` (via `python -m tools.zerocostchatbot.scrape`) crawls into a resumable pages database (`pages_db.py` the crawl state; pages are parsed by `kavalai.text.parse_html`), `build_index.py` chunks it with `kavalai.text.chunk_markdown` (`--target-chars`/`--max-chars`) and embeds it into a `CollectionRagService` collection (fastembed by default, drop-and-rebuild), `archive.html`/`archive.js` are the fully client-side demo page: Wayback-style browsing of the pages database plus the widget answering from the `.rag.db` via WebLLM (embedding + chat model in-browser, lexical fallback without WebGPU) (sql.js; node tests beside the pytest ones), and `make_demo.py` compiles that page into a static client-demo folder — `index.html` is `archive.html` with `window.KavalArchiveDefaults` baked in, beside the pages database, the RAG index (SQLite only) and the widget files from `kavalai/widget/`; `--endpoint` points the widget at a live agent server instead — the site-chatbot pipeline; its tests live in its `tests/` subfolder, and `libraryimprovement.md` at the root tracks the library changes it motivated |
| `kavalai/widget/` | The production chat widget, shipped in the wheel as package data (`kaval-chatbot.js`/`.css`, no build step): `kavalai.widget.widget_dir()` / `asset_path(name)` locate the installed files for a Python host (FastAPI `StaticFiles`), non-Python pages use a tag-pinned jsDelivr GitHub URL. A framework-free port of the kaval.ai website chatbot — floating or inline, themable via `--kcb-*` tokens (incl. `--kcb-font-family`, `--kcb-font-size`), markdown rendered without `innerHTML`. `agentConnector({url, headers, onResponse, storage})` speaks the agent-server SSE protocol: `headers` an object or sync/async function, `onResponse` + `setConversationId` adopt a server-issued id, the conversation id lives in `"session"`/`"local"`/`"none"`, `runId` comes from `workflow_started`; any `send` callback (e.g. the WebLLM bridge) fits the same shape. A turn is retried only when no SSE frame arrived — a started turn is paid for. Every visible string, aria labels and errors included, is a `texts` key; an "AI assistant" disclosure label is on by default (`disclosure: false` hides it, EU AI Act Art. 50); thumbs (+ `feedbackComment` box) render only with `onFeedback(runId, vote, comment)`, and `connector.sendFeedback` has that shape: it posts to the agent server's `POST /feedback` (`feedbackUrl`, default `url` with `/stream_agent` → `/feedback`) under one `client_key` per answer, so a vote, a changed vote and a comment stay one record; `widget.on("open"\|"close"\|"reply"\|"error"\|"resize"\|"feedback", cb)` returns an unsubscribe. Reference `docs/reference/widget.rst`; tests `node --test kavalai/widget/tests/kaval-chatbot.test.js` (fake DOM in `tests/fake-dom.js`; also checks the reference documents every texts key, event, token and class) and `tests/test_widget.py`; the look is checked via `preview.html` (`?theme=dark`, `?open=1`). Only the `.js`/`.css` enter the wheel; `webwidget/` stays the in-browser dev playground |

## Key Files

- `kavalai/agent_service.py` — `AgentService`: all runtime persistence (agents, sessions, runs, chat history, tasks, model-call stats) over a plain `async_sessionmaker`; sessions reusable by caller-supplied `external_id` (not unique — two concurrent first turns with one external id can create two sessions), and every run moves `sessions.updated_at`, which therefore means last activity. `get_chat_history(limit, max_chars, exclude_run_id)` windows the history (whole messages dropped from the oldest end; `exclude_run_id` leaves out one run's messages, the agent node's current turn); `add_model_call_stats` takes the Pydantic stat or a row, plus `agent_id` / `session_id` / `run_id`; `get_model_call_stats` and `summarise_model_calls` (totals, per model, per day — tokens only) share one set of filters (`_model_call_filters`: ids, `search` over the model name and the payloads cast to text with wildcards escaped, `start` / `end`); `list_sessions(agent_ids, …)` — the backoffice list's query, also callable on an open session as `summarise_sessions`; `agent_ids=[]` lists nothing — and `purge_sessions(before, agent_ids, batch_size)` (batched, cascades through the foreign keys, blanks the purged sessions' model-call payloads and keeps their token counts) are the multi-agent and retention entry points
- `kavalai/feedback.py` — what a chat application reports about an answer (stdlib + Pydantic, Pyodide-safe): `FeedbackIn` (the `POST /feedback` body: `run_id` or `session_id`, `vote` up/down, `rating` 1–5, markdown `comment`, `correction`, `tags`, `source`/`author`/`metadata`, `attachments` as `data:` URLs), `FeedbackSettings` (attachments **off** by default), `decode_image` (PNG/JPEG/WebP/GIF only, checked against the first bytes — never SVG, the backoffice serves them), and the read models `FeedbackRecord` / `FeedbackPage` / `FeedbackSummary`. Feedback is written by the **agent server**, never the backoffice (which opens project databases read-only). `AgentService.add_feedback` upserts under `(session_id, client_key)` — fields sent replace, fields omitted stay, attachments add — so the widget's vote, changed vote and later comment are one row; `list_feedback` / `summarise_feedback` (module-level on a held session, like `summarise_sessions`) serve the backoffice; `summarise_sessions(feedback=[up|down|any|none|comment|attachment], session_ids=, exclude_session_ids=, cached=)` filters and every row carries `votes_up` / `votes_down` / `feedback_count` and `cached_runs_count`. Rows cascade with their session, run or agent (agents revision 0007)
- `kavalai/answer_cache.py` — the answer cache: a whole run's output stored to be served to a later run with the same input (stdlib + Pydantic, Pyodide-safe). It is asked for **per run, never in the workflow document**: `run`/`run_stream(use_cache=, store_cache=, cache_ttl=, cache_scope=, cache_key=)`, both switches off by default (`use_cache` reads, `store_cache` writes after a completed walk; together they cache on first ask, `store_cache` alone is a precompute script). The engine owns the logic — `_resolved_cache_arguments` raises every refusal before the run is recorded (no scope, no lifetime, a non-JSON `cache_key`, nowhere to keep answers, cache arguments without a switch; `check_cache_arguments` is its public form), `answer_cache_key` hashes agent + workflow fingerprint (graph, engine model defaults, run `templates`) + scope + input or `cache_key`, `CacheRequest.lookup` checks expiry, and a failing store is a miss or a lost write, never a failed run. The scope is the run's `external_id` unless `cache_scope` names one; `GLOBAL_SCOPE` (an object, so no `external_id` can name it) is never a fallback. A hit goes through `_serve_cached` in `run_stream` — the one execution path — and is a run of its own: `runs.cached`, `runs.cache_source_run_id` (no foreign key), one `cache` task, `cached` on `WorkflowState`, on `workflow_completed` and in the `/run_agent` response; no node event and nothing streamed. Stores implement `BaseAnswerCache` (`get`/`set`/`delete`, optional `delete_scope`/`purge_expired`/`list_entries` named in `capabilities`, `connect`/`aclose` called with the engine's): `MemoryAnswerCache`, and `DatabaseAnswerCache` over `AgentService` (`cached_answers`, agents revision 0009), which the engine builds itself when it has an `agent_service` and no `answer_cache=`. `register_answer_cache` / `make_answer_cache(spec)` (a name, or a URI whose scheme is the name, passed as `uri=`) exist for the server's `KAVALAI_AGENT_ANSWER_CACHE`; `kavalai.testing.check_answer_cache` is the conformance check a new store runs. Add behaviour to the engine, not to a store. Guide: `docs/guides/caching.rst`
- `kavalai/db.py` — ORM models + `DatabaseManager`; `runs.duration_seconds` is the run's wall-clock time (monotonic clock, from `run_stream` start to the recorded result, success or failure; `NULL` while running or if the process died), set by the engine through `update_run(duration_seconds=…)` and also on `WorkflowState.duration_seconds`; `get_daily_stats` sums it and falls back to `updated_at - created_at` for rows without it; `ensure_async_scheme` maps `sqlite://` to `sqlite+aiosqlite://` and `get_sessionmaker(uri="sqlite:///…")` routes to the shared SQLite engine (schema ignored, foreign keys on), so every `KAVALAI_*_DB_URI` accepts a SQLite file; `json_typeof`/`json_array_length` are `@compiles` functions rendering `jsonb_*` on Postgres and `json_*` on SQLite — use them instead of `func.jsonb_*`, and never `.distinct(col)` (SQLAlchemy silently drops `DISTINCT ON` on SQLite; rank with a window function); `model_call_stats` records tokens only (`prompt_tokens` is the whole input on every provider; `cached_prompt_tokens` — read from the provider's prompt cache — and `cache_write_prompt_tokens` — written to it — are parts of it, `reasoning_tokens` a part of the output), attributed to `agent_id` / `session_id` / `run_id` (indexed, no foreign keys: a cost record outlives its conversation) — **no cost column**, deliberately: providers return tokens not money, and cached input is priced differently enough that a derived total would be wrong rather than stale (see `docs/guides/observability.rst`); `get_sqlite_compat_sessionmaker()` runs `AgentService` over the sync SQLite engine via `AsyncSessionShim` (Pyodide/browser, where greenlet/aiosqlite don't exist)
- `kavalai/workflow/engine.py` — core workflow engine (`WorkflowEngine.from_yaml_path`, YAML → execution); `run_stream()` yielding `WorkflowStreamEvent`s is the single execution path and `run()` just drains it. Node streaming is opt-in (`stream_output`, `stream_delta`, agent-only `stream_instructions` / `stream_partials`), settable from YAML and `WorkflowBuilder`. **One engine serves many concurrent runs**: per-run state (the `TokenAccumulator`) lives on `RunContext` and must be forwarded by `_branch_context`; engine-level state (the `FunctionKernel` and its MCP sessions) is opened by `await engine.connect()` and released by `await engine.aclose()`, never per run. `rag_services=` takes a bare `BaseRagService` (stored as `"default"`) or a dict; a `rag_query` node resolves *node → graph `rag_service` → `"default"`*, passed services beating registered ones, and an unresolvable name fails when the engine is constructed; a registered service is built on first use and then kept on the engine (engine-level state, like the kernel). The node passes the run's `TokenAccumulator` as `stats_receiver` to any service whose `query` accepts one (so the query embedding is a model call of the run), applies `min_similarity` itself, and records its hits (`id`/`source_id`/`similarity`/`metadata`, no text) on its task row and in `node_completed.output_data`. `RagQueryNode.match` is rendered per run by `RunContext.render_value` (a lone placeholder keeps its value's type) and passed as `match=` only when set. `LLMNode` and `AgentNode` share `use_history` / `history_limit` / `history_max_chars` (`_chat_history`); the agent node passes `exclude_current_run=True` because its prompt is the current turn (`get_chat_history(exclude_run_id=…)`), while the LLM node keeps the current user message as the last message. `run`/`run_stream` take `templates=` (values for templates the document *declares*; single-pass rendering, recorded as `run_templates` in `runs.context`; Python-only, never a request field) and `timeout=` (or the engine's `run_timeout`): the walk then runs in a task of its own (`_within_deadline`) and a timeout raises `WorkflowTimeoutError`, recorded as a failed run — `WorkflowException` failures are recorded too. `record_context=False` keeps only input/output in `runs.context`. A `restart` event is emitted only by nodes that stream, and `workflow_completed`/`workflow_failed` carry `run_id`
- `kavalai/workflow/models.py` — Pydantic data models for workflows: shared building blocks (`ArgumentInfo`, `RestServer`, `McpServer`, `PythonFunction`, `TemplateModel`, `WorkflowException`) and the v2 graph (`WorkflowGraph`, nodes); a graph has exactly one `start` node (derived `start`/`output_type` properties, no `start` field) and all `end` nodes must share one output data type; `RagQueryNode` (`type: rag_query`) is read-only — it reaches only `BaseRagService.query` — and is exempt from the "output must be declared in `data_types`" rule via `_NODES_WITH_OWN_OUTPUT_TYPE`, because Kaval.AI owns that node's output shape. A workflow names a *registration*, never a Python path or a connection string: a provider containing `.` and a `service` containing `://` are both rejected at load
- `kavalai/agent.py` — modular planning agent (uses the native LLM clients). Each step sends system(`prompt_template`: task, context variables, tools) → `history` (earlier `ChatMessage`s, from `prompt_stream(history=…)`) → user(`step_template`: planning data, steps so far, "provide the next step"); the two default `.j2` templates sit beside the module and receive the same variables. The step trace lives in the last message so the system prompt is identical across a run's steps. `prompt_stream(inputs=…)` is the mapping listed as context variables and resolved by a tool call's `input` references (default `run_context.data`); the engine passes the agent node's resolved `inputs`, never the whole run context. **Tool arguments are typed, and there is one mode**: the schema *sent* is built per invocation by `kavalai/step_schema.py` (`build_step_schema`: one call model per allowed tool from `FunctionKernel.get_tool_definitions`, `name` a `Literal` of the URI, `args` the tool's input model with every field nullable, `refs` a list of `{arg, source: step|input, key}`; a tool whose input model has a free-form value — `has_closed_schema` false, i.e. a `dict` parameter and most MCP/REST tools — takes `args_json`, a JSON string, because OpenAI refuses an untyped object and Gemini fills it with `{}`), while the reply is *read* with the lenient `ToolCall`, which also accepts the pre-typed `literal_args` / `planner_context_args` / `input_args` strings. A null in `args` means "not supplied". Nothing about a call's arguments fails a step: malformed JSON, a malformed `refs` entry and a reference to an unknown `call_id` / context variable raise `_ToolArgumentError` in `_resolve_args`, which `_call_tool` turns into the call's `Error: …` result without running the tool. `step_schema.py` imports Pydantic only (Pyodide)
- `kavalai/functionkernel.py` — tool registration and execution (REST, MCP, Python); unified tool URI format `protocol://[name|module].function_name(args: type) -> return_type`; duplicate tool/server names raise `WorkflowException`; `get_tool_descriptions()` takes an `allowed_tools` filter (`None` → all tools, `[]` → none, `"*"` → all, `proto://server.*` allows a whole server) and connects any unconnected MCP server first. `Agent(allowed_tools=…)` applies it to both the described tools and the tool calls it will execute; `AgentNode.allowed_tools` is `Optional[list[str]]` and the engine passes it through verbatim, so YAML and Python agree. MCP sessions are opened by `connect_mcp_servers()` and released by `close()` — both are kernel lifetime, never per run. Tool results: a declared Pydantic model is validated, everything else is wrapped as `.result`, and a mismatch raises `FunctionKernelException`
- `kavalai/run_context.py` — RunContext model and context resolution helpers
- `kavalai/settings.py` — the environment readers the entry points share (`llm_parameters_from_env` for the `KAVALAI_LLM_*` fleet defaults, `apply_normalizer_from_env` for `KAVALAI_EMBEDDING_NORMALIZER_YAML`); `kavalai/server.py`, `kavalai-eval`, `examples/ragindex/index_csv.py` and `tools/zerocostchatbot/build_index.py` call them, nothing else imports it. The engine reads **no** environment variable: `WorkflowEngine(default_llm_model=…, default_llm_parameters=…)` is what the server fills from `KAVALAI_DEFAULT_LLM_MODEL` / `KAVALAI_LLM_*`, and the parameter precedence is node `llm_kwargs` > graph `llm_kwargs` > engine defaults > provider defaults. `tests/test_config_drift.py` pins the allowlist of modules that may touch `os.environ`. The server also reads `KAVALAI_RAG_MODEL` + `KAVALAI_RAG_URI` (+ optional `KAVALAI_RAG_SCHEMA`) to register the `default` RAG service without a setup module — the URI is required with the model, never inferred from the agent database
- `kavalai/workflow/tasklog/` — `TaskLogger` and its backends (`PostgresTaskLogger`, `SqliteTaskLogger`, `MemoryTaskLogger`, `TeeTaskLogger`). A backend implements the public hooks `write_node` / `write_model_call(stats, *, agent_id, session_id, run_id)`; compose loggers with `TeeTaskLogger` rather than overriding `log_*`. `record_nodes=False` / `record_payloads=False` record less, explicitly (a model call's request is the whole prompt), and `max_payload_bytes` caps model-call payloads as well as node payloads. `TokenAccumulator` (per run) and `StatsBridge` forward the agent, session and run with every call; `MemoryTaskLogger.model_calls` holds `ModelCallRecord`s carrying those ids
- `kavalai/workflow/render.py` — renders a workflow graph to an SVG diagram (`render_workflow_svg`); used by the docs build (`docs/_ext/workflow_svgs.py`) and the backoffice `POST /workflows/render-svg` endpoint. The frontend `workflow-graph` component displays that backend SVG.
- `kavalai/migrate_db.py` — Alembic migration runner (`python -m kavalai.migrate_db {agents|backoffice}`): `migrate()` (blocking; inside a running event loop it runs on a worker thread) / `migrate_async()`, on `uri=` (async driver — asyncpg / aiosqlite through `run_sync`; a named sync driver is honoured) or `connection=` (joins the caller's transaction); only its `main()` reads env vars
- `backoffice/server.py` — FastAPI backoffice API (agents, sessions, stats, projects, feedback: `GET /projects/{id}/feedback`, `…/feedback/summary`, `…/feedback/attachments/{aid}` — the last served under the recorded type only, `nosniff`, `CSP: default-src 'none'; sandbox`; feedback figures leave out `eval:` sessions unless `include_eval`; `GET /agents/sessions/{id}?feedback=up&feedback=none…` filters the list, `?cached=true|false` keeps the sessions with or without a run served from the answer cache; a run in session details carries `cached` / `cache_source_run_id`, and the daily run series a `cached` count); `GET /liveness` (process only) and `GET /health` (`SELECT 1` on the backoffice database, 503 on any failure) are its unauthenticated probes — `dockerfiles/nginx.conf` needs a `location` for each API path, since any path it does not forward answers `index.html` with a 200
- `kavalai/server.py` — Agent REST server (sync + SSE streaming). Engine events are complete; what an HTTP client sees is decided here: `event_filter=` on `stream_sse_events` / `create_agent_router` / `create_agent_app`, and the `public_events` preset (drops `node_*`, token usage and restart reasons; a failure becomes `PUBLIC_FAILURE_MESSAGE` + run id). `sse_response(events, *, event_filter, headers)` and `AgentRequest[InputT]` let a host's own route (with its own admission checks) speak the same protocol; the router subclasses `AgentRequest` as `InputType` so the OpenAPI schema name clients discover stays. There is deliberately no per-request engine resolver: the router's typed schema comes from one engine's graph. `POST /feedback` is mounted whenever the engine has an `AgentService` (`feedback=FeedbackSettings(...)` on the router/app; `record_feedback` for a host's own route); `/run_agent` answers with `run_id`. The answer-cache fields of `AgentRequest` (`use_cache`, `store_cache`, `cache_ttl`, `cache_scope`, `cache_global`, `cache_key`; `cache_arguments()` turns them into run arguments) are honoured by the router only with `cache_controls=True` — 403 otherwise, since a client that sets them decides what other requests are served — and an argument the engine would refuse is a 422 before a stream opens. `main` reads `KAVALAI_AGENT_PUBLIC_EVENTS`, `KAVALAI_AGENT_RUN_TIMEOUT_SECONDS`, `KAVALAI_AGENT_OTEL` / `KAVALAI_AGENT_OTEL_CAPTURE_CONTENT`, `KAVALAI_AGENT_FEEDBACK_ATTACHMENTS` and `KAVALAI_AGENT_ANSWER_CACHE` / `KAVALAI_AGENT_CACHE_TTL_SECONDS` / `KAVALAI_AGENT_CACHE_CONTROLS`
- `kavalai/llm_clients/registry.py` — name→backend registries for LLM clients, embedding clients and RAG services. `register_llm_provider` / `register_embedding_provider` / `register_rag_service` accept a class, a **dotted path** (imported on first use) or a callable, plus `**defaults` bound at registration; duplicates raise, `replace=True` warns. Built-ins are registered as dotted strings so `import kavalai` still works under Pyodide with no provider SDK installed — never register a built-in as an imported class. Lookup is exact-then-provider-prefix, so `mycorp/model` can be pinned separately from `mycorp`. `make_client` / `make_embedding_client` / `make_rag_service` are lookups over these. The pieces a third party needs to write a client — `BaseLlmClient`, `BaseEmbeddingClient` and `ensure_user_turn` — are exported from `kavalai`, and the worked examples live in `notebooks/llm_clients.ipynb` ("Bringing your own provider") and `docs/cookbook/index.rst`
- `kavalai/rag/collections.py` — `CollectionRagService`: everything that follows from the shared storage model (naming, lazy provisioning, dimension check, `schema_version` upgrades, `list_collections`/`get_stats`/`create_collection`/`drop_collection`/`ensure_registry`/`get_embeddings_by_ids`, `delete_many`/`delete_by_metadata`/`replace`, row → `RagServiceResult`). **The registry's model is authoritative**: an existing collection is embedded with its recorded model (one client per model, `_client_for`); the constructor `model` only creates collections, and `embedding_client = x` overrides every model. `provision=False` issues no DDL (indexing into a missing collection raises before embedding); read paths never create the registry under either setting. Statistics go to `stats_receiver` (per call or constructor), never to a table. A backend implements the `_`-prefixed hooks — `_connection` yields its handle (async session or `sqlite3` connection), every other hook runs one statement on it and exchanges plain dicts (`id` a `UUID`, `metadata` a dict, timestamps `datetime`). `collection_name=None` means `"default"` on both backends. Add behaviour here, not in a backend, unless it is one backend's SQL. A SQLite file in the 1.0 single-table layout is refused, not converted
- `kavalai/rag/base.py` — `BaseRagService` declares three tiers: six required methods, four optional (`count_entries` / `iter_entries` / `delete_by_metadata` / `replace`, guarded by `supports()`), three defaulted (`compute_similarity_matrix`, `learn_normalizer`, `delete_many`). `source_ids=None` means no filter and `[]` matches nothing; `match=` (top-level metadata equality, the `delete_by_metadata` condition, validated by `validate_metadata_match`) is a condition of the scan on both backends — `metadata @>` under the GIN index with the iterative HNSW scan on Postgres, a `WHERE` on `vector_full_scan` on SQLite — never a post-filter of the `top_k` result. `similarity` is **higher-is-better cosine** (`1 - distance`) on every backend, and `query`/`query_batch` take `include_content`. Backends may add whatever else their store does well — `tests/rag/test_conformance.py` runs the declared contract against all of them, so add a backend there rather than only in its own test file
- `kavalai/llm_clients/llm_client.py` — high-level LLM client interface
- `kavalai/llm_clients/base_client.py` — `LlmClientParameters` (`max_output_tokens` is sent under each provider's own name; `reasoning_effort` reaches Gemini as `thinking_level` and Ollama as `think`; Scaleway takes `max_completion_tokens` and `reasoning_effort`; `prompt_cache` — `short` / `long` / `none` — reaches Anthropic as `cache_control` on the system message and the message before the last (`mark_cache_points`) and OpenAI as `prompt_cache_options.ttl` through `extra_body`, the other clients send nothing; `prompt_cache_key` is filled by the engine's `_make_llm_client` from `workflow/clients.node_cache_key`, at most 64 characters) and the retry/streaming base. Each client builds its request in `_call_kwargs` (Gemini: `_request`), so a new parameter is mapped there and unit-tested without a stream; `tests/llm_clients/cache_cases.py` is the live prompt-cache case each provider's integration tests run. A provider stop at the cap raises `OutputTruncatedError` (not retried; carries the partial output and token counts; the call is still recorded) — never a partially-filled model. `workflow/models.py` refuses unknown `llm_kwargs` keys at load, and `workflow/clients.build_parameters` refuses them too; there is no kwargs mapper
- `kavalai/net.py` — the SSRF guard for outbound requests to model-chosen URLs: `is_public_address`, `ensure_public_url` (a pre-check: scheme, userinfo, `localhost`/`metadata`/`*.internal`/`*.local`, IP literals in every encoding, IDNA, every resolved address), and `PublicOnlyTransport`, an httpx transport whose httpcore network backend resolves once, checks and dials the checked address (no DNS rebinding; SNI/`Host` keep the name; each redirect hop re-checked). Not imported by `kavalai/__init__.py`. `http_request` / `crawl_url` use it by default; `make_http_request(allow_private_networks=True)` / `make_crawl_url(...)` build intranet variants — a factory argument, so the model cannot set it. `use_proxy=True` and `crawl_url` get URL checks only (the proxy/browser resolves), so egress control is the real boundary there
- `kavalai/telemetry.py` / `kavalai/otel.py` — the tracing seam and its OpenTelemetry implementation. `Telemetry` (base install only, exported from `kavalai`) is a concrete class whose methods do nothing: `start_run`/`end_run`, `start_node`/`end_node`, `within(span, events)`, `tool_call(tool_uri)` (a context manager) and `model_call(stats)`. The engine holds one unconditionally (`WorkflowEngine(telemetry=…)`, also set on its kernel and passed to each run's `TokenAccumulator`), so nothing tests for `None`; span handles are opaque to it. **Telemetry is engine-level and no span is stored on `RunContext`** — parenting is by the current context. `OtelTelemetry.within` attaches the span around one `__anext__` only, **never across a `yield`** (the consumer's code runs there, and a generator finalised from another task could not detach); tasks a step creates (`_within_deadline`'s pump, parallel branches, a client's `_run`) copy the context and so inherit the span, which is why `_branch_context` is untouched. `end_run` is called once, in `run_stream`'s `finally`, for every exit; an abandoned walk is finalised by the event loop afterwards, so its node span ends just after the run's. `kavalai/otel.py` is not imported by `kavalai/__init__.py`, raises an install hint without the `otel` extra, and **reads no environment variable** (the OTLP exporters read `OTEL_*` themselves; `configure_sdk` is called only by `kavalai/server.py` under `KAVALAI_AGENT_OTEL`). Every emitted name is a constant at the top of the module, following GenAI semconv 1.41 (`SEMCONV_VERSION`) — rename there and add a `versions.rst` line. Model-call spans are built after the call from its `ModelCallStat` (clients unchanged); `capture_content` is off by default, the opposite of the task logger, and no id is ever a metric attribute. Tests: `tests/test_telemetry.py`, `tests/test_otel.py` (in-memory exporters, providers passed explicitly — never the global ones)
- `kavalai/testing.py` — offline test doubles in the base install (no provider SDK, no pytest): `ScriptedLlmClient` (replies from a list or a `(messages, response_model)` function, streamed through the real streamer/retry path; exceptions, `Interrupted(text, error)` and `max_output_tokens` → `OutputTruncatedError` simulate failures; one `ModelCallStat` per call; `calls` records requests; the instance is itself a `client_factory`), `FakeEmbeddingClient(model="hashing", dimension=8)` and `fake_providers(llm=, embedding=, name="fake")`, which registers both and restores the registries exactly on exit
- `kavalai/text.py` — HTML/markdown → RAG chunks, standard library only (Pyodide), not imported by `kavalai/__init__`: `parse_html` (one `html.parser` pass → `ParsedPage`: title, `Block`s with heading path, links, robots meta, `.markdown`; boilerplate rules are parameters) and `chunk_blocks` / `chunk_markdown` (about `target_chars` 1200, never over `max_chars` 2000 including the prefix; lines → sentences → words → hard cut). Linear-time — no regex; `tests/test_text.py` holds hypothesis properties and timing bounds

## Backend Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=kavalai tests/

# Run specific test file
pytest tests/test_functionkernel.py
```

- Framework: `pytest` + `pytest-asyncio`
- **Integration tests are deselected by default.** Anything that talks to a real provider or the internet carries `@pytest.mark.integration`, and `addopts = "-m 'not integration'"` in `pyproject.toml` skips them; `pytest -m integration` runs only them, which is what the second CI step does (each is still `skipif`-gated on its API key, so a missing secret skips rather than fails). There is one smoke test per LLM provider, not one per model: the runtime keeps **no model catalogue** and drops **no parameter** — a model that rejects a parameter fails the call with the provider's own error, which is the intended behaviour
- **Costly tests run only for the client you changed.** A live test that spends real money or minutes carries `@pytest.mark.costly` as well as `integration`: the prompt-cache cases (`tests/llm_clients/cache_cases.py`, two prompts of thousands of tokens per provider, `short` and `long` for OpenAI and Anthropic), every Ollama live test (it starts an `ollama/ollama` container through testcontainers unless `OLLAMA_HOST` answers; models kept in `~/.cache/kavalai-tests/ollama`) and the WebGPU browser tests (`tests/llm_clients/webgpu_page.py`: headless Chromium with WebGPU serves a wheel of the checkout and the docs chatbot demo, and `test_browser_client.py` runs the run-in-browser memory check and a `BrowserLLMClient` call through the real bridge; profile and model in `~/.cache/kavalai-tests/webgpu-chromium`). CI runs `-m 'integration and not costly'`. When you change a client, run that client's costly tests and no others — `.venv/bin/dotenv run -- .venv/bin/python -m pytest -m costly tests/llm_clients/test_<client>.py` — and run all of them only when a change touches every client (`base_client.py`, the streamer, `cache_cases.py`). The browser tests are the run-in-browser acceptance check (see Documentation)
- Tests never call a real model: use `kavalai.testing` rather than a hand-written `BaseLlmClient` subclass — pass `ScriptedLlmClient([...])` as `client_factory=`, or wrap the test in `with fake_providers(llm=...)` when the engine is built elsewhere; RAG tests assign `service.embedding_client = FakeEmbeddingClient()` or register it through `fake_providers` (`tests/rag/test_conformance.py` keeps its fixed vectors so its rankings are chosen by inspection). With a transient-error reply, patch `asyncio.sleep` in `kavalai.llm_clients.with_retry` to skip the backoff
- Target: **100% coverage** for new and modified code
- Keep tests for a single source file in a single test file (e.g. `agent.py` → `test_agent.py`)
- `tests/` holds tests for the library only. An example's tests live **in the example folder** beside what they test (`examples/chat_client/test_chat_client.py`, `examples/business_info_agent/test_business_info_agent.py`); `testpaths = ["tests", "examples", "tools"]`, so a bare `pytest` runs all of them (a root `tools/` module's tests also live beside the code). They cannot use `tests/conftest.py` fixtures — an example's test is expected to stand on its own
- At the end of every coding task, update the relevant tests and run them to catch regressions and confirm new behavior; always run tests before submitting a task. Run only failing tests to save time when you know which ones fail
- Mock MCP servers used in tests live in `tests/helpers/`

## Frontend Testing

```bash
cd frontend && npm test -- --watch=false
cd frontend && npm test -- --watch=false --code-coverage
```

- Framework: Jasmine + Karma in headless Chrome; CI runs `npm test -- --watch=false --browsers=ChromeHeadless`; one folder: `--include src/app/components/<page>`
- Every component, directive, service and the route table has a spec. A page spec renders the template and queries by `data-testid` or role — it asserts what the user sees, not component fields — and covers loading, error with Retry, empty and loaded; a form covers refused input, busy saving, the server's refusal and success; roles through `signedInAs('admin' | 'owner' | 'viewer')`
- Fixtures come from `src/testing.ts` (`makeProject`, `makeUser`, `makeSession`, `makeRun`, `makeTask`, `makeModelCall`, … with overrides; `settle(fixture)`); services are tested with `HttpTestingController`
- Update mocks when service interfaces change

## README style

`README.md` is the shop window, not the documentation, and is edited only
when asked. When it is, keep to the pattern it already follows:

- Each example is one short lead sentence saying what the snippet does
  ("Index the data", "Query the dataset"), then the code, then the real
  output under `Response:`. No commentary after the output — the code and the
  result make the point.
- No parameter explanations, internals or design rationale (`store="content"`,
  "not Jinja2", the missing cost column). They belong in the docs; the README
  says what a thing does, not how.
- One link per section, at the end, in the form "See [X](…) for more" — not a
  list of sub-topic anchors.
- The intro is one sentence and a bulleted feature list, each bullet a bold
  phrase, an em dash, and one clause. Install, backoffice and licence are a
  line each.
- Every output is genuine: run the snippet against the named model and paste
  what it printed, wrapped to 80 columns so it reads on a phone. Examples
  build on each other (the RAG index feeds the workflow), so a later section
  may reuse a name defined earlier without redefining it.
- It deep-links to documentation anchors, so renaming a tutorial heading
  breaks it.

## Documentation

- Sphinx builds from `docs/`; `sphinx-build -b html docs docs/_build/html` must
  finish with **zero warnings**.
- Five tutorials are notebooks symlinked from `docs/tutorials/` into
  `notebooks/`: `llm_clients`, `agents`, `workflow`, `rag`, `streamer`. Edit the
  notebook, never the symlink, and **re-execute it** — `nb_execution_mode` is
  `"off"`, so the docs render whatever outputs are stored in the file. Examples
  must be run against live providers, not written by hand.
- The remaining pages are `.rst`. Every code example in them should be executed
  before it is committed; paste the real output underneath.
- Cross-reference from notebooks with MyST roles (`` {doc}`agents` ``,
  `` {class}`~kavalai.Agent` ``), and from `.rst` with `:doc:` / `:class:`.
- `README.md` deep-links to anchors on the tutorial pages
  (e.g. `tutorials/llm_clients.html#streaming-responses`). Renaming a heading
  breaks them, and `README.md` is not to be edited — keep the headings stable.
- WebLLM / `browser/` examples belong **only** in
  `docs/tutorials/run_in_browser.rst`, which also hosts the live chat widget
  (`docs/_includes/chatbot-demo.html`, extracted by `tests/test_chatbot_demo.py`).
- **Run-in-browser acceptance test.** Any change touching the in-browser stack
  (`docs/tutorials/run_in_browser.rst`, `docs/_includes/chatbot-demo.html`,
  `webwidget/`, `docs/_static/pyodide/`, `kavalai/llm_clients/browser_client.py`)
  must pass the memory check in a real WebGPU browser against the built docs:
  in the chat widget send "Hi, I am John", then in the next turn ask "What is
  my name?" — the reply must contain the name. `tests/test_chatbot_demo.py::
  test_chatbot_remembers_earlier_turns` covers only the Python/engine layer.
  The JS bridge and WebLLM layer (model loading, session reuse, history
  delivery) are covered by `pytest -m costly tests/llm_clients/test_browser_client.py`,
  which sends those two messages through the demo in headless Chromium with
  WebGPU — the demo partial and a wheel of the checkout, not the built docs.
  Run it before committing; check the built docs by hand as well when the
  change is to the docs build (`docs/_ext/kaval_playground.py`,
  `docs/_static/pyodide/`) or the machine has no WebGPU.
- **Writing style.** The documentation is written in an academic, clean
  register, and new pages and edits must match it:
  - Declarative sentences in the present tense; plain, precise vocabulary.
    Prefer "the engine records every run" to "the engine will go ahead and
    record every run for you".
  - No marketing or enthusiasm — no "powerful", "seamless", "simply",
    "easily", exclamation marks or rhetorical questions. State what a thing
    does and why it is designed so; let the reader judge.
  - Impersonal or third-person phrasing by default. "You" is acceptable for
    instructions the reader performs; "we" and "let's" are not.
  - Every claim about behaviour is one the code exhibits — check the source
    before describing a control, a default or an error message, and name it
    exactly as it appears.
  - Explain the *reason* behind a design choice where one exists (the missing
    cost column, the refused unregistered user), in one or two sentences.
  - British spelling (behaviour, normalise, artefact), a spaced em dash
    (` — `) for asides, and `**bold**` only for the first mention of a UI
    element or a defined term.
  - Screenshots: describe what the image *shows the reader*, not that an image
    exists; give each one a full `:alt:` sentence. Crop captures to the
    application viewport — never ship a desktop or IDE capture.
- Keep code blocks within ~80 characters so the rendered page needs no
  horizontal scrollbar, and avoid elliptical comments (`# ...and a dozen more`)
  in examples — they read as missing code rather than as abbreviation.
- The architecture diagram is generated by `docs/_ext/architecture_svg.py` on
  every build; edit that module rather than the SVG.

## Coding Guidelines

- Use modern Angular control flow syntax: `@if`, `@for` — never `*ngIf` / `*ngFor`
- Build pages from `frontend/src/app/ui` and follow its `README.md`: a page opens with `ui-page-header`, uses `ui-card` / `ui-table`, shows failures as `ui-alert` with the text of `errorMessage` (never only `console.error`, never `alert()` / `confirm()`), destructive actions confirm in place or in `ui-dialog`; colours, fonts and spacing come from the tokens in `src/styles.css` (no hex literals); Tailwind only for layout; icons Font Awesome only. No DaisyUI
- Refactor code blocks with distinct responsibilities into dedicated functions
- A source file opens with the Apache License header and no copyright line: the copyright holders are listed once, in `CONTRIBUTORS` (referred to by `NOTICE` and shipped in the wheel through `license-files` in `pyproject.toml`)
- Comments: no `#:` attribute comments and no dash-rule section dividers
  (`# -- core entities -----`). Explain a field in the class docstring and a
  constant in the module or function docstring, not in a comment above it. A
  comment answers *why*, not *what*; if the name already says it, or the only
  content is implementation history ("typed loosely to avoid an import cycle"),
  omit it. Say a thing once, where the reader looks first
- **The package is typed** (`kavalai/py.typed`, PEP 561): consumers' type checkers read our annotations, so a wrong or missing one is a false error in someone else's CI. Every new or changed public function is fully annotated (parameters and return, `-> None` included), and the typing surface is updated in the same change whenever it is affected:
  - the `if TYPE_CHECKING:` imports in `kavalai/__init__.py` — one per lazily imported provider client; a provider added to the registry needs a line there (`tests/test_typing.py` compares the block with `_LAZY_CLIENTS`).
  - `__all__` in `kavalai/__init__.py` and the sub-packages — a name missing from it is not exported to a strict checker.
  - No separate `.pyi` stubs exist and none should be added: the annotations in the source are the stubs. Do not annotate FastAPI route handlers' return types or `@pythontool` functions just to satisfy a checker — both are read at run time (response model, tool schema).
  - Run `.venv/bin/python -m pytest tests/test_typing.py` after touching any of the above; it checks the marker and the `TYPE_CHECKING` block only. No test runs a type checker, so check a changed signature with `mypy --strict --follow-imports=silent` on a scratch script written against the public API — that shows what a consumer would see. The library's own internals are not yet mypy-clean and are not checked.
- Do not update `README.md`
- Python tools must be decorated with `@kavalai.pythontool` and registered via `register_python_tool`
- Keep this `CLAUDE.md` current: after a task, update it for important changes to project structure, components, or workflow

## Evaluation & Acceptance Testing

- `kavalai/eval/` evaluates an agent server that is **already running**. It
  talks HTTP and discovers the agent's input/output Pydantic types from the
  server's OpenAPI spec (via `kavalai/client.py`), so it knows nothing about
  the engine, the workflow file or the database.
- `SimpleEvaluator` compares the answer with expected values — no model, same
  verdict every time. Matchers: `equals`, `contains` (substring for text,
  case-insensitive; membership for a list), `not_contains`, `regex`, `one_of`.
- `JudgeEvaluator` asks a judging model whether the answer meets a
  plain-language criterion, and reports the judge's reason when it does not.
  The judge client is built on first use, so a run of literal cases needs no
  API key.
- `eval_runner.py` reads a YAML file of cases (`type: simple` or
  `type: judge`) and runs them in order:
  `uv run --env-file .env kavalai-eval <cases.yaml> --host … --port … --tag …
  --auth user:password`. Exit `0` all passed, `1` a case failed, `2` the run
  never reached a verdict — CI needs the third to tell "the suite is broken"
  from "the agent is wrong".
- **A case file never names the server it grades.** There is no `base_url`
  key, `--port` is required and `AgentEvaluator` has no default base URL: the
  agent under evaluation belongs to the run, so the same cases can be pointed
  at a laptop, at staging, or at two model versions in turn.
- **`kavalai.eval` reads no environment variables** — only
  `eval_runner.py:main()` does. Everything else is an argument.
- Both evaluators are meant to be called straight from a unit test:
  `result = await evaluator.evaluate(inputs, expected)`, then assert on
  `result.passed` / `result.reason`.
- A judged case with no criterion is refused, in `EvalCase` and in the
  evaluator: judging against nothing passes on any answer at all. A suite key
  that is not recognised is refused too — a silently ignored key is a case
  that never ran.
- A failing agent call fails its case with a reason rather than raising, so one
  broken case cannot end a run. Each case runs in a fresh session, recorded
  under `external_id = "eval:{tag}:{case}"` (`eval:{case}` without `--tag`).
  `--tag` names the run — a model version, a prompt variant, a build — and is
  what makes two runs comparable in the agent database afterwards; the `eval:`
  prefix is what the backoffice sessions page filters on. Sessions are written
  only when the agent server has an `AgentService`, and the evaluators behave
  identically when it does not.
- `examples/green_village/eval_cases.yaml` is the worked example: 64 cases,
  literal ones for the facts and judged ones for the comparisons and refusals.
- `examples/business_info_agent/eval_cases.yaml` is the open-web one: 10 cases
  against an agent that searches and crawls live pages, so they assert only
  what a company keeps stating about itself — and, in
  `unknown_business_is_not_invented`, that a business the web has never heard
  of comes back as null fields rather than a fluent invention.
- `examples/bakery/eval_cases.yaml` is the side-effecting one: 26 cases against
  a workflow that writes orders. It can be mostly literal because
  `compose_reply` stamps `status` / `order_id` / `missing` onto the answer from
  what Python decided — the model only ever writes `subject` and `body`.

## Agent Skills

`kavalai/.agents/skills/` holds the six skills shipped to clients so their
coding agents write Kaval.AI code correctly: `kavalai` (entry + router),
`kavalai-workflows`, `kavalai-tools`, `kavalai-serving`, `kavalai-rag`,
`kavalai-eval`. Long tables live in a skill's `references/`, read only when
needed.

- They ship **inside the wheel** (`[tool.setuptools.package-data]`), and
  `kavalai-skills install` (`kavalai/skills.py`) copies them into a client's
  `.claude/skills/`. An already-installed skill is kept unless `--force`, so a
  client's edits survive an upgrade.
- A skill carries only what a model gets *wrong* without it: our unguessable
  schemas, the places the design deliberately differs from the obvious
  (interpolation that is not Jinja2, `rag_service` a name not a URI, a failed
  SSE run returning 200, no cost column), and the load-time invariants.
- `tests/test_skills.py` is the drift guard: node types, node input types, eval
  matchers, `EvalCase`/`EvalSuite` keys and every environment variable a skill
  names are checked against the code. **Rename any of them and update the skill
  in the same commit** — a stale skill misleads a client's agent silently.
- User-facing docs: `docs/reference/skills.rst`.

## Database Migrations

- Alembic, two sets: `kavalai/migrations/agents/` and `kavalai/migrations/backoffice/`; the ORM models (`kavalai/db.py`, `kavalai/backoffice/db.py`) are the single source of truth. Both sets must apply on SQLite too (`tests/test_migrate_db.py` checks parity there as well): any ALTER goes through `op.batch_alter_table(..., schema=_target_schema())`, UUID columns are `uuid_column()` not `sa.UUID()`, and an unnamed constraint needs a `naming_convention` on the batch so SQLite can find it (backoffice revision 0002)
- Models are **schema-less**; the target schema is applied per-engine via `schema_translate_map` (`DatabaseManager.get_sessionmaker(..., schema=...)`). Library code never reads env vars — only entry-point `main()`s do
- New revision: change the models, then autogenerate against an empty scratch DB with the set's env (`config.attributes["connection"]`/`["schema"]`); parity tests in `tests/test_migrate_db.py` fail if models and revisions diverge
- Raw SQL bypasses `schema_translate_map` — qualify the schema explicitly (see `_translated_schema_prefix` in the agents initial revision, `SET search_path` in `PostgresRagService`). So does **reflection**: `op.batch_alter_table` reflects before altering, so pass the translated schema explicitly (`_target_schema()` in revision 0003) or the ALTER looks for the table in `public`
- Agents revision 0005 adds `model_call_stats.session_id` / `run_id` and composite indexes on `sessions`, `chat_messages` and `model_call_stats`, all created `IF NOT EXISTS` so an operator can build them beforehand with `CREATE INDEX CONCURRENTLY` under the same names; it drops the single-column indexes they replace and backfills `sessions.updated_at` from each session's last run. Data clean-ups (old embedding vectors in `model_call_stats.response_data`) are documented statements the operator runs, never part of a migration. `tests/test_migrate_db.py` drives Alembic to a named revision with `alembic.command` for such tests, since the runner only goes to head. Revision 0006 adds `runs.duration_seconds`, nullable and not backfilled; revision 0008 adds `model_call_stats.cache_write_prompt_tokens` likewise; revision 0009 adds the `cached_answers` table and `runs.cached` (`server_default` false and no Python-side default, so an older revision's seed insert through `Run.__table__` still works) / `runs.cache_source_run_id`
- Browser/Pyodide SQLite never runs Alembic: `DatabaseManager.init_sqlite*` uses `create_all` + a `PRAGMA user_version` stamp (`SQLITE_SCHEMA_VERSION`); bump it on schema changes so stale browser DBs are wiped and recreated

## Workflow Execution

1. A YAML definition is loaded (`WorkflowEngine.from_yaml_path`).
2. `SchemaParser` generates Pydantic models for workflow input/output.
3. The engine executes the tasks (prompts, tools) with pluggable `storage`/`task_logger` backends.
4. `AgentService` records sessions, runs, tasks and model-call stats in the agent database.

## Backoffice Security & Project Isolation

- Authentication is by password, by Google OAuth, or both (`kavalai/backoffice/server.py`). `KAVALAI_BO_SESSION_SECRET_KEY` is read once at import through `required_setting()` and the module refuses to import without it — no development fallback for the cookie key, deliberately. The session cookie is `Secure` unless `KAVALAI_BO_SESSION_COOKIE_SECURE=false` (`session_cookie_secure()`, read once at import; any value but true/false stops the start-up) — off is for plain-HTTP local development only, which is why `.env.example` and the test conftest set it. Google is optional: `google_oauth_settings()` returns `None` when neither `KAVALAI_BO_GOOGLE_CLIENT_ID` nor `KAVALAI_BO_GOOGLE_CLIENT_SECRET` is set (the Google routes then answer 404), refuses one without the other, and requires `KAVALAI_BO_FRONTEND_URL` only with them; `GET /auth/methods` tells the login page which to show. `tests/backoffice/conftest.py` fills in test values before the app is imported (the cookie setting off, because the test clients speak plain HTTP).
- Passwords: `POST /auth/login` (`{email, password}`; every failure is the same 401). `kavalai/backoffice/users.py` holds `hash_password` / `verify_password` (stdlib scrypt, `scrypt$n$r$p$salt$hash` in `users.password_hash`, backoffice revision 0005; `NULL` = OAuth-only user) and is the script that creates accounts — `python -m kavalai.backoffice.users add EMAIL [--admin] [--no-password]` / `set-password EMAIL`, the password prompted for or read with `--password-stdin`, never an argument. The hash never leaves the server: user endpoints answer through `public_user` (adds `has_password`) and take their body through `user_fields` (hashes `password`, drops a client-sent `password_hash`) — keep new user endpoints on both.
- A user's `picture` is loaded by every member who sees them, with their session cookie when it points at the backoffice, so `users.validate_picture_url` (via `server.checked_picture`, in `user_fields` and `profile_fields`) accepts only an absolute `https://` URL on a host other than the backoffice's (`backoffice_hosts`: request host, `Origin`, the frontend URL; any port), ≤ 2048 characters, and refuses anything a browser could parse differently from `urlsplit`. For the same reason **no state-changing route is a GET** — `/logout` and `rag/train-pca` are POSTs (the RAG page streams train-pca's SSE over `HttpClient`, not `EventSource`).
- Role-based access per project (`owner`, `viewer`); membership is verified on API calls.
- The last owner of a project cannot be removed or demoted.
- The backoffice manages multiple **projects**; each project points to its own agent database. `projects.db_type` is `postgresql` (default; `db_host`/`db_port`/`db_user`/`db_password`/`db_name`/`db_schema`) or `sqlite` (`db_name` is the file path, the rest ignored); `rag_schema` names the schema of the RAG collections when a deployment keeps them apart from the runtime tables (kavalapp: `agents_<mode>` and `rag_<mode>`), `NULL` meaning the agent schema; `read_only` (default on, backoffice revision 0004) makes `project_sessionmaker` ask `db_manager.get_sessionmaker(read_only=True)`, whose connections the database itself holds to reads (`default_transaction_read_only=on` on Postgres, `PRAGMA query_only` on SQLite, a separate cached engine per flag), and a form-built `Project(**data)` with `read_only=None` reads as read-only. `project_db_uri`/`project_sessionmaker`/`project_rag_schema`/`project_read_only` in `kavalai/backoffice/project_service.py` are the only readers of those fields, `project_fields` (`PROJECT_FIELDS`, checked against the model's columns by a test) is what a create/update/test-connection body may set — the projects page sends the listed project back, timestamps as strings included, and everything the server owns is dropped — and `rag_service_for_project` in `server.py` the only place a RAG service is built for a project — always `provision=False`, and `SqliteRagService(read_only=…)` follows the project — keep it that way. The backoffice never writes to a project's database; a feature that must would need the project switched to read-write first. The backoffice's own DB is `KAVALAI_BO_DB_URI`, Postgres or `sqlite:///file`; `tests/backoffice/conftest.py` runs the suite on both. Users have an `active_project_id` used as the default project; the sidebar's project switcher (`frontend/src/app/layout/shell.*`) sets it, and every page follows it.
- **Schema check** (`kavalai/backoffice/schema_status.py`): `agent_schema_status(session)` reads `alembic_version` of a project's agent database (a Core `table()`, so `schema_translate_map` applies) and compares it with `migrate_db.revisions("agents")[-1]` — `current` / `behind` / `ahead` (a revision this install does not know) / `unmigrated`; a SQLite file without Alembic goes by `PRAGMA user_version` against `SQLITE_SCHEMA_VERSION`. Served by `GET /projects/{id}/schema-status` and in the `schema` key of test-connection; `get_project_session` turns a failed query on a database that is not current into a 409 carrying the status message (`outdated_schema`) instead of the 503. The backoffice reports and never migrates. A new agents revision needs no change here.
- **Conversation analysis** (`kavalai/backoffice/analysis.py`, backoffice revision 0007: `project_analysis_settings`, `analysis_state`, `session_assessments`): a judge model (`JudgeVerdict`: sentiment, score, outcome, issues by turn, summary; `PROMPT_VERSION`) assesses idle conversations from their transcript and feedback, read from the project's database and stored in the backoffice's — `session_assessments.session_id` has no foreign key, and each pass removes assessments of deleted sessions. `AnalysisWorker` runs in the backoffice lifespan unless `KAVALAI_BO_ANALYSIS_WORKER=false`, leases each enabled project (`acquire_lease`, a conditional update on `analysis_state.locked_until`) and stops a pass at the first failed call. The key comes from `providers.client_options`. Cross-database filters (`matching_session_ids`, capped at `MAX_FILTER_SESSIONS`) become `session_ids` / `exclude_session_ids` of `summarise_sessions`. Endpoints: `GET`/`PUT /projects/{id}/analysis` (owners save), `POST …/analysis/sessions/{sid}` (owners; on demand), `GET …/analysis/summary`; `GET /agents/sessions/{id}` takes `sentiment`/`outcome`/`issue`/`analysed` and each row carries `assessment`, as do session details. Tests pass a `client_factory` (`(model, parameters, stats_receiver, options)`), never a real model.
- **Provider API keys** (`kavalai/backoffice/providers.py`, table `provider_credentials`, backoffice revision 0006) are the keys of the backoffice's *own* model calls (sentiment analysis), per project and provider (`PROVIDERS`: openai, anthropic, gemini, scaleway, ollama). Precedence: the project's stored key, then the backoffice process's own `OPENAI_API_KEY`/… (the client reads it itself when `client_options` returns no `api_key`). A key is sealed by `kavalai/backoffice/secrets.py` (`SecretBox`, AES-256-GCM, the project and provider as associated data, `key_id` for rotation) under `KAVALAI_BO_ENCRYPTION_KEY` (`…_PREVIOUS` decrypts only; `python -m kavalai.backoffice.secrets generate-key|rotate`); `server.SECRET_BOX` is `None` without it, and then storing a key is refused. Write-only like the database password: `GET /projects/{id}/providers` answers `provider_status` (`has_key`, `key_source` stored/environment, options); `PUT`/`DELETE …/providers/{provider}` are owners and administrators only, and an option marked `admin_only` (a base URL, the Ollama host — where the key is sent) administrators only.
- **The database password never leaves the server in a project.** Every project endpoint answers through `public_project` (`project_service.py`: every settable column but `db_password`, plus `has_password`), since every member, viewers included, receives it and the password would let them connect around their role and the read-only setting. `db_password` is write-only: `connection_fields` keeps the stored one when a body sends it empty or not at all (`None` clears it), and reuses it only while `CONNECTION_IDENTITY` (type, host, port, user, database) is unchanged — otherwise a 400 asks for it again, so whoever may edit the host cannot send the password elsewhere. `POST /projects/{id}/reveal-password` is the one way out: administrators only, logged. `POST /projects/test-connection/{id}` with a body tests unsaved settings (`merged_project`; owners only), without one the saved settings (any member); `new` is administrators only, since it makes the backoffice dial an address of the caller's choosing. Keep new project endpoints on `public_project`.
- `active_project_id` must always point at a project the user can still reach, or every project-scoped endpoint answers 403. `db.resolve_active_project_id()` repairs a stale value (falling back to another of the user's projects, or `None`) and runs on login and on `/user/get_details`; deleting a project or removing a member clears it, backed by `ON DELETE SET NULL` on the foreign key.

## Dangerous Commands

When the user denies a delete/remove or other destructive command, ask them to perform it manually rather than retrying.

## Tech Stack

- **Backend**: Python, FastAPI, SQLAlchemy (Async), Pydantic
- **Frontend**: Angular, the `ui/` component library (from the kavalapp console), Tailwind CSS for layout, Font Awesome
- **Database**: PostgreSQL (multiple schemas)
- **Workflows**: YAML definitions processed by `Workflow` class
- **Security**: `ruff`, `yamllint`, `bandit`, `gitleaks` pre-commit hooks

## Docker Commands

```bash
# Backoffice
docker run ... backoffice-migrations
docker run ... backoffice-server   # needs KAVALAI_BO_DB_URI, KAVALAI_BO_DB_SCHEMA

# Agent server
docker run ... agent-server        # needs KAVALAI_AGENT_WORKFLOW_PATH, KAVALAI_DB_URI, KAVALAI_DB_SCHEMA
# optional HTTP basic auth: KAVALAI_AGENT_BASIC_AUTH_USER, KAVALAI_AGENT_BASIC_AUTH_PASSWORD

# Migrations
docker run ... agent-migrations
```

`docker-compose.yml` holds only what local development and the tests use: `postgres_db`
(pgvector on 6543) and `crawl4ai` (`unclecode/crawl4ai`, REST API on 11235). There is no
Ollama service — `tests/llm_clients/test_ollama.py` starts its own container.
