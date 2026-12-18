# Environment variables

Read by the processes only — `python -m kavalai.server`,
`python -m kavalai.migrate_db`, `kavalai-eval`, the backoffice — and by the
client constructors that fall back to a provider key. Library code reads none
of them: the engine takes `default_llm_model` / `default_llm_parameters` as
arguments and a normalizer is installed with `set_default_normalizer`.

## Provider credentials

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | `OpenAIClient` and `openai/…` models |
| `GEMINI_API_KEY` | `GeminiClient` and `gemini/…` models |
| `ANTHROPIC_API_KEY` | `AnthropicClient` and `anthropic/…` models. Note the `_API_` — `ANTHROPIC_KEY` is **not** read |
| `SCW_SECRET_KEY` | Scaleway IAM secret key, for `scaleway/…` models and embeddings |
| `SCW_DEFAULT_PROJECT_ID` | Optional. The Scaleway project `scaleway/…` requests are billed to |
| `OLLAMA_HOST` | Ollama endpoint. Default `http://localhost:11434`. No key needed |
| `OPENAI_BASE_URL` | Read by the OpenAI SDK, not Kaval.AI: an OpenAI-compatible endpoint for `openai/…` models |
| `GOOGLE_API_KEY` | Read by the `google-genai` SDK, which prefers it over `GEMINI_API_KEY`. Kaval.AI reads only `GEMINI_API_KEY` |

Each client also accepts `api_key=` / `host=` directly, which wins over the
environment.

## Models

Read by `python -m kavalai.server` and, for the judge, by `kavalai-eval`.

| Variable | Description |
|---|---|
| `KAVALAI_DEFAULT_LLM_MODEL` | Model when a workflow and its nodes both omit `llm_model`, as `provider/model`. Passed to the engine as `default_llm_model` |
| `KAVALAI_LLM_TEMPERATURE` / `KAVALAI_LLM_TOP_P` / `KAVALAI_LLM_REASONING_EFFORT` / `KAVALAI_LLM_SERVICE_TIER` | Fleet-wide defaults for every model call, passed as `default_llm_parameters`. node `llm_kwargs` > graph `llm_kwargs` > these > provider defaults. Unset leaves the provider default |
| `KAVALAI_LLM_TIMEOUT_SECONDS` / `KAVALAI_LLM_STREAM_TIMEOUT_SECONDS` | Seconds before a call is abandoned (default `30`) and between streamed chunks (default twice the plain one) |
| `KAVALAI_EMBEDDING_NORMALIZER_YAML` | Path to a YAML file describing a custom `Normalizer`, installed at start-up with `set_default_normalizer` |
| `FASTEMBED_THREADS` | Thread count for local `fastembed` embedding |
| `FASTEMBED_CACHE_DIR` | Where `fastembed` caches models. Worth setting in a container so the model is not re-downloaded on every start |
| `KAVALAI_PROVIDER_MODULES` | Comma-separated modules the agent server imports before loading the workflow, so backends they register can be named from YAML. Every dotted registration is resolved afterwards, so a mistyped path fails at start-up rather than at the first request reaching that node |

There is no default *embedding* model variable: the model is always an
argument to `make_embedding_client`, the RAG services and the CSV indexer.

## Agent database

Read by `python -m kavalai.server` and `python -m kavalai.migrate_db agents`.

| Variable | Description |
|---|---|
| `KAVALAI_DB_URI` | e.g. `postgresql://user:pass@host:5432/kavalai` |
| `KAVALAI_DB_SCHEMA` | Schema holding the runtime tables. Default `public`; `agents` by convention |
| `KAVALAI_RAG_MODEL` | Embedding model of the `default` RAG service. Setting it registers that service without a setup module |
| `KAVALAI_RAG_URI` | Where that index lives, as a database URI. Required with `KAVALAI_RAG_MODEL`; never assumed to be the agent database |
| `KAVALAI_RAG_SCHEMA` | Schema of the RAG tables. Optional |
| `KAVALAI_DB_POOL_SIZE` | SQLAlchemy pool size. Default `0` |
| `KAVALAI_DB_MAX_OVERFLOW` | Pool overflow. Default `0` |
| `KAVALAI_SQL_ECHO` | Log every SQL statement. Default `false`. Useful once, noisy always |

## Agent server

| Variable | Description |
|---|---|
| `KAVALAI_AGENT_WORKFLOW_PATH` | Path to the workflow YAML to serve. **Required** |
| `KAVALAI_AGENT_SETUP_MODULE` | Module imported before the workflow loads — a dotted name or a `.py` path. Registers the `python://` tools and named RAG services the workflow refers to. A workflow with a `rag_query` node naming a registered service **cannot be built without it** |
| `KAVALAI_AGENT_HOST` | Bind address. Default `0.0.0.0` |
| `KAVALAI_AGENT_PORT` | Port. Default `10000` |
| `KAVALAI_AGENT_BASIC_AUTH_USER` | Basic-auth username. Auth is enabled only when **both** this and the password are set |
| `KAVALAI_AGENT_BASIC_AUTH_PASSWORD` | Basic-auth password |
| `KAVALAI_AGENT_OTEL` | Export every run to OpenTelemetry over OTLP/HTTP (a trace per run, token and latency histograms). Default `false`. Needs `kavalai[otel]` |
| `KAVALAI_AGENT_OTEL_CAPTURE_CONTENT` | Attach each model call's request and response to its span. Default `false` — spans carry no prompt or answer otherwise |
| `KAVALAI_AGENT_ANSWER_CACHE` | Where cached answers are kept: a registered answer-cache name (`memory`) or a URI whose scheme is one. Unset → the agent database |
| `KAVALAI_AGENT_CACHE_TTL_SECONDS` | Default lifetime of a cached answer. Unset → none, and `store_cache` without `cache_ttl` is refused |
| `KAVALAI_AGENT_CACHE_CONTROLS` | Let requests set `use_cache` / `store_cache` / `cache_ttl` / `cache_scope` / `cache_global` / `cache_key`. Default `false` → such a request gets 403. Only behind authentication |
| `KAVALAI_AGENT_FEEDBACK_ATTACHMENTS` | Accept image attachments (`data:` URLs of PNG, JPEG, WebP or GIF) on `POST /feedback`. Default `false` — a public chat would otherwise let anyone store images in the agent database |
| `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_HEADERS` | Read by the OpenTelemetry SDK, not Kaval.AI: where the exporters send and the headers they send. Per-signal forms (`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, `OTEL_EXPORTER_OTLP_METRICS_HEADERS`) take precedence |
| `OTEL_SERVICE_NAME` | Read by the OpenTelemetry SDK: the service name on every span and metric. The workflow's name when unset |

## Backoffice

| Variable | Description |
|---|---|
| `KAVALAI_BO_DB_URI` | The backoffice's **own** database — separate from any agent database |
| `KAVALAI_BO_DB_SCHEMA` | Schema for the backoffice tables |
| `KAVALAI_BO_HOST` | Interface `python -m kavalai.backoffice.server` binds to. Default `127.0.0.1` |
| `KAVALAI_BO_PORT` | Port. Default `12800` |
| `KAVALAI_BO_GOOGLE_CLIENT_ID` / `KAVALAI_BO_GOOGLE_CLIENT_SECRET` | Google OAuth sign-in. **Optional** — set both or neither; with neither, users sign in with a password only (`python -m kavalai.backoffice.users add EMAIL --admin` creates one) |
| `KAVALAI_BO_SESSION_SECRET_KEY` | Signing key for session cookies. **Required, no development fallback** — the backoffice refuses to start without it |
| `KAVALAI_BO_ENCRYPTION_KEY` | Key (32 bytes, base64; `python -m kavalai.backoffice.secrets generate-key`) the provider API keys stored in the backoffice are encrypted with. Optional: without it keys cannot be stored and the backoffice's own `OPENAI_API_KEY` etc. apply. **Not** the session key |
| `KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS` | Earlier encryption keys, comma-separated, read-only while `python -m kavalai.backoffice.secrets rotate` re-encrypts |
| `KAVALAI_BO_ANALYSIS_WORKER` | Whether the backoffice process runs the conversation-analysis worker. Default `true`; a per-project lease keeps replicas apart |
| `KAVALAI_BO_SESSION_COOKIE_SECURE` | Whether the session cookie is `Secure` (sent over HTTPS only). Default `true`; set `false` **only** for a backoffice on plain HTTP (local development) — there a browser refuses a `Secure` cookie and sign-in does not hold |
| `KAVALAI_BO_FRONTEND_URL` | Where a completed Google sign-in is redirected to. Required only with the Google client |

## Tools

| Variable | Description |
|---|---|
| `KAVALAI_TOR_PROXY_HOST` / `KAVALAI_TOR_PROXY_PORT` | Tor proxy used by `http_request(use_proxy=True)`. Default `localhost` / `8118` |

## A worked `.env` for local development

```bash
# Provider
OPENAI_API_KEY=sk-...
KAVALAI_DEFAULT_LLM_MODEL=openai/gpt-5.6-luna

# Agent database (runtime tables)
KAVALAI_DB_URI=postgresql://kavalai:kavalai@localhost:5432/kavalai
KAVALAI_DB_SCHEMA=agents

# Agent server
KAVALAI_AGENT_WORKFLOW_PATH=support_agent.yaml
KAVALAI_AGENT_PORT=10000

# Backoffice (its own database)
KAVALAI_BO_DB_URI=postgresql://kavalai:kavalai@localhost:5432/kavalai
KAVALAI_BO_DB_SCHEMA=backoffice
KAVALAI_BO_SESSION_SECRET_KEY=change-me
# Plain HTTP on localhost; leave unset behind HTTPS
KAVALAI_BO_SESSION_COOKIE_SECURE=false
# Optional: Google sign-in beside passwords
KAVALAI_BO_GOOGLE_CLIENT_ID=...
KAVALAI_BO_GOOGLE_CLIENT_SECRET=...
KAVALAI_BO_FRONTEND_URL=http://localhost:8400
```

Keep `.env` out of source control and prefer a secret store in production.
