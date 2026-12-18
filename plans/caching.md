# Caching in Kaval.AI — research notes

Status: research only, nothing is implemented. Written 2026-12-18 against
`main` at `e2e684f` and revised the same day to the design decisions recorded
in section 9. Provider facts were checked against the providers' current
documentation on that date; where a source could not be read it is marked
*unverified*.

## 1. Summary

"Caching" covers three separate mechanisms. They save different things and
belong in different places, so they are treated separately below.

| Layer | What is reused | Saves | Today in Kaval.AI |
|---|---|---|---|
| **A. Answer cache** | The output of a whole run | Nearly all latency and all tokens | Absent |
| **B. Step cache** | The result of one tool call, function node or RAG query | The slow data access, not the model time | Absent (only `crawl_url` uses crawl4ai's own cache) |
| **C. Provider prompt cache** | The model's processing of a repeated prompt *prefix* | Input cost (50–97 %) and time to first token on long prompts | Read counts are recorded; nothing is done to obtain hits, and Claude never caches |

Findings:

1. **Precomputing answers and caching them on arrival are one mechanism.**
   Both read the same store; they differ only in who writes to it and when.
   The library needs the store and a few run parameters. What is precomputed,
   and when, is a script the library user writes.
2. **A cache hit is an ordinary run.** The engine creates the session, run and
   chat rows before the graph is walked (`kavalai/workflow/engine.py:1249-1281`).
   A hit keeps all of that — its own run id, counted like any other run —
   skips the walk, and records that the answer was cached and which run
   produced it. The result returned to the caller says so as well.
3. **The library decides little; the caller decides the rest.** The key is the
   workflow, a scope and the input — or a key the caller supplies in place of
   the input. Freshness is a time-to-live, because the library cannot observe
   when the underlying data changes. Whether a workflow is safe to cache — no
   side effects, no dependence on the conversation — is not detectable
   either, so reading and storing are requested per call and are off by
   default.
4. **The store is an adapter, and the agent database is the default one.**
   The run that records a hit is written to the agent database wherever the
   entries live, so a faster store shortens a hit only marginally. The
   database keeps a deployment to one service and keeps entries visible to
   the backoffice; Redis and similar stores fit behind a three-method
   interface (3.5).
5. **Provider prompt caching has real gaps** (section 5). The largest: the
   Anthropic client never requests caching; the default agent templates place
   per-request text ahead of the stable text, which defeats prefix caching on
   every provider; and the token accounting would become wrong for Claude the
   moment caching is switched on.
6. **For latency, layer A is the lever.** Prompt caching lowers cost and time
   to first token for prompts above roughly 1 000–4 000 tokens; it does not
   shorten generation. Most prompts in the examples are below the providers'
   minimum cacheable length.

Recommended order: fix the prompt-cache accounting and layout first (small,
and it makes every later measurement trustworthy), then the answer cache, then
step caching if the data access is still the slow part.

## 2. What exists today

- `model_call_stats.cached_prompt_tokens` and `reasoning_tokens` exist (agents
  revision 0003) and are shown on the Model Calls page.
- OpenAI (`openai_client.py:179`), Gemini (`gemini_client.py:163`) and Scaleway
  (`scaleway_client.py:212`) copy the provider's cached-read count. Ollama
  reports none.
- No client sends any cache parameter. `LlmClientParameters`
  (`base_client.py:29-54`) has no cache field, and `llm_kwargs` refuses unknown
  keys at load, so nothing can be set from YAML either.
- There is no answer cache, no tool-result cache and no embedding cache for
  repeated RAG queries.
- `runs` has no field that could mark a served-from-cache run other than the
  free-form `context` JSON.

## 3. Layer A — the answer cache

### 3.1 The use case

Some inputs recur: the same request, for the same user, over data that changes
slowly — refreshed on a schedule, for instance. Each repetition costs a full
run. There are two ways to avoid it, and they share everything but the writer:

| | Precomputed | On arrival |
|---|---|---|
| Who writes the entry | A script, ahead of demand | The first request that misses |
| First request after the data changes | Fast | Pays full latency |
| Needs the inputs in advance | Yes | No |
| Cost | Every precomputed input, used or not | Only inputs actually sent |

Precomputation is not a library feature. The library offers the parameters
below; a script that calls the workflow with `store_cache=True` for whatever
inputs it chooses, whenever it chooses, is the precompute job. The library
ships no job, no input-list format and no scheduler.

### 3.2 Run parameters

Arguments of `run()` / `run_stream()`, beside `templates=` and `timeout=`:

| Parameter | Default | Effect |
|---|---|---|
| `store_cache` | `False` | After a successful walk, store the output under the key, replacing any entry there |
| `cache_ttl` | Engine default | Lifetime of the entry this run writes |
| `use_cache` | `False` | Look the key up before the walk; an unexpired entry is served and the walk is skipped |
| `cache_scope` | The run's `external_id` | Whose entries the run reads and writes: one `external_id`'s, or everyone's (3.3) |
| `cache_key` | The run's input | A value of the caller's choosing that stands in for the input in the key (3.3) |

The read switch is separate from the write switch because the two useful
writers need different behaviour on an existing entry:

| `use_cache` | `store_cache` | Behaviour | Use |
|---|---|---|---|
| off | off | Ordinary run; the cache is not touched | Default |
| on | off | Serve a stored entry; on a miss run normally and store nothing | Serving precomputed answers |
| off | on | Always execute, then overwrite the entry | The precompute script, and the refresh after the data changes |
| on | on | Serve a stored entry; on a miss execute and store | Caching on arrival |

With a single switch, a script that re-stores an input would be answered from
the entry it is meant to replace, and caching on arrival could not be
expressed.

`cache_ttl` is fixed when the entry is written (`expires_at`). The precedence
is the call argument, then an engine default (`WorkflowEngine(cache_ttl=…)`,
which `kavalai/server.py` can fill from an environment variable). Storing with
neither should be refused rather than given a built-in lifetime: no one value
suits both data that changes hourly and data that changes monthly, and a wrong
guess is silent.

The parameters need a store (3.5). On an engine that has neither a store nor
an `AgentService` to build the default one from they raise, in keeping with
the rest of the library — a parameter that is silently ignored is a run that
was not cached when the caller believed it was.

**Over HTTP.** A request field for `store_cache` lets any client that can
reach the route write entries, and `external_id` — the default scope — is
itself chosen by the client. The recommendation is that `AgentRequest` gains
the optional fields but the router honours them only when the host asks
(`create_agent_router(cache_controls=True)`), and refuses them otherwise. A
host with its own route passes the arguments itself after its admission
checks. A precompute script then either builds the engine in Python or calls
a server on which the controls are enabled behind authentication.

### 3.3 The key

| Component | Why | Where it comes from |
|---|---|---|
| Agent and workflow fingerprint | A changed prompt, model or `llm_kwargs` gives a different answer | Hash of `graph.model_dump()` plus the per-run `templates=` values. A deploy then invalidates by itself, and entries have to be stored again |
| Scope | Two users must not share an answer built from one user's data | `cache_scope`, by default the run's `external_id` |
| Canonical input | What was asked | `json.dumps(…, sort_keys=True)` of the validated input, so that defaults are filled in — or of `cache_key` when the caller passes one |

The engine hashes the four into one fixed-length string (SHA-256, hex). A
store only ever sees that string, so no adapter can build a key wrongly and
the key fits any store's length limit.

There is no data version in the key. The library cannot tell when the data
behind a tool or a RAG collection changed, so freshness is the TTL, and a
caller that knows the data changed stores again.

**Scope.** `external_id` is what hosts commonly set to the user's identity,
which makes it the natural default. It has a second role, however: it selects
the session. `initialize_workflow_run` continues the agent's most recent
session carrying that id (`kavalai/agent_service.py:1037-1048`). A script that
precomputes under a user's own `external_id` therefore writes its runs into
that user's conversation: they appear there in the backoffice, they count as
that user's interactions, and — where a node reads history — each one becomes
history for the next, so the stored answers depend on the order of the script.

`cache_scope` separates the two roles. The script runs under an `external_id`
of its own (a prefix of its choosing, which the Conversations page can leave
out the way it leaves out `eval:`) and names the user in `cache_scope`; the
user's request carries only its `external_id`, and the scope defaults to it.

A scope takes one of two forms:

- **An `external_id`** — a string in the same namespace as the session key,
  so a script's `cache_scope="<id>"` and a request's `external_id="<id>"`
  meet at the same entry.
- **Global** — one set of entries for every caller of the agent, for answers
  that do not depend on who asks. It is a constant of the library
  (`GLOBAL_SCOPE`), not a reserved string, and the kind of scope is hashed
  into the key, so no `external_id` can collide with it.

A run with neither a scope nor an `external_id` should refuse the cache
parameters instead of falling back to the global scope: sharing by accident
is the failure with the worst consequence, so global is always asked for.

**Custom keys.** `cache_key` replaces the input component of the key with a
value the caller supplies — any JSON-serialisable value, canonicalised and
hashed like the input. It is a small change: the key is derived in one
function, and the argument substitutes one of that function's inputs. The
agent, the workflow fingerprint and the scope stay in the key, so a custom
key cannot serve another user's entry or an answer written by an older
prompt.

It covers two needs with one argument:

- **A narrower key.** The input carries a field that does not affect the
  answer (a request timestamp, a display preference); the caller passes the
  fields that do.
- **A wider key.** Something outside the input determines the answer. A host
  that *does* know the version of its data — the date of the last load — puts
  it in the key (`cache_key={"input": data, "loaded": "2026-12-18"}`), and
  entries stop matching the moment the data changes. This is the data-version
  key the library cannot provide by itself, supplied by the party that can.

The hazard is a key that leaves out something the answer depends on: two
different inputs then share an entry. To keep that diagnosable, an entry
records the input of the run that produced it, and the hit's task row shows
the key it was served under beside the hit's own input.

Because one value replaces the input rather than extending it, a caller that
wants the input in the key includes it. Replacing is the more general of the
two forms — extending cannot express the narrower key.

### 3.4 What a hit records

1. `initialize_workflow_run` and the user `chat_messages` row, exactly as now.
   The hit has a run id of its own and lands in the session an uncached
   request would have landed in — never the ids of the run that produced the
   entry. Runs per day, sessions and durations therefore count hits like any
   other interaction.
2. Look up the key. On a hit, skip the walk.
3. Write one `tasks` row with `node_type = "cache"`, whose output is the
   entry's metadata (key, scope, age, expiry, source run id). The task
   debugger then shows a one-step run that says what happened.
4. `update_run` with the stored `output_data` and the real `duration_seconds`
   (milliseconds); add the assistant chat message, so later turns of the
   session see the answer in their history.
5. Emit `workflow_started` and `workflow_completed`. No `model_call_stats`
   rows are written — the run cost no tokens, and the totals stay honest.

How the run is marked:

| Option | Cost | Limits |
|---|---|---|
| `runs.context["cache"] = {...}` | No migration | Not indexable; filtering and counting need a JSON scan |
| Column `runs.cache_source_run_id` (nullable UUID, indexed, **no foreign key**) | An agents revision and a `SQLITE_SCHEMA_VERSION` bump | None — the sessions list can filter, `get_daily_stats` can report a hit rate |

The column is recommended. It carries no foreign key, for the reason
`model_call_stats.run_id` has none: an entry may outlive the run that produced
it. The entry holds its own copy of the output, so serving does not depend on
the source run. In the backoffice a cached run shows a "served from cache"
badge and a link to the source run, which has the full task and model-call
trace; once retention has purged that run, the id is shown without a link.

**What the caller is told.** Every result states whether it was cached:
`WorkflowState.cached`, a `cached` field on the `workflow_completed` event,
and `cached` in the `/run_agent` response beside `run_id`. The field passes
`public_events`. Whether an end user is shown it is the host's decision; the
chat widget needs no change, since it takes the reply from
`workflow_completed` (`kavalai/widget/kaval-chatbot.js:676`), and displays
nothing about the cache unless the host adds it.

**Feedback.** The cache and feedback are independent. Feedback on a cached
answer is recorded against the hit's own run, as for any run; the cache never
reads it, and a down-vote neither evicts nor flags an entry.

### 3.5 Storage

**What a store holds.** A store maps a key to an entry: the output and a
little metadata. It does not hold the record of a hit. The run row, its
`cache_source_run_id`, the cache task row and the chat messages are written
to the agent database by the engine, whichever store is in use. Two things
follow:

- Debugging a cached run in the backoffice works the same with every store.
- A hit already costs several writes to the agent database
  (`initialize_workflow_run`, the chat messages, `update_run`). The lookup is
  a small part of a hit's latency, so the choice between stores is mainly
  about operation, not speed.

**Options compared.**

| | Agent database (PostgreSQL, SQLite) | Process memory | Redis / Valkey | Memcached |
|---|---|---|---|---|
| Extra service to run | None | None | One | One |
| Survives a restart or deploy | Yes | No | Only with persistence configured | No |
| Shared by replicas, workers and a separate script | Yes (SQLite: on one host) | No | Yes | Yes |
| Expiry | `expires_at` column and a purge | Checked on read | Native | Native |
| Bounded size | Grows until purged | Needs a cap in the adapter | `maxmemory` and an eviction policy | Built-in LRU; 1 MB per item by default |
| Entries listed in the backoffice | Yes | No | No | No |
| Delete one scope's entries | One statement | A scan | An index the adapter must keep | Not possible — keys cannot be enumerated |
| Lookup | One indexed query | In process | One network round trip | One network round trip |

*Agent database.* A deployment stays one service: runs, RAG collections and
the cache in one PostgreSQL schema or one SQLite file, covered by the backup
and access control that already exist. Entries are durable, shared by every
replica, and visible to the backoffice, which can list them beside the runs
they came from. Erasure and the removal of a superseded workflow's entries
are SQL. The costs: there is no native expiry, so expired rows stay until a
purge runs; each stored answer is a write on the primary database; and SQLite
admits one writer at a time, so a script storing into the file a server is
using waits its turn.

*Process memory.* Nothing to deploy and nothing to configure — the right
store for tests, notebooks, single-process demonstrations and the in-browser
build. It is a poor fit for precomputation: a script in another process fills
its own memory, not the server's, so entries reach the server only if the
script calls that one server over HTTP, and every restart empties the store.
With several workers each has its own. Size needs a cap.

*Redis or Valkey.* Native expiry and eviction, shared by every replica, and
cache writes kept off the database. The price is a second service to deploy,
secure and monitor, which gives up the single-database deployment. Durability
is a configuration choice, and a flush loses every precomputed entry. Entries
are outside the project database and therefore not listed in the backoffice —
hits are still fully recorded there. Deleting one scope's entries requires
the adapter to maintain an index, and the answers, which are user data, sit
in a second system with its own access control and retention.

*Memcached.* The weakest fit: no persistence, no way to enumerate keys — so
no deletion by scope and no listing — and a default limit of 1 MB per item.
It suits only caching on arrival where losing every entry is harmless.

**Recommendation.** The agent database is the default: when no store is
passed, the engine builds one over its `AgentService`, so a deployment that
has a database has a cache without further configuration. A memory adapter
ships as well, for tests and single-process use. No Redis or Memcached
adapter ships; the interface below keeps one to a short class in the
deployment that needs it.

**The adapter interface.** Proposed, in a module that imports only Pydantic
so that it loads under Pyodide:

```python
class CachedAnswer(BaseModel):
    output_data: dict[str, Any]
    input_data: dict[str, Any] | None = None
    agent_name: str
    scope: str | None  # None is the global scope
    fingerprint: str
    source_run_id: UUID | None = None
    created_at: datetime
    expires_at: datetime


class BaseAnswerCache(ABC):
    capabilities: frozenset[str] = frozenset()

    @abstractmethod
    async def get(self, key: str) -> CachedAnswer | None:
        """The entry stored under ``key``, or None."""

    @abstractmethod
    async def set(self, key: str, entry: CachedAnswer) -> None:
        """Store ``entry`` under ``key``, replacing any entry there."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Remove the entry under ``key``; a missing key is not an error."""
```

What keeps an adapter small:

1. **Three required methods over an opaque key and one value.** The key is
   the engine's hash; the value is one model, so a key-value adapter stores
   `entry.model_dump_json()` and reads it back with `model_validate_json`. A
   Redis adapter is a `GET`, a `SET` with an expiry and a `DEL`.
2. **Correctness does not depend on the adapter.** The engine builds the key,
   decides what is stored, and checks `expires_at` on every entry it reads.
   An adapter may pass the remaining lifetime to its store's native expiry to
   reclaim space, but an adapter that never expires anything is still
   correct.
3. **Failures are the engine's concern.** A `get` that raises is a miss and a
   `set` that raises stores nothing; both are logged and the run succeeds. A
   cache outage costs latency, not availability, and an adapter needs no
   error handling of its own.
4. **Optional methods are declared, not assumed** — the `capabilities` /
   `supports()` convention of `BaseRagService` (`kavalai/rag/base.py:108`):
   `delete_scope(agent_name, scope)` for erasure, `purge_expired()` for
   stores without native expiry, `list_entries(…)` for inspection. A caller
   asks before calling; the database adapter implements all three.
5. **A conformance check ships with the library.** One contract test runs
   against every shipped adapter, in the manner of
   `tests/rag/test_conformance.py`, and is exposed from `kavalai.testing`
   (`check_answer_cache(cache)`), so the author of a custom adapter verifies
   it with one call in their own suite.

Wiring follows the RAG services. `WorkflowEngine(answer_cache=…)` takes an
instance; it is engine-level state, opened and released with the engine's
`connect()` / `aclose()` through optional hooks that do nothing by default.
For the server entry point, a registry entry in the manner of
`register_rag_service` (`register_answer_cache("redis",
"mycorp.caching.RedisAnswerCache")`, a dotted path imported on first use) and
one URI whose scheme selects the registration let a deployment change stores
without code. The engine itself reads no environment variable.

**The two shipped adapters.**

- `DatabaseAnswerCache` — one table in the agent database, written through
  `AgentService` like every other runtime record (for example
  `cached_answers`): the agent, the key (unique per agent, so storing is an
  upsert), the scope and the workflow fingerprint as columns of their own,
  the input and output, the source run id (no foreign key), `created_at` and
  `expires_at`. Expired rows are removed by a purge method in the manner of
  `purge_sessions`, never on the read path; `purge_sessions` itself leaves
  the table alone, since an entry's lifetime is its TTL. The backoffice opens
  project databases read-only, so it lists entries but does not remove them;
  removal belongs to the agent server, the same division as feedback.
- `MemoryAnswerCache(max_entries=…)` — a dictionary with a size cap, in the
  base install.

### 3.6 Where it belongs

Three placements were considered against `docs/tutorials/architecture.rst`.

- **In the engine (recommended).** The run is created and recorded inside
  `run_stream`, and "`run_stream()` is the only execution path" — a cache
  placed anywhere else either cannot record a run or duplicates the
  recording. Caching is a property of a call, not of the graph, so nothing
  enters the workflow document; the only change in `workflow/models.py` is
  the `cached` field of the stream event. The store is passed to the engine
  (`answer_cache=`, 3.5) and is engine-level state, like the RAG services.
- **In the host's own route.** Possible today without library changes: the
  host checks its own store and, on a hit, calls `initialize_workflow_run`,
  `add_chat_message` and `update_run` itself and answers through
  `sse_response`. Suitable for a prototype to measure hit rates; it duplicates
  recording logic the engine owns.
- **In front of the server (HTTP proxy, CDN).** Rejected: hits never reach the
  agent database, so they are invisible in the backoffice.

### 3.7 Matching

Exact matching on the canonical input only. Similarity matching (an embedding
above a threshold) raises the hit rate and introduces wrong answers that look
like successes: the published evidence is that correct and incorrect hits
overlap in similarity, so no single threshold separates them (vCache, arXiv
2502.03771). A host that wants differently worded inputs to share an entry
maps them onto one canonical input before the call — in its own code or in a
workflow step — where the mapping is visible and testable.

### 3.8 Left to the caller

The library does not detect the following. `store_cache` is off by default for
that reason, and the documentation of the feature has to state each plainly.

- **Side effects.** A hit skips every node, including function nodes and
  tools that write. A workflow that records something
  (`examples/bakery` stores an order) answers from the cache without recording
  it.
- **History.** The key does not contain the conversation. `use_history`
  defaults to true on `llm` and `agent` nodes, so an entry stored from a run
  inside a conversation may reflect earlier turns, and an entry is served
  whatever was said before. Storing from a session with no earlier messages
  — which a script with its own `external_id` per input gets for nothing — and
  setting `use_cache` only on requests that stand on their own avoids both.
- **Freshness.** Until its TTL ends, an entry is served even if the data has
  changed. Storing again replaces it.
- **Personal data.** An entry is a copy of output data. An erasure request
  has to cover the cache table; the scope column makes that one delete.
- **A wrong answer.** It is repeated until the entry expires, is stored again
  or is deleted.

Handled by the library regardless: only a successful run is stored — never a
failed, timed-out or truncated one; `kavalai-eval` sets none of the
parameters, so an evaluation always grades a real run.

Two smaller points. A cached reply arrives whole instead of streaming, which
is visible to the user. And with both switches on, identical requests that
miss at the same moment each execute; a per-key lock in the process removes
that if it proves to matter.

## 4. Layer B — step caching

If the model call is fast but the tool behind it is slow (a query against a
large database), caching the tool result keeps the answer freshly written
while removing most of the wait. Two forms fit the code:

- A `cache:` setting on `function` and `rag_query` nodes, keyed on the node's
  resolved inputs, with a TTL. A hit still writes the task row, marked as
  cached.
- A TTL cache inside `FunctionKernel` for tools the author registers as
  read-only, which also covers an agent's tool calls. It is engine-level
  state, like the MCP sessions.

Unlike layer A this is a property of the graph and of the tool registration,
so it does belong in the workflow document, and a registration flag such as
`read_only=True` is where the author states what the library cannot detect.

This layer is a second step. It matters where inputs vary — so layer A misses
— but the underlying queries repeat.

## 5. Layer C — provider prompt caching

### 5.1 How the providers behave (December 2026)

| Provider | Enabled how | Minimum prefix | Read price | Write price | Lifetime | Usage fields |
|---|---|---|---|---|---|---|
| Anthropic | **Only on request**: `cache_control` on a block (up to 4), or one top-level `cache_control` that marks the last block | 512 tokens on the current models; 1 024 on Sonnet 5 / Opus 4.8; 4 096 on Haiku 4.5 | 0.1× input (0.05× Opus 5.5 / Sonnet 5.5) | 1.25× (5 min), 2× (1 h) | 5 min or 1 h, refreshed by each read | `cache_read_input_tokens`, `cache_creation_input_tokens`; `input_tokens` **excludes** both |
| OpenAI | Automatic | 1 024 on GPT-5.6 and later; varies before | 0.1× (0.05× on some GPT-6 models) | 1.25× (30 min) or 2.5× (12 h) on GPT-5.6 and later; none before | `prompt_cache_options.ttl` `30m` / `12h`; older models `prompt_cache_retention` | `cached_tokens`, `cache_write_tokens`, both **inside** `input_tokens` |
| Gemini | Implicit on 2.5 and later. Explicit cache objects on 2.5 / 3.x only, not Gemini 4 | 4 096 on current models | 90 % off (3.x), 95 % off (4) | None today; 1.25× on Gemini 4 from 2027-01-12 | Best effort, up to 24 h | `cached_content_token_count`, inside `prompt_token_count` |
| Scaleway | Implicit, model-dependent (*unverified*) | — | Separate cached rate on some models | — | — | `prompt_tokens_details.cached_tokens` when present |
| Ollama | KV-cache reuse of a shared prefix while the model stays loaded (*unverified*) | — | — | — | `keep_alive`, 5 min default | None |

Every provider matches a **prefix**: the request must be byte-identical from
the start up to the cached point. The model, the tool list, the reasoning
effort and the structured-output schema are part of that prefix. A stable
prompt with one changing value near the top caches nothing after that value.

### 5.2 Gaps

In order of effect.

**G1. Claude calls never cache.** `AnthropicClient` builds the request without
any `cache_control` (`anthropic_client.py:96-106`), and Anthropic caches
nothing unless asked. The installed SDK (0.120.2) accepts the top-level
parameter on `messages.stream`.

**G2. The agent templates put the changing text first.**
`default_prompt_template.j2` renders `Prompt: {{ prompt }}` and the context
variables on lines 3–8, *before* the tool descriptions and the tool-calling
instructions — the large, stable part. Across runs the shared prefix is
therefore one sentence. Moving the tools and instructions above the prompt
and variables makes them cacheable across every run of the node, on every
provider.

**G3. The step trace is re-billed on every step.**
`default_step_template.j2` writes `current_step=N` ahead of
`[STEPS EXECUTED SO FAR]`. The counter changes each step, so the trace behind
it never matches, and an agent pays full price for step 1's tool output
again on every later step. Placing the planning data after the trace makes the
trace append-only. On OpenAI and Gemini that is sufficient. On Anthropic a
cache point sits on a block boundary, so the trace must also be sent as one
block per step (or one message per step) for earlier steps to be read back.

**G4. `llm` nodes put per-turn inputs ahead of the history.** `make_prompt`
appends `INPUT DATA:` to the system message (`engine.py:209-219`), and the
history follows (`engine.py:518-519`). In a RAG chat the inputs are the hits
and the user message, which change every turn, so the conversation after them
never caches. The cache-friendly order is stable instructions, then history,
then this turn's inputs. Changing it alters what the model reads, so it needs
an evaluation run (`examples/green_village`) before and after.

**G5. Prompt authors interpolate at the top.** For example
`examples/bakery/assistant.yaml:88` places the sender and subject on the
second line of the prompt. This is an authoring matter: a short section in
the workflow guide and the `kavalai-workflows` skill ("stable text first,
`{{ … }}` last") is the remedy.

**G6. The history window slides one message at a time.** Once a session
exceeds `history_limit` (50) or `history_max_chars`, each turn drops the
oldest message, so the front of the history changes on every request and
nothing behind it matches. Dropping in blocks — trim to 30 when 50 is
reached — keeps the prefix stable between trims.

**G7. The Anthropic accounting becomes wrong when caching is switched on.**
The client records `prompt_tokens = usage.input_tokens`, which on Anthropic is
only the *uncached remainder*, and sets `cached_prompt_tokens` to reads plus
writes (`anthropic_client.py:153-159`). With caching active:

- `prompt_tokens` under-reports the prompt, and by more the better the cache
  works;
- `ModelCallStat` documents `cached_prompt_tokens` as a subset of
  `prompt_tokens` (`base_client.py:104`), which no longer holds;
- the formula in `docs/guides/observability.rst:109`
  (`fresh = prompt_tokens - cached_prompt_tokens`) goes negative;
- OpenTelemetry reports writes as `gen_ai.usage.cache_read.input_tokens`
  (`otel.py:380`).

It is dormant only because of G1. The two must be fixed together:
`prompt_tokens` should mean total input on every provider (for Anthropic,
`input_tokens + cache_read + cache_creation`).

**G8. Cache writes are not recorded anywhere.** There is one column, for
reads. Writes are billed at 1.25–2.5× on Anthropic and on OpenAI GPT-5.6 and
later, and on Gemini 4 from January 2027. Without the count, a prompt that
writes on every call and never reads — which costs *more* than no caching —
looks the same as a healthy one. A second column (`cache_write_prompt_tokens`)
is needed in `ModelCallStat`, `model_call_stats` (a migration), the SQLite
task logger, the OTel attributes (`gen_ai.usage.cache_creation.input_tokens`)
and the Model Calls page. The installed OpenAI SDK (2.41.1) predates
`cache_write_tokens` and `prompt_cache_options`; it needs an upgrade.

**G9. The run summary omits cached tokens.** `TokenAccumulator.summary()`
(`workflow/tasklog/base.py:391-398`) returns prompt, completion and total
only, so `workflow_completed.token_usage` and a run's totals cannot show a
hit rate.

**G10. No cache controls can be set.** `LlmClientParameters` has no field for
prompt caching, so neither YAML nor the fleet defaults can ask for it. The
remedy is one provider-neutral setting, described in 5.3.

**G11. Nothing checks that caching works.** A cache that stops hitting raises
no error; the bill grows. One integration smoke test per provider — the same
long prompt twice, assert cached tokens on the second call — would catch a
regression in prompt assembly.

**G12. Minor.** Gemini explicit cache objects are unsupported; implicit
caching makes that acceptable, and Gemini 4 has no explicit caching. Ollama's
`keep_alive` cannot be set. Pre-warming (Anthropic `max_tokens: 0`, OpenAI
`prompt_cache_options.prewarm`) is unsupported and is worth adding only if
time to first token after idle periods turns out to matter.

### 5.3 One setting for every provider

Prompt caching is controlled the way reasoning effort is: one field of
`LlmClientParameters`, set once, which each client sends under its
provider's own parameter. The field is `prompt_cache`.

| `prompt_cache` | Anthropic | OpenAI | Gemini | Scaleway | Ollama |
|---|---|---|---|---|---|
| unset, or `none` | Nothing sent — **no caching** | Nothing sent — automatic, default lifetime | Implicit | Implicit | Prefix reuse while the model is loaded |
| `short` | `cache_control: {type: ephemeral}` — 5 min | `prompt_cache_options.ttl: 30m` | Nothing to send | Nothing to send | Nothing to send |
| `long` | `cache_control: {type: ephemeral, ttl: 1h}` | `prompt_cache_options.ttl: 12h` | Nothing to send | Nothing to send | Nothing to send |

It is set wherever `reasoning_effort` is, with the same precedence — node
`llm_kwargs`, then graph `llm_kwargs`, then the engine defaults, then the
provider's own behaviour:

```yaml
llm_kwargs:
  reasoning_effort: low
  prompt_cache: short
```

- In Python, `LlmClientParameters(prompt_cache="long")`.
- For a whole deployment, `KAVALAI_LLM_PROMPT_CACHE`, one more row of
  `LLM_PARAMETER_VARIABLES` in `kavalai/settings.py` (and so of
  `.env.example` and `docs/reference/config.rst`).
- `_validate_llm_kwargs` checks keys against the fields of
  `LlmClientParameters`, so the new key is accepted in YAML without a change
  there.

Where it differs from `reasoning_effort`, and why:

- **The values are translated, not passed through.** Providers share the
  vocabulary of effort (`low`, `medium`, `high`), so that value goes out as
  given. They do not share cache lifetimes — 5 min and 1 h on one, 30 min and
  12 h on another — so the field is a closed set (`none`, `short`, `long`)
  and each client maps it. An unknown value fails when the workflow loads.
- **`none` exists so that a node can decline a default.** With `short` set
  for the deployment, a node whose prompt never repeats sets `none` and pays
  no write premium. It means "send no cache parameter", not "do not cache":
  OpenAI, Gemini and Scaleway cache on their own, and the documentation read
  for this research shows no per-request switch to stop them.
- **Unset keeps the provider's behaviour**, as every other parameter does.
  Claude therefore still caches only when asked. The alternative — the
  Anthropic client asking by default — would raise the input price of every
  prompt that does not repeat within five minutes by a quarter, without
  anyone having chosen it.
- **`short` and `long` have a price, and it is the provider's.** A longer
  lifetime costs more to write (2× instead of 1.25× on Anthropic, 2.5×
  instead of 1.25× on OpenAI). `long` pays only where calls with the same
  prefix are further apart than the short lifetime.
- **No model catalogue.** The OpenAI client sends `prompt_cache_options` to
  whichever model is configured; a model that predates the parameter fails
  the call with the provider's own error, which is the library's standing
  rule. The installed SDK (2.41.1) has to be upgraded first.

Two things stay outside the setting. OpenAI's `prompt_cache_key` — a routing
hint with no counterpart elsewhere — is filled by the engine from the agent
and node name when `prompt_cache` is set, with an optional field to override
it. And the *position* of the Anthropic cache point is not a setting at all:
the client places it (top-level `cache_control` marks the last cacheable
block), and G3 decides whether an agent's earlier steps can be read back.

A client written by a third party reads `params.prompt_cache` like any other
field. Ignoring it is correct for a provider that caches on its own.

The name keeps the two caches apart: `prompt_cache` is an `llm_kwargs` key
about one model call; `use_cache`, `store_cache`, `cache_ttl`, `cache_scope`
and `cache_key` are arguments of a run (3.2).

### 5.4 What to expect

Most single-shot `llm` prompts in the examples are far below 1 024 tokens and
will not cache on any provider whatever is done. The gains are in three
places: agent nodes with many tools (G2), multi-step agent runs (G3) and long
conversations (G4, G6). For those, input cost falls by most of the cached
share and time to first token improves; generation time does not change.

## 6. Suggested sequence

Each step includes the review and simplification of the code it touches
(section 8).

1. **Accounting** — G7, G8, G9. One agents revision. Without it nothing below
   can be measured.
2. **Layout** — G2 and G3 in the two default templates, G6 in
   `get_chat_history`, guidance for G5. Verify with the examples' evaluation
   suites, then G11.
3. **Anthropic caching on** — G1 with a breakpoint at the end of the stable
   prefix, and the `prompt_cache` setting of 5.3. The caching guide
   (section 7) is created here with its prompt-caching section.
4. **Answer cache** — section 3: the adapter interface with its memory and
   database adapters and the conformance check, the cache table and
   `runs.cache_source_run_id` (one agents revision), the run parameters, the
   `cached` flag on results, and the backoffice badge, filter and hit count.
   The answer-cache sections of the caching guide, the other pages of
   section 7 and the skills in the same change.
5. **Cache controls over HTTP and store selection** — the opt-in request
   fields of 3.2, and the registry and URI of 3.5 for the server entry point.
6. **Step cache** — section 4, if measurements after step 4 show the data
   access still dominates.
7. G4 — the `llm` node message order — on its own, since it changes model
   input.

## 7. Documentation

Caching gets a guide of its own, `docs/guides/caching.rst`, listed in
`docs/guides/index.rst` and in `docs/_extra/llms.txt`. A reader arrives with
the one word and three different mechanisms in mind, so the page opens by
separating them and treats each under a stable heading. It is a guide, not a
reference page: the reasons — why there is no data version, why storing is
off by default, why a hit is a run — are what a reader cannot get from the
signatures.

Outline:

1. **Three kinds of caching** — the table of section 1: what each reuses and
   what it saves.
2. **Caching answers**
   - The four combinations of `use_cache` and `store_cache`, with one
     executed example of each writer: a script that stores ahead of demand,
     and a request that stores on a miss.
   - The key: workflow fingerprint, scope, input; `cache_scope` (an
     `external_id` or global) and `cache_key`, including the data-version
     use.
   - `cache_ttl` and how an entry is replaced.
   - What a hit records, how the result reports it, and how a cached run
     looks in the backoffice — with a screenshot from the scratch database.
   - What the library does not detect: side effects, history, freshness.
     Stated as plainly as in 3.8.
   - Over HTTP: the opt-in request fields.
3. **Choosing a store** — the comparison of 3.5, the two shipped adapters,
   and a complete custom adapter (a Redis one, as the worked example) checked
   with `check_answer_cache`.
4. **Provider prompt caching** — what each provider does, the minimum prefix,
   how to order a prompt so that it caches ("stable text first"), the
   `prompt_cache` setting with its per-provider table, and how to read
   cached and cache-write tokens. The token
   arithmetic stays in `docs/guides/observability.rst`; each page links to
   the other.
5. **Step caching** — added when section 4 is built.

The page is written with the code, not ahead of it: the documentation rules
require every claim to be one the code exhibits and every example to be
executed with its real output pasted. It is therefore created with the first
change that gives it true content — the prompt-caching section, at steps 1–3
of the sequence — and extended at steps 4 and 5.

Pages that change with it:

| Page | Change |
|---|---|
| `docs/guides/observability.rst` | The corrected token formula (G7), cache-write tokens (G8), a link to the guide |
| `docs/guides/data_model.rst` | The cache table and `runs.cache_source_run_id` |
| `docs/guides/workflows.rst` | Prompt ordering for authors (G5) |
| `docs/reference/config.rst` and `.env.example` | Each environment variable the server entry point gains (default TTL, store URI) |
| `docs/reference/providers.rst` | Registering a store, beside the other registries |
| `docs/ui/` | The "served from cache" badge and filter |
| `docs/tutorials/architecture.rst` | Where a caching change belongs; the store as engine-level state |
| `docs/versions.rst` | One line per release |
| `kavalai-serving` and `kavalai-workflows` skills | The parameters and their hazards; `tests/test_skills.py` then guards the names |

## 8. Simplifying what each step touches

Every step of the sequence comes with a review of the functionality it
changes and of the code directly related to it, and simplifies that code
where it can. Simple here means readable: a developer new to the function
can follow its logic and reason about what it does without holding the whole
file in mind. It does not mean shorter, cleverer or more general.

How it is applied:

- **The scope is what the step touches**, and what a reader has to
  understand to follow the change — not a refactoring of the library at
  large.
- **Before adding, make room.** A feature added to a long function makes it
  longer. Where a step lands in one, the function is first divided into named
  parts, and the feature is then added as one more part.
- **Behaviour does not change.** A simplification is verified by the existing
  tests passing before and after it, unmodified. Where the tests do not cover
  the code, the tests come first.
- **It stays reviewable apart from the feature**: the simplification and the
  behaviour change are separate, each readable as a diff of its own.
- **The outcome is reported** with each step — what was simplified, and what
  was reviewed and left as it is, with the reason.

Signs looked for: a function that does several things in sequence without
naming them; the same logic written out separately per provider; branches
nested deeply enough that the ordinary path is hard to find; a name that no
longer says what the thing does; a comment explaining what clearer code would
show.

Where the steps land today — places to review, measured on `main`, not
verdicts:

| Step | Code | Observation |
|---|---|---|
| Answer cache | `WorkflowEngine.run_stream` (`engine.py:1170`) | 203 lines, with the run initialisation inline. The cache adds a lookup and a hit path; initialisation, lookup, hit and walk should each be a named step, so that the function reads as their sequence |
| Answer cache | `AgentService.initialize_workflow_run` (`agent_service.py:981`) | 91 lines covering agent, session and run in one body; the hit path depends on it |
| Accounting, `prompt_cache` | `_run_chat_completions` in each client | 83–124 lines each, combining the request parameters, the stream, the usage counts and the recorded statistic. OpenAI and Scaleway already have a usage function (`usage_counts`, `chat_usage_counts`); Anthropic computes it inline (`anthropic_client.py:153-159`). One shape for all five makes the mapping of 5.3 and the counts of G7 and G8 comparable at a glance |
| Layout | `Agent.prompt_stream` (`agent.py:548`) | 161 lines; G2 and G3 change how its messages are assembled |
| Layout | The history window (`_chat_history`, `get_chat_history`) | G6 changes the trimming rule |
| Cache controls over HTTP | `create_agent_router` (`server.py:370`) | 166 lines with the routes defined inside it; the request fields add a branch to two of them |

## 9. Decisions

Taken on 2026-12-18:

1. The scope of an entry is the run's `external_id`, the field hosts use for
   user identity.
2. The library does not track the version of the underlying data; it cannot
   be determined reliably. Caching is requested explicitly — `store_cache`,
   off by default — with a configurable `cache_ttl`.
3. Precomputation is a script of the library user. The library provides the
   parameters and nothing else.
4. Every result says whether it was cached; whether end users are shown that
   is the host's decision. A hit has its own run, in a session chosen by the
   ordinary rules, and is counted as an interaction.
5. Caching does not interact with feedback.
6. A cached answer may outlive the run that produced it.
7. Side effects and other reasons a workflow may be unsafe to cache are not
   detected. The caller decides, through `store_cache`.
8. Reading is a switch of its own, `use_cache`, separate from `store_cache`
   and also off by default (3.2).
9. `cache_scope` selects whose entries a run reads and writes: one
   `external_id`'s — the default being the run's own — or the global scope
   (3.3).
10. The caller may supply the key (`cache_key`) in place of the input (3.3).
11. The store is an adapter. The agent database, PostgreSQL or SQLite, is the
    default, so that one database serves a whole deployment; a memory adapter
    ships for tests. Adapters for Redis, Memcached and others are not
    shipped, and the interface is kept small enough to write one (3.5).
12. Caching has a dedicated documentation page (section 7).
13. Provider prompt caching has one setting across providers, in the manner
    of `reasoning_effort` (5.3).
14. Each change reviews the functionality it touches and simplifies it for
    readability where possible (section 8).

Proposed in this document and still to be confirmed:

1. `cache_key` replaces the input in the key instead of extending it; the
   agent, the workflow fingerprint and the scope always remain (3.3).
2. A run with neither `cache_scope` nor `external_id` refuses the cache
   parameters; the global scope is never a fallback (3.3).
3. Cache fields in the HTTP request honoured only when the host enables them
   (3.2).
4. Storing without any TTL refused, instead of a built-in default lifetime
   (3.2).
5. A failing store degrades to a miss and never fails the run (3.5).
6. The unified setting is named `prompt_cache`, takes `none`, `short` and
   `long`, and when unset leaves each provider's own behaviour — so Claude
   caches only when it is set (5.3).

## 10. Sources

- OpenAI, *Prompt caching* guide —
  <https://developers.openai.com/api/docs/guides/prompt-caching>
- Google, *Context caching* (Gemini API) —
  <https://ai.google.dev/gemini-api/docs/caching>
- Anthropic, *Prompt caching* —
  <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>
  (read through the reference bundled with Claude Code's `claude-api` skill,
  dated 2026-11-03, not fetched live)
- Scaleway, Generative APIs cost estimator —
  <https://www.scaleway.com/en/docs/generative-apis/reference-content/cost-estimator/>
  (search excerpt only; the page refused the fetch)
- Ollama prefix reuse and `keep_alive` — secondary sources only; not confirmed
  against Ollama's own documentation
- *vCache: Verified Semantic Prompt Caching*, arXiv 2502.03771 — <https://arxiv.org/abs/2502.03771>
- Vercel, *Semantic caching for LLM apps* —
  <https://vercel.com/i/semantic-caching-llm-apps>
- Installed SDK versions, checked in the project `.venv`: `anthropic` 0.120.2,
  `openai` 2.41.1, `google-genai` 2.8.0, `ollama` 0.6.2
