Versions
========

The main changes in each release of the ``kavalai`` package. Releases are
tagged ``vX.Y.Z`` in the repository and published to PyPI.

Each release opens with a summary. **Added**, **Changed**, **Removed** and
**Fixed** list the changes to the package. **Upgrading** lists what an existing
deployment does to move to the release — migrations to run, names to change —
and is the section to read first when upgrading.

Unreleased
----------

The package is typed: it ships a ``py.typed`` marker, so a type checker reads
its annotations. The backoffice gains password sign-in and no longer requires
Google OAuth. Three backoffice migrations.

Added
^^^^^

* **Feedback.** An agent server records what people report about its answers
  — a vote, one to five stars, a markdown comment, a correction, tags and,
  when enabled, screenshots — through ``POST /feedback``, into the new
  ``feedback`` and ``feedback_attachments`` tables of the agent database. A
  report repeated under one ``client_key`` updates the earlier one.
  ``/run_agent`` answers with the ``run_id`` to rate, and
  ``AgentClient.send_feedback`` sends a report from Python. The chat
  widget's ``agentConnector`` gains ``sendFeedback``, which has the shape of
  ``onFeedback`` and posts to the server. See :doc:`guides/feedback`.
* **Conversation analysis in the backoffice.** A project may have a model
  of its choice assess each finished conversation — sentiment, outcome,
  issues per turn and a summary — from its transcript and feedback. A worker
  in the backoffice process does it (``KAVALAI_BO_ANALYSIS_WORKER``), one
  lease per project, into the backoffice database's ``session_assessments``;
  the agent database is only read. The conversation list filters by
  sentiment, outcome and issue. See :doc:`guides/feedback`.
* **Schema check of agent databases.** The backoffice compares the revision
  recorded in a project's agent database with the newest it ships
  (``GET /projects/{id}/schema-status``) and names the command to run when
  they differ: on the Overview, beneath **Test connection**, and — as a
  ``409`` — in place of the database error of a page whose table is missing.
  ``kavalai.migrate_db.revisions`` lists a migration set's revisions.
* **Model-provider keys in the backoffice.** A project's owner may store an
  API key per provider, for the model calls the backoffice makes itself; a
  project without one uses the backoffice's environment. Keys are encrypted
  with AES-256-GCM under ``KAVALAI_BO_ENCRYPTION_KEY`` in the new
  ``provider_credentials`` table and never returned by the API.
  ``python -m kavalai.backoffice.secrets`` generates a key and re-encrypts
  under a new one. The ``backoffice`` extra gains ``cryptography``.
* **Evaluation of variants, with measurements.** An evaluator grades a
  *target*: an agent server as before, a workflow engine in-process
  (``EngineTarget``), or a class of your own. ``run_experiment`` runs a suite
  on several named variants and ``compare_variants`` /
  ``format_comparison`` set them side by side. ``EvalResult`` gains
  ``duration_seconds``, ``first_event_seconds``, ``model_calls``,
  ``prompt_tokens``, ``completion_tokens`` and ``variant``, and a case may
  carry a free ``meta`` mapping. See :doc:`guides/evaluation`.
* **OpenTelemetry export.** ``WorkflowEngine(telemetry=OtelTelemetry())``
  exports every run as a trace — run, node, tool call and model call spans,
  named after the OpenTelemetry GenAI semantic conventions (version 1.41) —
  with token and latency histograms. :mod:`kavalai.otel` needs the new
  ``otel`` extra, which ``common`` and the agent image include; ``import
  kavalai`` imports no OpenTelemetry module. ``python -m kavalai.server``
  exports over OTLP/HTTP when ``KAVALAI_AGENT_OTEL=true``, configured by the
  standard ``OTEL_*`` variables. Prompts and answers are exported only with
  ``capture_content=True`` (``KAVALAI_AGENT_OTEL_CAPTURE_CONTENT``). The
  tables are unchanged. :class:`~kavalai.Telemetry` is the interface the
  engine calls, for a tracing system other than OpenTelemetry; ``StatsBridge``
  and ``TokenAccumulator`` take ``telemetry=`` and ``FunctionKernel`` takes it
  as its one argument. See :ref:`observability-opentelemetry`.

* **Scaleway as a built-in provider.** ``scaleway/<model>`` names a chat
  model of Scaleway Generative APIs (:class:`~kavalai.ScalewayClient`, on the
  Chat Completions API) and an embedding model
  (``ScalewayEmbeddingClient``; ``dimensions=`` shortens the vectors of
  ``qwen3-embedding-8b``). The key is read from ``SCW_SECRET_KEY`` and the
  optional billing project from ``SCW_DEFAULT_PROJECT_ID``. No new
  dependency: both clients use the ``openai`` SDK.

* **Password sign-in for the backoffice.** ``POST /auth/login`` takes an
  address and a password, and the sign-in page shows the form.
  ``users.password_hash`` holds a salted scrypt hash, never the password, and
  no user endpoint returns it. ``python -m kavalai.backoffice.users add``
  creates a user and ``set-password`` replaces a password; both prompt for it
  or read it from standard input.

* **Searching and adding up model calls.** ``AgentService.get_model_call_stats``
  takes ``search`` (the model name and the request and response text, matched
  case-insensitively, wildcards taken literally) and ``start`` / ``end``, and
  ``AgentService.summarise_model_calls`` adds up every call the same filters
  select: totals, per model and per day, in tokens.
  ``GET /projects/{id}/llm-call-stats`` takes ``search``, ``start_date`` and
  ``end_date``, and ``GET /projects/{id}/llm-call-stats/summary`` answers the
  summary; the Model calls page shows both.
* **A profile for every backoffice user.** ``GET /user/me`` returns the
  signed-in user's own record, ``PATCH /user/me`` changes its ``name`` and
  ``picture`` and refuses any other field, and ``POST /user/me/password``
  changes the password given the current one, or sets a first one for a user
  who signs in through Google only. The **Profile** page uses them, and the
  **Users** page's form now sets a password.

* **Health probes for the backoffice.** ``GET /liveness`` answers while the
  process runs, and ``GET /health`` also runs a query on the backoffice
  database and answers 503 when it fails. Neither needs a session. The
  backoffice image's nginx forwards both paths to the server.

* **``py.typed`` (PEP 561).** mypy no longer reports ``kavalai`` as missing
  library stubs, and calls into the package are checked against its real
  signatures. The public functions that had no annotations have them;
  ``BaseLlmClient.chat_completions`` and ``prompt`` are overloaded on
  ``response_model``; and the lazily imported provider clients
  (``OpenAIClient``, ``GeminiClient``, ``AnthropicClient``, ``OllamaClient``)
  are declared for type checkers, so a misspelt import from ``kavalai`` is an
  error rather than ``Any``.

* **Answer cache.** A run may store its output and a later run with the
  same input be served it without executing: ``use_cache`` and
  ``store_cache`` on ``WorkflowEngine.run`` / ``run_stream``, both off by
  default, with ``cache_ttl``, ``cache_scope`` (the run's ``external_id``
  unless named, or ``GLOBAL_SCOPE``) and ``cache_key``. A served run is
  recorded as a run of its own, marked ``cached`` on ``WorkflowState``, on
  the ``workflow_completed`` event, in the ``/run_agent`` response and in
  ``runs.cached``, with ``runs.cache_source_run_id`` naming the run that
  computed the answer. Answers are kept in the agent database's new
  ``cached_answers`` table, in a ``MemoryAnswerCache``, or in a store of the
  host's own (``BaseAnswerCache``, ``register_answer_cache``;
  ``kavalai.testing.check_answer_cache`` checks one). An agent server
  accepts the arguments as request fields only when built with
  ``cache_controls=True``; ``KAVALAI_AGENT_ANSWER_CACHE``,
  ``KAVALAI_AGENT_CACHE_TTL_SECONDS`` and ``KAVALAI_AGENT_CACHE_CONTROLS``
  configure the bundled one. The backoffice marks a served run **Served from
  cache** and filters conversations by it. See :doc:`tutorials/caching` and
  :doc:`guides/caching`.
* **Prompt caching has one setting.** ``prompt_cache`` on
  :class:`~kavalai.LlmClientParameters` — ``short``, ``long`` or ``none`` —
  is set like ``reasoning_effort``: in a node's or a graph's ``llm_kwargs``,
  or for a deployment with ``KAVALAI_LLM_PROMPT_CACHE``. The Anthropic client
  sends it as ``cache_control`` (5 minutes or 1 hour), without which Claude
  caches nothing; the OpenAI client sends it as the cache lifetime (30
  minutes or 12 hours), with a ``prompt_cache_key`` the engine fills from the
  workflow and node name. Unset, every provider behaves as before.
  :doc:`guides/caching` describes it.
* **Cache writes are counted.** A model call records
  ``cache_write_prompt_tokens`` — the input written to the provider's prompt
  cache, which Anthropic and the newer OpenAI models bill at a premium —
  beside ``cached_prompt_tokens``, the input read from it. Both are parts of
  ``prompt_tokens``. The count is stored in ``model_call_stats``, summed by
  ``summarise_model_calls`` and the daily statistics, exported as
  ``gen_ai.usage.cache_creation.input_tokens`` and shown on the Model Calls
  page. A run's ``token_usage`` gains ``cached_prompt_tokens`` and
  ``cache_write_prompt_tokens`` when one of its calls used a prompt cache.

Changed
^^^^^^^

* **``prompt_tokens`` of an Anthropic call is the whole input.** Anthropic
  reports the input in three parts, and the client recorded only the part
  that was neither read from the prompt cache nor written to it, with reads
  and writes added together as ``cached_prompt_tokens``. The recorded
  ``prompt_tokens`` is now the sum of the three, as it is for every other
  provider, and ``cached_prompt_tokens`` holds the reads alone. Nothing
  changes for a call that used no cache, which was every call unless a caller
  had enabled caching itself.
* **The default agent templates put the stable text first.** The system
  prompt lists the tools and the calling instructions before the task and its
  context variables, and the step message lists the executed steps before
  the step counter. A provider's prompt cache reuses only an unchanged
  prefix: the tool descriptions are now shared by every run of a node, and
  each step's message begins with the trace of the step before it. The
  content of both templates is unchanged; a custom ``prompt_template`` or
  ``step_template`` is not affected.
* **A long chat history is cut in steps.** A session with more messages than
  ``history_limit`` loses its oldest messages a fifth of the limit at a time
  instead of one per turn, so the history keeps its first message across
  turns and between four fifths of the limit and all of it is sent.
* **The backoffice front end has a new look and a sidebar.** It takes the
  design of the kavalapp console: a top bar with the user menu, a sidebar
  with a project switcher above the pages of the active project, and one
  component library for every page. A project's **Overview** and **Settings**
  replace the project page and its two editors; conversations and model calls
  are lists that open beside themselves, and a model call's prompt can be read
  as messages. DaisyUI, Angular Material and the unused front-end packages
  are gone.
* **Conversations open on a click, and show their runs whole.** A row of the
  conversation list opens the conversation; the list carries each session's
  identifier, with a copy button, and its last message, and takes the full
  width of a wide screen. A conversation shows every run with its timeline,
  steps and model calls. The timeline draws a run's model calls under the
  step that made them, placed by time. The Runs page is removed;
  ``/workflows`` leads to the conversations. The bar charts carry a scale
  and its unit.
* **Typed tool arguments.** An agent step is requested with one call model
  per allowed tool: ``name`` is the tool's URI and ``args`` an object held to
  the tool's input schema, where a call used to carry its arguments as JSON
  inside the strings ``literal_args``, ``planner_context_args`` and
  ``input_args``. By-reference arguments are a ``refs`` list of
  ``{arg, source, key}``, with ``source`` ``step`` (an earlier call's result)
  or ``input`` (a context variable). A tool whose input has a free-form value
  takes ``args_json``, a JSON string. Measured on seven models of three
  providers, the share of steps with the correct tool calls rose from 65% to
  96%. :mod:`kavalai.step_schema` builds the schema; see
  :ref:`agents-tool-calls`.

* **Unusable tool arguments are an error the model reads.** Arguments that
  are not valid JSON, and a reference to a ``call_id`` or a context variable
  that does not exist, become the call's error result and the tool is not
  run. The first was logged and the tool called without arguments; the second
  passed ``None``.

* **Google sign-in is optional.** With neither
  ``KAVALAI_BO_GOOGLE_CLIENT_ID`` nor ``KAVALAI_BO_GOOGLE_CLIENT_SECRET`` set
  the backoffice starts and offers password sign-in only;
  ``KAVALAI_BO_FRONTEND_URL`` is required only with the Google client.
  ``GET /auth/methods`` reports which methods are on. The ``/users``
  endpoints return ``has_password`` and accept ``password``.

Fixed
^^^^^

* **A project's database password reached every member.** ``GET
  /projects/all`` and ``GET /projects/get/{id}`` returned ``db_password`` in
  plain text to viewers as well as owners, and with it a way to connect to the
  agent database around their role and around the read-only setting, which the
  backoffice applies to its own connections only. The project endpoints now
  answer without it and report ``has_password``; the Projects page masks it in
  the connection strings, and an administrator can ask for it with ``POST
  /projects/{id}/reveal-password``, which is logged. Saving a project without a
  password keeps the stored one, but only while the type, host, port, user and
  database stay the same; a change to any of them asks for the password again,
  so it cannot be sent to another server. ``POST /projects/test-connection``
  now tests the settings as typed, before they are saved, for an owner; testing
  a new project's settings is for administrators only.
* A failed connection test showed ``Http failure response … 400 Bad Request``
  instead of the database's error message.
* Adding a user, or changing a user's address, to an address another user
  already has answered ``503 Backoffice database is not connected``. It now
  answers ``409 A user with this email address already exists.``
* The backoffice's per-day charts were empty for a SQLite project. SQLite
  returns ``date(created_at)`` as a string, which never matched the dates the
  series are keyed by, so ``get_daily_stats`` counted every day as zero; the
  dates are now read as dates on both backends.
* **A picture URL could call the backoffice from its viewers' browsers.**
  Every member who sees a user loads that user's picture, with their session
  cookie when it points at the backoffice, so a picture of ``/api/logout``
  logged each viewer out and one of ``/api/projects/{id}/rag/train-pca``
  started a PCA training per page view. A picture is now refused unless it is
  an absolute ``https://`` URL on another host than the backoffice (any port
  of it), at most 2048 characters long — the session cookie carries it — and
  written as a browser reads it (no whitespace, backslash, user information or
  encoded host). ``/logout`` and ``train-pca`` are POSTs, so no image can
  trigger them; ``train-pca`` takes ``{"collection_name": …}`` as its body,
  and the RAG explorer reads its progress stream over the POST.
* **The backoffice's session cookie was not marked ``Secure``.** The
  attribute was switched off in the source, so a browser also sent the cookie
  over plain HTTP, where anyone on the network path could read it and act as
  the signed-in user. It is now set by default;
  ``KAVALAI_BO_SESSION_COOKIE_SECURE=false`` removes it for a backoffice
  served over plain HTTP.

Upgrading
^^^^^^^^^

* Run ``python -m kavalai.migrate_db agents`` (revision 0007 adds the
  ``feedback`` and ``feedback_attachments`` tables; revision 0008 adds
  ``model_call_stats.cache_write_prompt_tokens``, nullable and not
  backfilled; revision 0009 adds the ``cached_answers`` table and
  ``runs.cached`` / ``runs.cache_source_run_id``, every existing run reading
  as not cached). A browser store is recreated, since
  ``SQLITE_SCHEMA_VERSION`` is now 9. A file written by ``SqliteTaskLogger``
  gains the column when it is next opened.
* Run ``python -m kavalai.migrate_db backoffice`` (revision 0005 adds
  ``users.password_hash``; revision 0006 the ``provider_credentials``
  table; revision 0007 the analysis tables). Existing users keep signing in through Google until they are given
  a password. Set ``KAVALAI_BO_ENCRYPTION_KEY`` to store provider keys.
* The OpenTelemetry export needs no migration and is off unless
  ``telemetry=`` or ``KAVALAI_AGENT_OTEL`` turns it on. An image built with
  ``--build-arg EXTRAS=…`` names ``otel`` itself to keep the switch working.
* Remove instructions about the tool-call format from agent prompts, and
  rewrite a custom ``Agent(prompt_template=…)`` for the typed form: the model
  is now held to a schema without ``literal_args``. No workflow file changes.
  A reply in the earlier form is still read, so scripted test replies that
  use ``literal_args`` keep passing; ``ToolCall``'s three string fields are
  now optional and default to ``None``, not ``"{}"``.
* A backoffice served over plain HTTP sets
  ``KAVALAI_BO_SESSION_COOKIE_SECURE=false``, or its users can no longer sign
  in: a browser does not keep a ``Secure`` cookie it received over HTTP
  (some make an exception for ``localhost``). One served over HTTPS needs no
  change; a ``.env`` copied from ``.env.example`` gains the line when it is
  used for local development.
* A script that read ``db_password`` from ``GET /projects/all`` or ``GET
  /projects/get/{id}`` asks ``POST /projects/{id}/reveal-password`` as an
  administrator instead.
* A client that logged out with ``GET /logout`` or trained a PCA with ``GET
  …/rag/train-pca?collection_name=…`` sends a POST instead; the GETs answer
  ``405``. Stored pictures are not re-checked: one that is not an ``https://``
  URL on another host is found with ``SELECT email, picture FROM users WHERE
  picture NOT LIKE 'https://%'`` plus a look at the hosts, and cleared.
* Delete any type-checker override for ``kavalai`` (``ignore_missing_imports``
  or ``follow_untyped_imports``). Calls into the package are then checked, so
  a project may see errors that the override had hidden.

1.0.7 — 2026-10-02
------------------

An ``agent`` node with chat history answers the current turn, and answers on
its last step. No migration.

Fixed
^^^^^

* **An agent node answered the previous turn.** Each step sends the system
  prompt, the earlier turns and a step message; the earlier turns end on the
  previous user message, and the step message did not say what the current one
  was, so a model reading the conversation answered the turn before. The step
  message now opens with ``[CURRENT REQUEST]`` and the run's user message, as
  the chat history records it. ``Agent.prompt`` and ``Agent.prompt_stream``
  take ``request``; the engine passes the run's, which ``RunContext`` keeps as
  ``user_message`` (parallel branches included).
* **An agent node could end without an output.** A model that kept calling
  tools used every step and the run completed with nothing. The last step's
  message now says it is the last and that tool calls will not be run, and tool
  calls returned on it are not run (they had no step left to be read in), so
  the model answers from what the earlier steps found. A run that still ends
  without an output is logged. Step templates receive ``last_step`` and
  ``request``.

Upgrading
^^^^^^^^^

* A custom ``step_template`` should state ``request`` where the agent has chat
  history, and may use ``last_step``.

1.0.6 — 2026-09-29
------------------

The ``agent`` node remembers the conversation and sees only its declared
inputs. No migration.

Added
^^^^^

* **Chat history in agent nodes.** The ``agent`` node takes ``use_history``
  (default on), ``history_limit`` and ``history_max_chars`` as the ``llm`` node
  does, so a chatbot whose answer is produced by an agent loop remembers the
  conversation. The earlier turns are sent with every step, between the system
  prompt and the step message, and without the current user message — the
  node's ``prompt`` carries it — so ``history_limit`` counts the earlier
  messages only; ``AgentService.get_chat_history`` takes ``exclude_run_id`` for
  this. The agent's intermediate steps are not written to the chat history.
  ``Agent.prompt`` and ``Agent.prompt_stream`` take ``history``, a sequence of
  :class:`~kavalai.ChatMessage`, and ``WorkflowBuilder.agent`` the three node
  keys.

Changed
^^^^^^^

* The agent's prompt is two templates. ``prompt_template`` renders the system
  message — the task, the context variables and the tool descriptions — and
  the new ``step_template`` (``default_step_template.j2``) renders the user
  message that closes each step's conversation: the planning data, the steps
  executed so far and the instruction to produce the next step, which were in
  the system prompt before. The system prompt is now the same on every step
  of a run. Both templates receive the same variables.

Fixed
^^^^^

* An ``agent`` node listed the whole run context as its context variables —
  the parsed input and every earlier node's output, a retrieved passage list
  included, rendered in full on every step, and twice when the prompt
  interpolated the same value. The node now hands the agent its resolved
  ``inputs`` and nothing else, as the ``llm`` node does; a tool call's
  ``input_args`` name those inputs. ``Agent.prompt`` and
  ``Agent.prompt_stream`` take them as ``inputs``, and list the run context's
  ``data`` when the argument is absent, as before.

Upgrading
^^^^^^^^^

* An ``agent`` node in a session with earlier turns now sends them to the
  model. A node that should not — a research step whose session is reused for
  re-runs, say — sets ``use_history: false``.
* An ``Agent`` built with a custom ``prompt_template`` that renders ``steps``
  keeps working, but the default ``step_template`` renders them too, so the
  model reads the step trace twice; move the step section into a
  ``step_template`` of your own, or pass one that renders only the closing
  instruction.

1.0.5 — 2026-09-25
------------------

Every run records how long it took, the backoffice opens a project's database
read-only, and retrieval can be filtered by metadata. The release carries one
migration in each set.

Added
^^^^^

* **Run duration.** ``runs.duration_seconds`` (agents revision 0006) records
  the wall-clock time of every workflow invocation, measured by the engine
  with a monotonic clock and written with the result, on success and on
  failure alike; :class:`~kavalai.WorkflowState` carries it as
  ``duration_seconds``, and ``AgentService.update_run`` takes it.

  * The backoffice shows it on each run of a conversation. The daily runtime
    chart sums it, falling back to ``updated_at - created_at`` for runs
    recorded before the column existed, which are not backfilled. The
    workflows page lays runs out in lanes by when they actually ended.

* **Read-only projects in the backoffice.** ``projects.read_only`` (backoffice
  revision 0004, on for every existing project) makes each connection the
  backoffice opens to a project's agent database refuse writes at the
  database: ``default_transaction_read_only=on`` on PostgreSQL, ``PRAGMA
  query_only`` on SQLite.

  * ``DatabaseManager.get_sessionmaker(read_only=True)`` and
    ``SqliteRagService(read_only=True)`` are new, and the RAG service the
    explorer builds no longer provisions on any project.
  * ``projects.rag_schema`` names the schema of a project's RAG collections
    when a deployment keeps them apart from the runtime tables; empty means
    the agent schema, as before.

* **Metadata filtering in retrieval.** ``query`` and ``query_batch`` take
  ``match``, a mapping of top-level metadata keys to string, number or boolean
  values, and return only the entries whose metadata has every one of them
  equal — the condition ``delete_by_metadata`` already deleted by.
  ``batch_query_with_join`` takes it too.

  * The filter is a condition of the nearest-neighbour search itself, not
    applied to its result, so ``top_k`` matching entries come back when the
    collection holds that many: on PostgreSQL it is ``metadata @> :match``
    under the collection's GIN index, with pgvector's iterative index scan
    enabled as it is for ``source_ids``; on SQLite it joins the ``WHERE``
    clause of the full scan.
  * The ``rag_query`` node and ``WorkflowBuilder.rag_query`` carry it as
    ``match``. A string value is a template, and one that is exactly one
    ``{{ context.* }}`` placeholder takes the referenced value with its type,
    so a filter an earlier node extracted passes through unchanged. The
    rendered filter is recorded with the node's inputs on its task row.

* **Documentation assistant.** The documentation site carries a chat widget
  answering questions about Kaval.AI from the documentation, served by a
  Kaval.AI agent.

Fixed
^^^^^

* ``kavalai[runtime]`` declares ``sqlalchemy[asyncio]``. SQLAlchemy 2.1 no
  longer installs ``greenlet`` by default, so a fresh install of the extra
  resolved to a SQLAlchemy whose async engine failed to import. The base
  package still lists neither, and stays importable under Pyodide.

Upgrading
^^^^^^^^^

* Run the agents migrations (``python -m kavalai.migrate_db agents``) for
  revision ``0006``, which adds the nullable ``runs.duration_seconds`` and
  rewrites nothing. Runs recorded before it keep ``NULL`` and are reported
  from their timestamps.
* Run the backoffice migrations (``python -m kavalai.migrate_db backoffice``)
  for revision ``0004``. Every existing project becomes read-only; the
  backoffice writes nothing to a project's database, so nothing it does
  changes. A project's RAG explorer no longer creates the ``rag_collections``
  registry when it is missing — index a collection first.
* Browser (Pyodide) SQLite databases are recreated on first use, since
  ``SQLITE_SCHEMA_VERSION`` moved to ``6``.

1.0.4 — 2026-09-12
------------------

A release about serving an agent to the public. Outbound requests are guarded
against server-side request forgery, the stream a visitor sees can be filtered,
and a turn's spend is bounded. The two RAG services share one storage model, a
SQLite file is accepted wherever a database URI is, the chat widget ships in
the wheel, and ``common`` is divided into four extras by weight. Test doubles
(:mod:`kavalai.testing`) and an HTML parser and chunker (:mod:`kavalai.text`)
join the base install.

Security
^^^^^^^^

This release closes several ways in which an agent served to the public could
be made to reach internal networks, to disclose what only its operator should
see, or to spend without bound. This section names them; the detail is under
the headings that follow.

* **Server-side request forgery.** ``http_request`` and ``crawl_url`` refuse
  loopback, private, link-local and cloud metadata targets. ``http_request``
  connects to the address it checked, so DNS rebinding cannot redirect it.
  An agent meant to reach an intranet is built with
  ``allow_private_networks=True``, an argument of the tool factory that the
  model cannot set. See :mod:`kavalai.net` under *Serving and tools*.
* **Disclosure to end users.** :func:`kavalai.server.public_events` removes
  node events, token usage and restart reasons from a stream, and replaces a
  failed run's error text — which can carry provider request ids, quota state
  or SQL — with a fixed message quoting the run id.
* **Unbounded spend per turn.** ``max_output_tokens`` caps what a call may
  generate, ``history_limit`` and ``history_max_chars`` bound the history an
  ``llm`` node sends, and ``run_timeout`` bounds a run. A misspelt cap in
  ``llm_kwargs`` fails the load instead of being ignored. ``get_chat_history``
  returned the oldest fifty messages of a session, so a long conversation paid
  for a full history on every turn while the model never saw the latest
  exchange.
* **Fail-open retrieval filter.** ``source_ids=[]`` searched the whole
  collection; it now matches nothing, so a caller that derives the list from
  what a user may see, and derives an empty one, receives no entries.
* **Least privilege.** ``provision=False`` on the RAG services issues no DDL,
  and read paths no longer create the registry, so the role an agent server
  connects as needs no ``CREATE`` right on the RAG schema.
* **Personal data in the agent database.** ``record_payloads=False`` keeps
  prompts, inputs, outputs and model-call payloads out of the task log, and
  the session deletes blank the model-call payloads of the conversations they
  remove, so a deleted conversation does not survive as a prompt in
  ``model_call_stats``.
* **Crafted input.** :mod:`kavalai.text` parses HTML and chunks text in
  linear time, without regular expressions, so a crafted page cannot stall
  the process that indexes it; its tests bound the time taken on adversarial
  input.

Added
^^^^^

Workflow engine
"""""""""""""""

* ``LLMNode.history_limit`` (default ``50``) and ``history_max_chars``: the
  chat history an ``llm`` node sends is the most recent messages, and at most
  that many characters of them — whole messages are dropped from the oldest
  end. ``AgentService.get_chat_history`` takes ``max_chars``.
* ``templates=`` on :meth:`~kavalai.WorkflowEngine.run` and
  :meth:`~kavalai.WorkflowEngine.run_stream`: values for templates the
  document declares, for one run. Rendering is one pass, so the values need no
  escaping; they are recorded under ``run_templates`` in ``runs.context``.
* ``timeout=`` on ``run`` / ``run_stream`` and ``run_timeout=`` on the engine
  cancel a run after that many seconds, parallel branches included, and record
  it as failed with the new :class:`~kavalai.WorkflowTimeoutError`. The agent
  server reads ``KAVALAI_AGENT_RUN_TIMEOUT_SECONDS``.
* ``WorkflowEngine(record_context=False)`` keeps only a run's input and output
  in ``runs.context``.
* ``rag_query`` nodes take ``min_similarity``, and record their hits — ``id``,
  ``source_id``, ``similarity``, ``metadata`` — on the task row and in the
  ``output_data`` of ``node_completed``, whatever ``store`` says. The query
  embedding is reported to the run's token accumulator.
* ``workflow_completed`` and ``workflow_failed`` events carry ``run_id``.

LLM clients
"""""""""""

* ``max_output_tokens`` on :class:`~kavalai.LlmClientParameters`, sent under
  each provider's own name: ``max_output_tokens`` (OpenAI, Gemini),
  ``max_tokens`` (Anthropic, WebLLM), ``options.num_predict`` (Ollama). On
  reasoning models the cap includes the reasoning tokens.
  ``KAVALAI_LLM_MAX_OUTPUT_TOKENS`` sets it for the agent server and the eval
  judge.
* :class:`~kavalai.OutputTruncatedError`, raised when a provider stops at the
  output cap instead of the partial answer being returned. It is not retried,
  carries the partial output and token counts, and the truncated call is still
  recorded. It and :class:`~kavalai.LlmClientException` are exported from
  ``kavalai``.
* ``reasoning_effort`` reaches Gemini, as ``thinking_level``, and Ollama, as
  ``think`` (``"none"`` sends ``false``).
* ``dimensions=`` on the OpenAI and Gemini embedding clients. Bound at
  registration —
  ``register_embedding_provider("openai-512", OpenAIEmbeddingClient,
  dimensions=512)`` — it gives a reduced model a name of its own.

Retrieval
"""""""""

* :class:`~kavalai.rag.CollectionRagService` (:mod:`kavalai.rag.collections`):
  the storage model the two RAG services share — a ``rag_collections``
  registry and one table per collection — with the browse methods the
  backoffice needs (``list_collections``, ``get_stats``, ``create_collection``,
  ``drop_collection``, ``get_embeddings_by_ids``) on both backends. ``model``
  is optional on both constructors; without one a service browses existing
  collections.
* ``sqlite:///path`` is accepted wherever a database URI is: ``KAVALAI_DB_URI``
  for the agent server and migrations, ``DatabaseManager.get_sessionmaker``,
  and :func:`~kavalai.rag.rag_service_from_uri`, the counterpart of
  ``PostgresRagService.from_uri`` that picks the RAG service from the URI
  scheme and forwards further keyword options to it.
* ``delete_many(ids, collection_name=None)`` on every RAG service (one
  statement per collection on the SQL backends; a loop over ``delete`` by
  default), and, in the optional tier, ``delete_by_metadata(collection_name,
  match)`` and ``replace(collection_name, texts, metadata_list,
  source_ids=None, *, match=None, source_id=None)``. A ``match`` is equality
  on top-level keys with scalar values, served by ``metadata @> :match`` on
  PostgreSQL. ``replace`` embeds first, then deletes and inserts in one
  transaction, so a failure leaves the old rows; empty ``texts`` deletes the
  selection.
* ``min_similarity=`` on ``query`` and ``query_batch``.
* ``stats_receiver=`` on ``query``, ``query_batch``, ``index``, ``index_batch``
  and ``replace``, and on the RAG service constructors as the default. Each
  embedding call's ``ModelCallStat`` goes to it; a ``rag_query`` node passes
  the run's receiver.
* ``provision=False`` on the RAG services: no DDL; a missing registry reads as
  empty and indexing into a missing collection raises ``RuntimeError`` naming
  ``create_collection()``. Collections are created beforehand with
  ``create_collection(name, dim, *, model=None, vector_type=None)``, which
  issues DDL whatever ``provision`` says, and ``ensure_registry()`` is public.
* ``vector_type="halfvec"`` on ``PostgresRagService`` (pgvector 0.7 or
  later): 16-bit embeddings and HNSW indexes for up to 4,000 dimensions. The
  type is read back from the collection's column.
* Filtered PostgreSQL queries enable ``hnsw.iterative_scan = relaxed_order``
  for their transaction on pgvector 0.8 or later, so a filter whose rows lie
  away from the query still returns ``top_k`` rows.
* ``KAVALAI_RAG_MODEL`` registers the ``default`` RAG service when the agent
  server starts, over the index at ``KAVALAI_RAG_URI`` (a Postgres URI or
  ``sqlite:///file``) in the optional ``KAVALAI_RAG_SCHEMA``, with the
  normalizer from ``KAVALAI_EMBEDDING_NORMALIZER_YAML``; a deployment with one
  index needs no setup module. The URI is required with the model: the index
  is not assumed to live in the agent database.

Persistence and observability
"""""""""""""""""""""""""""""

* ``model_call_stats.session_id`` and ``run_id`` (agents migration ``0005``):
  every model call a run makes — the query embedding of a ``rag_query`` node
  included — is attributed to its agent, session and run, so cost per run and
  per conversation is a query.

  * ``TaskLogger.log_model_call``, ``TokenAccumulator``, ``StatsBridge`` and
    ``AgentService.add_model_call_stats`` take ``session_id`` and ``run_id``;
    ``get_model_call_stats`` filters by ``agent_id``, ``session_id`` and
    ``run_id``.
  * ``MemoryTaskLogger.model_calls`` holds ``ModelCallRecord`` objects
    carrying the ids, with ``model_calls_for_run``; ``SqliteTaskLogger``'s own
    table gains the columns and ``get_model_calls(run_id)`` filters by them.

* ``record_nodes`` and ``record_payloads`` on every task logger: record no
  node rows, or keep names, timings, errors and token counts but not the
  prompts, inputs, outputs and model-call payloads.
* ``write_node`` and ``write_model_call``, the public hooks a task logger
  backend implements, and ``TeeTaskLogger`` to put a logger of one's own —
  a meter, say — beside the database one.
* ``AgentService.list_sessions(agent_ids, *, search, external_id_prefix,
  exclude_external_id_prefix, start, end, limit, offset)`` — the backoffice
  list's query, scoped to several agents at once — and
  ``AgentService.purge_sessions(before, agent_ids=None, batch_size=1000)``,
  which deletes idle sessions in batches, yields each batch's ids, and blanks
  the purged sessions' model-call payloads while keeping their token counts.
* ``migrate(set_name, connection=…)`` runs a migration set on an open
  connection, inside the caller's transaction, and ``migrate_async`` does the
  same from inside an event loop, with an ``AsyncConnection`` or a URI.

Serving and tools
"""""""""""""""""

* :func:`kavalai.server.public_events`, an event filter for streams served to
  people other than the operator (no node events, token usage or restart
  reasons; a failure's text replaced by a fixed message quoting the run id),
  and ``event_filter=`` on ``stream_sse_events``, ``create_agent_router`` and
  ``create_agent_app``. ``KAVALAI_AGENT_PUBLIC_EVENTS`` applies it under
  ``python -m kavalai.server``.
* ``kavalai.server.sse_response`` and ``AgentRequest[InputT]``, so a route of
  a host's own speaks the same SSE protocol as the router.
* :mod:`kavalai.net`, a guard against server-side request forgery for tools
  that fetch a URL the model chooses. :func:`~kavalai.net.is_public_address`
  and :func:`~kavalai.net.ensure_public_url` refuse loopback, private,
  link-local, carrier-grade NAT, multicast, reserved and cloud metadata
  targets, and any IPv6 address that maps, translates or tunnels to such an
  IPv4 address. :class:`~kavalai.net.PublicOnlyTransport` is an httpx
  transport that resolves a host once, checks every address and connects to
  the address it checked, so DNS rebinding cannot redirect it; each redirect
  hop is checked again. ``make_http_request(allow_private_networks=True)`` and
  ``make_crawl_url(allow_private_networks=True)`` build the bundled tools for
  an agent meant to reach an intranet; the switch is an argument of the
  factory, not of the tool, so the model cannot set it.
* The chat widget ships in the wheel as ``kavalai.widget``
  (``kavalai/widget/kaval-chatbot.js`` and ``.css``, moved from
  ``chatbotwidget/``); ``widget_dir()`` and ``asset_path(name)`` locate the
  installed files for a Python host, and :doc:`reference/widget` documents it.
  New options:

  * ``texts`` for every visible string, aria labels and error messages
    included, and a disclosure label, ``AI assistant``, on by default
    (``disclosure: false`` removes it).
  * ``onFeedback(runId, vote, comment)`` with thumbs and an optional comment
    box, and ``widget.on(...)`` events (``open``, ``close``, ``reply``,
    ``error``, ``resize``, ``feedback``).
  * ``agentConnector`` ``headers`` (an object or a function), ``onResponse``,
    ``setConversationId`` and ``storage`` (``"session"``, ``"local"``,
    ``"none"``); the reply carries the ``runId`` of ``workflow_started``.
  * ``--kcb-font-family`` and ``--kcb-font-size``.

Backoffice
""""""""""

* SQLite for the backoffice. ``KAVALAI_BO_DB_URI`` accepts a ``sqlite:///path``
  URI, the backoffice migration set applies to SQLite, and a project has a
  ``db_type`` — ``postgresql`` (default) or ``sqlite``, in which case its
  ``db_name`` is the agent database file. The project form and the projects
  page show the fields the chosen type needs.
* ``GET /projects/{project_id}/llm-call-stats`` accepts ``agent_id``,
  ``session_id`` and ``run_id``. The **Model calls** page links each call to
  its conversation and to its run's tasks, filters by the ``run_id`` and
  ``session_id`` query parameters, and is reached from a conversation's
  **Model calls** button. The task debugger lists the run's model calls —
  tokens and duration per call — beneath its tasks.
* ``GET /projects/{project_id}/rag/collections`` returns each collection's
  name, model, dimension, schema version and entry count.

Packaging, testing and text
"""""""""""""""""""""""""""

* Four extras dividing ``common`` by weight: ``runtime`` (provider SDKs, MCP,
  FastAPI, asyncpg, sqlite-vector), ``webtools`` (crawl4ai), ``fastembed`` and
  ``backoffice`` (Authlib, itsdangerous, scikit-learn, sse-starlette).
  ``common`` installs all four and keeps its meaning.
* :mod:`kavalai.testing`, test doubles in the base install that replace the
  model and nothing else. :class:`~kavalai.testing.ScriptedLlmClient` answers
  from a list of replies or a function, streams each reply through the base
  client's streamer, retry and restart handling, reports a
  :class:`~kavalai.ModelCallStat` for every call and records the requests it
  received; the instance is itself an engine ``client_factory``.
  :class:`~kavalai.testing.FakeEmbeddingClient` embeds any text
  deterministically by hashing its words, and
  :func:`~kavalai.testing.fake_providers` registers both under a provider name
  for a ``with`` block and restores the registries on exit.
* :mod:`kavalai.text`: ``parse_html`` reduces a page to its title, text blocks
  with their heading paths, links and robots directives in one pass, with the
  boilerplate rules as parameters; ``chunk_blocks`` and ``chunk_markdown`` pack
  blocks into chunks of about ``target_chars`` (1200) and never over
  ``max_chars`` (2000), splitting at lines, sentences and words before
  cutting. Standard library only, so it runs under Pyodide, and linear in its
  input. ``tools/zerocostchatbot`` uses it, and ``build_index.py`` gains
  ``--target-chars``.

Changed
^^^^^^^

Workflow engine and LLM clients
"""""""""""""""""""""""""""""""

* An ``llm_kwargs`` key that is not a field of ``LlmClientParameters`` fails
  the workflow load, naming the key and listing the valid ones, with a hint
  towards ``max_output_tokens`` for ``max_tokens``,
  ``max_completion_tokens``, ``num_predict`` and ``max_new_tokens``; a value of
  the wrong type fails too. Such keys were ignored before.
  ``workflow.clients.build_parameters`` refuses them as well.
* A ``restart`` event is emitted only by a node that streams; a node that
  streams nothing has no partial output for a client to discard.
* A run that fails with a :class:`~kavalai.WorkflowException` is recorded as
  failed on its run row, as other failures already were.
* A RAG service registered by name is built once per engine and kept, instead
  of on every ``rag_query`` execution.
* The OpenAI embedding client records the response's ``model`` and ``usage``
  only; the vectors are no longer copied into ``model_call_stats``.
* The OpenAI client sends a structured-output schema as ``text.format``, so
  the SDK no longer validates a truncated answer before the stream reports
  why it stopped. An OpenAI response that is incomplete for another reason,
  and an Anthropic stop at ``model_context_window_exceeded``, raise
  ``LlmClientException``. An error a client raises as a ``RuntimeError``
  subclass reaches the stream consumer as that type.

Retrieval
"""""""""

* ``source_ids=[]`` matches nothing: ``query`` returns ``[]`` and
  ``query_batch`` one empty list per text, without embedding; ``None`` still
  means no filter. ``index_batch`` with ``source_ids=[]`` and non-empty texts
  raises the length error. A query on a collection that does not exist returns
  ``[]`` without embedding.
* The registry's model is authoritative: an existing collection is queried and
  indexed with the model recorded for it, one embedding client per model. The
  constructor's ``model`` is the model for *new* collections; a mismatch logs
  a warning. A service built with ``model=None`` can query and index existing
  collections and refuses only to create one.
* Read paths (``list_collections``, ``get_stats``, ``count_entries``,
  ``query``, the deletes) no longer create the registry.
* When two processes create one collection at once with different dimensions
  or models, the one whose registry row lost raises ``ValueError`` instead of
  carrying on.
* ``SqliteRagService`` uses the shared storage model: a registry and a table
  per collection, each with its own embedding dimension, instead of a single
  ``rag_index`` table with one dimension per file. A file in the old layout is
  refused with a message asking for the index to be rebuilt; the
  ``table_name`` constructor argument is gone. ``collection_name=None`` now
  means ``"default"``, as on Postgres, rather than every collection.
* ``examples/ragindex/index_csv.py --replace`` uses ``replace``, one source
  per transaction. ``--index`` in ``index_csv.py`` and ``query_index.py`` is a
  database URI or a SQLite file path; the ``postgres`` shorthand, which read
  ``KAVALAI_DB_URI``, is gone.

Persistence and observability
"""""""""""""""""""""""""""""

* ``sessions.updated_at`` is moved by every run and so records a session's
  last activity; before, nothing updated it after the session was created.
  Migration ``0005`` backfills it from each session's last run, adds composite
  indexes — ``sessions(agent_id, external_id)``,
  ``sessions(agent_id, updated_at)``, ``sessions(updated_at)``,
  ``chat_messages(session_id, created_at)``,
  ``chat_messages(agent_id, created_at)``,
  ``model_call_stats(agent_id, created_at)`` — and drops the single-column
  indexes they replace. ``SQLITE_SCHEMA_VERSION`` is ``5``.
* A task logger's ``max_payload_bytes`` caps model-call payloads as well as
  node payloads.
* ``AgentService.delete_history_for_session`` also blanks the session's
  model-call payloads.
* ``kavalai.backoffice.sessions.get_sessions_summary`` delegates to
  :func:`kavalai.agent_service.summarise_sessions`, where ``SessionSummary``
  now lives.
* Migrations run over the runtime's async drivers — asyncpg for
  ``postgresql://``, aiosqlite for ``sqlite://`` — through Alembic's
  ``run_sync`` recipe, instead of converting the URI to psycopg2. A URI that
  names a synchronous driver is run on that driver. ``migrate()`` called
  inside a running event loop runs on a worker thread. Its ``schema``,
  ``skip_create_schema`` and ``max_wait`` are keyword-only, and SQLite is no
  longer waited for.
* Backoffice migration ``0002`` runs in batch mode, and UUID columns in the
  backoffice set use ``uuid_column()``, so the set applies on SQLite as it
  does on Postgres.

Serving and tools
"""""""""""""""""

* ``http_request`` refuses private, loopback, link-local and cloud metadata
  targets with :class:`~kavalai.net.UnsafeUrlError`, and is a coroutine
  function. The guarded client ignores ``HTTP_PROXY`` / ``HTTPS_PROXY``; with
  ``use_proxy=True`` only the URL pre-check applies, since the proxy resolves
  the name. ``crawl_url`` refuses such a URL with ``success=False`` and a
  ``Refused:`` message, and withholds the content when crawl4ai reports a
  final URL that fails the check.
* The widget no longer retries a turn the server has started: once an SSE
  frame has arrived, a broken stream ends with the ``interrupted`` text
  instead of sending the message again and paying for the run twice. Statuses
  below 500 are not retried either.

Backoffice
""""""""""

* The conversation list is ordered by last activity — the time of a session's
  most recent run — and labels its timestamp accordingly. It no longer depends
  on Postgres-only SQL (``DISTINCT ON``, ``jsonb_typeof``):
  :func:`~kavalai.db.json_typeof` and :func:`~kavalai.db.json_array_length`
  render per dialect and a window function ranks the messages.
* ``POST /projects/{project_id}/rag/query`` no longer requires ``model``: an
  existing collection is embedded with its recorded model, which the PCA
  projection uses as well. The RAG explorer shows the selected collection's
  recorded model instead of asking for one, and drops **All Collections**,
  since a query searches exactly one collection.

Packaging
"""""""""

* The agent image installs ``kavalai[runtime]`` (``--build-arg EXTRAS=…`` for
  more) and the backoffice image ``kavalai[runtime,backoffice]``.
* Install hints name the narrowest extra, e.g.
  ``pip install "kavalai[runtime]"``; the agent server, the backoffice, its
  embedding projector, FastEmbed and the crawl4ai tools fail with a hint
  instead of a bare ``ImportError``.

Removed
^^^^^^^

* ``kavalai.llm_clients.kwargs_mapper``, which nothing imported and which
  disagreed with the clients.
* ``psycopg2-binary`` from every extra, and
  ``kavalai.migrate_db.ensure_sync_scheme``.
* The RAG services no longer write embedding statistics into
  ``model_call_stats`` themselves. A standalone indexing job that wants the
  record passes ``stats_receiver=StatsBridge(task_logger, agent_id)``.
* ``PostgresRagService``'s ``agent`` parameter.
* The private task logger hooks ``_log_node_impl`` and
  ``_log_model_call_impl`` (now ``write_node`` / ``write_model_call``), and
  ``kavalai.workflow.tasklog.postgres._to_orm_stat``.
* ``chatbotwidget/`` at the repository root; the widget lives in
  ``kavalai/widget/``. ``tools/zerocostchatbot/htmlmd.py`` and the tool's own
  chunker, replaced by :mod:`kavalai.text`.

Fixed
^^^^^

* ``AgentService.get_chat_history`` returned the oldest ``limit`` messages of
  a session instead of the most recent ones, so a long conversation lost its
  latest turns from the model's view.
* A response cut off at the output limit was returned as if complete: partial
  text, or for structured output JSON repaired into a model with content
  missing. Every client now checks the provider's stop reason.
* Gemini usage without a candidate token count (a cap spent on thoughts alone)
  no longer fails the stats record.
* The wheel carries ``default_prompt_template.j2``; ``Agent()`` from an
  installed 1.0.x wheel raised ``FileNotFoundError``.
* ``sse-starlette``, imported by the backoffice, is declared rather than
  arriving through ``mcp``; the dead ``demo_agents/**`` package-data globs are
  gone.
* Widget styles: the button reset no longer overrides the send button,
  launcher, greeting and choice chips, and the ``hidden`` attribute is
  honoured, so the typing indicator and a closed window no longer show.
  Conversation ids are generated on pages without a secure context.
* A ``normalizer`` given to a RAG service was never applied: the services
  passed it to the embedding client without asking for normalisation. It is
  now applied on the index side and on the query side alike.
* SQLite ``delete_by_metadata`` does not treat JSON ``true`` as the number 1,
  matching PostgreSQL.
* The Postgres insert casts embeddings to the schema-qualified
  ``public.vector`` type, as the query always did.

Upgrading
^^^^^^^^^

Migrations and stored data:

* Run the agents migrations (``python -m kavalai.migrate_db agents``) for
  revision ``0005``. It rewrites ``sessions`` once. On a large PostgreSQL
  database the indexes can be built beforehand with ``CREATE INDEX
  CONCURRENTLY`` under the names above, and the revision then leaves them.
  Embedding vectors that earlier releases copied into
  ``model_call_stats.response_data`` are not removed by the migration; clear
  them when convenient with ``update model_call_stats set response_data =
  null where call_type = 'embedding' and response_data is not null;``.
* Browser (Pyodide) SQLite databases are recreated on first use, since
  ``SQLITE_SCHEMA_VERSION`` moved to ``5``.
* An index built under 1.0.3 by a RAG service that had a ``normalizer`` holds
  unnormalised vectors, while its queries are now normalised. Rebuild such an
  index, or construct the service without the normalizer.

Workflows and code:

* A workflow whose ``llm_kwargs`` carries a key the clients do not know — most
  often ``max_tokens`` — no longer loads. Rename it (``max_output_tokens``) or
  remove it; it had no effect before.
* An agent that must reach an intranet through ``http_request`` or
  ``crawl_url`` registers ``make_http_request(allow_private_networks=True)``
  / ``make_crawl_url(allow_private_networks=True)`` instead. A direct
  synchronous call of ``http_request`` now returns a coroutine.
* ``PostgresRagService(session_maker, model=None, *, normalizer=None,
  schema=None, provision=True, stats_receiver=None, vector_type="vector")``:
  the positional ``agent`` parameter is gone and every option after ``model``
  is keyword-only. Pass ``normalizer=`` by name; replace ``agent=`` with
  ``stats_receiver=StatsBridge(task_logger, agent_id)`` where the statistics
  are wanted.
* ``model=`` on a RAG service now names the model for collections it creates.
  Existing collections are embedded with their recorded model, and a service
  without a model can query them, where it used to raise.
* A caller that computes ``source_ids`` and may produce an empty list now gets
  no hits for it, rather than a search of the whole collection. Pass ``None``
  where "no restriction" is meant.
* A task logger subclass overriding ``_log_node_impl`` /
  ``_log_model_call_impl`` implements ``write_node`` /
  ``write_model_call(stats, *, agent_id, session_id, run_id)`` instead. Code
  that imported ``_to_orm_stat`` to store statistics passes the Pydantic
  ``ModelCallStat`` to ``AgentService.add_model_call_stats`` or to a
  ``StatsBridge``.

Installation:

* Code that used psycopg2 because ``kavalai[common]`` happened to install it
  — a sync engine on a ``postgresql://`` URI, for instance — must now depend
  on ``psycopg2-binary`` itself, or move to asyncpg. ``python -m
  kavalai.migrate_db`` needs neither change: it uses asyncpg, and an explicit
  ``postgresql+psycopg2://`` URI still works where psycopg2 is installed.
* A service that installed ``common`` only to serve workflows can install
  ``kavalai[runtime]``; add ``fastembed`` for local embedding models and
  ``webtools`` for ``crawl_url`` / ``web_search``.
* Pages that load the widget from ``chatbotwidget/`` load it from
  ``kavalai/widget/`` (or from the installed package, through
  ``kavalai.widget.widget_dir()``).

1.0.3 — 2026-08-28
------------------

Third-party providers register by name, the workflow engine gains ``rag_query``
and ``parallel`` nodes and an explicit lifecycle, and :mod:`kavalai.eval`
grades a running agent. The packaging extras and several environment variables
are renamed, so read *Changed* and *Removed* before upgrading.

Added
^^^^^

* Provider registries (:mod:`kavalai.llm_clients.registry`):
  :func:`~kavalai.register_llm_provider`,
  :func:`~kavalai.register_embedding_provider` and
  :func:`~kavalai.register_rag_service` accept a class, a dotted path or a
  callable, so a third-party client is one registration away. ``BaseLlmClient``,
  ``BaseEmbeddingClient`` and ``ensure_user_turn`` are exported for that purpose,
  and ``KAVALAI_PROVIDER_MODULES`` loads such modules at start-up.
* ``rag_query`` workflow node and ``WorkflowEngine(rag_services=…)``; a node
  resolves its service as *node → graph → "default"*.
* ``parallel`` workflow node with concurrent branch execution.
* Engine lifecycle: ``await engine.connect()`` / ``await engine.aclose()``, or
  the async context manager, open and release the MCP sessions once per engine.
* ``Agent(allowed_tools=…)`` and ``allowed_tools`` on ``agent`` nodes, with
  ``"*"`` and ``proto://server.*`` patterns.
* Fleet-wide model defaults: ``WorkflowEngine(default_llm_model=…,
  default_llm_parameters=…)``, filled by the server from
  ``KAVALAI_DEFAULT_LLM_MODEL`` and the ``KAVALAI_LLM_*`` variables.
* Evaluation package :mod:`kavalai.eval` (``SimpleEvaluator``,
  ``JudgeEvaluator``, YAML case files) and the ``kavalai-eval`` console script.
* Six agent skills shipped in the wheel and installed by ``kavalai-skills
  install``.
* ``gpu`` extra (``fastembed-gpu``) for local embedding on an NVIDIA GPU.
* Key-free ``web_search`` tool over DuckDuckGo, and a ``crawl4ai`` Compose
  service.
* ``KAVALAI_AGENT_SETUP_MODULE`` registers tools and RAG services before the
  agent server loads its workflow.
* Migrations: ``model_call_stats`` records ``cached_prompt_tokens`` and
  ``reasoning_tokens``; ``tasks`` records ``seq``, ``parent_task_name`` and
  ``tool_uri``; ``users.active_project_id`` is cleared when its project is
  deleted.
* Documentation: quickstart, architecture, comparison, serving, guides,
  reference, cookbook and deployment pages; examples ``green_village``,
  ``bakery``, ``business_info_agent``, ``ragindex`` and ``chat_client``.

Changed
^^^^^^^

* **Breaking.** Packaging extras collapsed to ``common``, ``common_web``,
  ``gpu``, ``test`` and ``docs``; the per-provider extras (``openai``,
  ``gemini``, ``anthropic``, ``ollama``, ``rag``, ``postgres``, ``mcp``,
  ``server``, ``tools``, ``all``, …) are gone. Install with
  ``pip install "kavalai[common]"``.
* **Breaking.** Environment variables renamed: ``GOOGLE_OAUTH_CLIENT_ID`` /
  ``_SECRET`` → ``KAVALAI_BO_GOOGLE_CLIENT_ID`` / ``_SECRET``,
  ``FRONTEND_URL`` → ``KAVALAI_BO_FRONTEND_URL``, ``BACKOFFICE_HOST`` /
  ``_PORT`` → ``KAVALAI_BO_HOST`` / ``_PORT``, ``KAVALAI_LLM_TIMEOUT`` →
  ``KAVALAI_LLM_TIMEOUT_SECONDS``, ``TOR_PROXY_HOST`` / ``_PORT`` →
  ``KAVALAI_TOR_PROXY_HOST`` / ``_PORT``. ``KAVALAI_BO_SESSION_SECRET_KEY`` is
  required and has no fallback.
* ``create_model_call_stat(duration_sections=…)`` renamed to
  ``duration_seconds``.
* The Gemini client retries only HTTP 429; 400, 401 and 403 raise immediately.
* Integration tests carry the ``integration`` marker and are deselected by
  default.

Removed
^^^^^^^

* **Breaking.** ``KAVALAI_OPENAI_SERVICE_TIER`` — use
  ``KAVALAI_LLM_SERVICE_TIER`` or ``llm_kwargs``.
* ``kavalai.tools.websearch`` (Serper, LangSearch, Google Custom Search) and
  their API-key variables; the RSS tool.
* ``cost`` and ``currency`` columns on ``model_call_stats`` (see
  :doc:`guides/observability` for the reason).
* ``KAVALAI_DEFAULT_EMBEDDING_MODEL``.
* ``kavalai/tools/index_csv.py`` and ``cli_chat.py`` — now
  ``examples/ragindex`` and ``examples/chat_client``.

Fixed
^^^^^

* ``PostgresTaskLogger`` dropped ``cached_prompt_tokens`` and
  ``reasoning_tokens``.
* A stale ``active_project_id`` after a project was deleted or a member removed
  made every project-scoped backoffice endpoint answer 403.
* The backoffice sessions page issued one query per session.

1.0.2 — 2026-08-11
------------------

Streaming execution, the Anthropic client and a SQLite RAG service, on a
flattened package layout with Alembic migrations.

Added
^^^^^

* ``AnthropicClient``.
* ``SqliteRagService`` — a sqlite-vector file index that also runs in the
  browser — behind the ``BaseRagService`` interface shared with
  ``PostgresRagService``.
* Streaming: ``WorkflowEngine.run_stream()`` yielding ``WorkflowStreamEvent``,
  ``POST /stream_agent`` on the agent server, per-node ``stream_delta`` /
  ``stream_instructions`` / ``stream_partials`` flags and
  ``stream_timeout_seconds`` on ``LlmClientParameters``.
* Alembic migration sets ``agents`` and ``backoffice`` replace the plain-SQL
  scripts.

Changed
^^^^^^^

* **Breaking.** Package layout flattened: ``kavalai.agents.*`` moved to the top
  level (``kavalai.agent``, ``kavalai.db``, ``kavalai.server``, …).
* **Breaking.** ``LlmClientParameters`` no longer defaults ``temperature`` and
  ``top_p``; the provider's defaults apply.
* All workflow persistence goes through ``AgentService``.

Removed
^^^^^^^

* **Breaking.** ``kavalai.workflow.storage`` (``DataStorage``, ``RunHandle``,
  ``InMemoryDataStorage``, ``SqliteDataStorage``) and the ``RagService`` class,
  replaced by ``AgentService`` and the RAG services above.

1.0.1 — 2026-07-06
------------------

First release on PyPI.

* A minimal, Pyodide-compatible core with optional extras; Python 3.12 or
  later.
* LLM clients for OpenAI, Gemini and Ollama behind one streaming interface, a
  FastEmbed embedding client, and ``BrowserLLMClient`` (WebLLM) for execution
  in the browser.
* The planning agent and function kernel (Python, REST and MCP tools).
* The workflow engine with ``start``, ``end``, ``llm``, ``agent``,
  ``function``, ``if`` and ``switch`` nodes, YAML definitions and SVG rendering.
* PostgreSQL/pgvector RAG service.
* The agent REST server and the backoffice (FastAPI and Angular) with agents,
  conversations, RAG, workflow and task pages.
* The documentation site.
