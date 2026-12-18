Configuration
=============

Kaval.AI is configured with environment variables. Library code never reads them
on its own — only the processes do (``python -m kavalai.server``,
``python -m kavalai.migrate_db``, ``kavalai-eval``, the backoffice), and the
client constructors fall back to their provider's key variable. Anything you
build yourself can pass the same values explicitly: the engine takes
``default_llm_model`` and ``default_llm_parameters``, and a normalizer is
installed with :func:`~kavalai.set_default_normalizer`.
``.env.example`` in the repository lists every variable, and
``tests/test_config_drift.py`` checks it against the code in both directions.

In development, keep them in a ``.env`` file and load it with
`python-dotenv <https://pypi.org/project/python-dotenv/>`_:

.. code-block:: python

   import dotenv

   dotenv.load_dotenv()

Provider credentials
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``OPENAI_API_KEY``
     - Used by :class:`~kavalai.OpenAIClient` and ``openai/…`` models.
   * - ``GEMINI_API_KEY``
     - Used by :class:`~kavalai.GeminiClient` and ``gemini/…`` models.
   * - ``ANTHROPIC_API_KEY``
     - Used by :class:`~kavalai.AnthropicClient` and ``anthropic/…`` models.
       Note the ``_API_`` — ``ANTHROPIC_KEY`` is **not** read.
   * - ``SCW_SECRET_KEY``
     - Scaleway IAM secret key. Used by :class:`~kavalai.ScalewayClient`,
       ``scaleway/…`` models and ``scaleway/…`` embeddings.
   * - ``SCW_DEFAULT_PROJECT_ID``
     - Optional. The Scaleway project ``scaleway/…`` requests are billed to;
       the default project of the key's organisation when unset.
   * - ``OLLAMA_HOST``
     - Ollama endpoint. Default ``http://localhost:11434``. No key needed.
   * - ``OPENAI_BASE_URL``
     - Read by the OpenAI SDK, not by Kaval.AI: points ``openai/…`` models at
       a proxy or an OpenAI-compatible endpoint when no ``base_url`` is passed.
   * - ``GOOGLE_API_KEY``
     - Read by the ``google-genai`` SDK, which prefers it over
       ``GEMINI_API_KEY`` when both are set. Kaval.AI reads only
       ``GEMINI_API_KEY``.

Each client also accepts ``api_key=`` (or ``host=``) directly, which wins over
the environment. :doc:`providers` lists every provider these credentials belong
to, and how to find out which models each one offers.

Models
------

Read by ``python -m kavalai.server`` and, for the judge, by ``kavalai-eval``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``KAVALAI_DEFAULT_LLM_MODEL``
     - Model used when a workflow and its nodes both omit ``llm_model``, as
       ``provider/model``. The agent server passes it to the engine as
       ``default_llm_model``; an engine built in Python takes the argument
       directly.
   * - ``KAVALAI_LLM_TEMPERATURE``, ``KAVALAI_LLM_TOP_P``,
       ``KAVALAI_LLM_REASONING_EFFORT``, ``KAVALAI_LLM_SERVICE_TIER``
     - Fleet-wide defaults for every model call, passed to the engine as
       ``default_llm_parameters`` and to the eval judge. A graph's or node's
       ``llm_kwargs`` override them: node > graph > these > provider defaults.
       An unset value leaves the provider's own default in force.
   * - ``KAVALAI_LLM_PROMPT_CACHE``
     - Prompt caching at the model provider for every model call: ``short``,
       ``long`` or ``none``, with the precedence of the variables above.
       Unset, each provider behaves as it does by itself, under which
       Anthropic caches nothing. See :doc:`../guides/caching`.
   * - ``KAVALAI_LLM_MAX_OUTPUT_TOKENS``
     - Most tokens a model call may generate, reasoning tokens included. A
       call that reaches it raises
       :class:`~kavalai.llm_clients.base_client.OutputTruncatedError` instead
       of returning a partial answer. Unset leaves the provider's own limit in
       force; Anthropic, which requires a value, is sent ``64000``.
   * - ``KAVALAI_LLM_TIMEOUT_SECONDS``
     - Seconds before a model call is abandoned. Default ``30``.
   * - ``KAVALAI_LLM_STREAM_TIMEOUT_SECONDS``
     - Inactivity timeout between streamed chunks. Defaults to twice the
       plain timeout.
   * - ``KAVALAI_EMBEDDING_NORMALIZER_YAML``
     - Path to a YAML file describing a custom embedding
       :class:`~kavalai.Normalizer`. The agent server and the ``ragindex``
       example install it with :func:`~kavalai.set_default_normalizer` at
       start-up.
   * - ``FASTEMBED_THREADS``
     - Thread count for local ``fastembed`` embedding.
   * - ``FASTEMBED_CACHE_DIR``
     - Where ``fastembed`` caches downloaded models. Worth setting in a
       container so the model is not re-downloaded on every start.
   * - ``KAVALAI_PROVIDER_MODULES``
     - Comma-separated modules the agent server imports before loading the
       workflow, so any backends they register with
       :func:`~kavalai.register_llm_provider`,
       :func:`~kavalai.register_embedding_provider` or
       :func:`~kavalai.register_rag_service` can be named from the YAML. Every
       dotted registration is resolved afterwards, so a mistyped path fails at
       start-up rather than at the first request that reaches that node.

Agent database
--------------

Read by ``python -m kavalai.server`` and ``python -m kavalai.migrate_db agents``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``KAVALAI_DB_URI``
     - Connection string for the agent database, e.g.
       ``postgresql://user:pass@host:5432/kavalai``.
   * - ``KAVALAI_DB_SCHEMA``
     - Schema holding the runtime tables. Default ``public``; ``agents`` by
       convention.
   * - ``KAVALAI_RAG_MODEL``
     - Embedding model of the ``default`` RAG service. Setting it registers
       that service at start-up, without a setup module, so a workflow's
       ``rag_query`` nodes resolve. The normalizer from
       ``KAVALAI_EMBEDDING_NORMALIZER_YAML``, when set, is attached to it.
   * - ``KAVALAI_RAG_URI``
     - Where that index lives, as a database URI (``sqlite:///site.rag.db``
       or a Postgres URI). Required whenever ``KAVALAI_RAG_MODEL`` is set —
       the index is not assumed to live in the agent database.
   * - ``KAVALAI_RAG_SCHEMA``
     - Schema holding the RAG tables. Optional; the backend's default
       otherwise.
   * - ``KAVALAI_DB_POOL_SIZE``
     - SQLAlchemy pool size. Default ``0``.
   * - ``KAVALAI_DB_MAX_OVERFLOW``
     - Pool overflow. Default ``0``.
   * - ``KAVALAI_SQL_ECHO``
     - Log every SQL statement. Default ``false``. Useful once, noisy always.

Agent server
------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``KAVALAI_AGENT_WORKFLOW_PATH``
     - Path to the workflow YAML to serve. Required.
   * - ``KAVALAI_AGENT_SETUP_MODULE``
     - Optional module imported before the workflow is loaded — a dotted name
       or a ``.py`` path. Registers the ``python://`` tools and named RAG
       services the workflow refers to; a workflow with a ``rag_query`` node
       naming a registered service cannot be built without it.
   * - ``KAVALAI_AGENT_HOST``
     - Bind address. Default ``0.0.0.0``.
   * - ``KAVALAI_AGENT_PORT``
     - Port. Default ``10000``.
   * - ``KAVALAI_AGENT_PUBLIC_EVENTS``
     - Serve ``/stream_agent`` through
       :func:`~kavalai.server.public_events`: no node events, no token
       counts, no restart reasons, and a fixed message quoting the run id in
       place of a failed run's error text. Default ``false``. Set it when
       people other than the operator reach the server.
   * - ``KAVALAI_AGENT_RUN_TIMEOUT_SECONDS``
     - Seconds after which a run is cancelled and recorded as failed, passed
       to the engine as ``run_timeout``. Unset sets no limit.
   * - ``KAVALAI_AGENT_OTEL``
     - Export every run to OpenTelemetry over OTLP/HTTP: a trace per run and
       token and latency histograms. Default ``false``. Needs the ``otel``
       extra. See :ref:`observability-opentelemetry`.
   * - ``KAVALAI_AGENT_OTEL_CAPTURE_CONTENT``
     - Attach each model call's request and response to its span. Default
       ``false``: the request is the whole prompt, and the endpoint is
       commonly a third party's.
   * - ``KAVALAI_AGENT_FEEDBACK_ATTACHMENTS``
     - Accept image attachments on ``POST /feedback``. Default ``false``:
       anyone who reaches the chat could otherwise store images in the agent
       database. See :doc:`../guides/feedback`.
   * - ``KAVALAI_AGENT_ANSWER_CACHE``
     - Where cached answers are kept: a registered answer-cache name
       (``memory``), or a URI whose scheme is one, which the store receives
       as ``uri=``. Unset, they are kept in the agent database. See
       :doc:`../guides/caching`.
   * - ``KAVALAI_AGENT_CACHE_TTL_SECONDS``
     - Seconds a cached answer lives when the request that stores it names
       no ``cache_ttl``, passed to the engine as ``cache_ttl``. Unset, there
       is no default lifetime and storing without one is refused.
   * - ``KAVALAI_AGENT_CACHE_CONTROLS``
     - Let requests set the answer-cache fields (``use_cache``,
       ``store_cache``, ``cache_ttl``, ``cache_scope``, ``cache_global``,
       ``cache_key``). Default ``false``, and such a request is answered 403:
       a client that can store an answer decides what later requests of its
       scope are served. Turn it on only behind authentication.
   * - ``OTEL_EXPORTER_OTLP_ENDPOINT``, ``OTEL_EXPORTER_OTLP_HEADERS``
     - Read by the OpenTelemetry SDK, not by Kaval.AI: where the exporters
       send, and the headers they send. The per-signal forms
       (``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``, ``…_METRICS_ENDPOINT``,
       ``…_TRACES_HEADERS``, ``…_METRICS_HEADERS``) take precedence. See
       :ref:`deploy-opentelemetry`.
   * - ``OTEL_SERVICE_NAME``, ``OTEL_RESOURCE_ATTRIBUTES``
     - Read by the OpenTelemetry SDK: the service name on every span and
       metric — the workflow's name when unset — and further resource
       attributes.
   * - ``KAVALAI_AGENT_BASIC_AUTH_USER``
     - Basic-auth username. Auth is disabled only when both this and the
       password are unset; setting either one enables it.
   * - ``KAVALAI_AGENT_BASIC_AUTH_PASSWORD``
     - Basic-auth password.

See :doc:`../tutorials/serving`.

Backoffice
----------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``KAVALAI_BO_DB_URI``
     - Connection string for the backoffice's **own** database — separate from
       any agent database.
   * - ``KAVALAI_BO_DB_SCHEMA``
     - Schema for the backoffice tables.
   * - ``KAVALAI_BO_HOST``
     - Interface ``python -m kavalai.backoffice.server`` binds to. Default
       ``127.0.0.1``.
   * - ``KAVALAI_BO_PORT``
     - Port for the backoffice server. Default ``12800``.
   * - ``KAVALAI_BO_GOOGLE_CLIENT_ID``
     - Google OAuth client id. Optional: with neither this nor the secret
       set, users sign in with a password only.
   * - ``KAVALAI_BO_GOOGLE_CLIENT_SECRET``
     - Google OAuth client secret. Set together with the client id, or not
       at all.
   * - ``KAVALAI_BO_SESSION_SECRET_KEY``
     - Signing key for session cookies. Required, with no development
       fallback: a cookie signed with a well-known key is a backoffice that
       looks as if it works until it is exposed.
   * - ``KAVALAI_BO_SESSION_COOKIE_SECURE``
     - Whether the session cookie carries the ``Secure`` attribute, so that a
       browser sends it over HTTPS only. Default ``true``. Set it to
       ``false`` only for a backoffice served over plain HTTP, such as a
       local one; any other value than ``true`` or ``false`` stops the
       start-up.
   * - ``KAVALAI_BO_ENCRYPTION_KEY``
     - Key the model-provider API keys stored in the backoffice are
       encrypted with (AES-256-GCM): 32 bytes, base64, generated by
       ``python -m kavalai.backoffice.secrets generate-key``. Optional:
       without it no key can be stored, and the provider variables of the
       backoffice's own environment (``OPENAI_API_KEY`` and the like) apply.
       A malformed value stops the start-up. It is kept apart from the
       session key so that rotating one leaves the other intact.
   * - ``KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS``
     - Earlier encryption keys, comma-separated. They decrypt and never
       encrypt, so stored keys stay readable while
       ``python -m kavalai.backoffice.secrets rotate`` re-encrypts them under
       the current key.
   * - ``KAVALAI_BO_ANALYSIS_WORKER``
     - Whether the process runs the worker that analyses conversations for
       the projects that switch the analysis on. Default ``true``; a lease
       per project keeps replicas from analysing one project twice. Any
       value other than ``true`` or ``false`` stops the start-up.
   * - ``KAVALAI_BO_FRONTEND_URL``
     - Where a completed Google sign-in is redirected to. Required when the
       Google client is set, unused otherwise.

The backoffice refuses to start without the session key, with only one of the
two Google variables, or with a Google client and no front-end URL; the
message names the missing variable.

Tools
-----

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Description
   * - ``KAVALAI_TOR_PROXY_HOST`` / ``KAVALAI_TOR_PROXY_PORT``
     - Tor proxy used by ``http_request(use_proxy=True)``. Default
       ``localhost`` / ``8118``.

See :doc:`tools`.

A worked example
----------------

A ``.env`` for local development against Docker Compose:

.. code-block:: bash

   # Provider
   OPENAI_API_KEY=sk-...
   KAVALAI_DEFAULT_LLM_MODEL=openai/gpt-5.6-luna

   # Agent database (runtime tables)
   KAVALAI_DB_URI=postgresql://kavalai:kavalai@localhost:5432/kavalai
   KAVALAI_DB_SCHEMA=agents

   # Agent server
   KAVALAI_AGENT_WORKFLOW_PATH=examples/support_agent/support_agent.yaml
   KAVALAI_AGENT_PORT=10000

   # Backoffice (its own database)
   KAVALAI_BO_DB_URI=postgresql://kavalai:kavalai@localhost:5432/kavalai
   KAVALAI_BO_DB_SCHEMA=backoffice
   KAVALAI_BO_SESSION_SECRET_KEY=change-me
   # Plain HTTP on localhost; leave unset behind HTTPS.
   KAVALAI_BO_SESSION_COOKIE_SECURE=false
   # Optional: Google sign-in beside passwords.
   KAVALAI_BO_GOOGLE_CLIENT_ID=...
   KAVALAI_BO_GOOGLE_CLIENT_SECRET=...
   KAVALAI_BO_FRONTEND_URL=http://localhost:8400

.. warning::

   A ``.env`` holds credentials. Keep it out of source control, and prefer your
   platform's secret store in production. The workflow YAML supports
   ``url_env`` / ``command_env`` / ``username_env`` / ``password_env`` for
   exactly this reason — see :doc:`yaml`.
