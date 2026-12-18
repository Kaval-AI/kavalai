=======
Caching
=======

Two things can be kept from one run for the next, and they are independent of
each other.

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * -
     - Answer cache
     - Prompt caching
   * - What is reused
     - The whole output of an earlier run with the same input.
     - The provider's processed form of the text a model call begins with.
   * - What is saved
     - The run: no node executes and no model is called.
     - Part of the input price and of the latency of a call. The model still
       runs and writes a new answer.
   * - Who keeps it
     - A store of the deployment: the agent database, or one the host
       provides.
     - The model provider.
   * - How it is asked for
     - ``use_cache`` and ``store_cache``, per run. Both are off by default.
     - ``prompt_cache`` in ``llm_kwargs``. Some providers also cache without
       being asked.

:doc:`../tutorials/caching` turns both on in three short steps; this guide
covers every option and the reasons behind them.

The answer cache
----------------

Some inputs recur over data that changes slowly: the same questions about a
weekly report, the same lookups against a catalogue that is updated once a
day. Running the workflow again for each of them repeats model calls whose
result is already known. The **answer cache** stores the output of a run and
serves it to a later run with the same input.

It is controlled by arguments of :meth:`~kavalai.workflow.engine.WorkflowEngine.run` and
``run_stream``. Nothing in a workflow document switches it on: whether an
answer may be reused depends on who asks and when, which the document does
not know.

Reading and storing
~~~~~~~~~~~~~~~~~~~

Two switches are separate because two different callers use them.
``use_cache`` lets a run be answered from the store; ``store_cache`` makes a
run that executed store its output.

.. list-table::
   :header-rows: 1
   :widths: 14 14 72

   * - ``use_cache``
     - ``store_cache``
     - The run
   * - off
     - off
     - Executes. The cache is not touched. This is the default.
   * - on
     - off
     - Is served a stored answer if there is one, and executes otherwise
       without storing — a request served from answers computed ahead of
       demand.
   * - off
     - on
     - Always executes and replaces the stored answer — the script that
       computes those answers, or refreshes them.
   * - on
     - on
     - Is served a stored answer, or executes and stores its own — an answer
       cached when it is first asked for.

The engine below records into an in-memory SQLite agent database, which is
then also where the answers are kept:

.. code-block:: python

   import asyncio

   from pydantic import BaseModel

   from kavalai.agent_service import AgentService
   from kavalai.db import db_manager
   from kavalai.workflow import WorkflowBuilder


   class Message(BaseModel):
       user_message: str


   class Reply(BaseModel):
       agent_response: str


   def guide(**engine_arguments):
       return (
           WorkflowBuilder("Village guide", llm_model="openai/gpt-5.6-luna")
           .data_model("input", Message)
           .data_model("output", Reply)
           .start("reply")
           .llm(
               "reply",
               prompt="Answer the visitor in one sentence.",
               inputs={"message": "input"},
               output="output",
               next="end",
           )
           .end()
           .build_engine(**engine_arguments)
       )


   async def main():
       await db_manager.init_sqlite()
       service = AgentService(db_manager.get_sqlite_sessionmaker())
       engine = guide(agent_service=service, cache_ttl=3600)

       for _ in range(2):
           state = await engine.run(
               {"user_message": "Why is the sea salty?"},
               external_id="visitor-7",
               use_cache=True,
               store_cache=True,
           )
           print(
               f"cached={state.cached} run={state.run_id[:8]} "
               f"{state.duration_seconds:.2f} s, "
               f"{state.token_usage['model_calls']} model call(s)"
           )
           print(state.output_data["agent_response"])

       listing = await service.list_sessions()
       row = listing["sessions"][0]
       print(row.external_id, row.runs_count, row.cached_runs_count)


   asyncio.run(main())

.. code-block:: text

   cached=False run=1fd61786 4.03 s, 1 model call(s)
   The sea is salty because rain and rivers gradually dissolve minerals
   and salts from rocks and carry them into the ocean, where water
   evaporates but the salts remain and accumulate.
   cached=True run=dede1f98 0.00 s, 0 model call(s)
   The sea is salty because rain and rivers gradually dissolve minerals
   and salts from rocks and carry them into the ocean, where water
   evaporates but the salts remain and accumulate.
   visitor-7 2 1

The second run has a run id of its own and is counted as a run of the
session; it called no model. ``state.cached`` says which of the two happened.

Answers computed ahead of demand use the switches one at a time. A script
runs the workflow for each expected input with ``store_cache``; requests then
set ``use_cache`` only, so an input nobody prepared is answered by a normal
run and is not stored. Here the entries are kept in a
:class:`~kavalai.answer_cache.MemoryAnswerCache` and shared by every caller:

.. code-block:: python

   from kavalai import GLOBAL_SCOPE, MemoryAnswerCache

   QUESTIONS = ["Why is the sea salty?", "Why is the sky blue?"]


   async def main():
       engine = guide(answer_cache=MemoryAnswerCache())

       for question in QUESTIONS:
           await engine.run(
               {"user_message": question},
               store_cache=True,
               cache_ttl=24 * 3600,
               cache_scope=GLOBAL_SCOPE,
           )

       for question in ["Why is the sky blue?", "Why is grass green?"]:
           state = await engine.run(
               {"user_message": question},
               external_id="visitor-7",
               use_cache=True,
               cache_scope=GLOBAL_SCOPE,
           )
           print(f"{question} cached={state.cached}")

.. code-block:: text

   Why is the sky blue? cached=True
   Why is grass green? cached=False

The script is ordinary code of the deployment, run on whatever schedule the
data changes. The library provides no scheduler and no list of inputs: which
inputs are worth preparing, and when their answers go stale, is knowledge of
the application.

The key
~~~~~~~

An entry is found under a key derived from four things:

* **The agent** — the workflow's name.
* **The workflow** — a fingerprint of the workflow document, of the engine's
  ``default_llm_model`` and ``default_llm_parameters``, and of the
  ``templates=`` values of the run. An answer written under another prompt or
  another model has another key and is never served. The fingerprint does not
  cover the Python functions a workflow calls or the data they read.
* **The scope** — whose entries these are.
* **What was asked** — the run's validated input, or the caller's
  ``cache_key``.

The **scope** is the ``external_id`` of the run unless ``cache_scope`` names
another one. Entries are therefore private to one caller by default: what one
user was answered is never served to another. ``cache_scope=GLOBAL_SCOPE``
shares the entries between every caller of the agent. A run with neither an
``external_id`` nor a ``cache_scope`` is refused rather than given the global
scope, because sharing answers between callers by accident is the failure
with the worst consequence.

``GLOBAL_SCOPE`` is an object, not a reserved string, so no ``external_id``
can name it. Nor is it ``None``, which is the default of ``cache_scope`` and
the value a missing identifier most often produces —
``cache_scope=user.get("id")`` for a request without a user. Were ``None``
the global scope, that request would read and write every caller's answers;
as it is, it falls back to the run's ``external_id`` or is refused. Inside a
store the global scope is recorded as ``None`` (a ``NULL`` ``scope``), since
by then the choice has been made and checked. Over HTTP, where ``null`` and
a missing field mean the same, a request asks for it with
``"cache_global": true``.

Two inputs match when they are equal as data; the cache does not judge whether
two differently worded questions mean the same. ``cache_key`` replaces the
input in the key with any JSON-serialisable value of the caller's choosing —
a normalised form of the question, or the input together with the version of
the data it was answered from:

.. code-block:: python

   first = await engine.run(
       {"user_message": "When does the bakery open?"},
       external_id="visitor-7",
       use_cache=True,
       store_cache=True,
       cache_ttl=3600,
       cache_key={"topic": "bakery-hours"},
   )
   second = await engine.run(
       {"user_message": "bakery opening time??"},
       external_id="visitor-7",
       use_cache=True,
       cache_key={"topic": "bakery-hours"},
   )
   print(first.cached, second.cached)
   print(second.output_data == first.output_data)

.. code-block:: text

   False True
   True

An entry keeps the input of the run that wrote it, so a run served under a
custom key can be compared with the request it answered.

Lifetime
~~~~~~~~

``cache_ttl`` is the lifetime of an entry in seconds, fixed when the entry is
written. A run's own ``cache_ttl`` takes precedence over the engine's
(``WorkflowEngine(cache_ttl=…)``). There is no built-in lifetime: none suits
both data that changes hourly and data that changes monthly, so a run that
stores without one is refused.

An expired entry is not served; the engine checks the expiry of every entry
it reads, whatever the store does. Storing again under the same key replaces
the entry and starts a new lifetime, which is how a script refreshes an
answer before it expires.

A cache argument that could not be honoured is refused before the run is
recorded — a missing scope or lifetime, a ``cache_key`` that is not
JSON-serialisable, an engine with nowhere to keep answers, or ``cache_ttl``,
``cache_scope`` or ``cache_key`` without either switch. An argument that was
silently ignored would leave a run the caller believes was cached.

What a hit records
~~~~~~~~~~~~~~~~~~

A run served from the cache is a run. It has its own run id in the caller's
session, its user and assistant messages enter the chat history, and it is
counted wherever runs are counted. What distinguishes it:

* ``WorkflowState.cached`` is true, as is ``cached`` on the
  ``workflow_completed`` event and in the ``/run_agent`` response.
* ``runs.cached`` is set, and ``runs.cache_source_run_id`` names the run that
  computed the answer, when that run was recorded. The source run may since
  have been deleted; the entry does not depend on it.
* ``runs.context`` holds the input and a ``cache`` object: the key, the scope
  and the entry's source run, creation time and expiry.
* With a task logger configured, the run has one task, named ``cache``,
  whose inputs are the same and whose output is the answer, so the task
  debugger shows a run of one step.
* It makes no model call. Its ``token_usage`` reports ``model_calls: 0``.

No node runs, so the stream of a served run consists of ``workflow_started``
and ``workflow_completed``: the answer arrives whole in ``output_data``, with
no node events and no streamed text.

In the backoffice a served run carries a **Served from cache** badge, and the
conversation list can be narrowed to conversations with or without one
(:doc:`../ui/index`). Feedback on a served run is recorded against that run,
like feedback on any other.

What is left to the caller
~~~~~~~~~~~~~~~~~~~~~~~~~~

The library cannot tell whether an answer is safe to reuse. Storing is off by
default for that reason, and the following are the caller's to decide.

* **Side effects.** A served run executes no node — no function, no tool. A
  workflow that writes something, such as an order, answers from the cache
  without writing it.
* **Conversation history.** The key does not contain the conversation. An
  entry stored from a run in the middle of a conversation may reflect its
  earlier turns, and an entry is served whatever was said before. Storing
  from sessions without earlier messages, and setting ``use_cache`` only on
  requests that stand on their own, avoids both.
* **Freshness.** Until its lifetime ends an entry is served even if the data
  behind it has changed. Storing again replaces it; a version of the data in
  ``cache_key`` makes an old entry unreachable at once.
* **Personal data.** An entry is a copy of a run's input and output. A
  request to erase a person's data has to cover the store;
  ``delete_scope(agent_name, external_id)`` removes that person's entries.
* **A wrong answer.** It is repeated until the entry expires, is replaced or
  is deleted.

Handled by the engine in every case: only a completed run is stored — never
one that failed, timed out or was truncated. A store that fails does not fail
the run: a failed read is treated as a miss and a failed write stores
nothing, and both are logged. Two identical requests that miss at the same
moment both execute, and the later one's answer is kept.

Stores
~~~~~~

Where the entries are kept is a property of the engine.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Store
     - Behaviour
   * - The agent database
     - The default for an engine with an ``agent_service``. Entries are rows
       of ``cached_answers``: they survive a restart and are shared by every
       process on the database. The database expires nothing by itself — an
       expired row stays, unserved, until ``purge_expired()`` removes it.
   * - :class:`~kavalai.answer_cache.MemoryAnswerCache`
     - A dictionary of the process, for tests, notebooks and a deployment of
       one process. ``max_entries`` (1024 by default) bounds it, dropping
       the entry stored longest ago.
   * - A custom store
     - Anything that implements :class:`~kavalai.answer_cache.BaseAnswerCache`, passed as
       ``WorkflowEngine(answer_cache=…)``.

An engine with neither an ``answer_cache`` nor an ``agent_service`` refuses
the cache arguments. ``engine.connect()`` and ``engine.aclose()`` call the
store's hooks of the same names, so a store that holds a connection is opened
and released with the engine.

A store is three methods over an opaque key of 64 characters and one value.
The engine derives the key, checks expiry and records the hit, so a
key-value store keeps an entry as a JSON string:

.. code-block:: python

   from typing import Optional

   from kavalai import BaseAnswerCache, CachedAnswer


   class KeyValueAnswerCache(BaseAnswerCache):
       """Cached answers as JSON strings in a key-value client."""

       def __init__(self, uri: str = "") -> None:
           self.uri = uri
           self.client: dict[str, str] = {}

       async def get(self, key: str) -> Optional[CachedAnswer]:
           stored = self.client.get(key)
           if stored is None:
               return None
           return CachedAnswer.model_validate_json(stored)

       async def set(self, key: str, entry: CachedAnswer) -> None:
           self.client[key] = entry.model_dump_json()

       async def delete(self, key: str) -> None:
           self.client.pop(key, None)

The dictionary stands for the client of a key-value service; with a real one
the three methods make its get, set and delete calls, and ``set`` may pass
the entry's remaining lifetime to the service's own expiry to reclaim space.
Three further methods are optional — ``delete_scope``, ``purge_expired`` and
``list_entries`` — and a store names the ones it implements in
``capabilities``, which ``supports()`` reads.

:func:`kavalai.testing.check_answer_cache` runs the contract against a store,
and :func:`~kavalai.llm_clients.registry.register_answer_cache` gives it a name by which an agent
server can select it, as it stands or as the scheme of a URI:

.. code-block:: python

   from kavalai import register_answer_cache
   from kavalai.llm_clients.registry import make_answer_cache
   from kavalai.testing import check_answer_cache

   await check_answer_cache(KeyValueAnswerCache())
   print("The store keeps the contract.")

   register_answer_cache("kv", KeyValueAnswerCache)
   store = make_answer_cache("kv://cache.internal:6379/0")
   print(type(store).__name__, store.uri)
   print(store.supports("purge_expired"))

.. code-block:: text

   The store keeps the contract.
   KeyValueAnswerCache kv://cache.internal:6379/0
   False

Over HTTP
~~~~~~~~~

The agent server's request body has a field for each argument —
``use_cache``, ``store_cache``, ``cache_ttl``, ``cache_scope``, ``cache_key``
and ``cache_global``, which stands for ``cache_scope=GLOBAL_SCOPE``. A client
that may set them decides which answers other requests are served, so a
server honours them only when it is built with ``cache_controls=True``
(``KAVALAI_AGENT_CACHE_CONTROLS`` for the bundled server):

.. code-block:: python

   import httpx

   from kavalai.server import create_agent_app


   def http(app):
       return httpx.AsyncClient(
           transport=httpx.ASGITransport(app=app),
           base_url="http://agent",
           timeout=120,
       )


   body = {
       "data": {"user_message": "Why is the sky blue?"},
       "external_id": "visitor-7",
       "use_cache": True,
       "store_cache": True,
   }
   app = create_agent_app(
       engine, auth_dependency=lambda: None, cache_controls=True
   )
   async with http(app) as client:
       for _ in range(2):
           response = await client.post("/run_agent", json=body)
           answer = response.json()
           print(response.status_code, answer["run_id"][:8], answer["cached"])

.. code-block:: text

   200 e10454f1 False
   200 a4f9fc58 True

Without ``cache_controls`` a request that sets any of the fields is answered
``403``:

.. code-block:: python

   app = create_agent_app(engine, auth_dependency=lambda: None)
   async with http(app) as client:
       response = await client.post("/run_agent", json=body)
       print(response.status_code, response.json()["detail"])

.. code-block:: text

   403 This server does not accept answer-cache fields from requests
   (store_cache, use_cache).

A request the engine would refuse — one with no scope, or storing with no
lifetime — is answered ``422`` with the engine's message, before a stream is
opened.

A host that must decide per request — only for some users, only for some
inputs — serves the workflow from a route of its own and passes the arguments
to ``engine.run_stream`` itself (:doc:`../tutorials/serving`).
``KAVALAI_AGENT_ANSWER_CACHE`` selects the bundled server's store and
``KAVALAI_AGENT_CACHE_TTL_SECONDS`` its default lifetime
(:doc:`../reference/config`). ``kavalai-eval`` sets none of the fields, so an
evaluation always grades a run that executed.

Prompt caching
--------------

Much of a prompt is the same from one model call to the next: the
instructions, the tool descriptions, the conversation so far. **Prompt
caching** is the provider keeping its processed form of that repeated text, so
that a later call which begins with the same text is read at a fraction of the
input price and starts answering sooner. The model still runs and still writes
a new answer; what is saved is the reading of the repeated part.

The sections below describe how prompt caching is requested, how Kaval.AI
arranges a prompt so that it can be cached, and how to see whether it was.

What a provider caches
~~~~~~~~~~~~~~~~~~~~~~

Every provider matches a **prefix**. A call reads from the cache only when it
is identical to an earlier call from its first character up to the cached
point, and the model, the reasoning effort and the output schema count as part
of that text. A prompt of fixed instructions with one changing value on its
second line therefore shares one line with the next call, however long the
instructions after it are.

Two further conditions apply on every provider. A prefix shorter than the
provider's minimum — between about one and four thousand tokens, depending on
the model — is not cached, and no error says so. And a cached prefix is kept
for a limited time, which each read renews.

The providers differ in whether they cache without being asked:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Prefix
     - Without a setting
   * - ``anthropic/``
     - Nothing is cached. Caching happens only for the parts of a request
       that ask for it.
   * - ``openai/``
     - A repeated prefix is cached automatically, for the provider's default
       lifetime.
   * - ``gemini/``
     - A repeated prefix is cached implicitly.
   * - ``scaleway/``, ``ollama/``
     - Whatever the model server does by itself. Kaval.AI sends nothing and
       records the cached count where the provider reports one.

The ``prompt_cache`` setting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prompt caching is controlled as reasoning effort is: by one field of
:class:`~kavalai.LlmClientParameters`, which each client sends under its
provider's own parameter.

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - Value
     - ``anthropic/``
     - ``openai/``
   * - ``short``
     - ``cache_control`` of type ``ephemeral`` — kept for 5 minutes
     - ``prompt_cache_options.ttl`` of ``30m``
   * - ``long``
     - ``cache_control`` with ``ttl`` of ``1h``
     - ``prompt_cache_options.ttl`` of ``12h``
   * - ``none``
     - nothing is sent
     - nothing is sent

The Gemini, Scaleway and Ollama clients send nothing for any value, because
their providers offer no such control. ``none`` exists so that a node can
decline a default set for the graph or the deployment; it does not stop a
provider that caches by itself. Left unset, each provider behaves as in the
table of the previous section.

The setting is given wherever ``reasoning_effort`` is, with the same
precedence — a node's ``llm_kwargs``, then the graph's, then the engine's
defaults:

.. code-block:: yaml

   llm_kwargs:
     reasoning_effort: low
     prompt_cache: short

In Python it is ``LlmClientParameters(prompt_cache="short")``, and for every
workflow an agent server runs, the ``KAVALAI_LLM_PROMPT_CACHE`` environment
variable (:doc:`../reference/config`). A value outside the three fails when
the workflow is loaded.

A longer lifetime is not free. The providers that charge for writing a cache
entry charge more than their plain input price for the written tokens, and
more again for the long lifetime, so ``long`` pays only where calls with the
same prefix arrive further apart than the short lifetime. A prompt that is
written on every call and never read costs more than one that is not cached at
all; `Reading the counts`_ shows how to recognise it.

A second field, ``prompt_cache_key``, is a routing hint for the providers that
take one (OpenAI): calls that share a key and a prefix are directed to the
same cache. When ``prompt_cache`` is ``short`` or ``long`` the workflow engine
fills it with the workflow and node name, since the calls of one node share
their instructions. A key given in ``llm_kwargs`` is kept as it is; OpenAI
accepts at most 64 characters.

How a prompt is arranged
~~~~~~~~~~~~~~~~~~~~~~~~

The engine builds each call so that what recurs comes first.

An ``llm`` node sends a system message — the rendered ``prompt`` followed by
the node's ``inputs`` — and then the chat history, which ends with the current
user message. What two calls of the node share is the prompt up to its first
changing value. Inputs that change on every turn, such as retrieved passages,
end the shared prefix before the history begins.

An ``agent`` node sends a system message, the chat history, and one message
per step of its loop:

* The system message lists the tool descriptions and the calling instructions
  before the task and its context variables. The tools are the same for every
  run of the node, so they are a prefix all its runs share.
* The step message lists the steps executed so far before the step counter.
  The message of one step therefore begins with the whole message of the step
  before it.

A session longer than ``history_limit`` loses its oldest messages a fifth of
the limit at a time, not one per turn. A window that moved with every turn
would begin with a different message on each call and never match the one
before; cut in steps, the history keeps its first message for several turns.
``history_max_chars`` still trims message by message.

On Anthropic, which caches only what a request marks, the client marks two
points: the end of the system message, and the end of the message before the
last. The last message is the new turn, or an agent's step message, which no
later call repeats as it is, so it is not marked. An agent's step trace is
therefore not read from the cache on Anthropic, while the system message and
the history before it are.

Writing a prompt that caches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The arrangement above covers what the engine composes. Within a prompt the
order is the author's: put the text that never changes first and every
``{{ … }}`` reference after it.

.. code-block:: yaml

   prompt: |
     You answer questions about the delivery terms below.
     {{ templates.delivery_terms }}

     Customer: {{ context.input.customer_name }}

Reversing the last two parts would end the shared prefix at the customer's
name, before the terms. The same holds for a date, a request identifier or any
other value that differs between calls: placed near the top, it leaves nothing
after it to reuse.

A value passed as ``templates=`` to a run is part of the prompt like any other
text. If it differs between runs, the shared prefix ends where it is inserted.

Reading the counts
~~~~~~~~~~~~~~~~~~

Every model call records two counts beside its input: the tokens read from the
provider's cache and the tokens written to it. Both are parts of
``prompt_tokens``, which is the whole input on every provider. A run's
``token_usage`` carries their sums when they are not zero.

The workflow below sends a handbook of some six thousand tokens with every
question:

.. code-block:: python

   import asyncio

   from pydantic import BaseModel

   from kavalai.workflow import WorkflowBuilder

   HANDBOOK = "\n".join(
       f"Rule {number}: order {number} is packed on shelf {number % 17} "
       f"and leaves through gate {number % 5}."
       for number in range(1, 301)
   )


   class Message(BaseModel):
       user_message: str


   class Reply(BaseModel):
       agent_response: str


   async def main():
       engine = (
           WorkflowBuilder(
               "Warehouse desk",
               llm_model="openai/gpt-5.6-luna",
               llm_kwargs={"prompt_cache": "short"},
           )
           .data_model("input", Message)
           .data_model("output", Reply)
           .start("reply")
           .llm(
               "reply",
               prompt="Answer from the warehouse handbook.\n" + HANDBOOK,
               inputs={"message": "input"},
               output="output",
               next="end",
           )
           .end()
           .build_engine()
       )
       state = await engine.run(
           {"user_message": "Which gate does order 12 use?"}
       )
       print(state.output_data["agent_response"])
       print(state.token_usage)


   asyncio.run(main())

The first execution writes the prompt to the cache:

.. code-block:: text

   Order 12 uses gate 2.
   {'model_calls': 1, 'prompt_tokens': 6062, 'completion_tokens': 20,
    'total_tokens': 6082, 'cache_write_prompt_tokens': 6059}

A second execution, a few seconds later, reads it:

.. code-block:: text

   Order 12 leaves through gate 2.
   {'model_calls': 1, 'prompt_tokens': 6062, 'completion_tokens': 21,
    'total_tokens': 6083, 'cached_prompt_tokens': 6059}

Three tokens of 6062 were read as fresh input: the part of the request after
the cached prefix.

The same counts are recorded for each call in ``model_call_stats``
(``cached_prompt_tokens`` and ``cache_write_prompt_tokens``), shown on the
backoffice's **Model Calls** page and reported to OpenTelemetry;
:doc:`observability` describes them and how to price them. Two patterns are
worth looking for:

* A read count of zero on calls that repeat a long prompt. Something near the
  top of the prompt changes between calls, or the prompt is shorter than the
  provider's minimum.
* A write count as large as the input on every call, with no reads. The
  prompt is cached and never reused — on a provider that charges for the
  write, this costs more than not caching.
