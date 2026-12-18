Caching
=======

Kaval.AI can save work in two places:

* **Prompt caching** — the model provider keeps the start of a prompt that
  repeats, so the next call reads it at a fraction of the price and answers
  sooner. The model still writes a new answer each time.
* **The answer cache** — Kaval.AI keeps the whole output of a workflow run,
  and a later run with the same input is served it without running at all.

This tutorial turns each on in a few lines. :doc:`../guides/caching` covers
every option and the reasons behind them.

The examples call ``openai/gpt-5.6-luna``, so they need ``OPENAI_API_KEY``
and the ``runtime`` extra. They use top-level ``await``, as in a notebook or
``python -m asyncio``; the outputs are from real runs.

Step 1: cache a long prompt
---------------------------

A prompt caches only from its first character up to the first thing that
changes. Put the fixed text first — here a handbook of some six thousand
tokens — and the question last:

.. code-block:: python

   from kavalai import (
       ChatHistory,
       ChatMessage,
       LlmClientParameters,
       ModelStatsReceiver,
       make_client,
   )

   HANDBOOK = "\n".join(
       f"Rule {n}: order {n} is packed on shelf {n % 17} and leaves "
       f"through gate {n % 5}."
       for n in range(1, 301)
   )


   class PrintUsage(ModelStatsReceiver):
       def receive_model_stats(self, stats):
           print(
               f"  input={stats.prompt_tokens} "
               f"read={stats.cached_prompt_tokens} "
               f"written={stats.cache_write_prompt_tokens}"
           )


   client = make_client(
       "openai/gpt-5.6-luna",
       LlmClientParameters(prompt_cache="short"),
       stats_receiver=PrintUsage(),
   )

   for question in ["Which gate does order 12 use?",
                    "Which shelf holds order 40?"]:
       history = ChatHistory(messages=[
           ChatMessage(role="system", content=HANDBOOK),
           ChatMessage(role="user", content=question),
       ])
       print(await client.chat_completions(chat_history=history))

.. code-block:: text

     input=6018 read=0 written=6015
   Order 12 uses gate 2.
     input=6017 read=6003 written=11
   Order 40 is packed on shelf 6.

The first call wrote the handbook to the provider's cache. The second asked
something else, yet 6003 of its 6017 input tokens were read from the cache.

``prompt_cache`` is ``short``, ``long`` or ``none``. OpenAI caches a repeated
prompt even without it, and the setting chooses how long; Anthropic caches
nothing unless it is set. In a workflow, the same setting goes in
``llm_kwargs`` — ``WorkflowBuilder(..., llm_kwargs={"prompt_cache":
"short"})`` or ``llm_kwargs: {prompt_cache: short}`` in YAML — and
``KAVALAI_LLM_PROMPT_CACHE=short`` sets it for a whole deployment.

Step 2: reuse a workflow's answer
---------------------------------

The answer cache needs somewhere to keep answers. An engine with an
``AgentService`` keeps them in its agent database, here an in-memory SQLite
one. ``cache_ttl`` is how long, in seconds, a stored answer is served:

.. code-block:: python

   from pydantic import BaseModel

   from kavalai.agent_service import AgentService
   from kavalai.db import db_manager
   from kavalai.workflow import WorkflowBuilder


   class Message(BaseModel):
       user_message: str


   class Reply(BaseModel):
       agent_response: str


   await db_manager.init_sqlite()
   service = AgentService(db_manager.get_sqlite_sessionmaker())

   engine = (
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
       .build_engine(agent_service=service, cache_ttl=3600)
   )

Nothing is cached until a run asks. ``use_cache=True`` lets a run be answered
from the cache; ``store_cache=True`` stores the answer of a run that executed.
The ``external_id`` says who is asking:

.. code-block:: python

   async def ask(question, visitor):
       state = await engine.run(
           {"user_message": question},
           external_id=visitor,
           use_cache=True,
           store_cache=True,
       )
       print(
           f"{visitor}: cached={state.cached}, "
           f"{state.token_usage['model_calls']} model call(s), "
           f"{state.duration_seconds:.2f} s"
       )


   await ask("Why is the sea salty?", "visitor-7")
   await ask("Why is the sea salty?", "visitor-7")
   await ask("Why is the sea salty?", "visitor-8")

.. code-block:: text

   visitor-7: cached=False, 1 model call(s), 4.37 s
   visitor-7: cached=True, 0 model call(s), 0.00 s
   visitor-8: cached=False, 1 model call(s), 1.72 s

The second question from ``visitor-7`` was answered from the cache, with no
model call. ``visitor-8`` asked the same thing and the workflow ran again:
answers belong to the caller who stored them, so one person's answer is never
served to another.

A run served from the cache is still a run — it has its own run id, enters
the conversation and is counted:

.. code-block:: python

   listing = await service.list_sessions()
   for row in listing["sessions"]:
       print(row.external_id, row.runs_count, row.cached_runs_count)

.. code-block:: text

   visitor-8 1 0
   visitor-7 2 1

In the backoffice such a run carries a **Served from cache** badge, and the
conversation list can be filtered to the conversations that have one.

Step 3: prepare answers everyone shares
---------------------------------------

When the same questions come from everyone and the answers are not personal,
compute them ahead of time and share them. ``GLOBAL_SCOPE`` stores answers
for every caller of the agent, instead of for one ``external_id``. A script —
run nightly, or whenever the data changes — stores the answers with
``store_cache`` alone:

.. code-block:: python

   from kavalai import GLOBAL_SCOPE

   PREPARED = ["Why is the sky blue?", "How long does an egg take to boil?"]

   for question in PREPARED:
       await engine.run(
           {"user_message": question},
           store_cache=True,
           cache_ttl=24 * 3600,
           cache_scope=GLOBAL_SCOPE,
       )

Requests then read with ``use_cache`` alone:

.. code-block:: python

   async def answer(question, visitor):
       state = await engine.run(
           {"user_message": question},
           external_id=visitor,
           use_cache=True,
           cache_scope=GLOBAL_SCOPE,
       )
       print(f"{visitor} {question!r}: cached={state.cached}")


   await answer("Why is the sky blue?", "visitor-21")
   await answer("Why is the sky blue?", "visitor-22")
   await answer("Why is grass green?", "visitor-21")
   await answer("Why is grass green?", "visitor-22")

.. code-block:: text

   visitor-21 'Why is the sky blue?': cached=True
   visitor-22 'Why is the sky blue?': cached=True
   visitor-21 'Why is grass green?': cached=False
   visitor-22 'Why is grass green?': cached=False

Both visitors were served the prepared answer. A question nobody prepared runs
the workflow as usual and, without ``store_cache``, is not stored — so the
script alone decides what is shared. Running the script again replaces each
answer and starts its lifetime anew.

Before you turn it on
---------------------

A served answer is a copy, so check that a copy is what you want:

* **No step runs.** A workflow that writes something — an order, a ticket —
  does not write it when the answer comes from the cache.
* **The conversation is not part of the key.** Cache questions that stand on
  their own, not replies that depend on what was said before.
* **An answer is served until its lifetime ends**, even if the data behind it
  has changed. Store it again to refresh it.
* **There are no silent defaults.** Storing without a lifetime is refused, and
  so is a run with neither an ``external_id`` nor a ``cache_scope``: answers
  are shared between callers only when ``GLOBAL_SCOPE`` says so.

Where next
----------

* :doc:`../guides/caching` — matching on a key of your own (``cache_key``),
  what a served run records, keeping answers in Redis or another store, and
  the request fields of the agent server.
* :doc:`../guides/observability` — what the cached token counts cost.
