=======
Caching
=======

Much of a prompt is the same from one model call to the next: the
instructions, the tool descriptions, the conversation so far. **Prompt
caching** is the provider keeping its processed form of that repeated text, so
that a later call which begins with the same text is read at a fraction of the
input price and starts answering sooner. The model still runs and still writes
a new answer; what is saved is the reading of the repeated part.

This guide describes how prompt caching is requested, how Kaval.AI arranges a
prompt so that it can be cached, and how to see whether it was.

What a provider caches
----------------------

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
----------------------------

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
------------------------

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
----------------------------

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
------------------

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
