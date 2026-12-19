"""The prompt-cache case each provider's integration tests run.

A cache that stops hitting raises no error; the bill grows. Each provider
test file calls :func:`ask_twice_with_a_long_shared_prefix` against the real
API and asserts on the cached tokens the second call reports, which catches a
change in how a prompt is assembled or a cache parameter is sent.

The tests are marked ``costly``: each sends two prompts of several thousand
tokens, so they run by hand when the client they cover changes, never in CI.
"""

import asyncio
from uuid import uuid4

from kavalai.llm_clients.base_client import BaseLlmClient, ChatHistory, ChatMessage


def long_shared_prefix(rules: int = 400) -> str:
    """A system prompt well above every provider's minimum cacheable length.

    It opens with a value no earlier run has sent, so the first call of a
    test finds nothing in the cache and the second finds what the first left.
    400 rules are some eight thousand tokens; a local model with a smaller
    context window takes fewer.
    """
    rules = "\n".join(
        f"Rule {number}: an order numbered {number} is packed on shelf "
        f"{number % 17} and leaves through gate {number % 5}."
        for number in range(1, rules + 1)
    )
    return f"Warehouse handbook, edition {uuid4()}.\n{rules}"


async def ask_twice_with_a_long_shared_prefix(
    client: BaseLlmClient, rules: int = 400
) -> None:
    """Two calls that differ only in their last message."""
    handbook = long_shared_prefix(rules)
    for question in ("Which gate does order 12 use?", "Which shelf holds order 40?"):
        await client.chat_completions(
            chat_history=ChatHistory(
                messages=[
                    ChatMessage(role="system", content=handbook),
                    ChatMessage(role="user", content=question),
                ]
            )
        )
        # A provider needs a moment before a prompt it has just seen is served.
        await asyncio.sleep(2)
