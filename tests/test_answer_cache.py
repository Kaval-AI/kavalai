"""The answer cache's key, entry model and in-memory store."""

from datetime import datetime, timedelta, timezone

import pytest

from kavalai.answer_cache import (
    GLOBAL_SCOPE,
    BaseAnswerCache,
    CachedAnswer,
    MemoryAnswerCache,
    answer_cache_key,
    fingerprint,
)
from kavalai.testing import check_answer_cache

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def make_entry(answer="yes", *, agent="desk", scope="user-1", lifetime=60):
    return CachedAnswer(
        output_data={"agent_response": answer},
        agent_name=agent,
        scope=scope,
        fingerprint="f" * 64,
        created_at=NOW,
        expires_at=NOW + timedelta(seconds=lifetime),
    )


def key(**overrides):
    parts = {
        "agent_name": "desk",
        "workflow_fingerprint": "f" * 64,
        "scope": "user-1",
        "value": {"user_message": "hello"},
    }
    return answer_cache_key(**{**parts, **overrides})


def test_a_key_is_a_sha256_digest_that_ignores_the_order_of_fields():
    assert len(key()) == 64
    assert key(value={"a": 1, "b": 2}) == key(value={"b": 2, "a": 1})


@pytest.mark.parametrize(
    "changed",
    [
        {"agent_name": "other"},
        {"workflow_fingerprint": "0" * 64},
        {"scope": "user-2"},
        {"scope": None},
        {"value": {"user_message": "goodbye"}},
    ],
)
def test_every_part_of_a_key_changes_it(changed):
    assert key(**changed) != key()


def test_the_global_scope_cannot_be_named_by_an_external_id():
    assert key(scope=None) != key(scope="global")
    assert repr(GLOBAL_SCOPE) == "GLOBAL_SCOPE"


def test_a_key_value_that_is_not_json_is_refused():
    with pytest.raises(ValueError, match="cache key is not JSON-serialisable"):
        key(value={"when": NOW})


def test_a_fingerprint_ignores_the_order_of_fields():
    assert fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})


def test_an_entry_expires_at_its_expiry_time():
    entry = make_entry(lifetime=60)

    assert not entry.is_expired(NOW + timedelta(seconds=59))
    assert entry.is_expired(NOW + timedelta(seconds=60))
    assert entry.is_expired()


async def test_the_memory_store_meets_the_contract():
    await check_answer_cache(MemoryAnswerCache())


async def test_the_memory_store_drops_the_entry_stored_longest_ago():
    cache = MemoryAnswerCache(max_entries=2)
    await cache.set("a", make_entry("a"))
    await cache.set("b", make_entry("b"))
    await cache.set("a", make_entry("a again"))
    await cache.set("c", make_entry("c"))

    assert await cache.get("b") is None
    assert [key for key, _ in await cache.list_entries()] == ["c", "a"]


def test_the_memory_store_needs_room_for_one_entry():
    with pytest.raises(ValueError, match="at least 1"):
        MemoryAnswerCache(max_entries=0)


class KeyValueOnly(BaseAnswerCache):
    """A store with the three required methods and nothing else."""

    def __init__(self):
        self.values = {}

    async def get(self, key):
        raw = self.values.get(key)
        return CachedAnswer.model_validate_json(raw) if raw else None

    async def set(self, key, entry):
        self.values[key] = entry.model_dump_json()

    async def delete(self, key):
        self.values.pop(key, None)


async def test_a_store_of_three_methods_meets_the_contract():
    cache = KeyValueOnly()

    await check_answer_cache(cache)
    await cache.connect()
    await cache.aclose()

    assert cache.values == {}
    assert not cache.supports("delete_scope")


@pytest.mark.parametrize(
    "call",
    [
        lambda cache: cache.delete_scope("desk", None),
        lambda cache: cache.purge_expired(),
        lambda cache: cache.list_entries(),
    ],
)
async def test_an_optional_method_a_store_lacks_says_so(call):
    with pytest.raises(NotImplementedError, match="KeyValueOnly cannot"):
        await call(KeyValueOnly())


class ForgetsToReplace(KeyValueOnly):
    async def set(self, key, entry):
        self.values.setdefault(key, entry.model_dump_json())


async def test_the_contract_names_what_a_broken_store_gets_wrong():
    with pytest.raises(AssertionError, match="must replace the entry"):
        await check_answer_cache(ForgetsToReplace())
