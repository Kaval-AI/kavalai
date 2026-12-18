"""The answer cache: a whole run's output, stored to be served again.

Copyright 2026 OÜ KAVAL AI (registry code 17393877)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

A store maps a key to a :class:`CachedAnswer`. The workflow engine owns
everything else: it derives the key (:func:`answer_cache_key`), decides what is
stored, checks every entry's expiry, and records a served entry as a run of
its own. A store is therefore three methods over an opaque string and one
value, and :class:`BaseAnswerCache` is all a custom one implements.

``GLOBAL_SCOPE`` is the scope of entries every caller of an agent shares. It
is an object and not a reserved string, so no ``external_id`` can name it.

The module imports the standard library and Pydantic only, so it loads under
Pyodide.
"""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable, Optional, Union
from uuid import UUID

from pydantic import BaseModel

if TYPE_CHECKING:
    from kavalai.agent_service import AgentService

__all__ = [
    "GLOBAL_SCOPE",
    "BaseAnswerCache",
    "CacheRequest",
    "CacheScope",
    "CachedAnswer",
    "DatabaseAnswerCache",
    "GlobalScope",
    "MemoryAnswerCache",
    "answer_cache_key",
    "fingerprint",
    "resolve_scope",
]


class GlobalScope:
    """The type of :data:`GLOBAL_SCOPE`."""

    def __repr__(self) -> str:
        return "GLOBAL_SCOPE"


GLOBAL_SCOPE = GlobalScope()

CacheScope = Union[str, GlobalScope]


class CachedAnswer(BaseModel):
    """One stored answer and what is needed to explain it.

    ``output_data`` is the output of the run that produced the entry and
    ``input_data`` that run's input, kept so that an entry served under a
    custom key can be compared with the request it answered. ``scope`` is the
    ``external_id`` the entry belongs to, or ``None`` for the global scope.
    ``fingerprint`` identifies the workflow that wrote the entry;
    ``source_run_id`` is that run, when it was recorded. ``expires_at`` is
    fixed when the entry is written, and both times are timezone-aware.
    """

    output_data: dict[str, Any]
    input_data: Optional[dict[str, Any]] = None
    agent_name: str
    scope: Optional[str] = None
    fingerprint: str
    source_run_id: Optional[UUID] = None
    created_at: datetime
    expires_at: datetime

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """Whether the entry's lifetime has ended."""
        return self.expires_at <= (now or datetime.now(timezone.utc))


def _canonical(value: Any, *, what: str) -> str:
    """``value`` as JSON whose text depends only on its content."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{what} is not JSON-serialisable: {error}") from error


def fingerprint(value: Any) -> str:
    """A SHA-256 digest of a JSON-serialisable value, independent of key order."""
    return hashlib.sha256(_canonical(value, what="The value").encode()).hexdigest()


def answer_cache_key(
    *, agent_name: str, workflow_fingerprint: str, scope: Optional[str], value: Any
) -> str:
    """The key of one answer: who asked which workflow what.

    Args:
        agent_name: The agent the answer belongs to.
        workflow_fingerprint: Identifies the workflow, so an answer written by
            an older prompt or model is never served.
        scope: The ``external_id`` whose entry this is, or ``None`` for the
            global scope. The kind of scope is part of the key, so the global
            scope cannot collide with any ``external_id``.
        value: What was asked — the run's input, or the caller's own
            ``cache_key``. Any JSON-serialisable value.

    Returns:
        A SHA-256 digest in hexadecimal, 64 characters.

    Raises:
        ValueError: ``value`` is not JSON-serialisable.
    """
    material = {
        "agent": agent_name,
        "workflow": workflow_fingerprint,
        "scope": ["global"] if scope is None else ["external_id", scope],
        "value": json.loads(_canonical(value, what="The cache key")),
    }
    return fingerprint(material)


def resolve_scope(
    cache_scope: Optional[CacheScope], external_id: Optional[str]
) -> Optional[str]:
    """Whose entries a run reads and writes.

    Returns the ``external_id`` the entries belong to, or ``None`` for the
    global scope. ``cache_scope`` wins; without it the scope is the run's own
    ``external_id``.

    Raises:
        ValueError: Neither names a scope. The global scope is never a
            fallback: sharing answers between callers by accident is the
            failure with the worst consequence, so it is always asked for.
    """
    if isinstance(cache_scope, GlobalScope):
        return None
    scope = cache_scope or external_id
    if not scope:
        raise ValueError(
            "The answer cache needs a scope: pass cache_scope=, run with an "
            "external_id, or pass cache_scope=GLOBAL_SCOPE to share the "
            "answers between every caller of the agent."
        )
    return scope


class BaseAnswerCache(ABC):
    """What a store of cached answers implements.

    Three methods are required. A key is an opaque string of 64 characters; an
    entry is one model, which a key-value store keeps as
    ``entry.model_dump_json()`` and reads back with
    ``CachedAnswer.model_validate_json``.

    A store need not expire anything to be correct: the engine checks
    ``expires_at`` on every entry it reads. A store may still pass the
    remaining lifetime to its own expiry to reclaim space. Nor does a store
    handle its own failures: the engine treats a ``get`` that raises as a
    miss and a ``set`` that raises as nothing stored.

    Three further methods are optional, and ``capabilities`` names the ones a
    store implements — ``delete_scope``, ``purge_expired`` and
    ``list_entries``. A caller asks :meth:`supports` before calling one.

    ``connect`` and ``aclose`` are called with the engine's own, for a store
    that holds a connection; by default they do nothing.

    :func:`kavalai.testing.check_answer_cache` runs this contract against a
    store.
    """

    capabilities: frozenset[str] = frozenset()

    def supports(self, capability: str) -> bool:
        """Whether an optional method is implemented by this store."""
        return capability in self.capabilities

    @abstractmethod
    async def get(self, key: str) -> Optional[CachedAnswer]:
        """The entry stored under ``key``, or ``None``."""

    @abstractmethod
    async def set(self, key: str, entry: CachedAnswer) -> None:
        """Store ``entry`` under ``key``, replacing any entry there."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Remove the entry under ``key``; a missing key is not an error."""

    async def delete_scope(self, agent_name: str, scope: Optional[str]) -> int:
        """Remove an agent's entries of one scope and return how many.

        ``scope`` is an ``external_id``, or ``None`` for the global scope.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot delete by scope.")

    async def purge_expired(self) -> int:
        """Remove every expired entry and return how many."""
        raise NotImplementedError(f"{type(self).__name__} cannot purge.")

    async def list_entries(
        self, agent_name: Optional[str] = None, *, limit: int = 100
    ) -> list[tuple[str, CachedAnswer]]:
        """Up to ``limit`` ``(key, entry)`` pairs, the newest first."""
        raise NotImplementedError(f"{type(self).__name__} cannot list its entries.")

    async def connect(self) -> None:
        """Open whatever the store needs; called by ``WorkflowEngine.connect``."""

    async def aclose(self) -> None:
        """Release whatever the store holds; called by ``WorkflowEngine.aclose``."""


class MemoryAnswerCache(BaseAnswerCache):
    """Cached answers in a dictionary of this process.

    For tests, notebooks and a single-process deployment: the entries are
    gone when the process ends, and another process — a second worker, a
    script — has a store of its own. ``max_entries`` bounds the size; storing
    beyond it drops the entry stored longest ago.
    """

    capabilities = frozenset({"delete_scope", "purge_expired", "list_entries"})

    def __init__(self, max_entries: int = 1024) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")
        self.max_entries = max_entries
        self._entries: dict[str, CachedAnswer] = {}

    async def get(self, key: str) -> Optional[CachedAnswer]:
        return self._entries.get(key)

    async def set(self, key: str, entry: CachedAnswer) -> None:
        # Removed first, so a replaced entry counts as the newest.
        self._entries.pop(key, None)
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            del self._entries[next(iter(self._entries))]

    async def delete(self, key: str) -> None:
        self._entries.pop(key, None)

    async def delete_scope(self, agent_name: str, scope: Optional[str]) -> int:
        return self._remove(
            lambda entry: entry.agent_name == agent_name and entry.scope == scope
        )

    async def purge_expired(self) -> int:
        now = datetime.now(timezone.utc)
        return self._remove(lambda entry: entry.is_expired(now))

    async def list_entries(
        self, agent_name: Optional[str] = None, *, limit: int = 100
    ) -> list[tuple[str, CachedAnswer]]:
        newest_first = reversed(self._entries.items())
        matching = [
            (key, entry)
            for key, entry in newest_first
            if agent_name is None or entry.agent_name == agent_name
        ]
        return matching[:limit]

    def _remove(self, matches: Callable[[CachedAnswer], bool]) -> int:
        keys = [key for key, entry in self._entries.items() if matches(entry)]
        for key in keys:
            del self._entries[key]
        return len(keys)


class DatabaseAnswerCache(BaseAnswerCache):
    """Cached answers in the agent database, the engine's default store.

    The entries are rows of ``cached_answers``, written through the
    :class:`~kavalai.agent_service.AgentService` like every other runtime
    record. They survive a restart, are shared by every process that uses the
    database, and can be listed in the backoffice. The database has no expiry
    of its own: an expired row stays, unserved, until :meth:`purge_expired`
    removes it.
    """

    capabilities = frozenset({"delete_scope", "purge_expired", "list_entries"})

    def __init__(self, agent_service: "AgentService") -> None:
        self.agent_service = agent_service

    async def get(self, key: str) -> Optional[CachedAnswer]:
        return await self.agent_service.get_cached_answer(key)

    async def set(self, key: str, entry: CachedAnswer) -> None:
        await self.agent_service.set_cached_answer(key, entry)

    async def delete(self, key: str) -> None:
        await self.agent_service.delete_cached_answer(key)

    async def delete_scope(self, agent_name: str, scope: Optional[str]) -> int:
        return await self.agent_service.delete_cached_answers(agent_name, scope)

    async def purge_expired(self) -> int:
        return await self.agent_service.purge_cached_answers()

    async def list_entries(
        self, agent_name: Optional[str] = None, *, limit: int = 100
    ) -> list[tuple[str, CachedAnswer]]:
        return await self.agent_service.list_cached_answers(agent_name, limit=limit)


@dataclass(frozen=True)
class CacheRequest:
    """What one run asked of the answer cache, resolved and checked.

    ``read`` and ``write`` are the run's ``use_cache`` and ``store_cache``.
    ``key`` is the digest the entry is looked up and stored under, derived
    from the agent, ``workflow_fingerprint``, ``scope`` and what was asked.
    ``ttl`` is the lifetime in seconds of an entry this run writes; it is set
    whenever ``write`` is.
    """

    store: BaseAnswerCache
    key: str
    scope: Optional[str]
    workflow_fingerprint: str
    read: bool
    write: bool
    ttl: Optional[float] = None

    async def lookup(self) -> Optional[CachedAnswer]:
        """The entry this run may be served, or ``None``.

        ``None`` when the run does not read, nothing is stored under the key,
        or the entry has expired.

        Raises:
            Exception: Whatever the store raised; the caller decides that a
                failing store is a miss.
        """
        if not self.read:
            return None
        entry = await self.store.get(self.key)
        if entry is None or entry.is_expired():
            return None
        return entry

    async def store_answer(
        self,
        *,
        agent_name: str,
        input_data: Optional[dict[str, Any]],
        output_data: dict[str, Any],
        source_run_id: Optional[UUID],
    ) -> CachedAnswer:
        """Store a run's output under the key and return the entry."""
        now = datetime.now(timezone.utc)
        entry = CachedAnswer(
            output_data=output_data,
            input_data=input_data,
            agent_name=agent_name,
            scope=self.scope,
            fingerprint=self.workflow_fingerprint,
            source_run_id=source_run_id,
            created_at=now,
            expires_at=now + timedelta(seconds=self.ttl or 0),
        )
        await self.store.set(self.key, entry)
        return entry
