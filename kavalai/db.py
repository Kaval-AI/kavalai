"""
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
"""

from datetime import datetime, timezone
from typing import Any, Callable, Optional, Union
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    Index,
    JSON,
    MetaData,
    TEXT,
    ForeignKey,
    DateTime,
    Integer,
    LargeBinary,
    Numeric,
    SmallInteger,
    String,
    TypeDecorator,
    UniqueConstraint,
    Uuid,
    create_engine,
    event,
    false,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, JSONB
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    Session,
    sessionmaker,
)
from sqlalchemy.pool import StaticPool
from sqlalchemy.sql.functions import GenericFunction
from sqlalchemy.types import TypeEngine

from kavalai import idb


def uuid_column() -> TypeEngine[Any]:
    """UUID column type.

    Uses PostgreSQL's native ``uuid`` on Postgres and SQLAlchemy's generic
    :class:`~sqlalchemy.Uuid` on SQLite, so the same ORM models work against
    both the production Postgres backend and the SQLite/IndexedDB backend used
    under Pyodide.
    """
    return PG_UUID(as_uuid=True).with_variant(Uuid(as_uuid=True), "sqlite")


def json_column() -> TypeEngine[Any]:
    """JSON column type: ``JSONB`` on Postgres, generic ``JSON`` on SQLite."""
    return JSONB().with_variant(JSON(), "sqlite")


class json_typeof(GenericFunction):
    """Type name of a JSON value: ``array``, ``object``, ``null``, ...

    Renders as ``jsonb_typeof`` on Postgres and ``json_type`` on SQLite, so a
    query over a :func:`json_column` reads the same against both. Written for
    the backoffice session list, which counts the tasks whose ``errors`` hold
    something.
    """

    type = TEXT()
    """The SQL type of the result."""

    inherit_cache = True
    """The compiled form depends on nothing but the arguments, so SQLAlchemy
    may cache it."""


class json_array_length(GenericFunction):
    """Number of elements in a JSON array: ``jsonb_array_length`` on Postgres,
    ``json_array_length`` on SQLite."""

    type = Integer()
    """The SQL type of the result."""

    inherit_cache = True
    """The compiled form depends on nothing but the arguments, so SQLAlchemy
    may cache it."""


@compiles(json_typeof, "postgresql")
def _json_typeof_postgresql(element, compiler, **kw):
    return f"jsonb_typeof({compiler.process(element.clauses, **kw)})"


@compiles(json_typeof, "sqlite")
def _json_typeof_sqlite(element, compiler, **kw):
    return f"json_type({compiler.process(element.clauses, **kw)})"


@compiles(json_array_length, "postgresql")
def _json_array_length_postgresql(element, compiler, **kw):
    return f"jsonb_array_length({compiler.process(element.clauses, **kw)})"


@compiles(json_array_length, "sqlite")
def _json_array_length_sqlite(element, compiler, **kw):
    return f"json_array_length({compiler.process(element.clauses, **kw)})"


class VectorType(TypeDecorator):
    impl = TEXT
    cache_ok = True

    def __init__(self, dim=None) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        # Outside PostgreSQL (e.g. the SQLite/IndexedDB backend used under
        # Pyodide) the ``pgvector`` type is unavailable, so fall back to the
        # TEXT representation produced by ``process_bind_param``.
        if dialect.name != "postgresql":
            return dialect.type_descriptor(TEXT())

        from sqlalchemy.types import UserDefinedType

        class Vector(UserDefinedType):
            def __init__(self, dim=None) -> None:
                self.dim = dim

            def get_col_spec(self, **kw: Any):
                if self.dim:
                    return f"public.vector({self.dim})"
                return "public.vector"

        return dialect.type_descriptor(Vector(self.dim))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return str(list(value))

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        # value is already a list or string depending on driver
        if isinstance(value, str):
            return [float(x) for x in value.strip("[]").split(",")]
        return value


def ensure_async_scheme(uri: str) -> str:
    """Return ``uri`` with the async driver for its backend.

    ``postgresql`` (any driver) becomes ``postgresql+asyncpg`` and ``sqlite``
    becomes ``sqlite+aiosqlite``; anything else is returned unchanged.
    """
    if uri and "://" in uri:
        scheme, rest = uri.split("://", 1)
        if scheme.startswith("postgresql"):
            return f"postgresql+asyncpg://{rest}"
        if scheme.startswith("sqlite"):
            return f"sqlite+aiosqlite://{rest}"
    return uri


def is_sqlite_uri(uri: str) -> bool:
    """Whether ``uri`` names a SQLite database (any driver spelling)."""
    return bool(uri) and uri.split("://", 1)[0].startswith("sqlite")


def sqlite_path_from_uri(uri: str) -> str:
    """The file path a ``sqlite:///...`` URI points at (``:memory:`` included)."""
    return make_url(uri).database or ":memory:"


def build_db_uri(
    user: str,
    password: str,
    host: str,
    port: Union[int, str],
    db_name: str,
    scheme: str = "postgresql+asyncpg",
) -> str:
    """Builds a database URI from components."""
    return f"{scheme}://{user}:{password}@{host}:{port}/{db_name}"


# Version stamp for SQLite databases bootstrapped via ``create_all`` (written
# to ``PRAGMA user_version``). Bump on any ORM schema change: SQLite stores
# created with a different version are dropped and recreated on init.
# 2: rag_index left the shared metadata (RAG backends self-provision).
# 5: model_call_stats.session_id / run_id and the composite indexes.
SQLITE_SCHEMA_VERSION = 9


def _drop_all_sqlite_tables(connection) -> None:
    """Drop every table in a SQLite database (sync connection).

    Used when ``PRAGMA user_version`` doesn't match ``SQLITE_SCHEMA_VERSION``:
    browser/IndexedDB stores have no migration path, a stale file is wiped.
    """
    rows = connection.exec_driver_sql(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
    try:
        for (name,) in rows:
            if not name.startswith("sqlite_"):
                connection.exec_driver_sql(f'DROP TABLE IF EXISTS "{name}"')
    finally:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")


class EngineOptionsConflictError(ValueError):
    """Raised when a cached engine is requested with conflicting options.

    Engines are cached per ``(url, schema)`` and their options (``pool_size``,
    ``max_overflow``, ``echo``) are fixed by whichever call creates them. A
    later call that explicitly asks for different options would otherwise
    silently receive an engine configured differently than requested — raising
    surfaces the disagreeing call sites so they can be aligned.
    """


# Engine options applied when a caller leaves them unspecified (``None``).
_ENGINE_OPTION_DEFAULTS = {"echo": False, "pool_size": 1, "max_overflow": 0}


class DatabaseManager:
    """Manages dynamic engine creation and session factories."""

    # Default location of the SQLite file when running under Pyodide. It lives
    # inside the IDBFS mount point so it is persisted to the browser's
    # IndexedDB (see :mod:`kavalai.idb`).
    SQLITE_PYODIDE_DB_PATH = f"{idb.MOUNT_DIR}/kavalai.db"

    def __init__(self) -> None:
        self._engines = {}
        # Effective creation options per Postgres engine cache key, used to
        # detect conflicting option requests on cache hits.
        self._engine_options = {}

    def get_sessionmaker(
        self,
        *,
        user: Optional[str] = None,
        password: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[Union[int, str]] = None,
        db_name: Optional[str] = None,
        uri: Optional[str] = None,
        schema: Optional[str] = None,
        echo: Optional[bool] = None,
        pool_size: Optional[int] = None,
        max_overflow: Optional[int] = None,
        read_only: bool = False,
    ) -> async_sessionmaker[AsyncSession]:
        """Return an ``async_sessionmaker`` for the given database and schema.

        A ``sqlite://`` URI is served by :meth:`get_sqlite_sessionmaker`: the
        file named by the URI, foreign keys on, one shared connection, and
        ``schema`` ignored because SQLite has none.

        ``read_only=True`` returns an engine of its own whose connections
        refuse every write at the database: on PostgreSQL each connection is
        opened with ``default_transaction_read_only=on``, so an ``INSERT``,
        ``UPDATE``, ``DELETE`` or DDL statement fails with "cannot execute ...
        in a read-only transaction" whatever the role may do; on SQLite each
        connection sets ``PRAGMA query_only``. The guarantee is the
        connection's, not the caller's discipline, which is what the
        backoffice needs when it is pointed at a production database.

        ``schema`` selects the schema the ORM tables live in. The models are
        defined schema-less; the schema is applied per-engine via SQLAlchemy's
        ``schema_translate_map``, so the same models can target any schema at
        runtime. ``schema=None`` leaves table names unqualified (Postgres then
        resolves them via the connection's ``search_path``, i.e. ``public``).

        ``echo``, ``pool_size`` and ``max_overflow`` are engine-level options,
        fixed by the call that first creates the engine for a given
        ``(url, schema)`` (unspecified options fall back to
        ``echo=False, pool_size=1, max_overflow=0``). A later call may repeat
        the effective options or leave them unspecified; explicitly requesting
        different ones raises :class:`EngineOptionsConflictError` instead of
        silently returning an engine configured otherwise.
        """
        if uri:
            url = ensure_async_scheme(uri)
        else:
            url = build_db_uri(user, password, host, port, db_name)

        # A SQLite URI takes the SQLite engine: no connection pool to size and
        # no schemas, so ``schema`` and the pool options do not apply.
        if is_sqlite_uri(url):
            return self.get_sqlite_sessionmaker(
                db_path=sqlite_path_from_uri(url),
                echo=bool(echo),
                read_only=read_only,
            )

        # Cache per (url, schema, read_only): translate maps and connection
        # settings are engine-level options.
        key = (url, schema, bool(read_only))
        requested = {"echo": echo, "pool_size": pool_size, "max_overflow": max_overflow}
        if key not in self._engines:
            effective = {
                name: default if requested[name] is None else requested[name]
                for name, default in _ENGINE_OPTION_DEFAULTS.items()
            }
            connect_args = (
                {
                    "connect_args": {
                        "server_settings": {"default_transaction_read_only": "on"}
                    }
                }
                if read_only
                else {}
            )
            engine = create_async_engine(
                url,
                echo=effective["echo"],
                pool_size=effective["pool_size"],
                max_overflow=effective["max_overflow"],
                **connect_args,
            )
            if schema:
                engine = engine.execution_options(schema_translate_map={None: schema})
            self._engines[key] = engine
            self._engine_options[key] = effective
        else:
            created_with = self._engine_options[key]
            conflicts = {
                name: {"requested": value, "engine": created_with[name]}
                for name, value in requested.items()
                if value is not None and value != created_with[name]
            }
            if conflicts:
                safe_url = make_url(url).render_as_string(hide_password=True)
                raise EngineOptionsConflictError(
                    f"Engine for {safe_url} (schema={schema!r}) was created with "
                    f"{created_with} but this call requested conflicting options: "
                    f"{conflicts}. Engine options are fixed by the first caller — "
                    f"align the call sites (or omit the options to reuse the engine)."
                )
        engine = self._engines[key]
        return async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

    # SQLite / IndexedDB backend.
    #
    # A pure-Python, pyodide-compatible backend. The ORM models are schema-less
    # and live directly in the SQLite file (no ATTACH aliasing). Under Pyodide
    # the file sits on IDBFS so it is persisted to the browser's IndexedDB.
    #
    # Two flavours are offered: an async engine (for normal CPython, where
    # ``greenlet`` is available) and a *sync* engine. ``greenlet`` has no pyodide
    # build, and SQLAlchemy's async engine depends on it, so in the browser the
    # sync engine is the one that works -- see :meth:`get_sqlite_sync_engine`.
    #
    # ``init_sqlite``/``init_sqlite_sync`` bootstrap the schema with
    # ``create_all`` (Alembic is never imported in the browser) and stamp
    # ``PRAGMA user_version`` with ``SQLITE_SCHEMA_VERSION``. Browser stores are
    # per-user and ephemeral: on a version mismatch the database is dropped and
    # recreated rather than migrated.

    def _resolve_sqlite_path(self, db_path: Optional[str]) -> str:
        """Resolve the SQLite database file path."""
        if db_path is None:
            db_path = self.SQLITE_PYODIDE_DB_PATH if idb.is_pyodide() else ":memory:"
        return db_path

    @staticmethod
    def _fk_pragma_listener(dbapi_connection, _record) -> None:
        """Connect listener that enables SQLite foreign keys."""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    @staticmethod
    def _query_only_pragma_listener(dbapi_connection, _record) -> None:
        """Connect listener that makes a SQLite connection refuse writes."""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA query_only=ON")
        finally:
            cursor.close()

    def get_sqlite_engine(
        self,
        *,
        db_path: Optional[str] = None,
        echo: bool = False,
        read_only: bool = False,
    ) -> AsyncEngine:
        """Return a cached **async** SQLite engine backed by ``db_path``.

        Requires ``greenlet`` (SQLAlchemy's async engine dependency), so this is
        for CPython. Under pyodide use :meth:`get_sqlite_sync_engine` instead.

        ``db_path`` defaults to the IndexedDB-backed file under Pyodide and to an
        in-memory database otherwise. SQLite foreign keys are enabled. A
        :class:`~sqlalchemy.pool.StaticPool` keeps a single shared connection so
        an in-memory database survives across sessions. ``read_only=True`` is
        a second engine on the same file whose connection has
        ``PRAGMA query_only`` set, so a write fails with "attempt to write a
        readonly database".
        """
        db_path = self._resolve_sqlite_path(db_path)
        key = f"sqlite-async{'-ro' if read_only else ''}::{db_path}"
        if key not in self._engines:
            engine = create_async_engine(
                f"sqlite+aiosqlite:///{db_path}", echo=echo, poolclass=StaticPool
            )
            event.listen(engine.sync_engine, "connect", self._fk_pragma_listener)
            if read_only:
                event.listen(
                    engine.sync_engine, "connect", self._query_only_pragma_listener
                )
            self._engines[key] = engine
        return self._engines[key]

    def get_sqlite_sessionmaker(
        self,
        *,
        db_path: Optional[str] = None,
        echo: bool = False,
        read_only: bool = False,
    ) -> async_sessionmaker[AsyncSession]:
        """Return an ``async_sessionmaker`` bound to the async SQLite engine."""
        engine = self.get_sqlite_engine(db_path=db_path, echo=echo, read_only=read_only)
        return async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init_sqlite(
        self, *, db_path: Optional[str] = None, echo: bool = False
    ) -> None:
        """Prepare the async SQLite/IndexedDB backend (mount, create tables, persist).

        Stamps ``PRAGMA user_version``; a database written by a different
        schema version is dropped and recreated (browser stores are ephemeral,
        there is no in-place upgrade path).
        """
        await idb.mount()
        engine = self.get_sqlite_engine(db_path=db_path, echo=echo)
        async with engine.begin() as conn:
            version = (await conn.exec_driver_sql("PRAGMA user_version")).scalar()
            if version not in (0, SQLITE_SCHEMA_VERSION):
                await conn.run_sync(_drop_all_sqlite_tables)
            await conn.run_sync(Base.metadata.create_all)
            await conn.exec_driver_sql(f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION}")
        await idb.flush()

    def get_sqlite_sync_engine(
        self, *, db_path: Optional[str] = None, echo: bool = False
    ) -> Engine:
        """Return a cached **sync** SQLite engine backed by ``db_path``.

        This is the pyodide-friendly variant: SQLAlchemy's synchronous engine
        does not need ``greenlet`` (which has no pyodide build). It behaves like
        :meth:`get_sqlite_engine` otherwise -- foreign keys enabled and a shared
        connection.
        """
        db_path = self._resolve_sqlite_path(db_path)
        key = f"sqlite-sync::{db_path}"
        if key not in self._engines:
            engine = create_engine(
                f"sqlite:///{db_path}", echo=echo, poolclass=StaticPool
            )
            event.listen(engine, "connect", self._fk_pragma_listener)
            self._engines[key] = engine
        return self._engines[key]

    def get_sqlite_sync_sessionmaker(
        self, *, db_path: Optional[str] = None, echo: bool = False
    ) -> sessionmaker[Session]:
        """Return a sync ``sessionmaker`` bound to the sync SQLite engine."""
        engine = self.get_sqlite_sync_engine(db_path=db_path, echo=echo)
        return sessionmaker(bind=engine, expire_on_commit=False)

    @staticmethod
    def _ensure_sqlite_schema_sync(engine) -> None:
        """Create the ORM tables on a sync SQLite engine and stamp the version.

        Drops a stale-version database first (browser stores are ephemeral,
        there is no in-place upgrade path). Safe to call repeatedly.
        """
        with engine.begin() as conn:
            version = conn.exec_driver_sql("PRAGMA user_version").scalar()
            if version not in (0, SQLITE_SCHEMA_VERSION):
                _drop_all_sqlite_tables(conn)
            Base.metadata.create_all(conn)
            conn.exec_driver_sql(f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION}")

    async def init_sqlite_sync(
        self, *, db_path: Optional[str] = None, echo: bool = False
    ) -> None:
        """Prepare the sync SQLite/IndexedDB backend (mount, create tables, persist).

        Mounts IndexedDB (under Pyodide), creates all ORM tables and persists the
        resulting database. The table creation itself is synchronous; only the
        IndexedDB mount/flush are awaited. Safe to call repeatedly. Stamps
        ``PRAGMA user_version`` and drops a stale-version database (see
        :meth:`init_sqlite`).
        """
        await idb.mount()
        engine = self.get_sqlite_sync_engine(db_path=db_path, echo=echo)
        self._ensure_sqlite_schema_sync(engine)
        await idb.flush()

    def get_sqlite_compat_sessionmaker(
        self, *, db_path: str = ":memory:", echo: bool = False
    ) -> Callable[[], "AsyncSessionShim"]:
        """Return an async-interface sessionmaker over the **sync** SQLite engine.

        For platforms without ``greenlet`` (Pyodide/WASM), where neither
        SQLAlchemy's async engine nor ``aiosqlite`` can run: sessions produced
        here expose the awaitable surface :class:`~kavalai.agent_service.AgentService`
        uses (``execute``/``commit``/``refresh``/``flush``/``rollback``) but run
        each call synchronously, briefly blocking the event loop — fine for
        local SQLite queries.

        Bootstraps the schema on first use. ``db_path`` defaults to a private
        in-memory database; for a persistent Pyodide/IndexedDB store call
        :meth:`init_sqlite_sync` first and pass its (default) file path.
        """
        engine = self.get_sqlite_sync_engine(db_path=db_path, echo=echo)
        self._ensure_sqlite_schema_sync(engine)
        sync_maker = sessionmaker(bind=engine, expire_on_commit=False)
        return lambda: AsyncSessionShim(sync_maker())

    async def flush(self) -> None:
        """Persist pending SQLite changes to IndexedDB (no-op outside Pyodide)."""
        await idb.flush()


class AsyncSessionShim:
    """Async facade over a synchronous ORM :class:`~sqlalchemy.orm.Session`.

    Produced by :meth:`DatabaseManager.get_sqlite_compat_sessionmaker` for
    greenlet-less platforms (Pyodide/WASM). The awaitable methods execute
    synchronously on the calling thread.

    The surface has to match what :class:`~kavalai.agent_service.AgentService`
    and :mod:`kavalai.crud` actually call — a method missing here does not fail
    at import, it fails in the browser at the moment a user hits that code path
    (``crud.get_one`` did exactly that). ``tests/test_agent_service.py`` runs
    the service against this shim as well as the real async session so the two
    cannot drift apart again.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    async def __aenter__(self) -> "AsyncSessionShim":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self._session.rollback()
        self._session.close()

    def add(self, obj: Any) -> None:
        self._session.add(obj)

    async def execute(self, statement: Any) -> Any:
        return self._session.execute(statement)

    async def flush(self) -> None:
        self._session.flush()

    async def commit(self) -> None:
        self._session.commit()

    async def rollback(self) -> None:
        self._session.rollback()

    async def refresh(self, obj: Any) -> None:
        self._session.refresh(obj)

    async def get(self, entity: Any, ident: Any, **kwargs: Any) -> Any:
        return self._session.get(entity, ident, **kwargs)

    async def delete(self, obj: Any) -> None:
        self._session.delete(obj)

    async def merge(self, obj: Any, **kwargs: Any) -> Any:
        return self._session.merge(obj, **kwargs)

    async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalar(statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalars(statement, *args, **kwargs)

    async def close(self) -> None:
        self._session.close()

    def get_bind(self) -> Any:
        return self._session.get_bind()


# Global instance to manage cached engines
db_manager = DatabaseManager()


class Base(DeclarativeBase):
    # Schema-less by design: the target schema is applied per-engine via
    # ``schema_translate_map`` (see ``DatabaseManager.get_sessionmaker``), so
    # the library never reads configuration from the environment.
    metadata = MetaData()


class Agent(Base):
    """A configured agent.

    One row holds an agent's definition: its name, optional description, the
    JSON input/output schemas it exposes, and the workflow document that drives
    its execution. Sessions, tasks and chat messages all reference the agent
    they belong to.
    """

    __tablename__ = "agents"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(TEXT, nullable=False)
    description: Mapped[str | None] = mapped_column(TEXT)
    input_schema: Mapped[dict | None] = mapped_column(json_column())
    output_schema: Mapped[dict | None] = mapped_column(json_column())
    workflow: Mapped[dict | None] = mapped_column(json_column())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    sessions: Mapped[list["Session"]] = relationship(
        back_populates="agent", cascade="all, delete-orphan", passive_deletes=True
    )
    tasks: Mapped[list["Task"]] = relationship(back_populates="agent")
    chat_messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="agent", cascade="all, delete-orphan", passive_deletes=True
    )


class ModelCallStat(Base):
    """Token usage and timing for a single LLM or embedding call.

    Each row records one model call (``call_type`` distinguishes e.g. chat
    completion from embedding): the model used, the request/response payloads,
    token counts, batch size and duration.

    Cost is deliberately **not** recorded. Providers do not return it — only
    tokens — so any figure here would come from a price table the library would
    have to keep current, and cached input tokens are priced differently enough
    that a total derived from ``prompt_tokens`` alone would be wrong by a
    multiple. ``cached_prompt_tokens``, ``cache_write_prompt_tokens`` and
    ``reasoning_tokens`` are stored instead, which is what makes cost
    computable downstream (e.g. with ``genai-prices``) from a row like this
    one. The first two are subsets of ``prompt_tokens`` — the input read from
    the provider's prompt cache, billed at a fraction of fresh input, and the
    input written to it, billed at a premium — and the third is the part of
    ``completion_tokens`` the user never sees. Each is ``NULL`` when the
    provider does not report it.

    ``agent_id``, ``session_id`` and ``run_id`` attribute the call to the run
    that made it, so cost per run and per conversation is a query. None of
    them is a foreign key: a cost record outlives the conversation it belongs
    to. Purging a session blanks its calls' payloads — the prompt is the
    conversation again — and keeps the token counts.
    """

    __tablename__ = "model_call_stats"
    __table_args__ = (
        Index("ix_model_call_stats_agent_id_created_at", "agent_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    call_type: Mapped[str] = mapped_column(TEXT, nullable=False, index=True)
    model: Mapped[str] = mapped_column(TEXT, nullable=False, index=True)
    agent_id: Mapped[UUID | None] = mapped_column(uuid_column())
    session_id: Mapped[UUID | None] = mapped_column(uuid_column(), index=True)
    run_id: Mapped[UUID | None] = mapped_column(uuid_column(), index=True)
    request_data: Mapped[dict | None] = mapped_column(json_column())
    response_data: Mapped[dict | None] = mapped_column(json_column())
    response_code: Mapped[int | None] = mapped_column(Integer)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    total_tokens: Mapped[int | None] = mapped_column(Integer)
    batch_size: Mapped[int | None] = mapped_column(Integer)
    duration_seconds: Mapped[float | None] = mapped_column(Numeric(10, 6))
    cached_prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    cache_write_prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class Session(Base):
    """A user conversation/session with an agent.

    A session groups together everything exchanged with one agent over a
    conversation: its runs, tasks and chat messages. ``external_id`` lets a
    caller correlate the session with an identifier in their own system.

    ``updated_at`` is the time of the session's last run: every run moves it.
    Retention and the recent-first lists sort on it, which is why it is
    indexed.
    """

    __tablename__ = "sessions"
    __table_args__ = (
        Index("ix_sessions_agent_id_external_id", "agent_id", "external_id"),
        Index("ix_sessions_agent_id_updated_at", "agent_id", "updated_at"),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    agent_id: Mapped[UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    external_id: Mapped[str | None] = mapped_column(TEXT)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        index=True,
    )

    agent: Mapped["Agent"] = relationship(back_populates="sessions")
    runs: Mapped[list["Run"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    tasks: Mapped[list["Task"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    chat_messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    feedback: Mapped[list["Feedback"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class Run(Base):
    """One workflow run within a session.

    A run captures a single invocation of the agent's workflow: the input it
    was called with, the output it produced, the resolved run context and how
    long it took. Each run belongs to a session and owns the tasks executed
    during it.

    ``duration_seconds`` is the wall-clock time of the invocation, from the
    moment the engine starts the run until it records the result — a success
    or a failure alike — measured with a monotonic clock. It is ``NULL`` while
    the run is in progress, for a run whose process died before it could
    record anything, and for every run written before this column existed.
    ``updated_at - created_at`` approximates it for those.

    ``cached`` marks a run whose output was served from the answer cache
    instead of being computed: the workflow was not walked and no model was
    called. ``cache_source_run_id`` is then the run that produced the served
    answer, when that run was recorded. It carries no foreign key, because a
    cached answer may outlive the run it came from.
    """

    __tablename__ = "runs"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    input_data: Mapped[dict | None] = mapped_column(json_column())
    output_data: Mapped[dict | None] = mapped_column(json_column())
    context: Mapped[dict | None] = mapped_column(json_column())
    duration_seconds: Mapped[float | None] = mapped_column(Numeric)
    cached: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=false()
    )
    cache_source_run_id: Mapped[UUID | None] = mapped_column(uuid_column(), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    session: Mapped["Session"] = relationship(back_populates="runs")
    tasks: Mapped[list["Task"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", passive_deletes=True
    )
    chat_messages: Mapped[list["ChatMessage"]] = relationship(back_populates="run")


class CachedAnswerRow(Base):
    """One entry of the answer cache kept in the agent database.

    Written and read through
    :class:`~kavalai.answer_cache.DatabaseAnswerCache`; see
    :class:`~kavalai.answer_cache.CachedAnswer` for the meaning of each field.
    ``key`` is the digest the engine derives and is unique, so storing an
    answer again replaces its row. ``scope`` is ``NULL`` for the global scope.

    The row refers to nothing by foreign key. ``agent_name`` and
    ``source_run_id`` are plain values: an entry's lifetime is its
    ``expires_at``, not that of the conversation it was computed in, so a
    purge of sessions leaves the table alone.
    """

    __tablename__ = "cached_answers"
    __table_args__ = (
        UniqueConstraint("key", name="uq_cached_answers_key"),
        Index("ix_cached_answers_agent_name_scope", "agent_name", "scope"),
        Index("ix_cached_answers_expires_at", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    key: Mapped[str] = mapped_column(String(64), nullable=False)
    agent_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    scope: Mapped[str | None] = mapped_column(TEXT)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    input_data: Mapped[dict | None] = mapped_column(json_column())
    output_data: Mapped[dict] = mapped_column(json_column(), nullable=False)
    source_run_id: Mapped[UUID | None] = mapped_column(uuid_column())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class Task(Base):
    """One workflow-node execution within a run.

    A task records the execution of a single node in the workflow: its name and
    node type, the inputs it received, the output it produced, the prompt used
    (if any), any errors raised and how long it took. Tasks belong to a run (and
    its session) and provide the step-by-step trace of a run.
    """

    __tablename__ = "tasks"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    agent_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("agents.id", ondelete="SET NULL"), index=True
    )
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    inputs: Mapped[dict | None] = mapped_column(json_column())
    output: Mapped[dict | None] = mapped_column(json_column())
    name: Mapped[str | None] = mapped_column(TEXT)
    node_type: Mapped[str | None] = mapped_column(TEXT)
    prompt: Mapped[str | None] = mapped_column(TEXT)
    errors: Mapped[list[str] | None] = mapped_column(json_column())
    duration_seconds: Mapped[float | None] = mapped_column(Numeric)
    # Trajectory columns. ``seq`` is the per-run execution order and is what
    # actually carries the structure: ordering by it reconstructs the executed
    # path exactly, including the interleaving under a ``parallel`` node.
    # ``parent_task_name`` names the node that produced this row (set on the
    # tool-call rows an agent node emits) and is the readable join key that
    # survives an export to a warehouse. ``tool_uri`` is set by both function
    # nodes and agent tool calls, so one predicate finds every call to a tool
    # regardless of whether a human wired it into the YAML or an agent chose it.
    seq: Mapped[int | None] = mapped_column(Integer)
    parent_task_name: Mapped[str | None] = mapped_column(TEXT, index=True)
    tool_uri: Mapped[str | None] = mapped_column(TEXT, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    agent: Mapped["Agent"] = relationship(back_populates="tasks")
    session: Mapped["Session"] = relationship(back_populates="tasks")
    run: Mapped["Run"] = relationship(back_populates="tasks")


class ChatMessage(Base):
    """One message in a session's chat history.

    Each row is a single message (``role`` such as ``user`` or ``assistant``
    with its text ``content``) belonging to a session. It optionally references
    the run that produced it, forming the ordered conversation transcript.
    """

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("ix_chat_messages_session_id_created_at", "session_id", "created_at"),
        Index("ix_chat_messages_agent_id_created_at", "agent_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    agent_id: Mapped[UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("runs.id", ondelete="SET NULL"), index=True
    )
    role: Mapped[str] = mapped_column(TEXT, nullable=False)
    content: Mapped[str] = mapped_column(TEXT, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    agent: Mapped["Agent"] = relationship(back_populates="chat_messages")
    session: Mapped["Session"] = relationship(back_populates="chat_messages")
    run: Mapped["Run"] = relationship(back_populates="chat_messages")


class Feedback(Base):
    """What a person reported about an answer, or about a whole conversation.

    Written by the agent server's ``POST /feedback`` through
    :meth:`~kavalai.agent_service.AgentService.add_feedback`; see
    :class:`kavalai.feedback.FeedbackIn` for the meaning of each field.
    ``run_id`` is ``NULL`` for feedback on the conversation as a whole.
    ``vote`` is ``1`` for up and ``-1`` for down, ``rating`` one to five.

    ``client_key`` is the sender's key for one report: a report repeated
    under it within the session updates this row rather than adding another,
    so a vote changed from up to down is counted once, as down.

    Feedback goes with its session, run or agent: comments and screenshots
    are the conversation again, and are deleted with it.
    """

    __tablename__ = "feedback"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "client_key", name="uq_feedback_session_id_client_key"
        ),
        Index("ix_feedback_agent_id_created_at", "agent_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    agent_id: Mapped[UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    client_key: Mapped[str | None] = mapped_column(TEXT)
    vote: Mapped[int | None] = mapped_column(SmallInteger)
    rating: Mapped[int | None] = mapped_column(SmallInteger)
    comment: Mapped[str | None] = mapped_column(TEXT)
    correction: Mapped[str | None] = mapped_column(TEXT)
    tags: Mapped[list[str] | None] = mapped_column(json_column())
    source: Mapped[str | None] = mapped_column(TEXT)
    author: Mapped[str | None] = mapped_column(TEXT)
    extra: Mapped[dict | None] = mapped_column("metadata", json_column())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    session: Mapped["Session"] = relationship(back_populates="feedback")
    attachments: Mapped[list["FeedbackAttachment"]] = relationship(
        back_populates="feedback",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="FeedbackAttachment.created_at",
    )


class FeedbackAttachment(Base):
    """An image attached to a feedback, such as a screenshot.

    ``media_type`` is one of :data:`kavalai.feedback.FEEDBACK_MEDIA_TYPES`,
    checked against the bytes when the image was recorded, since the
    backoffice serves ``data`` under it.
    """

    __tablename__ = "feedback_attachments"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    feedback_id: Mapped[UUID] = mapped_column(
        ForeignKey("feedback.id", ondelete="CASCADE"), nullable=False, index=True
    )
    media_type: Mapped[str] = mapped_column(TEXT, nullable=False)
    name: Mapped[str | None] = mapped_column(TEXT)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    feedback: Mapped["Feedback"] = relationship(back_populates="attachments")
