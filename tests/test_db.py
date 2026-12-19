import sqlite3

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from kavalai.db import (
    SQLITE_SCHEMA_VERSION,
    Agent,
    Session,
    Run,
    Task,
    ChatMessage,
    ModelCallStat,
    db_manager,
    ensure_async_scheme,
    is_sqlite_uri,
    sqlite_path_from_uri,
)
from kavalai.crud import insert, delete, get_one


@pytest.mark.asyncio
async def test_session_run_task_flow(agents_db: AsyncSession):
    """Test the hierarchy: Agent -> Session -> Run -> Task."""
    # 1. Setup Agent
    agent = await insert(agents_db, Agent, {"name": "Bot"})

    # 2. Create Session
    session = await insert(
        agents_db, Session, {"agent_id": agent.id, "external_id": "user_123"}
    )
    assert session.agent_id == agent.id

    # 3. Create Run (Execution)
    run = await insert(
        agents_db,
        Run,
        {
            "session_id": session.id,
            "input_data": {"query": "Execute task"},
            "context": {"metadata": "test-context"},
        },
    )
    assert run.session_id == session.id

    # 4. Create Task linked to the run
    task = await insert(
        agents_db,
        Task,
        {
            "agent_id": agent.id,
            "session_id": session.id,
            "run_id": run.id,
            "inputs": {"sub_task": "process_data"},
        },
    )
    assert task.run_id == run.id

    # 5. Create Chat Message linked to run
    message = await insert(
        agents_db,
        ChatMessage,
        {
            "agent_id": agent.id,
            "session_id": session.id,
            "run_id": run.id,
            "role": "assistant",
            "content": "Hello there!",
        },
    )
    assert message.run_id == run.id


@pytest.mark.asyncio
async def test_run_set_null_on_delete_for_messages(agents_db: AsyncSession):
    """Ensure deleting a run sets run_id to NULL in messages instead of deleting them."""
    agent = await insert(agents_db, Agent, {"name": "Persistence Test"})
    session = await insert(agents_db, Session, {"agent_id": agent.id})
    run = await insert(agents_db, Run, {"session_id": session.id})

    message = await insert(
        agents_db,
        ChatMessage,
        {
            "agent_id": agent.id,
            "session_id": session.id,
            "run_id": run.id,
            "role": "assistant",
            "content": "I am linked to a run",
        },
    )

    # FIX: Capture the ID before expiring the object
    message_id = message.id

    # Action: Delete ONLY the run
    await delete(agents_db, Run, run.id)

    # This detaches the local 'message' object from its current state
    agents_db.expire_all()

    # Asserts - Use the local message_id variable
    fetched_msg = await get_one(agents_db, ChatMessage, message_id)

    assert fetched_msg is not None
    assert fetched_msg.run_id is None  # Check ON DELETE SET NULL works


@pytest.mark.asyncio
async def test_agent_model_call_stats(agents_db: AsyncSession):
    """Test Agent and ModelCallStat models (no direct FK)."""
    # 1. Create Agent
    agent = await insert(
        agents_db,
        Agent,
        {
            "name": "Test Agent",
        },
    )
    assert agent.name == "Test Agent"

    # 2. Create Call Stat linked to agent (by ID only)
    stat = await insert(
        agents_db,
        ModelCallStat,
        {
            "call_type": "llm",
            "model": "gpt-4",
            "agent_id": agent.id,
            "response_code": 200,
            "cached_prompt_tokens": 12,
        },
    )
    assert stat.agent_id == agent.id

    # 3. Verify no automatic NULLing (since no FK)
    agent_id = agent.id
    stat_id = stat.id

    # Action: Delete the agent
    await delete(agents_db, Agent, agent_id)

    # Clear session to force re-fetch from DB
    agents_db.expire_all()

    assert await get_one(agents_db, Agent, agent_id) is None

    # Re-fetch stat to see if it's still there and STILL HAS agent_id
    # (because there is no FK and no ON DELETE SET NULL)
    fetched_stat = await get_one(agents_db, ModelCallStat, stat_id)
    assert fetched_stat is not None
    assert fetched_stat.agent_id == agent_id


def test_ensure_async_scheme():
    """Test the ensure_async_scheme utility function."""
    # Test converting standard postgresql scheme
    assert (
        ensure_async_scheme("postgresql://user:pass@host:5432/db")
        == "postgresql+asyncpg://user:pass@host:5432/db"
    )

    # Test with already correct scheme
    assert (
        ensure_async_scheme("postgresql+asyncpg://user:pass@host:5432/db")
        == "postgresql+asyncpg://user:pass@host:5432/db"
    )

    # Test with other postgresql variations
    assert (
        ensure_async_scheme("postgresql+psycopg2://user:pass@host:5432/db")
        == "postgresql+asyncpg://user:pass@host:5432/db"
    )

    # SQLite gets its async driver too; an unknown scheme is left alone
    assert ensure_async_scheme("sqlite:///:memory:") == "sqlite+aiosqlite:///:memory:"
    assert ensure_async_scheme("sqlite+aiosqlite:///x.db") == "sqlite+aiosqlite:///x.db"
    assert ensure_async_scheme("mysql://u:p@h/db") == "mysql://u:p@h/db"

    # Test with invalid URI
    assert ensure_async_scheme("not_a_uri") == "not_a_uri"
    assert ensure_async_scheme("") == ""
    assert ensure_async_scheme(None) is None


@pytest.mark.asyncio
async def test_sqlite_compat_sessionmaker_runs_agent_service():
    """The greenlet-free compat shim (sync SQLite engine behind an async
    session surface) supports the full AgentService flow — the stack the
    in-browser playground runs on."""
    from kavalai.agent_service import AgentService
    from kavalai.db import DatabaseManager

    service = AgentService(DatabaseManager().get_sqlite_compat_sessionmaker())

    agent, session, run = await service.initialize_workflow_run(
        agent_name="shim-bot", external_id="chat-1", input_data={"q": "hi"}
    )
    assert agent.id and session.id and run.id
    assert session.external_id == "chat-1"

    # The same external id reuses the session; a new one starts fresh.
    _, session2, run2 = await service.initialize_workflow_run(
        agent_name="shim-bot", external_id="chat-1"
    )
    assert session2.id == session.id and run2.id != run.id
    _, other, _ = await service.initialize_workflow_run(
        agent_name="shim-bot", external_id="chat-2"
    )
    assert other.id != session.id

    await service.add_chat_message(
        agent_id=agent.id, session_id=session.id, role="user", content="hello"
    )
    history = await service.get_chat_history(session.id)
    assert [(m.role, m.content) for m in history] == [("user", "hello")]

    updated = await service.update_run(run.id, output_data={"a": 1})
    assert updated.output_data == {"a": 1}


def _stale_browser_store(path) -> None:
    """A SQLite store stamped by the previous schema version, with a row."""
    connection = sqlite3.connect(path)
    with connection:
        connection.execute(
            "CREATE TABLE model_call_stats (id TEXT PRIMARY KEY, call_type TEXT)"
        )
        connection.execute("INSERT INTO model_call_stats VALUES ('old', 'llm')")
        connection.execute(f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION - 1}")
    connection.close()


def _store_layout(path) -> tuple[int, set[str], int]:
    connection = sqlite3.connect(path)
    try:
        (version,) = connection.execute("PRAGMA user_version").fetchone()
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(model_call_stats)")
        }
        (rows,) = connection.execute("SELECT count(*) FROM model_call_stats").fetchone()
    finally:
        connection.close()
    return version, columns, rows


@pytest.mark.parametrize("flavour", ["async", "compat"])
async def test_a_stale_browser_store_is_recreated(tmp_path, flavour):
    """Browser stores have no migrations: an older stamp means start again."""
    from kavalai.db import DatabaseManager

    path = str(tmp_path / "browser.db")
    _stale_browser_store(path)
    manager = DatabaseManager()
    if flavour == "async":
        await manager.init_sqlite(db_path=path)
        await manager.get_sqlite_engine(db_path=path).dispose()
    else:
        manager.get_sqlite_compat_sessionmaker(db_path=path)
        manager.get_sqlite_sync_engine(db_path=path).dispose()

    version, columns, rows = _store_layout(path)
    assert version == SQLITE_SCHEMA_VERSION
    assert {"agent_id", "session_id", "run_id"} <= columns
    assert rows == 0
    assert _answer_cache_layout(path) == (True, {"cached", "cache_source_run_id"})


def _answer_cache_layout(path) -> tuple[bool, set[str]]:
    """Whether the store has the answer-cache table, and which of the cache
    columns its ``runs`` table has: what a browser store must hold once the
    schema version is bumped for the answer cache."""
    connection = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        run_columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
    finally:
        connection.close()
    return "cached_answers" in tables, run_columns & {"cached", "cache_source_run_id"}


@pytest.mark.asyncio
async def test_delete_missing_row_reports_false(agents_db: AsyncSession):
    from uuid import uuid4

    assert await delete(agents_db, Agent, uuid4()) is False


def test_sqlite_uri_helpers():
    assert is_sqlite_uri("sqlite:///x.db")
    assert is_sqlite_uri("sqlite+aiosqlite:///x.db")
    assert not is_sqlite_uri("postgresql://u:p@h/db")
    assert not is_sqlite_uri("")
    assert sqlite_path_from_uri("sqlite:////tmp/agents.db") == "/tmp/agents.db"
    assert sqlite_path_from_uri("sqlite:///rel.db") == "rel.db"
    assert sqlite_path_from_uri("sqlite://") == ":memory:"


@pytest.mark.asyncio
async def test_a_read_only_sqlite_engine_refuses_writes(tmp_path):
    """``read_only=True`` is a second engine on the file with
    ``PRAGMA query_only``: reads as before, a write refused by SQLite."""
    from sqlalchemy.exc import OperationalError

    db_path = tmp_path / "agents.db"
    await db_manager.init_sqlite(db_path=str(db_path))
    writer = db_manager.get_sessionmaker(uri=f"sqlite:///{db_path}")
    reader = db_manager.get_sessionmaker(uri=f"sqlite:///{db_path}", read_only=True)
    assert reader.kw["bind"] is not writer.kw["bind"]
    assert (
        reader.kw["bind"]
        is db_manager.get_sqlite_sessionmaker(db_path=str(db_path), read_only=True).kw[
            "bind"
        ]
    )

    async with writer() as session:
        agent = await insert(session, Agent, {"name": "bot"})
    async with reader() as session:
        assert (await session.execute(text("PRAGMA query_only"))).scalar() == 1
        assert (await session.execute(text("PRAGMA foreign_keys"))).scalar() == 1
        assert (await get_one(session, Agent, agent.id)).name == "bot"
        with pytest.raises(OperationalError, match="readonly database"):
            await delete(session, Agent, agent.id)
    async with writer() as session:
        assert (await get_one(session, Agent, agent.id)).name == "bot"


@pytest.mark.asyncio
async def test_a_read_only_postgres_engine_refuses_writes(request):
    """``read_only=True`` opens each connection with
    ``default_transaction_read_only=on``, so the server refuses a write
    whatever the role may do — the backoffice's guarantee on production."""
    from sqlalchemy.exc import DBAPIError

    config = request.getfixturevalue("agents_db_config")
    request.getfixturevalue("migrated_agents_db")
    writer = db_manager.get_sessionmaker(uri=config["uri"], schema=config["schema"])
    reader = db_manager.get_sessionmaker(
        uri=config["uri"], schema=config["schema"], read_only=True
    )
    assert reader.kw["bind"] is not writer.kw["bind"]
    assert (
        reader.kw["bind"]
        is db_manager.get_sessionmaker(
            uri=config["uri"], schema=config["schema"], read_only=True
        ).kw["bind"]
    )

    async with writer() as session:
        agent = await insert(session, Agent, {"name": "bot"})
    async with reader() as session:
        assert (
            await session.execute(text("SHOW default_transaction_read_only"))
        ).scalar() == "on"
        assert (await get_one(session, Agent, agent.id)).name == "bot"
        with pytest.raises(DBAPIError, match="read-only transaction"):
            await delete(session, Agent, agent.id)
    async with writer() as session:
        assert (await get_one(session, Agent, agent.id)).name == "bot"
        await delete(session, Agent, agent.id)


@pytest.mark.asyncio
async def test_get_sessionmaker_serves_sqlite_uris(tmp_path):
    """A ``sqlite://`` URI lands on the SQLite engine: schema ignored, the
    same shared engine as ``get_sqlite_sessionmaker`` and foreign keys on."""
    db_path = tmp_path / "agents.db"
    session_maker = db_manager.get_sessionmaker(
        uri=f"sqlite:///{db_path}", schema="ignored"
    )
    assert (
        session_maker.kw["bind"]
        is db_manager.get_sqlite_sessionmaker(db_path=str(db_path)).kw["bind"]
    )
    async with session_maker() as session:
        assert (await session.execute(text("PRAGMA foreign_keys"))).scalar() == 1
