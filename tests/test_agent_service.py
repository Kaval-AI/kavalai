import asyncio
import base64
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import func, select, update

from kavalai.agent_service import (
    AgentService,
    _orm_stat,
    get_feedback_attachment,
    history_window_size,
)
from kavalai.db import (
    ChatMessage,
    DatabaseManager,
    Feedback,
    FeedbackAttachment,
    ModelCallStat,
    Run,
    Session,
    Task,
)
from kavalai.feedback import (
    FeedbackError,
    FeedbackIn,
    FeedbackSettings,
    FeedbackTargetNotFound,
)
from kavalai.llm_clients.base_client import ModelCallStat as PydModelCallStat
from kavalai.migrate_db import migrate


def _utc(moment: datetime) -> datetime:
    """SQLite returns naive UTC timestamps, Postgres aware ones."""
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


async def _set_last_activity(session_maker, session_id, when: datetime) -> None:
    async with session_maker() as db:
        await db.execute(
            update(Session).where(Session.id == session_id).values(updated_at=when)
        )
        await db.commit()


async def _count(session_maker, model, *where) -> int:
    async with session_maker() as db:
        stmt = select(func.count()).select_from(model).where(*where)
        return (await db.execute(stmt)).scalar()


async def _session_with_history(service, session_maker, agent, last_activity):
    """A session with one run, task, message and model call, last active then."""
    _, session, run = await service.initialize_workflow_run(agent_name=agent.name)
    await service.add_chat_message(
        agent.id, session.id, "user", "My card number is 4111.", run_id=run.id
    )
    await service.add_task(session_id=session.id, run_id=run.id, name="answer")
    await service.add_model_call_stats(
        PydModelCallStat(
            call_type="llm",
            model="fake/scripted",
            request_data='{"messages": ["My card number is 4111."]}',
            response_data='"Noted."',
            total_tokens=5,
        ),
        agent.id,
        session_id=session.id,
        run_id=run.id,
    )
    await _set_last_activity(session_maker, session.id, last_activity)
    return session


@pytest.fixture(scope="session")
def aiosqlite_session_maker(tmp_path_factory):
    """A SQLite file migrated by Alembic and opened through ``aiosqlite``: what
    an agent server given ``KAVALAI_DB_URI=sqlite:///…`` runs on."""
    uri = f"sqlite:///{tmp_path_factory.mktemp('agents') / 'agents.db'}"
    migrate("agents", uri=uri)
    return DatabaseManager().get_sessionmaker(uri=uri)


@pytest.fixture(params=["postgres", "sqlite", "sqlite-compat"])
def session_maker(request, agents_session_maker, aiosqlite_session_maker):
    """The service, run against every session implementation.

    The browser leg matters: under Pyodide there is no greenlet and no
    ``aiosqlite``, so ``AgentService`` runs over ``AsyncSessionShim``, a
    hand-written facade. A method the service starts using but the shim never
    implemented does not fail here at import — it fails for a user, mid-session,
    in the browser. The ``sqlite`` leg is the same dialect over the real async
    driver and a schema built by the migrations rather than ``create_all``.
    """
    if request.param == "postgres":
        return agents_session_maker
    if request.param == "sqlite":
        return aiosqlite_session_maker
    return DatabaseManager().get_sqlite_compat_sessionmaker()


@pytest.mark.asyncio
class TestAgentService:
    async def test_get_or_create_agent(self, session_maker):
        service = AgentService(session_maker)

        # Test Creation
        agent = await service.get_or_create_agent(
            name="ResearchAgent",
            description="Tests the agent creation",
            workflow={"steps": ["start", "end"]},
        )
        assert agent.name == "ResearchAgent"
        assert agent.workflow["steps"] == ["start", "end"]

        # Test Retrieval
        existing_agent = await service.get_or_create_agent(name="ResearchAgent")
        assert existing_agent.id == agent.id

    async def test_get_or_create_session_logic(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="SessionTest")

        # 1. Test creation when no session_id is provided
        session = await service.get_or_create_session(agent_id=agent.id)
        assert session.id is not None

        # 2. Test retrieval with existing session_id
        retrieved = await service.get_or_create_session(
            agent_id=agent.id, session_id=session.id
        )
        assert retrieved.id == session.id

        # 3. Test non-existent session_id returns None
        not_found = await service.get_or_create_session(
            agent_id=agent.id, session_id=uuid4()
        )
        assert not_found is None

    async def test_run_and_task_tracking(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="TaskTest")
        session = await service.get_or_create_session(agent_id=agent.id)

        # Create Run
        run = await service.create_run(
            session_id=session.id, input_data={"user_query": "search for AI news"}
        )
        assert run.id is not None

        # Add Task to Run
        task = await service.add_task(
            session_id=session.id,
            run_id=run.id,
            agent_id=agent.id,
            name="TestTask",
            inputs={"query": "AI news"},
            output={"results": ["result1"]},
            duration_seconds=1.5,
        )
        assert task.run_id == run.id
        assert task.name == "TestTask"
        assert task.output["results"] == ["result1"]
        assert task.duration_seconds == 1.5

    async def test_chat_history_retrieval(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="ChatTest")
        session = await service.get_or_create_session(agent_id=agent.id)

        # Add a few messages
        await service.add_chat_message(agent.id, session.id, "user", "Message 1")
        await service.add_chat_message(agent.id, session.id, "assistant", "Response 1")

        history = await service.get_chat_history(session.id)

        assert len(history) == 2
        assert history[0].role == "user"
        assert history[0].content == "Message 1"
        assert history[1].role == "assistant"
        assert history[1].content == "Response 1"

    async def test_get_model_call_stats(self, agents_session_maker, agents_db):
        # Postgres only: agents_db truncates the tables so the count assertions
        # below see only the stats created here, whatever the collection order.
        service = AgentService(agents_session_maker)

        # Create some call stats
        async with agents_session_maker() as agents_db:
            for i in range(10):
                stat = ModelCallStat(
                    call_type="llm",
                    model="gpt-4o",
                    response_code=200,
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                    duration_seconds=0.1,
                    request_data={"query": f"test {i}"},
                    response_data={"answer": f"result {i}"},
                    cached_prompt_tokens=4,
                )
                agents_db.add(stat)
            await agents_db.commit()

        # Test retrieval all
        stats = await service.get_model_call_stats()
        assert len(stats) == 10

        # Test filter by type
        stats = await service.get_model_call_stats(call_type="llm")
        assert len(stats) == 10

        # Test filter by non-existent type
        stats = await service.get_model_call_stats(call_type="embedding")
        assert len(stats) == 0

        # Test pagination
        stats = await service.get_model_call_stats(limit=5, offset=0)
        assert len(stats) == 5

        stats = await service.get_model_call_stats(limit=5, offset=5)
        assert len(stats) == 5

    async def test_model_calls_are_searched_bounded_and_summarised(self, session_maker):
        """Search reads the model name and the payloads as text, the window
        bounds the recording time, and the summary adds up every matching
        call rather than one page. A fresh agent id keeps other tests' rows
        out of the sums on the shared Postgres leg."""
        service = AgentService(session_maker)
        agent = uuid4()
        day1 = datetime(2026, 11, 23, 10, 0, tzinfo=timezone.utc)
        day2 = datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)
        rows = [
            ModelCallStat(
                call_type="llm",
                model="gpt-a",
                agent_id=agent,
                response_code=200,
                prompt_tokens=100,
                completion_tokens=10,
                total_tokens=110,
                cached_prompt_tokens=20,
                cache_write_prompt_tokens=8,
                reasoning_tokens=3,
                duration_seconds=1.0,
                request_data={"messages": [{"content": "How many claims?"}]},
                response_data={"text": "307 claims"},
                created_at=day1,
            ),
            ModelCallStat(
                call_type="llm",
                model="gpt-a",
                agent_id=agent,
                response_code=500,
                prompt_tokens=50,
                completion_tokens=5,
                total_tokens=55,
                duration_seconds=3.0,
                request_data={"messages": [{"content": "Hello 50%"}]},
                created_at=day2,
            ),
            ModelCallStat(
                call_type="embedding",
                model="emb",
                agent_id=agent,
                response_code=None,
                prompt_tokens=7,
                total_tokens=7,
                duration_seconds=0.5,
                request_data={"input": "claims"},
                created_at=day2,
            ),
        ]
        async with session_maker() as session:
            for row in rows:
                session.add(row)
            await session.commit()

        async def listed(**filters):
            calls = await service.get_model_call_stats(
                agent_id=agent, limit=100, **filters
            )
            return sorted((c.model, c.response_code or 0) for c in calls)

        assert await listed(search="CLAIMS") == [("emb", 0), ("gpt-a", 200)]
        assert await listed(search="gpt-a") == [("gpt-a", 200), ("gpt-a", 500)]
        assert await listed(search="50%") == [("gpt-a", 500)]
        # A wildcard in the text is a character, not a pattern.
        assert await listed(search="_") == []
        assert await listed(start=day2) == [("emb", 0), ("gpt-a", 500)]
        assert await listed(end=day1) == [("gpt-a", 200)]

        summary = await service.summarise_model_calls(agent_id=agent)
        assert summary.totals.model_dump() == {
            "calls": 3,
            "errors": 1,
            "prompt_tokens": 157,
            "completion_tokens": 15,
            "cached_prompt_tokens": 20,
            "cache_write_prompt_tokens": 8,
            "reasoning_tokens": 3,
            "total_tokens": 172,
            "average_seconds": pytest.approx(1.5),
        }
        assert [
            (m.model, m.call_type, m.calls, m.total_tokens) for m in summary.by_model
        ] == [
            ("gpt-a", "llm", 2, 165),
            ("emb", "embedding", 1, 7),
        ]
        assert [d.model_dump() for d in summary.by_day] == [
            {
                "date": "2026-11-23",
                "calls": 1,
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "embedding_tokens": 0,
            },
            {
                "date": "2026-11-24",
                "calls": 2,
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "embedding_tokens": 7,
            },
        ]

        embedding = await service.summarise_model_calls("embedding", agent_id=agent)
        assert (embedding.totals.calls, embedding.totals.errors) == (1, 0)

        nothing = await service.summarise_model_calls(
            agent_id=agent, search="no such text"
        )
        assert nothing.totals.calls == 0
        assert nothing.totals.average_seconds is None
        assert (nothing.by_model, nothing.by_day) == ([], [])

    async def test_get_history_value(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="HistoryTest")
        session = await service.get_or_create_session(agent_id=agent.id)

        # Create Run 1
        run1 = await service.create_run(session_id=session.id)
        await service.update_run(
            run_id=run1.id,
            context={"search_results": "result1", "other": "val1", "nested": {"a": 1}},
        )

        # Create Run 2
        run2 = await service.create_run(session_id=session.id)
        await service.update_run(
            run_id=run2.id,
            context={
                "search_results": "result2",
                "something": "else",
                "nested": {"b": 2},
            },
        )

        # Test single retrieval (most recent)
        val = await service.get_history_value(session.id, "search_results")
        assert val == "result2"

        val_other = await service.get_history_value(session.id, "other")
        assert val_other == "val1"

        # Test path retrieval
        val_nested = await service.get_history_value(session.id, "nested.b")
        assert val_nested == 2

        # Test non-existent key
        val_none = await service.get_history_value(session.id, "non_existent")
        assert val_none is None

    async def test_initialize_workflow_run_new_agent(self, session_maker):
        """Test batch initialization creates new agent, session, and run."""
        service = AgentService(session_maker)

        input_data = {"user_query": "test query"}
        agent, session, run = await service.initialize_workflow_run(
            agent_name="TestWorkflowAgent",
            agent_description="Test description",
            input_schema={"type": "object"},
            output_schema={"type": "object"},
            workflow={"tasks": []},
            input_data=input_data,
        )

        # Verify agent was created
        assert agent.id is not None
        assert agent.name == "TestWorkflowAgent"
        assert agent.description == "Test description"
        assert agent.workflow == {"tasks": []}

        # Verify session was created
        assert session.id is not None
        assert session.agent_id == agent.id

        # Verify run was created
        assert run.id is not None
        assert run.session_id == session.id
        assert run.input_data == input_data

    async def test_initialize_workflow_run_existing_agent(self, session_maker):
        """Test batch initialization reuses existing agent."""
        service = AgentService(session_maker)

        # Create agent first
        existing_agent = await service.get_or_create_agent(
            name="ExistingAgent",
            description="Original description",
            workflow={"v": 1},
        )

        # Initialize workflow with same agent name
        agent, session, run = await service.initialize_workflow_run(
            agent_name="ExistingAgent",
            agent_description="Updated description",
            workflow={"v": 2},
            input_data={"query": "test"},
        )

        # Should reuse same agent
        assert agent.id == existing_agent.id
        # Should update description and workflow
        assert agent.description == "Updated description"
        assert agent.workflow == {"v": 2}

        # Should create new session and run
        assert session.id is not None
        assert session.agent_id == agent.id
        assert run.id is not None
        assert run.session_id == session.id

    async def test_initialize_workflow_run_with_existing_session(self, session_maker):
        """Test batch initialization with existing session_id."""
        service = AgentService(session_maker)

        # Create agent and session first
        agent = await service.get_or_create_agent(name="SessionReuseAgent")
        existing_session = await service.get_or_create_session(agent_id=agent.id)

        # Initialize workflow with existing session_id
        agent_result, session_result, run = await service.initialize_workflow_run(
            agent_name="SessionReuseAgent",
            session_id=existing_session.id,
            input_data={"query": "test"},
        )

        # Should reuse same session
        assert session_result.id == existing_session.id
        assert session_result.agent_id == agent.id

        # Should create new run
        assert run.id is not None
        assert run.session_id == existing_session.id

    async def test_initialize_workflow_run_with_external_id(self, session_maker):
        """Test batch initialization with external_id for session."""
        service = AgentService(session_maker)

        agent, session, run = await service.initialize_workflow_run(
            agent_name="ExternalIdAgent",
            external_id="user-123-session",
            input_data={"query": "test"},
        )

        # Verify session has external_id
        assert session.external_id == "user-123-session"
        assert session.agent_id == agent.id

        # The same external_id reuses the session on later runs (new run each
        # time); a different one starts a fresh session.
        _, session2, run2 = await service.initialize_workflow_run(
            agent_name="ExternalIdAgent",
            external_id="user-123-session",
        )
        assert session2.id == session.id
        assert run2.id != run.id

        _, session3, _ = await service.initialize_workflow_run(
            agent_name="ExternalIdAgent",
            external_id="user-456-session",
        )
        assert session3.id != session.id

    async def test_initialize_workflow_run_invalid_session_id(self, session_maker):
        """Test batch initialization with non-existent session_id raises error."""
        service = AgentService(session_maker)

        with pytest.raises(ValueError, match="Session with ID .* not found"):
            await service.initialize_workflow_run(
                agent_name="InvalidSessionAgent",
                session_id=uuid4(),  # Non-existent session
                input_data={"query": "test"},
            )

    async def test_chat_history_windowing(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="ChatWindowTest")
        session = await service.get_or_create_session(agent_id=agent.id)

        for i in range(5):
            await service.add_chat_message(
                agent_id=agent.id,
                session_id=session.id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"message {i}",
            )

        messages = await service.get_chat_history(session.id)
        assert [m.content for m in messages] == [f"message {i}" for i in range(5)]

        window = await service.get_chat_history(session.id, limit=2)
        assert [m.content for m in window] == ["message 3", "message 4"]

    async def test_chat_history_excludes_a_run(self, session_maker):
        service = AgentService(session_maker)
        agent, session, earlier = await service.initialize_workflow_run(
            agent_name="ChatExcludeTest"
        )
        _, _, current = await service.initialize_workflow_run(
            agent_name="ChatExcludeTest", session_id=session.id
        )
        for run_id, content in (
            (earlier.id, "earlier"),
            (None, "unattributed"),
            (current.id, "current"),
        ):
            await service.add_chat_message(
                agent_id=agent.id,
                session_id=session.id,
                run_id=run_id,
                role="user",
                content=content,
            )

        kept = await service.get_chat_history(session.id, exclude_run_id=current.id)
        assert [m.content for m in kept] == ["earlier", "unattributed"]
        # The window measures what is sent, not what was skipped.
        one = await service.get_chat_history(
            session.id, limit=1, exclude_run_id=current.id
        )
        assert [m.content for m in one] == ["unattributed"]
        everything = await service.get_chat_history(session.id)
        assert [m.content for m in everything] == ["earlier", "unattributed", "current"]

    async def test_add_model_call_stats_assigns_agent(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="StatAgentTest")

        stat = await service.add_model_call_stats(
            ModelCallStat(call_type="llm", model="test/model"), agent_id=agent.id
        )
        assert stat.agent_id == agent.id

    async def test_delete_history_for_session(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="DeleteSessionTest")
        session = await service.get_or_create_session(agent_id=agent.id)
        other_session = await service.get_or_create_session(agent_id=agent.id)

        for sess in (session, other_session):
            await service.add_chat_message(
                agent_id=agent.id, session_id=sess.id, role="user", content="hello"
            )
            run = await service.create_run(session_id=sess.id)
            await service.add_task(session_id=sess.id, run_id=run.id, name="node-1")

        await service.delete_history_for_session(session.id)
        assert await service.get_chat_history(session.id) == []
        assert len(await service.get_chat_history(other_session.id)) == 1

    async def test_delete_history_for_session_blanks_model_call_payloads(
        self, session_maker
    ):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name=f"Blank-{uuid4()}")
        now = datetime.now(timezone.utc)
        session = await _session_with_history(service, session_maker, agent, now)
        kept = await _session_with_history(service, session_maker, agent, now)

        await service.delete_history_for_session(session.id)

        (call,) = await service.get_model_call_stats(session_id=session.id)
        assert call.total_tokens == 5
        blank = (
            ModelCallStat.request_data.is_(None),
            ModelCallStat.response_data.is_(None),
        )
        assert (
            await _count(
                session_maker,
                ModelCallStat,
                ModelCallStat.session_id == session.id,
                *blank,
            )
            == 1
        )
        assert (
            await _count(
                session_maker,
                ModelCallStat,
                ModelCallStat.session_id == kept.id,
                *blank,
            )
            == 0
        )
        assert await _count(session_maker, Task, Task.session_id == session.id) == 0
        # The session and its run stay; only the history goes.
        assert await _count(session_maker, Run, Run.session_id == session.id) == 1

    async def test_delete_history_for_agent(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="DeleteAgentTest")
        session = await service.get_or_create_session(agent_id=agent.id)

        await service.add_chat_message(
            agent_id=agent.id, session_id=session.id, role="user", content="hello"
        )
        await service.add_model_call_stats(
            ModelCallStat(call_type="llm", model="m"), agent_id=agent.id
        )

        await service.delete_history_for_agent(agent.id)
        assert await service.get_chat_history(session.id) == []
        stats = await service.get_model_call_stats(call_type="llm", limit=100)
        assert not any(s.agent_id == agent.id for s in stats)

    async def test_get_or_create_agent_updates_changed_fields(self, session_maker):
        service = AgentService(session_maker)
        created = await service.get_or_create_agent(
            name="Updatable", description="first"
        )

        updated = await service.get_or_create_agent(
            name="Updatable",
            description="second",
            workflow={"name": "wf"},
        )

        assert updated.id == created.id
        assert updated.description == "second"
        assert updated.workflow == {"name": "wf"}

        # Passing the same values again is a no-op.
        unchanged = await service.get_or_create_agent(
            name="Updatable", description="second"
        )
        assert unchanged.description == "second"

    async def test_update_run_rejects_an_unknown_run(self, session_maker):
        service = AgentService(session_maker)
        with pytest.raises(ValueError, match="Run not found"):
            await service.update_run(run_id=uuid4(), output_data={"a": 1})

    async def test_update_run_stores_output_data(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="OutputBot")
        session = await service.get_or_create_session(agent_id=agent.id)
        run = await service.create_run(session_id=session.id)

        stored = await service.update_run(
            run_id=run.id, output_data={"agent_response": "hi"}
        )

        assert stored.output_data == {"agent_response": "hi"}
        assert stored.duration_seconds is None

    async def test_update_run_stores_the_duration_and_keeps_it(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="TimedBot")
        session = await service.get_or_create_session(agent_id=agent.id)
        run = await service.create_run(session_id=session.id)

        stored = await service.update_run(run_id=run.id, duration_seconds=1.25)
        assert float(stored.duration_seconds) == 1.25

        # A later update that says nothing about the duration leaves it alone.
        stored = await service.update_run(run_id=run.id, context={"a": 1})
        assert float(stored.duration_seconds) == 1.25
        assert stored.context == {"a": 1}

    async def test_get_history_value_skips_runs_without_context(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name="SparseHistory")
        session = await service.get_or_create_session(agent_id=agent.id)

        run = await service.create_run(session_id=session.id)
        await service.update_run(run_id=run.id, context={"answer": "kept"})
        # A newer run that never recorded a context must not mask the older one.
        await service.create_run(session_id=session.id)

        assert await service.get_history_value(session.id, "answer") == "kept"

    async def test_a_continued_session_records_its_last_activity(self, session_maker):
        service = AgentService(session_maker)
        name = f"Activity-{uuid4()}"
        _, session, _ = await service.initialize_workflow_run(
            agent_name=name, external_id="visitor-1"
        )
        long_ago = datetime(2020, 1, 1, tzinfo=timezone.utc)

        await _set_last_activity(session_maker, session.id, long_ago)
        _, by_key, _ = await service.initialize_workflow_run(
            agent_name=name, external_id="visitor-1"
        )
        assert by_key.id == session.id
        assert _utc(by_key.updated_at) > long_ago

        await _set_last_activity(session_maker, session.id, long_ago)
        _, by_id, _ = await service.initialize_workflow_run(
            agent_name=name, session_id=session.id
        )
        assert _utc(by_id.updated_at) > long_ago

    async def test_chat_history_character_budget(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name=f"Budget-{uuid4()}")
        session = await service.get_or_create_session(agent_id=agent.id)
        for content in ("aaaa", "bb", "cccccc", "d"):
            await service.add_chat_message(agent.id, session.id, "user", content)

        async def window(**kwargs):
            messages = await service.get_chat_history(session.id, **kwargs)
            return [message.content for message in messages]

        assert await window(max_chars=7) == ["cccccc", "d"]
        # "bb" would fit in what is left, but the window stays contiguous: the
        # first message that does not fit ends it.
        assert await window(max_chars=6) == ["d"]
        assert await window(max_chars=0) == []
        assert await window(max_chars=100) == ["aaaa", "bb", "cccccc", "d"]
        assert await window(limit=2, max_chars=100) == ["cccccc", "d"]

    async def test_a_long_history_keeps_its_first_message_for_a_step_of_turns(
        self, session_maker
    ):
        """A window that started one message later every turn would never
        begin with the messages a provider's prompt cache already holds."""
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name=f"Stepped-{uuid4()}")
        session = await service.get_or_create_session(agent_id=agent.id)

        async def window_after_one_more_message(index):
            await service.add_chat_message(
                agent.id, session.id, "user", f"message {index}"
            )
            messages = await service.get_chat_history(session.id, limit=10)
            return [message.content for message in messages]

        windows = [await window_after_one_more_message(i) for i in range(14)]

        assert windows[9] == [f"message {i}" for i in range(10)]
        # Messages 11 and 12 both find the window starting at "message 2".
        assert windows[10] == [f"message {i}" for i in range(2, 11)]
        assert windows[11] == [f"message {i}" for i in range(2, 12)]
        assert windows[12][0] == windows[13][0] == "message 4"

    async def test_model_calls_carry_their_run(self, session_maker):
        service = AgentService(session_maker)
        agent, session, run = await service.initialize_workflow_run(
            agent_name=f"Calls-{uuid4()}"
        )
        _, _, later = await service.initialize_workflow_run(
            agent_name=agent.name, session_id=session.id
        )

        row = await service.add_model_call_stats(
            PydModelCallStat(
                call_type="llm", model="fake/x", total_tokens=7, cached_prompt_tokens=2
            ),
            agent.id,
            session_id=session.id,
            run_id=run.id,
        )
        assert isinstance(row, ModelCallStat)
        assert (row.agent_id, row.session_id, row.run_id) == (
            agent.id,
            session.id,
            run.id,
        )
        assert row.cached_prompt_tokens == 2
        await service.add_model_call_stats(
            PydModelCallStat(call_type="embedding", model="fake/e", total_tokens=3),
            agent.id,
            session_id=session.id,
            run_id=later.id,
        )

        by_run = await service.get_model_call_stats(run_id=run.id)
        assert [call.total_tokens for call in by_run] == [7]
        by_session = await service.get_model_call_stats(session_id=session.id)
        assert sorted(call.total_tokens for call in by_session) == [3, 7]
        embeddings = await service.get_model_call_stats(
            call_type="embedding", agent_id=agent.id
        )
        assert [call.total_tokens for call in embeddings] == [3]

    async def test_list_sessions_across_agents(self, session_maker):
        service = AgentService(session_maker)
        tenant_a, tenant_b, elsewhere = [
            await service.get_or_create_agent(name=f"List-{i}-{uuid4()}")
            for i in range(3)
        ]
        now = datetime.now(timezone.utc)

        async def session_for(agent, external_id, minutes_ago):
            _, session, run = await service.initialize_workflow_run(
                agent_name=agent.name, external_id=external_id
            )
            await service.add_chat_message(
                agent.id, session.id, "user", f"hello from {external_id}", run.id
            )
            await _set_last_activity(
                session_maker, session.id, now - timedelta(minutes=minutes_ago)
            )
            return session

        user = await session_for(tenant_a, "user-1", 40)
        preview = await session_for(tenant_a, "pre_view:1", 30)
        lookalike = await session_for(tenant_b, "prexview:2", 20)
        anonymous = await session_for(tenant_b, None, 10)
        await session_for(elsewhere, "user-2", 0)
        tenant = [tenant_a.id, tenant_b.id]

        def ids(listing):
            return [summary.session_id for summary in listing["sessions"]]

        listed = await service.list_sessions(tenant)
        assert ids(listed) == [anonymous.id, lookalike.id, preview.id, user.id]
        assert listed["total_count"] == 4
        assert listed["sessions"][-1].first_message == "hello from user-1"
        assert listed["sessions"][-1].messages_count == 1

        # The prefix is literal: "_" is not a wildcard, and a session without
        # an external id is not excluded by one.
        kept = await service.list_sessions(
            tenant, exclude_external_id_prefix="pre_view:"
        )
        assert ids(kept) == [anonymous.id, lookalike.id, user.id]

        only = await service.list_sessions(tenant, external_id_prefix="USER-")
        assert ids(only) == [user.id]

        page = await service.list_sessions(tenant, limit=1, offset=1)
        assert ids(page) == [lookalike.id]
        assert page["total_count"] == 4

        assert await service.list_sessions([]) == {"sessions": [], "total_count": 0}

        # Continuing a conversation moves it to the top.
        await service.initialize_workflow_run(
            agent_name=tenant_a.name, external_id="user-1"
        )
        listed = await service.list_sessions(tenant)
        assert listed["sessions"][0].session_id == user.id
        assert listed["sessions"][0].runs_count == 2

    async def test_purge_sessions_in_batches(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name=f"Purge-{uuid4()}")
        other = await service.get_or_create_agent(name=f"Kept-{uuid4()}")
        now = datetime.now(timezone.utc)
        old = [
            await _session_with_history(
                service, session_maker, agent, now - timedelta(days=days)
            )
            for days in (90, 60, 40)
        ]
        recent = await _session_with_history(service, session_maker, agent, now)
        other_old = await _session_with_history(
            service, session_maker, other, now - timedelta(days=90)
        )

        batches = [
            batch
            async for batch in service.purge_sessions(
                now - timedelta(days=30), [agent.id], batch_size=2
            )
        ]

        # Oldest first, one transaction per batch.
        assert batches == [[old[0].id, old[1].id], [old[2].id]]
        purged = [session.id for session in old]
        remaining = await _count(
            session_maker, Session, Session.agent_id.in_([agent.id, other.id])
        )
        assert remaining == 2
        assert await _count(session_maker, Session, Session.id == recent.id) == 1
        assert await _count(session_maker, Session, Session.id == other_old.id) == 1
        for model in (Run, Task, ChatMessage):
            assert await _count(session_maker, model, model.session_id.in_(purged)) == 0

        # The cost record stays; the conversation in its payloads does not.
        calls = await service.get_model_call_stats(agent_id=agent.id, limit=10)
        assert sorted(call.total_tokens for call in calls) == [5, 5, 5, 5]
        blank = (
            ModelCallStat.request_data.is_(None),
            ModelCallStat.response_data.is_(None),
        )
        in_purged = ModelCallStat.session_id.in_(purged)
        assert await _count(session_maker, ModelCallStat, in_purged, *blank) == 3
        assert (
            await _count(
                session_maker,
                ModelCallStat,
                ModelCallStat.session_id == recent.id,
                *blank,
            )
            == 0
        )

    async def test_purge_sessions_scope(self, session_maker):
        service = AgentService(session_maker)
        agent = await service.get_or_create_agent(name=f"Scope-{uuid4()}")
        ancient = await _session_with_history(
            service,
            session_maker,
            agent,
            datetime(2000, 1, 1, tzinfo=timezone.utc),
        )
        far_future = datetime.now(timezone.utc) + timedelta(days=1)

        # An empty list of agents purges nothing, however late the cutoff.
        assert [batch async for batch in service.purge_sessions(far_future, [])] == []
        assert await _count(session_maker, Session, Session.id == ancient.id) == 1

        # ``None`` means every agent.
        cutoff = datetime(2001, 1, 1, tzinfo=timezone.utc)
        batches = [batch async for batch in service.purge_sessions(cutoff)]
        assert batches == [[ancient.id]]
        assert await _count(session_maker, Session, Session.id == ancient.id) == 0


def test_orm_stat_converts_and_passes_through():
    pyd = PydModelCallStat(
        call_type="llm",
        model="openai/x",
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
        cached_prompt_tokens=1,
        reasoning_tokens=1,
    )
    orm = _orm_stat(pyd)
    assert isinstance(orm, ModelCallStat)
    assert orm.model == "openai/x" and orm.total_tokens == 5
    # The token-detail columns must survive the conversion too.
    assert orm.cached_prompt_tokens == 1 and orm.reasoning_tokens == 1
    # An ORM stat is returned unchanged.
    assert _orm_stat(orm) is orm


def test_orm_stat_fills_a_missing_model_name():
    # The column is NOT NULL; a failed call may not know its model yet.
    assert _orm_stat(PydModelCallStat(call_type="llm")).model == ""


async def test_a_call_without_payloads_stores_sql_null(session_maker):
    """``IS NULL`` finds a call recorded without payloads, as it finds a purged one."""
    service = AgentService(session_maker)
    model = f"fake/{uuid4()}"
    await service.add_model_call_stats(
        PydModelCallStat(call_type="llm", model=model, total_tokens=1)
    )

    assert (
        await _count(
            session_maker,
            ModelCallStat,
            ModelCallStat.model == model,
            ModelCallStat.request_data.is_(None),
            ModelCallStat.response_data.is_(None),
        )
        == 1
    )


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
PNG_URL = "data:image/png;base64," + base64.b64encode(PNG).decode()
WITH_ATTACHMENTS = FeedbackSettings(attachments=True, max_attachments=2)


async def _rated_run(service, agent_name):
    agent, session, run = await service.initialize_workflow_run(agent_name=agent_name)
    return agent, session, run


@pytest.mark.asyncio
class TestFeedback:
    async def test_a_vote_on_a_run_is_recorded_on_its_session(self, session_maker):
        service = AgentService(session_maker)
        agent, session, run = await _rated_run(service, f"fb-{uuid4()}")

        feedback_id = await service.add_feedback(FeedbackIn(run_id=run.id, vote="up"))

        async with session_maker() as db:
            row = (
                await db.execute(select(Feedback).where(Feedback.id == feedback_id))
            ).scalar_one()
        assert (row.agent_id, row.session_id, row.run_id) == (
            agent.id,
            session.id,
            run.id,
        )
        assert row.vote == 1

    async def test_a_conversation_can_be_rated_without_a_run(self, session_maker):
        service = AgentService(session_maker)
        agent, session, _ = await _rated_run(service, f"fb-{uuid4()}")

        await service.add_feedback(
            FeedbackIn(session_id=session.id, rating=4, comment="**Good** overall")
        )

        page = await service.list_feedback([agent.id])
        assert page.total_count == 1
        record = page.items[0]
        assert record.run_id is None
        assert (record.rating, record.comment) == (4, "**Good** overall")
        assert record.agent_name == agent.name

    async def test_unknown_or_foreign_targets_are_refused(self, session_maker):
        service = AgentService(session_maker)
        _, session, run = await _rated_run(service, f"fb-{uuid4()}")
        _, other_session, _ = await _rated_run(service, f"fb-{uuid4()}")

        with pytest.raises(FeedbackTargetNotFound, match="no such run"):
            await service.add_feedback(FeedbackIn(run_id=uuid4(), vote="up"))
        with pytest.raises(FeedbackTargetNotFound, match="no such session"):
            await service.add_feedback(FeedbackIn(session_id=uuid4(), vote="up"))
        # A run must belong to the session sent beside it.
        with pytest.raises(FeedbackTargetNotFound):
            await service.add_feedback(
                FeedbackIn(run_id=run.id, session_id=other_session.id, vote="up")
            )
        # An agent server refuses another agent's runs.
        with pytest.raises(FeedbackTargetNotFound):
            await service.add_feedback(
                FeedbackIn(run_id=run.id, vote="up"), agent_name="someone-else"
            )

    async def test_a_repeated_key_updates_one_row(self, session_maker):
        service = AgentService(session_maker)
        agent, session, run = await _rated_run(service, f"fb-{uuid4()}")

        first = await service.add_feedback(
            FeedbackIn(run_id=run.id, client_key="answer-1", vote="up", tags=["fast"])
        )
        second = await service.add_feedback(
            FeedbackIn(run_id=run.id, client_key="answer-1", vote="down")
        )
        third = await service.add_feedback(
            FeedbackIn(run_id=run.id, client_key="answer-1", comment="Wrong price")
        )

        assert first == second == third
        page = await service.list_feedback([agent.id])
        assert page.total_count == 1
        record = page.items[0]
        # The vote was replaced, the comment added, the tags kept.
        assert (record.vote, record.comment, record.tags) == (
            "down",
            "Wrong price",
            ["fast"],
        )

    async def test_reports_without_a_key_are_never_merged(self, session_maker):
        service = AgentService(session_maker)
        agent, _, run = await _rated_run(service, f"fb-{uuid4()}")

        await service.add_feedback(FeedbackIn(run_id=run.id, vote="up"))
        await service.add_feedback(FeedbackIn(run_id=run.id, vote="up"))

        assert (await service.list_feedback([agent.id])).total_count == 2

    async def test_attachments_need_permission(self, session_maker):
        service = AgentService(session_maker)
        _, _, run = await _rated_run(service, f"fb-{uuid4()}")
        report = FeedbackIn(run_id=run.id, attachments=[{"data_url": PNG_URL}])

        with pytest.raises(FeedbackError, match="not accepted"):
            await service.add_feedback(report)

    async def test_attachments_are_stored_and_counted_per_key(self, session_maker):
        service = AgentService(session_maker)
        agent, _, run = await _rated_run(service, f"fb-{uuid4()}")

        await service.add_feedback(
            FeedbackIn(
                run_id=run.id,
                client_key="shot",
                comment="See the screenshot",
                attachments=[{"data_url": PNG_URL, "name": "screen.png"}],
            ),
            settings=WITH_ATTACHMENTS,
        )
        await service.add_feedback(
            FeedbackIn(
                run_id=run.id, client_key="shot", attachments=[{"data_url": PNG_URL}]
            ),
            settings=WITH_ATTACHMENTS,
        )
        with pytest.raises(FeedbackError, match="at most 2 attachments"):
            await service.add_feedback(
                FeedbackIn(
                    run_id=run.id,
                    client_key="shot",
                    attachments=[{"data_url": PNG_URL}],
                ),
                settings=WITH_ATTACHMENTS,
            )

        record = (await service.list_feedback([agent.id])).items[0]
        assert [(a.media_type, a.name, a.size_bytes) for a in record.attachments] == [
            ("image/png", "screen.png", len(PNG)),
            ("image/png", None, len(PNG)),
        ]
        async with session_maker() as db:
            stored = await get_feedback_attachment(db, record.attachments[0].id)
            assert stored.data == PNG
            assert await get_feedback_attachment(db, uuid4()) is None

    async def test_list_filters(self, session_maker):
        service = AgentService(session_maker)
        agent, session, run = await _rated_run(service, f"fb-{uuid4()}")
        _, eval_session, eval_run = await service.initialize_workflow_run(
            agent_name=agent.name, external_id="eval:demo:greets"
        )
        await service.add_feedback(
            FeedbackIn(run_id=run.id, vote="up", rating=5, tags=["Fast"])
        )
        await service.add_feedback(
            FeedbackIn(
                run_id=run.id,
                vote="down",
                comment="Quoted 100% off",
                attachments=[{"data_url": PNG_URL}],
            ),
            settings=WITH_ATTACHMENTS,
        )
        await service.add_feedback(FeedbackIn(run_id=eval_run.id, vote="down"))

        async def count(**filters):
            return (await service.list_feedback([agent.id], **filters)).total_count

        assert await count() == 3
        assert await count(votes=["up"]) == 1
        assert await count(votes=["up", "down"]) == 3
        assert await count(rating=5) == 1
        assert await count(has_comment=True) == 1
        assert await count(has_comment=False) == 2
        assert await count(has_attachments=True) == 1
        assert await count(has_attachments=False) == 2
        assert await count(tag="fast") == 1
        assert await count(tag="fas") == 0
        assert await count(search="100%") == 1
        assert await count(search="1_0") == 0
        assert await count(exclude_external_id_prefix="eval:") == 2
        assert await count(session_id=eval_session.id) == 1
        assert await count(run_id=run.id) == 2
        future = datetime.now(timezone.utc) + timedelta(days=1)
        assert await count(start=future) == 0
        assert await count(end=future) == 3
        assert (await service.list_feedback([])).total_count == 0
        page = await service.list_feedback([agent.id], limit=1, offset=1)
        assert (len(page.items), page.total_count) == (1, 3)
        newest = (await service.list_feedback([agent.id], limit=1)).items[0]
        assert newest.external_id == "eval:demo:greets"

    async def test_summary(self, session_maker):
        service = AgentService(session_maker)
        agent, positive, positive_run = await _rated_run(service, f"fb-{uuid4()}")
        _, negative, negative_run = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        _, mixed, mixed_run = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        await service.initialize_workflow_run(agent_name=agent.name)  # unrated
        _, _, eval_run = await service.initialize_workflow_run(
            agent_name=agent.name, external_id="eval:x"
        )
        for run_id, vote, rating in [
            (positive_run.id, "up", 5),
            (positive_run.id, "up", 4),
            (negative_run.id, "down", 1),
            (mixed_run.id, "up", None),
            (mixed_run.id, "down", None),
            (eval_run.id, "down", None),
        ]:
            await service.add_feedback(
                FeedbackIn(run_id=run_id, vote=vote, rating=rating)
            )
        await service.add_feedback(
            FeedbackIn(session_id=negative.id, comment="Never answered")
        )

        summary = await service.summarise_feedback(
            [agent.id], exclude_external_id_prefix="eval:"
        )

        assert (summary.votes_up, summary.votes_down) == (3, 2)
        assert summary.ratings == 3
        assert summary.rating_average == pytest.approx(10 / 3)
        assert summary.rating_counts == [1, 0, 0, 1, 1]
        assert summary.comments == 1
        assert summary.attachments == 0
        assert summary.sessions.model_dump() == {
            "total": 4,
            "rated": 3,
            "positive": 1,
            "negative": 1,
            "mixed": 1,
        }
        assert len(summary.by_day) == 1
        assert (summary.by_day[0].up, summary.by_day[0].down) == (3, 2)
        assert summary.by_day[0].date == datetime.now(timezone.utc).date().isoformat()

        everything = await service.summarise_feedback([agent.id])
        assert everything.votes_down == 3
        assert everything.sessions.total == 5

        nothing = await service.summarise_feedback(
            [agent.id], start=datetime.now(timezone.utc) + timedelta(days=1)
        )
        assert nothing.rating_average is None
        assert nothing.by_day == []
        assert nothing.sessions.total == 0
        early = await service.summarise_feedback(
            [agent.id], end=datetime(2000, 1, 1, tzinfo=timezone.utc)
        )
        assert early.votes_up == 0

    async def test_sessions_carry_feedback_counts_and_filters(self, session_maker):
        service = AgentService(session_maker)
        agent, up_session, up_run = await _rated_run(service, f"fb-{uuid4()}")
        _, down_session, down_run = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        _, quiet_session, _ = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        _, both_session, both_run = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        await service.add_feedback(FeedbackIn(run_id=up_run.id, vote="up"))
        await service.add_feedback(
            FeedbackIn(
                run_id=down_run.id,
                vote="down",
                comment="No",
                attachments=[{"data_url": PNG_URL}],
            ),
            settings=WITH_ATTACHMENTS,
        )
        await service.add_feedback(FeedbackIn(run_id=both_run.id, vote="up"))
        await service.add_feedback(FeedbackIn(run_id=both_run.id, vote="down"))

        async def ids(**filters):
            listed = await service.list_sessions([agent.id], **filters)
            return {summary.session_id for summary in listed["sessions"]}

        listed = await service.list_sessions([agent.id])
        counts = {
            s.session_id: (s.votes_up, s.votes_down, s.feedback_count)
            for s in listed["sessions"]
        }
        assert counts == {
            up_session.id: (1, 0, 1),
            down_session.id: (0, 1, 1),
            quiet_session.id: (0, 0, 0),
            both_session.id: (1, 1, 2),
        }
        assert await ids(feedback=["up"]) == {up_session.id, both_session.id}
        assert await ids(feedback=["down"]) == {down_session.id, both_session.id}
        assert await ids(feedback=["none"]) == {quiet_session.id}
        assert await ids(feedback=["any"]) == {
            up_session.id,
            down_session.id,
            both_session.id,
        }
        assert await ids(feedback=["comment"]) == {down_session.id}
        assert await ids(feedback=["attachment"]) == {down_session.id}
        assert await ids(feedback=["up", "none"]) == {
            up_session.id,
            both_session.id,
            quiet_session.id,
        }
        assert await ids(feedback=[]) == set()
        assert await ids(session_ids=[quiet_session.id, uuid4()]) == {quiet_session.id}
        assert await ids(session_ids=[]) == set()
        assert await ids(exclude_session_ids=[quiet_session.id]) == {
            up_session.id,
            down_session.id,
            both_session.id,
        }
        with pytest.raises(ValueError, match="unknown feedback filter sideways"):
            await ids(feedback=["sideways"])

    async def test_feedback_goes_with_its_conversation(self, session_maker):
        service = AgentService(session_maker)
        agent, session, run = await _rated_run(service, f"fb-{uuid4()}")
        _, other, other_run = await service.initialize_workflow_run(
            agent_name=agent.name
        )
        feedback_id = await service.add_feedback(
            FeedbackIn(run_id=run.id, vote="up", attachments=[{"data_url": PNG_URL}]),
            settings=WITH_ATTACHMENTS,
        )
        await service.add_feedback(FeedbackIn(run_id=other_run.id, vote="down"))

        await service.delete_history_for_session(session.id)
        assert (
            await _count(session_maker, Feedback, Feedback.session_id == session.id)
            == 0
        )
        assert (
            await _count(
                session_maker,
                FeedbackAttachment,
                FeedbackAttachment.feedback_id == feedback_id,
            )
            == 0
        )
        assert (
            await _count(session_maker, Feedback, Feedback.session_id == other.id) == 1
        )

        far_future = datetime.now(timezone.utc) + timedelta(days=1)
        async for _ in service.purge_sessions(far_future, [agent.id]):
            pass
        assert await _count(session_maker, Feedback, Feedback.agent_id == agent.id) == 0

    async def test_attachments_go_with_their_feedback(self, session_maker):
        service = AgentService(session_maker)
        agent, _, run = await _rated_run(service, f"fb-{uuid4()}")
        feedback_id = await service.add_feedback(
            FeedbackIn(run_id=run.id, vote="up", attachments=[{"data_url": PNG_URL}]),
            settings=WITH_ATTACHMENTS,
        )

        await service.delete_history_for_agent(agent.id)

        assert await _count(session_maker, Feedback, Feedback.agent_id == agent.id) == 0
        assert (
            await _count(
                session_maker,
                FeedbackAttachment,
                FeedbackAttachment.feedback_id == feedback_id,
            )
            == 0
        )


@pytest.mark.parametrize(
    "total, limit, kept",
    [
        (0, 50, 0),
        (50, 50, 50),
        (51, 50, 41),
        (60, 50, 50),
        (61, 50, 41),
        (7, 2, 2),
        (7, 0, 0),
    ],
)
def test_history_window_size_drops_the_oldest_messages_a_step_at_a_time(
    total, limit, kept
):
    assert history_window_size(total, limit) == kept


async def test_the_database_answer_cache_meets_the_contract(session_maker):
    from kavalai.answer_cache import DatabaseAnswerCache
    from kavalai.testing import check_answer_cache

    await check_answer_cache(DatabaseAnswerCache(AgentService(session_maker)))


async def test_cached_answers_are_listed_newest_first_and_purged_by_expiry(
    session_maker,
):
    from datetime import timedelta

    from kavalai.answer_cache import CachedAnswer

    service = AgentService(session_maker)
    now = datetime.now(timezone.utc)

    def entry(age_seconds, lifetime):
        created = now - timedelta(seconds=age_seconds)
        return CachedAnswer(
            output_data={"agent_response": "yes"},
            input_data={"user_message": "is it?"},
            agent_name="cache-listing",
            scope=None,
            fingerprint="f" * 64,
            source_run_id=uuid4(),
            created_at=created,
            expires_at=created + timedelta(seconds=lifetime),
        )

    await service.set_cached_answer("old" + "0" * 61, entry(3600, 60))
    await service.set_cached_answer("new" + "0" * 61, entry(10, 600))

    listed = await service.list_cached_answers("cache-listing")
    assert [key[:3] for key, _ in listed] == ["new", "old"]
    assert listed[0][1].expires_at.tzinfo is not None
    assert len(await service.list_cached_answers("cache-listing", limit=1)) == 1

    assert await service.purge_cached_answers() == 1
    assert await service.get_cached_answer("old" + "0" * 61) is None
    assert await service.delete_cached_answers("cache-listing", None) == 1


async def test_a_run_served_from_the_cache_is_marked(session_maker):
    service = AgentService(session_maker)
    agent, session, run = await service.initialize_workflow_run(
        agent_name="cache-marking", input_data={"user_message": "hi"}
    )
    source = uuid4()

    updated = await service.update_run(
        run.id, output_data={"a": 1}, cached=True, cache_source_run_id=source
    )

    assert updated.cached is True
    assert updated.cache_source_run_id == source


def answer_entry(number):
    from kavalai.answer_cache import CachedAnswer

    now = datetime.now(timezone.utc)
    return CachedAnswer(
        output_data={"writer": number},
        input_data={"user_message": "same question"},
        agent_name="cache-race",
        scope=None,
        fingerprint="f" * 64,
        source_run_id=uuid4(),
        created_at=now,
        expires_at=now + timedelta(minutes=5),
    )


@pytest.mark.parametrize("writers", [2, 8])
async def test_concurrent_writers_of_one_key_leave_one_entry(
    agents_db_config, migrated_agents_db, writers
):
    """Runs that store the same answer at once each succeed, and one of the
    answers stays. The pool is as wide as the writers, so their transactions
    overlap rather than queue for one connection."""
    wide = DatabaseManager().get_sessionmaker(
        uri=agents_db_config["uri"],
        schema=agents_db_config["schema"],
        pool_size=writers,
        max_overflow=0,
    )
    service = AgentService(wide)
    try:
        for _ in range(5):
            key = uuid4().hex * 2
            await asyncio.gather(
                *(service.set_cached_answer(key, answer_entry(n)) for n in range(writers))
            )
            stored = await service.get_cached_answer(key)
            assert stored.output_data["writer"] in range(writers)
            assert len(await service.list_cached_answers("cache-race", limit=1000)) == 1
            await service.delete_cached_answer(key)
    finally:
        await wide.kw["bind"].dispose()
