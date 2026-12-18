import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from kavalai.agent_service import AgentService
from kavalai.backoffice import analysis, db, providers
from kavalai.backoffice.analysis import (
    AnalysisSettingsIn,
    AnalysisSettingsOut,
    AnalysisWorker,
)
from kavalai.backoffice.secrets import SecretBox, generate_key, parse_key
from kavalai.db import db_manager
from kavalai.feedback import FeedbackIn
from kavalai.testing import ScriptedLlmClient

LATER = datetime.now(timezone.utc) + timedelta(hours=2)


def verdict(sentiment="negative", outcome="unresolved", turn=1, kind="wrong_answer"):
    return json.dumps(
        {
            "sentiment": sentiment,
            "score": -1.7 if sentiment == "negative" else 0.8,
            "outcome": outcome,
            "issues": [{"kind": kind, "turn": turn, "note": "The price is wrong."}]
            if turn
            else [],
            "summary": "The user asked for a price.",
        }
    )


class Judge:
    """A client factory answering from a list, recording what it was given."""

    def __init__(self, *replies):
        self.scripted = ScriptedLlmClient(list(replies))
        self.built = []

    def __call__(self, model, parameters, stats_receiver, options):
        self.built.append((model, parameters, options))
        return self.scripted(model, parameters, stats_receiver)


@pytest.fixture
async def agents(tmp_path):
    """An agent database with two conversations: one rated, one an evaluation."""
    path = str(tmp_path / "agents.db")
    await db_manager.init_sqlite(db_path=path)
    maker = db_manager.get_sqlite_sessionmaker(db_path=path)
    service = AgentService(maker)
    agent, rated, run = await service.initialize_workflow_run(agent_name="support")
    await service.add_chat_message(agent.id, rated.id, "user", "Price of rye?", run.id)
    await service.add_chat_message(agent.id, rated.id, "assistant", "3 €", run.id)
    _, _, second = await service.initialize_workflow_run(
        agent_name="support", session_id=rated.id
    )
    await service.add_chat_message(agent.id, rated.id, "user", "Wrong!", second.id)
    await service.add_chat_message(agent.id, rated.id, "assistant", "Sorry.", second.id)
    await service.add_feedback(
        FeedbackIn(run_id=run.id, vote="down", rating=1, comment="It is 4 €")
    )
    await service.add_feedback(FeedbackIn(session_id=rated.id, tags=["price"]))
    _, evaluated, eval_run = await service.initialize_workflow_run(
        agent_name="support", external_id="eval:x:case"
    )
    await service.add_chat_message(agent.id, evaluated.id, "user", "Hi", eval_run.id)
    _, silent, _ = await service.initialize_workflow_run(agent_name="support")
    return {
        "maker": maker,
        "path": path,
        "agent": agent,
        "rated": rated,
        "runs": (run, second),
        "evaluated": evaluated,
        "silent": silent,
        "service": service,
    }


async def _project(backoffice_db, path):
    project = db.Project(id=uuid.uuid4(), name="P", db_type="sqlite", db_name=path)
    backoffice_db.add(project)
    await backoffice_db.commit()
    return project


def settings(**overrides):
    values = dict(enabled=True, model="openai/gpt-5-mini", reasoning_effort="low")
    values.update(overrides)
    return AnalysisSettingsOut(**values)


def test_settings_are_validated():
    assert AnalysisSettingsIn().enabled is False
    cleaned = AnalysisSettingsIn(
        model=" anthropic/claude-x ", instructions="  ", reasoning_effort=""
    )
    assert (cleaned.model, cleaned.instructions, cleaned.reasoning_effort) == (
        "anthropic/claude-x",
        None,
        None,
    )
    for bad, message in [
        ({"enabled": True}, "choose a model"),
        ({"model": "gpt-5"}, "provider/model"),
        ({"model": "nobody/x"}, "unknown provider 'nobody'"),
        ({"reasoning_effort": "extreme"}, "reasoning_effort"),
        ({"idle_minutes": 0}, "idle_minutes"),
    ]:
        with pytest.raises(ValidationError, match=message):
            AnalysisSettingsIn(**bad)


async def test_settings_round_trip_with_their_author(backoffice_db):
    user = db.User(id=uuid.uuid4(), email="o@test", name="o")
    project = db.Project(id=uuid.uuid4(), name="P")
    backoffice_db.add_all([user, project])
    await backoffice_db.commit()

    assert (await analysis.load_settings(backoffice_db, project.id)).enabled is False
    await analysis.save_settings(
        backoffice_db,
        project.id,
        AnalysisSettingsIn(
            enabled=True, model="openai/gpt-5-mini", daily_session_limit=9
        ),
        user.id,
    )
    loaded = await analysis.load_settings(backoffice_db, project.id)
    assert (loaded.enabled, loaded.daily_session_limit, loaded.updated_by) == (
        True,
        9,
        "o@test",
    )
    await analysis.save_settings(backoffice_db, project.id, AnalysisSettingsIn())
    loaded = await analysis.load_settings(backoffice_db, project.id)
    assert (loaded.enabled, loaded.updated_by) == (False, None)


async def test_the_transcript_numbers_turns_and_places_feedback(agents):
    async with agents["maker"]() as project_db:
        transcript = await analysis.build_transcript(project_db, agents["rated"].id)

    run, second = agents["runs"]
    assert transcript.turn_runs == {1: run.id, 2: second.id}
    assert transcript.text.splitlines() == [
        "[Turn 1] User: Price of rye?",
        "[Turn 1] Assistant: 3 €",
        "[Turn 1] Feedback: thumbs down; 1 of 5 stars; comment: It is 4 €",
        "[Turn 2] User: Wrong!",
        "[Turn 2] Assistant: Sorry.",
        "Feedback on the conversation: tags price",
    ]


def test_feedback_lines_name_every_part():
    from kavalai.feedback import FeedbackAttachmentInfo, FeedbackRecord

    now = datetime.now(timezone.utc)
    record = FeedbackRecord(
        id=uuid.uuid4(),
        agent_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        correction="Four euros",
        attachments=[
            FeedbackAttachmentInfo(
                id=uuid.uuid4(), media_type="image/png", name=None, size_bytes=1
            )
        ],
        created_at=now,
        updated_at=now,
    )
    assert analysis._feedback_line(record) == (
        "expected answer: Four euros; 1 screenshot(s)"
    )
    empty = record.model_copy(update={"correction": None, "attachments": []})
    assert analysis._feedback_line(empty) == "no content"


async def test_messages_without_runs_start_a_turn_at_each_user_message(agents):
    service, agent = agents["service"], agents["agent"]
    session = agents["silent"]
    for role, text in [("assistant", "Welcome"), ("user", "a"), ("assistant", "b")]:
        await service.add_chat_message(agent.id, session.id, role, text)
    async with agents["maker"]() as project_db:
        transcript = await analysis.build_transcript(project_db, session.id)
    assert transcript.turn_runs == {1: None, 2: None}
    assert transcript.text.splitlines()[1] == "[Turn 2] User: a"


def test_a_long_transcript_keeps_the_first_line_and_the_end(monkeypatch):
    monkeypatch.setattr(analysis, "MAX_TRANSCRIPT_CHARS", 200)
    lines = ["first"] + [f"line {i:03d} " + "x" * 20 for i in range(50)]
    text = analysis._fit(lines)
    assert len(text) <= 200
    assert text.startswith("first\n[… ")
    assert text.endswith(lines[-1])
    assert analysis._clip("abcdef", 3) == "abc …[cut]"


async def test_a_session_is_judged_and_stored(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    box = SecretBox(parse_key(generate_key()))
    await providers.store_provider(
        backoffice_db, project.id, "openai", box=box, api_key="sk-p", is_admin=False
    )
    judge = Judge(verdict(turn=1), verdict("positive", "resolved", turn=None))

    async with agents["maker"]() as project_db:
        first = await analysis.analyse_session(
            backoffice_db,
            project_db,
            project.id,
            agents["rated"].id,
            settings(instructions="Prices matter most."),
            box=box,
            client_factory=judge,
        )
        again = await analysis.analyse_session(
            backoffice_db,
            project_db,
            project.id,
            agents["rated"].id,
            settings(),
            box=box,
            client_factory=judge,
        )

    model, parameters, options = judge.built[0]
    assert (model, parameters.reasoning_effort, options) == (
        "openai/gpt-5-mini",
        "low",
        {"api_key": "sk-p"},
    )
    system, user = judge.scripted.calls[0].messages
    assert "Prices matter most." in system.content
    assert "[Turn 1] Feedback: thumbs down" in user.content
    assert (first.sentiment, first.outcome, first.score) == (
        "negative",
        "unresolved",
        -1.0,
    )
    assert first.issues[0].run_id == agents["runs"][0].id
    assert first.prompt_version == analysis.PROMPT_VERSION
    assert first.agent_id == agents["agent"].id
    assert (again.sentiment, again.issues) == ("positive", [])
    stored = await analysis.assessments_for(
        backoffice_db, project.id, [agents["rated"].id]
    )
    assert stored[agents["rated"].id].sentiment == "positive"
    assert await analysis.assessments_for(backoffice_db, project.id, []) == {}


async def test_no_connection_is_held_through_the_model_call(backoffice_db, agents):
    """A project's engine has a pool of one: a connection held while the
    judge answers would make every page of the project wait for it."""
    project = await _project(backoffice_db, agents["path"])
    project_id = project.id
    held = []

    async with agents["maker"]() as project_db:

        def reply(messages, response_model):
            held.append((project_db.in_transaction(), backoffice_db.in_transaction()))
            return verdict(turn=1)

        scripted = ScriptedLlmClient(reply)
        await analysis.analyse_session(
            backoffice_db,
            project_db,
            project_id,
            agents["rated"].id,
            settings(),
            box=None,
            client_factory=lambda model, parameters, stats, options: scripted(
                model, parameters, stats
            ),
        )

    assert held == [(False, False)]


async def test_an_issue_in_an_unknown_turn_has_no_run(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    async with agents["maker"]() as project_db:
        result = await analysis.analyse_session(
            backoffice_db,
            project_db,
            project.id,
            agents["rated"].id,
            settings(),
            box=None,
            client_factory=Judge(verdict(turn=9)),
        )
    assert result.issues[0].run_id is None


async def test_what_cannot_be_analysed_is_refused(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    judge = Judge()
    async with agents["maker"]() as project_db:
        with pytest.raises(ValueError, match="no model"):
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                agents["rated"].id,
                settings(enabled=False, model=None),
                box=None,
                client_factory=judge,
            )
        with pytest.raises(LookupError, match="not found"):
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                uuid.uuid4(),
                settings(),
                box=None,
                client_factory=judge,
            )
        with pytest.raises(LookupError, match="no messages"):
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                agents["silent"].id,
                settings(),
                box=None,
                client_factory=judge,
            )


async def test_a_pass_analyses_idle_sessions_once_and_skips_evaluations(
    backoffice_db, agents
):
    project = await _project(backoffice_db, agents["path"])
    judge = Judge(verdict(), verdict())

    async with agents["maker"]() as project_db:
        recent = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(),
            box=None,
            client_factory=judge,
        )
        first = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(),
            box=None,
            client_factory=judge,
            now=LATER,
        )
        repeat = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(),
            box=None,
            client_factory=judge,
            now=LATER,
        )
        with_evals = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(exclude_external_id_prefix=None),
            box=None,
            client_factory=judge,
            now=LATER,
        )

    assert (recent, first, repeat, with_evals) == (0, 1, 0, 1)


async def test_a_session_active_since_is_analysed_again(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    judge = Judge(verdict(), verdict())
    async with agents["maker"]() as project_db:
        await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(),
            box=None,
            client_factory=judge,
            now=LATER,
        )
    service, agent = agents["service"], agents["agent"]
    await service.initialize_workflow_run(
        agent_name="support", session_id=agents["rated"].id
    )
    async with agents["maker"]() as project_db:
        count = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(),
            box=None,
            client_factory=judge,
            now=LATER,
        )
    assert count == 1


async def test_the_budget_and_daily_limit_bound_a_pass(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    judge = Judge(verdict(), verdict())
    # A day ahead of the clock, so an assessment stamped with the clock rather
    # than the pass's time would fall on another day and escape the limit.
    tomorrow = LATER + timedelta(days=1)
    async with agents["maker"]() as project_db:
        one = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(exclude_external_id_prefix=None, max_sessions_per_pass=1),
            box=None,
            client_factory=judge,
            now=tomorrow,
        )
        capped = await analysis.run_pass(
            backoffice_db,
            project_db,
            project.id,
            settings(exclude_external_id_prefix=None, daily_session_limit=1),
            box=None,
            client_factory=judge,
            now=tomorrow,
        )
    assert (one, capped) == (1, 0)


async def test_assessments_of_deleted_sessions_are_removed(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    gone = uuid.uuid4()
    backoffice_db.add(
        db.SessionAssessment(
            project_id=project.id,
            session_id=gone,
            sentiment="neutral",
            outcome="unclear",
            model="m",
            prompt_version=1,
            analysed_until=LATER,
        )
    )
    await backoffice_db.commit()
    async with agents["maker"]() as project_db:
        assert await analysis.remove_orphans(backoffice_db, project_db, project.id) == 1
        assert await analysis.remove_orphans(backoffice_db, project_db, project.id) == 0


async def test_the_overview_reports_usage_and_the_last_pass(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    empty = await analysis.overview(backoffice_db, project.id, worker_enabled=True)
    assert (empty.state.running, empty.usage.sessions, empty.worker_enabled) == (
        False,
        0,
        True,
    )
    async with agents["maker"]() as project_db:
        await analysis.analyse_session(
            backoffice_db,
            project_db,
            project.id,
            agents["rated"].id,
            settings(),
            box=None,
            client_factory=Judge(verdict()),
        )
    now = datetime.now(timezone.utc)
    assert await analysis.acquire_lease(backoffice_db, project.id, "w", now)
    busy = await analysis.overview(backoffice_db, project.id, worker_enabled=False)
    assert busy.state.running is True
    assert busy.usage.sessions == 1
    assert busy.usage.prompt_tokens > 0
    assert busy.choices.sentiments == list(analysis.SENTIMENTS)


async def test_filters_select_assessed_sessions(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    async with agents["maker"]() as project_db:
        for session, reply in [
            (agents["rated"], verdict()),
            (agents["evaluated"], verdict("positive", "resolved", kind="tone")),
        ]:
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                session.id,
                settings(),
                box=None,
                client_factory=Judge(reply),
            )

    async def ids(**filters):
        return set(
            await analysis.matching_session_ids(backoffice_db, project.id, **filters)
        )

    rated, evaluated = agents["rated"].id, agents["evaluated"].id
    assert await ids() == {rated, evaluated}
    assert await ids(sentiments=["negative"]) == {rated}
    assert await ids(outcomes=["resolved"]) == {evaluated}
    assert await ids(issues=["tone"]) == {evaluated}
    assert await ids(issues=["refused"]) == set()
    assert await ids(agent_id=uuid.uuid4()) == set()
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    assert await ids(start=tomorrow) == set()
    assert await ids(end=tomorrow) == {rated, evaluated}


async def test_too_many_matches_are_refused(backoffice_db, agents, monkeypatch):
    project = await _project(backoffice_db, agents["path"])
    async with agents["maker"]() as project_db:
        for session in (agents["rated"], agents["evaluated"]):
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                session.id,
                settings(),
                box=None,
                client_factory=Judge(verdict()),
            )
    monkeypatch.setattr(analysis, "MAX_FILTER_SESSIONS", 1)
    with pytest.raises(analysis.TooManySessions, match="narrow the dates"):
        await analysis.matching_session_ids(backoffice_db, project.id)


async def test_the_summary_compares_sentiment_with_votes(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    service = agents["service"]
    _, _, liked_run = await service.initialize_workflow_run(agent_name="support")
    await service.add_chat_message(
        agents["agent"].id, liked_run.session_id, "user", "Thanks", liked_run.id
    )
    await service.add_feedback(FeedbackIn(run_id=liked_run.id, vote="up"))
    await service.add_feedback(
        FeedbackIn(run_id=agents["runs"][1].id, vote="up", client_key="k")
    )
    _, _, eval_run = await service.initialize_workflow_run(
        agent_name="support", session_id=agents["evaluated"].id
    )
    await service.add_feedback(FeedbackIn(run_id=eval_run.id, vote="up"))
    async with agents["maker"]() as project_db:
        assert (
            await analysis.summarise(backoffice_db, project_db, project.id)
        ).assessed == 0
        for session_id, reply in [
            (agents["rated"].id, verdict()),
            (liked_run.session_id, verdict("negative", "resolved", kind="tone")),
            (agents["evaluated"].id, verdict("positive", "resolved", turn=None)),
        ]:
            await analysis.analyse_session(
                backoffice_db,
                project_db,
                project.id,
                session_id,
                settings(),
                box=None,
                client_factory=Judge(reply),
            )
        summary = await analysis.summarise(backoffice_db, project_db, project.id)

    assert summary.assessed == 3
    assert summary.sentiments == {"negative": 2, "positive": 1}
    assert summary.outcomes == {"unresolved": 1, "resolved": 2}
    assert summary.issues == {"wrong_answer": 1, "tone": 1}
    assert summary.average_score == pytest.approx((-1 - 1 + 0.8) / 3)
    # The rated session has an up and a down vote: mixed, so not compared.
    assert (summary.agreement.voted, summary.agreement.agreeing) == (2, 1)
    assert summary.agreement.up == {"negative": 1, "positive": 1}


def _worker(backoffice_db, agents, judge):
    class Shared:
        """The test's open session, entered and left without closing it."""

        async def __aenter__(self):
            return backoffice_db

        async def __aexit__(self, *exc):
            return False

    return AnalysisWorker(
        Shared, lambda project: agents["maker"], box=None, client_factory=judge
    )


async def test_the_worker_analyses_enabled_projects_and_records_the_pass(
    backoffice_db, agents
):
    project = await _project(backoffice_db, agents["path"])
    off = await _project(backoffice_db, agents["path"])
    await analysis.save_settings(backoffice_db, off.id, AnalysisSettingsIn())
    await analysis.save_settings(
        backoffice_db,
        project.id,
        AnalysisSettingsIn(enabled=True, model="openai/gpt-5-mini"),
    )
    worker = _worker(backoffice_db, agents, Judge(verdict()))

    await worker.run_once(now=LATER)

    state = await backoffice_db.get(db.AnalysisState, project.id)
    await backoffice_db.refresh(state)
    assert (state.last_pass_sessions, state.last_error, state.locked_until) == (
        1,
        None,
        None,
    )
    assert await backoffice_db.get(db.AnalysisState, off.id) is None


async def test_a_failing_pass_records_its_error_and_frees_the_lease(
    backoffice_db, agents
):
    project = await _project(backoffice_db, agents["path"])
    await analysis.save_settings(
        backoffice_db,
        project.id,
        AnalysisSettingsIn(enabled=True, model="openai/gpt-5-mini"),
    )
    worker = _worker(backoffice_db, agents, Judge(RuntimeError("bad key")))
    project_id = project.id

    assert await worker.run_project(project_id, now=LATER)

    state = (
        await backoffice_db.execute(
            select(db.AnalysisState)
            .where(db.AnalysisState.project_id == project_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    assert "bad key" in state.last_error
    assert state.locked_until is None


async def test_a_held_lease_keeps_other_workers_out(backoffice_db, agents):
    project = await _project(backoffice_db, agents["path"])
    now = datetime.now(timezone.utc)
    assert await analysis.acquire_lease(backoffice_db, project.id, "a", now)
    assert not await analysis.acquire_lease(backoffice_db, project.id, "b", now)
    worker = _worker(backoffice_db, agents, Judge())
    assert not await worker.run_project(project.id, now=now)
    assert await analysis.acquire_lease(
        backoffice_db, project.id, "b", now + analysis.LEASE + timedelta(seconds=1)
    )


async def test_run_forever_survives_a_failed_pass(monkeypatch):
    import asyncio

    worker = AnalysisWorker(None, None, box=None, interval=0)
    calls = []

    async def run_once():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database down")
        raise asyncio.CancelledError

    monkeypatch.setattr(worker, "run_once", run_once)
    with pytest.raises(asyncio.CancelledError):
        await worker.run_forever()
    assert len(calls) == 2


async def test_two_workers_creating_the_state_row_at_once(backoffice_db, monkeypatch):
    from unittest.mock import AsyncMock

    project = db.Project(id=uuid.uuid4(), name="P")
    backoffice_db.add(project)
    await backoffice_db.commit()
    project_id = project.id
    now = datetime.now(timezone.utc)
    assert await analysis.acquire_lease(backoffice_db, project_id, "a", now)

    # The other worker saw no row and inserts one too.
    monkeypatch.setattr(backoffice_db, "get", AsyncMock(return_value=None))
    assert not await analysis.acquire_lease(backoffice_db, project_id, "b", now)


def test_the_default_factory_builds_from_the_registry():
    from kavalai.llm_clients.base_client import LlmClientParameters
    from kavalai.testing import fake_providers

    with fake_providers(llm=ScriptedLlmClient([])):
        client = analysis.default_client_factory(
            "fake/judge", LlmClientParameters(), analysis._TokenCount(), {}
        )
    assert isinstance(client, ScriptedLlmClient)
