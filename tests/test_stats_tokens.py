import pytest
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession
from kavalai.db import Agent, ModelCallStat
from kavalai.stats import get_summary_stats, get_daily_stats
from kavalai.crud import insert


@pytest.mark.asyncio
async def test_stats_with_tokens_and_models(agents_db: AsyncSession):
    # 1. Setup Agent
    agent = await insert(agents_db, Agent, {"name": "TokenBot"})

    # 2. Create Model Call Stats for LLM
    await insert(
        agents_db,
        ModelCallStat,
        {
            "agent_id": agent.id,
            "call_type": "llm",
            "model": "gpt-4",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cached_prompt_tokens": 40,
            "cache_write_prompt_tokens": 25,
        },
    )

    await insert(
        agents_db,
        ModelCallStat,
        {
            "agent_id": agent.id,
            "call_type": "llm",
            "model": "claude-3",
            "prompt_tokens": 200,
            "completion_tokens": 100,
            "reasoning_tokens": 30,
        },
    )

    # 3. Create Model Call Stats for Embedding
    await insert(
        agents_db,
        ModelCallStat,
        {
            "agent_id": agent.id,
            "call_type": "embedding",
            "model": "text-embedding-3-small",
            "prompt_tokens": 500,
            "completion_tokens": 0,
            "total_tokens": 500,
        },
    )

    # Test summary stats
    summary = await get_summary_stats(agents_db, agent_id=agent.id)
    assert summary["total_prompt_tokens"] == 300
    assert summary["total_completion_tokens"] == 150
    assert summary["total_embedding_tokens"] == 500

    # Test daily stats
    daily = await get_daily_stats(agents_db, days=7, agent_id=agent.id)

    # Check LLM grouping
    assert "gpt-4" in daily["llm"]
    assert "claude-3" in daily["llm"]

    # Check Embedding grouping
    assert "text-embedding-3-small" in daily["embedding"]

    # Verify values in series
    today_str = datetime.now(timezone.utc).date().isoformat()

    gpt4_today = next(d for d in daily["llm"]["gpt-4"] if d["date"] == today_str)
    assert gpt4_today["prompt_tokens"] == 100
    assert gpt4_today["completion_tokens"] == 50
    assert gpt4_today["cached_prompt_tokens"] == 40
    assert gpt4_today["cache_write_prompt_tokens"] == 25
    assert daily["llm"]["gpt-4"][0]["cache_write_prompt_tokens"] == 0

    embedding_today = next(
        d
        for d in daily["embedding"]["text-embedding-3-small"]
        if d["date"] == today_str
    )
    assert embedding_today["prompt_tokens"] == 500


@pytest.mark.asyncio
async def test_daily_run_series_is_grouped_per_agent(agents_db: AsyncSession):
    from kavalai.db import Run, Session as DbSession

    agent = await insert(agents_db, Agent, {"name": "RunBot"})
    session = await insert(
        agents_db, DbSession, {"agent_id": agent.id, "external_id": "u1"}
    )
    for _ in range(2):
        await insert(agents_db, Run, {"session_id": session.id, "input_data": {}})

    daily = await get_daily_stats(agents_db, days=7, agent_id=agent.id)

    series = daily["runs"]["RunBot"]
    assert len(series) == 7
    # Every day is represented; the runs land on the most recent one.
    assert {entry["count"] for entry in series} == {0, 2}
    assert all("duration_seconds" in entry for entry in series)


async def test_daily_run_durations_sum_the_recorded_duration(agents_db: AsyncSession):
    """A run's recorded duration counts; a run without one (written before the
    column existed, or still in progress) falls back to its timestamps."""
    from datetime import datetime, timedelta, timezone

    from kavalai.db import Run, Session as DbSession

    agent = await insert(agents_db, Agent, {"name": "TimedBot"})
    session = await insert(
        agents_db, DbSession, {"agent_id": agent.id, "external_id": "u1"}
    )
    now = datetime.now(timezone.utc)
    await insert(
        agents_db,
        Run,
        {
            "session_id": session.id,
            "duration_seconds": 2.5,
            # Timestamps far apart, to show they are not what is summed.
            "created_at": now - timedelta(minutes=10),
            "updated_at": now,
        },
    )
    await insert(
        agents_db,
        Run,
        {
            "session_id": session.id,
            "created_at": now - timedelta(seconds=30),
            "updated_at": now,
        },
    )

    daily = await get_daily_stats(agents_db, days=7, agent_id=agent.id)

    today = [e for e in daily["runs"]["TimedBot"] if e["count"] == 2]
    assert len(today) == 1
    assert today[0]["duration_seconds"] == pytest.approx(2.5 + 30, abs=1)


@pytest.mark.asyncio
async def test_daily_stats_count_the_days_on_sqlite(tmp_path):
    """SQLite returns ``date(created_at)`` as a string; the series are keyed
    by ``date``, so without normalising every day read as zero there."""
    from kavalai.db import Run, Session, db_manager

    db_path = tmp_path / "agents.db"
    await db_manager.init_sqlite(db_path=str(db_path))
    async with db_manager.get_sessionmaker(uri=f"sqlite:///{db_path}")() as db:
        agent = await insert(db, Agent, {"name": "LiteBot"})
        session = await insert(db, Session, {"agent_id": agent.id})
        await insert(db, Run, {"session_id": session.id, "duration_seconds": 2.5})
        await insert(
            db,
            Run,
            {"session_id": session.id, "duration_seconds": 0.5, "cached": True},
        )
        await insert(
            db,
            ModelCallStat,
            {
                "agent_id": agent.id,
                "call_type": "llm",
                "model": "gpt-4",
                "prompt_tokens": 100,
                "completion_tokens": 50,
            },
        )

        daily = await get_daily_stats(db, days=7)

    today = datetime.now(timezone.utc).date().isoformat()
    assert daily["sessions"][-1] == {"date": today, "count": 1}
    assert daily["runs"]["LiteBot"][-1] == {
        "date": today,
        "count": 2,
        "cached": 1,
        "duration_seconds": 3.0,
    }
    assert daily["runs"]["LiteBot"][0]["cached"] == 0
    assert daily["llm"]["gpt-4"][-1]["date"] == today
    assert daily["llm"]["gpt-4"][-1]["prompt_tokens"] == 100
