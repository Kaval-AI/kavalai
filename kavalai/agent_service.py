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
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, TypedDict
from uuid import UUID, uuid4

from pydantic import BaseModel
from sqlalchemy import (
    Text,
    asc,
    case,
    cast,
    delete,
    desc,
    false,
    func,
    null,
    or_,
    select,
    update,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.exc import IntegrityError
from kavalai.db import (
    CachedAnswerRow,
    Agent,
    ChatMessage,
    Feedback,
    FeedbackAttachment,
    ModelCallStat,
    Run,
    Session,
    Task,
    json_array_length,
    json_typeof,
)
from kavalai.answer_cache import CachedAnswer
from kavalai.feedback import (
    FeedbackAttachmentInfo,
    FeedbackDay,
    FeedbackError,
    FeedbackIn,
    FeedbackPage,
    FeedbackRecord,
    FeedbackSessionCounts,
    FeedbackSettings,
    FeedbackSummary,
    FeedbackTargetNotFound,
    decode_image,
    vote_name,
    vote_value,
)
from kavalai.resolvers import resolve_path, find_key_recursive
from kavalai.utils import clean_text, to_plain


class SessionSummary(BaseModel):
    """One row of a session list.

    Aggregates a session's owning agent, its run/task/message and error
    counts, and a preview of its first and last messages. ``updated_at`` is
    the time of the session's last run.

    ``external_id`` is the caller-supplied key for the conversation. Evaluation
    runs record ``eval:{tag}:{case}``, so filtering on that prefix lands on
    exactly the conversation a failing case produced.

    ``votes_up`` and ``votes_down`` count the session's feedback rows voting
    each way, ``feedback_count`` all of its feedback rows.
    ``cached_runs_count`` is how many of its runs were served from the answer
    cache.
    """

    session_id: UUID
    agent_id: UUID
    agent_name: str
    external_id: str | None = None
    runs_count: int
    cached_runs_count: int = 0
    tasks_count: int
    messages_count: int
    first_message: str | None
    last_message: str | None
    errors_count: int
    votes_up: int = 0
    votes_down: int = 0
    feedback_count: int = 0
    created_at: datetime
    updated_at: datetime


class SessionsResponse(TypedDict):
    sessions: list[SessionSummary]
    total_count: int


class ModelCallTotals(BaseModel):
    """Model calls added up: how many, how many failed (a response code
    outside 2xx; a call without one is not counted as failed), their tokens,
    and the average call in seconds (``None`` without calls)."""

    calls: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cache_write_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    average_seconds: float | None = None


class ModelCallModelTotals(ModelCallTotals):
    """The totals of one model and call type."""

    model: str
    call_type: str


class ModelCallDay(BaseModel):
    """One day of model calls: the input and output tokens of the LLM calls,
    and the tokens of the embedding calls. ``date`` is ``YYYY-MM-DD``, the
    day in the database's time zone."""

    date: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    embedding_tokens: int


class ModelCallSummary(BaseModel):
    """What :meth:`AgentService.summarise_model_calls` answers: the totals,
    the totals per model (most tokens first) and the tokens per day (oldest
    first, only the days with calls)."""

    totals: ModelCallTotals
    by_model: list[ModelCallModelTotals]
    by_day: list[ModelCallDay]


def _like_pattern(text: str) -> str:
    """``%text%`` with the wildcards of ``text`` escaped by a backslash."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _model_call_filters(
    *,
    call_type: Optional[str] = None,
    agent_id: Optional[UUID] = None,
    session_id: Optional[UUID] = None,
    run_id: Optional[UUID] = None,
    search: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> list[Any]:
    """The conditions the model call list and its summary share.

    ``search`` is a case-insensitive substring of the model name or of the
    request or response payload, read as text; ``start`` and ``end`` bound the
    time the call was recorded, both inclusive.
    """
    filters: list[Any] = []
    if call_type:
        filters.append(ModelCallStat.call_type == call_type)
    if agent_id:
        filters.append(ModelCallStat.agent_id == agent_id)
    if session_id:
        filters.append(ModelCallStat.session_id == session_id)
    if run_id:
        filters.append(ModelCallStat.run_id == run_id)
    if search:
        pattern = _like_pattern(search)
        filters.append(
            or_(
                ModelCallStat.model.ilike(pattern, escape="\\"),
                cast(ModelCallStat.request_data, Text).ilike(pattern, escape="\\"),
                cast(ModelCallStat.response_data, Text).ilike(pattern, escape="\\"),
            )
        )
    if start:
        filters.append(ModelCallStat.created_at >= start)
    if end:
        filters.append(ModelCallStat.created_at <= end)
    return filters


_SUMMED_TOKEN_COUNTS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_prompt_tokens",
    "cache_write_prompt_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def _model_call_sums() -> list[Any]:
    """The aggregate columns of a :class:`ModelCallTotals`.

    The call count and the failures come first, then one sum per name in
    ``_SUMMED_TOKEN_COUNTS``, then the average duration; :func:`_totals` reads
    a row back in the same order.
    """
    failed = case(
        (
            ModelCallStat.response_code.is_not(None)
            & (
                (ModelCallStat.response_code < 200)
                | (ModelCallStat.response_code >= 300)
            ),
            1,
        ),
        else_=0,
    )
    return [
        func.count(ModelCallStat.id),
        func.coalesce(func.sum(failed), 0),
        *[
            func.coalesce(func.sum(getattr(ModelCallStat, name)), 0)
            for name in _SUMMED_TOKEN_COUNTS
        ],
        func.avg(ModelCallStat.duration_seconds),
    ]


def _totals(row: Any) -> Dict[str, Any]:
    calls, errors, *sums, average = row
    return {
        "calls": int(calls),
        "errors": int(errors),
        **{name: int(value) for name, value in zip(_SUMMED_TOKEN_COUNTS, sums)},
        "average_seconds": float(average) if average is not None else None,
    }


HISTORY_WINDOW_STEPS = 5


def history_window_size(total: int, limit: int) -> int:
    """How many of a session's ``total`` messages its history window holds.

    A session within ``limit`` is kept whole. A longer one is not cut to its
    newest ``limit`` messages, because that window would start one message
    later on every turn, and a provider's prompt cache reuses a conversation
    only while it still begins with the same messages. The oldest messages
    are dropped a step at a time instead — a step being ``limit`` divided by
    ``HISTORY_WINDOW_STEPS`` — so the window keeps its first message for a
    step's worth of turns and holds between four fifths of ``limit`` and all
    of it. A ``limit`` below ``HISTORY_WINDOW_STEPS`` has a step of one
    message, which is the plain newest-``limit`` window.
    """
    step = max(1, limit // HISTORY_WINDOW_STEPS)
    surplus = max(0, total - limit)
    dropped = -(-surplus // step) * step
    return total - dropped


def _orm_stat(stats: Any) -> ModelCallStat:
    """The ``model_call_stats`` row for a stats record of either kind.

    LLM clients report the Pydantic ``ModelCallStat``; a row built by hand is
    passed through.
    """
    if isinstance(stats, ModelCallStat):
        return stats
    # SQL NULL rather than JSON null for a payload that was not recorded, as a
    # purge writes it, so one ``IS NULL`` finds every call without a payload.
    return ModelCallStat(
        call_type=stats.call_type,
        model=stats.model or "",
        request_data=null() if stats.request_data is None else stats.request_data,
        response_data=null() if stats.response_data is None else stats.response_data,
        response_code=stats.response_code,
        prompt_tokens=stats.prompt_tokens,
        completion_tokens=stats.completion_tokens,
        total_tokens=stats.total_tokens,
        cached_prompt_tokens=stats.cached_prompt_tokens,
        cache_write_prompt_tokens=stats.cache_write_prompt_tokens,
        reasoning_tokens=stats.reasoning_tokens,
        batch_size=stats.batch_size,
        duration_seconds=stats.duration_seconds,
    )


async def summarise_sessions(
    db_session: AsyncSession,
    agent_ids: Optional[Sequence[UUID]] = None,
    *,
    search: Optional[str] = None,
    external_id_prefix: Optional[str] = None,
    exclude_external_id_prefix: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    feedback: Optional[Sequence[str]] = None,
    session_ids: Optional[Sequence[UUID]] = None,
    exclude_session_ids: Optional[Sequence[UUID]] = None,
    cached: Optional[bool] = None,
    limit: int = 50,
    offset: int = 0,
) -> SessionsResponse:
    """List sessions, most recently active first, with their counts.

    The query behind :meth:`AgentService.list_sessions` and the backoffice
    conversation list, on a session the caller already holds.

    Args:
        agent_ids: Sessions of these agents only. ``None`` lists every
            agent's; an empty list lists nothing.
        search: Case-insensitive substring of any message in the session.
        external_id_prefix: The session's caller-supplied key starts with
            this, case-insensitively. Pasting ``eval:pr-412:`` shows every
            conversation that experiment produced.
        exclude_external_id_prefix: Leave out sessions whose key starts with
            this — a host's preview conversations, for example.
        start: Sessions created at or after this time.
        end: Sessions created at or before this time.
        feedback: Sessions whose feedback matches any of these: ``up`` (a vote
            up), ``down`` (a vote down), ``any`` (any feedback), ``none`` (no
            feedback), ``comment`` (a comment) and ``attachment`` (an
            attachment). A conversation with votes both ways matches ``up``
            and ``down``.
        session_ids: Only these sessions — the ones another store selected,
            such as the backoffice's sentiment analysis.
        exclude_session_ids: Not these sessions.
        cached: ``True`` for sessions with a run served from the answer
            cache, ``False`` for sessions without one.

    ``None`` leaves a filter out; an empty ``feedback`` or ``session_ids``
    lists nothing.

    Raises:
        ValueError: ``feedback`` names an unknown condition.
    """
    filters = []
    if feedback is not None:
        filters.append(_feedback_condition(feedback))
    if session_ids is not None:
        filters.append(Session.id.in_(list(session_ids)))
    if exclude_session_ids:
        filters.append(Session.id.not_in(list(exclude_session_ids)))
    if cached is not None:
        served_from_cache = select(Run.session_id).where(Run.cached.is_(True))
        filters.append(
            Session.id.in_(served_from_cache)
            if cached
            else Session.id.not_in(served_from_cache)
        )
    if agent_ids is not None:
        filters.append(Session.agent_id.in_(list(agent_ids)))
    if start:
        filters.append(Session.created_at >= start)
    if end:
        filters.append(Session.created_at <= end)
    if external_id_prefix:
        filters.append(Session.external_id.ilike(f"{external_id_prefix}%"))
    if exclude_external_id_prefix:
        filters.append(
            or_(
                Session.external_id.is_(None),
                ~Session.external_id.startswith(
                    exclude_external_id_prefix, autoescape=True
                ),
            )
        )
    if search:
        matching_sessions = select(ChatMessage.session_id).where(
            ChatMessage.content.ilike(f"%{search}%")
        )
        filters.append(Session.id.in_(matching_sessions))

    count_stmt = select(func.count()).select_from(
        select(Session.id).where(*filters).subquery()
    )
    total_count = (await db_session.execute(count_stmt)).scalar() or 0

    runs_count_sub = (
        select(
            Run.session_id,
            func.count(Run.id).label("count"),
            func.sum(case((Run.cached.is_(True), 1), else_=0)).label("cached"),
        )
        .group_by(Run.session_id)
        .subquery()
    )
    tasks_count_sub = (
        select(Task.session_id, func.count(Task.id).label("count"))
        .group_by(Task.session_id)
        .subquery()
    )
    messages_count_sub = (
        select(ChatMessage.session_id, func.count(ChatMessage.id).label("count"))
        .group_by(ChatMessage.session_id)
        .subquery()
    )
    errors_count_sub = (
        select(Task.session_id, func.count(Task.id).label("count"))
        .where(Task.errors.is_not(None))
        .where(
            case(
                (
                    json_typeof(Task.errors) == "array",
                    json_array_length(Task.errors) > 0,
                ),
                else_=json_typeof(Task.errors) != "null",
            )
        )
        .group_by(Task.session_id)
        .subquery()
    )
    feedback_count_sub = (
        select(
            Feedback.session_id,
            func.count(Feedback.id).label("count"),
            func.coalesce(func.sum(case((Feedback.vote > 0, 1), else_=0)), 0).label(
                "up"
            ),
            func.coalesce(func.sum(case((Feedback.vote < 0, 1), else_=0)), 0).label(
                "down"
            ),
        )
        .group_by(Feedback.session_id)
        .subquery()
    )

    stmt = (
        select(
            Session.id.label("session_id"),
            Session.agent_id,
            Agent.name.label("agent_name"),
            Session.external_id,
            func.coalesce(runs_count_sub.c.count, 0).label("runs_count"),
            func.coalesce(runs_count_sub.c.cached, 0).label("cached_runs_count"),
            func.coalesce(tasks_count_sub.c.count, 0).label("tasks_count"),
            func.coalesce(messages_count_sub.c.count, 0).label("messages_count"),
            func.coalesce(errors_count_sub.c.count, 0).label("errors_count"),
            func.coalesce(feedback_count_sub.c.count, 0).label("feedback_count"),
            func.coalesce(feedback_count_sub.c.up, 0).label("votes_up"),
            func.coalesce(feedback_count_sub.c.down, 0).label("votes_down"),
            Session.created_at,
            Session.updated_at,
        )
        .join(Agent, Session.agent_id == Agent.id)
        .outerjoin(runs_count_sub, Session.id == runs_count_sub.c.session_id)
        .outerjoin(tasks_count_sub, Session.id == tasks_count_sub.c.session_id)
        .outerjoin(messages_count_sub, Session.id == messages_count_sub.c.session_id)
        .outerjoin(errors_count_sub, Session.id == errors_count_sub.c.session_id)
        .outerjoin(feedback_count_sub, Session.id == feedback_count_sub.c.session_id)
        .where(*filters)
        .order_by(desc(Session.updated_at), desc(Session.id))
        .limit(limit)
        .offset(offset)
    )
    rows = (await db_session.execute(stmt)).all()

    session_ids = [row.session_id for row in rows]
    first_messages = await _boundary_messages(db_session, session_ids, asc)
    last_messages = await _boundary_messages(db_session, session_ids, desc)

    summaries = [
        SessionSummary(
            session_id=row.session_id,
            agent_id=row.agent_id,
            agent_name=row.agent_name,
            external_id=row.external_id,
            runs_count=row.runs_count,
            cached_runs_count=int(row.cached_runs_count),
            tasks_count=row.tasks_count,
            messages_count=row.messages_count,
            errors_count=row.errors_count,
            feedback_count=int(row.feedback_count),
            votes_up=int(row.votes_up),
            votes_down=int(row.votes_down),
            first_message=first_messages.get(row.session_id),
            last_message=last_messages.get(row.session_id),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
        for row in rows
    ]
    return {"sessions": summaries, "total_count": total_count}


async def _boundary_messages(
    db_session: AsyncSession, session_ids: list[UUID], direction
) -> dict[UUID, str]:
    """The oldest (``asc``) or newest (``desc``) message content per session.

    One query for the whole page instead of one per session. A window
    function rather than ``DISTINCT ON``, which only Postgres has — SQLAlchemy
    would silently degrade it to a plain ``DISTINCT`` on SQLite.
    """
    if not session_ids:
        return {}
    ranked = (
        select(
            ChatMessage.session_id,
            ChatMessage.content,
            func.row_number()
            .over(
                partition_by=ChatMessage.session_id,
                order_by=direction(ChatMessage.created_at),
            )
            .label("rank"),
        )
        .where(ChatMessage.session_id.in_(session_ids))
        .subquery()
    )
    stmt = select(ranked.c.session_id, ranked.c.content).where(ranked.c.rank == 1)
    return dict((await db_session.execute(stmt)).all())


FEEDBACK_CONDITIONS = ("up", "down", "any", "none", "comment", "attachment")


def _feedback_condition(conditions: Sequence[str]) -> Any:
    """Sessions whose feedback matches any of ``conditions``."""
    unknown = sorted(set(conditions) - set(FEEDBACK_CONDITIONS))
    if unknown:
        raise ValueError(
            f"unknown feedback filter {', '.join(unknown)}; "
            f"expected any of {', '.join(FEEDBACK_CONDITIONS)}"
        )
    with_feedback = {
        "up": Feedback.vote > 0,
        "down": Feedback.vote < 0,
        "any": None,
        "comment": Feedback.comment.is_not(None),
        "attachment": Feedback.id.in_(select(FeedbackAttachment.feedback_id)),
    }
    clauses: list[Any] = []
    for condition in dict.fromkeys(conditions):
        if condition == "none":
            clauses.append(Session.id.not_in(select(Feedback.session_id)))
            continue
        matching = select(Feedback.session_id)
        where = with_feedback[condition]
        if where is not None:
            matching = matching.where(where)
        clauses.append(Session.id.in_(matching))
    return or_(*clauses) if clauses else false()


def _feedback_filters(
    agent_ids: Optional[Sequence[UUID]] = None,
    *,
    session_id: Optional[UUID] = None,
    run_id: Optional[UUID] = None,
    votes: Optional[Sequence[str]] = None,
    rating: Optional[int] = None,
    has_comment: Optional[bool] = None,
    has_attachments: Optional[bool] = None,
    tag: Optional[str] = None,
    search: Optional[str] = None,
    exclude_external_id_prefix: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> list[Any]:
    """The conditions the feedback list and its summary share.

    They apply to ``feedback`` joined with its ``sessions`` row; ``start`` and
    ``end`` bound the time the feedback was first recorded.
    """
    filters: list[Any] = []
    if agent_ids is not None:
        filters.append(Feedback.agent_id.in_(list(agent_ids)))
    if session_id:
        filters.append(Feedback.session_id == session_id)
    if run_id:
        filters.append(Feedback.run_id == run_id)
    if votes is not None:
        values = [vote_value(vote) for vote in votes]
        filters.append(Feedback.vote.in_(values))
    if rating is not None:
        filters.append(Feedback.rating == rating)
    if has_comment is not None:
        filters.append(
            Feedback.comment.is_not(None) if has_comment else Feedback.comment.is_(None)
        )
    if has_attachments is not None:
        with_attachments = Feedback.id.in_(select(FeedbackAttachment.feedback_id))
        filters.append(with_attachments if has_attachments else ~with_attachments)
    if tag:
        pattern = _like_pattern(f'"{tag}"')
        filters.append(cast(Feedback.tags, Text).ilike(pattern, escape="\\"))
    if search:
        pattern = _like_pattern(search)
        filters.append(
            or_(
                Feedback.comment.ilike(pattern, escape="\\"),
                Feedback.correction.ilike(pattern, escape="\\"),
            )
        )
    if exclude_external_id_prefix:
        filters.append(_not_prefixed(exclude_external_id_prefix))
    if start:
        filters.append(Feedback.created_at >= start)
    if end:
        filters.append(Feedback.created_at <= end)
    return filters


def _not_prefixed(prefix: str) -> Any:
    """Sessions without a key, or with one that does not start with ``prefix``."""
    return or_(
        Session.external_id.is_(None),
        ~Session.external_id.startswith(prefix, autoescape=True),
    )


async def list_feedback(
    db_session: AsyncSession,
    agent_ids: Optional[Sequence[UUID]] = None,
    *,
    session_id: Optional[UUID] = None,
    run_id: Optional[UUID] = None,
    votes: Optional[Sequence[str]] = None,
    rating: Optional[int] = None,
    has_comment: Optional[bool] = None,
    has_attachments: Optional[bool] = None,
    tag: Optional[str] = None,
    search: Optional[str] = None,
    exclude_external_id_prefix: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    limit: int = 50,
    offset: int = 0,
) -> FeedbackPage:
    """Recorded feedback, newest first, on a session the caller holds.

    Args:
        agent_ids: Feedback on these agents only; ``None`` means every agent
            and an empty list nothing.
        votes: ``up`` and/or ``down``; feedback with a vote in the list.
        rating: Feedback giving exactly this many stars.
        has_comment: With (``True``) or without (``False``) a comment.
        has_attachments: With or without attachments.
        tag: Feedback carrying this tag, case-insensitively.
        search: A case-insensitive substring of the comment or correction.
        exclude_external_id_prefix: Leave out the feedback on sessions whose
            key starts with this — ``eval:`` keeps evaluation runs out.
        start: Feedback first recorded at or after this time.
        end: Feedback first recorded at or before this time.

    The attachments are listed without their bytes; read one with
    :func:`get_feedback_attachment`.
    """
    filters = _feedback_filters(
        agent_ids,
        session_id=session_id,
        run_id=run_id,
        votes=votes,
        rating=rating,
        has_comment=has_comment,
        has_attachments=has_attachments,
        tag=tag,
        search=search,
        exclude_external_id_prefix=exclude_external_id_prefix,
        start=start,
        end=end,
    )
    joined = select(Feedback.id).join(Session, Feedback.session_id == Session.id)
    total = (
        await db_session.execute(
            select(func.count()).select_from(joined.where(*filters).subquery())
        )
    ).scalar() or 0
    stmt = (
        select(Feedback, Agent.name, Session.external_id)
        .join(Session, Feedback.session_id == Session.id)
        .join(Agent, Feedback.agent_id == Agent.id)
        .where(*filters)
        .order_by(desc(Feedback.created_at), desc(Feedback.id))
        .limit(limit)
        .offset(offset)
    )
    rows = (await db_session.execute(stmt)).all()
    attachments = await _attachment_infos(db_session, [row[0].id for row in rows])
    items = [
        _feedback_record(row[0], row[1], row[2], attachments.get(row[0].id, []))
        for row in rows
    ]
    return FeedbackPage(items=items, total_count=int(total))


async def _attachment_infos(
    db_session: AsyncSession, feedback_ids: list[UUID]
) -> dict[UUID, list[FeedbackAttachmentInfo]]:
    """The attachments of these feedback rows, without their bytes."""
    if not feedback_ids:
        return {}
    stmt = (
        select(
            FeedbackAttachment.feedback_id,
            FeedbackAttachment.id,
            FeedbackAttachment.media_type,
            FeedbackAttachment.name,
            FeedbackAttachment.size_bytes,
        )
        .where(FeedbackAttachment.feedback_id.in_(feedback_ids))
        .order_by(FeedbackAttachment.created_at, FeedbackAttachment.id)
    )
    infos: dict[UUID, list[FeedbackAttachmentInfo]] = {}
    for feedback_id, *info in (await db_session.execute(stmt)).all():
        infos.setdefault(feedback_id, []).append(
            FeedbackAttachmentInfo(
                id=info[0], media_type=info[1], name=info[2], size_bytes=info[3]
            )
        )
    return infos


def _feedback_record(
    row: Feedback,
    agent_name: Optional[str],
    external_id: Optional[str],
    attachments: list[FeedbackAttachmentInfo],
) -> FeedbackRecord:
    return FeedbackRecord(
        id=row.id,
        agent_id=row.agent_id,
        agent_name=agent_name,
        session_id=row.session_id,
        run_id=row.run_id,
        external_id=external_id,
        vote=vote_name(row.vote),
        rating=row.rating,
        comment=row.comment,
        correction=row.correction,
        tags=list(row.tags or []),
        source=row.source,
        author=row.author,
        metadata=row.extra,
        attachments=attachments,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def get_feedback_attachment(
    db_session: AsyncSession, attachment_id: UUID
) -> Optional[FeedbackAttachment]:
    """One attachment with its bytes, or ``None``."""
    stmt = select(FeedbackAttachment).where(FeedbackAttachment.id == attachment_id)
    return (await db_session.execute(stmt)).scalars().first()


async def summarise_feedback(
    db_session: AsyncSession,
    agent_ids: Optional[Sequence[UUID]] = None,
    *,
    exclude_external_id_prefix: Optional[str] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> FeedbackSummary:
    """Feedback added up over a period, on a session the caller holds.

    The filters mean what they mean in :func:`list_feedback`. The
    conversation counts take ``total`` from the sessions *created* in the
    period and the verdicts from the votes *recorded* in it.
    """
    filters = _feedback_filters(
        agent_ids,
        exclude_external_id_prefix=exclude_external_id_prefix,
        start=start,
        end=end,
    )
    is_up = case((Feedback.vote > 0, 1), else_=0)
    is_down = case((Feedback.vote < 0, 1), else_=0)

    def scoped(stmt: Any) -> Any:
        return stmt.join(Session, Feedback.session_id == Session.id).where(*filters)

    totals = (
        await db_session.execute(
            scoped(
                select(
                    func.coalesce(func.sum(is_up), 0),
                    func.coalesce(func.sum(is_down), 0),
                    func.count(Feedback.rating),
                    func.avg(Feedback.rating),
                    func.count(Feedback.comment),
                ).select_from(Feedback)
            )
        )
    ).one()
    rating_rows = (
        await db_session.execute(
            scoped(
                select(Feedback.rating, func.count(Feedback.id))
                .select_from(Feedback)
                .where(Feedback.rating.is_not(None))
                .group_by(Feedback.rating)
            )
        )
    ).all()
    attachments = (
        await db_session.execute(
            scoped(
                select(func.count(FeedbackAttachment.id))
                .select_from(FeedbackAttachment)
                .join(Feedback, FeedbackAttachment.feedback_id == Feedback.id)
            )
        )
    ).scalar() or 0
    day = func.date(Feedback.created_at)
    day_rows = (
        await db_session.execute(
            scoped(
                select(day, func.sum(is_up), func.sum(is_down))
                .select_from(Feedback)
                .where(Feedback.vote.is_not(None))
                .group_by(day)
                .order_by(day)
            )
        )
    ).all()
    per_session = scoped(
        select(
            Feedback.session_id,
            func.sum(is_up).label("up"),
            func.sum(is_down).label("down"),
        )
        .select_from(Feedback)
        .where(Feedback.vote.is_not(None))
        .group_by(Feedback.session_id)
    ).subquery()
    verdicts = (
        await db_session.execute(
            select(
                func.count(),
                func.coalesce(
                    func.sum(
                        case(
                            ((per_session.c.up > 0) & (per_session.c.down == 0), 1),
                            else_=0,
                        )
                    ),
                    0,
                ),
                func.coalesce(
                    func.sum(
                        case(
                            ((per_session.c.down > 0) & (per_session.c.up == 0), 1),
                            else_=0,
                        )
                    ),
                    0,
                ),
            ).select_from(per_session)
        )
    ).one()
    session_filters: list[Any] = []
    if agent_ids is not None:
        session_filters.append(Session.agent_id.in_(list(agent_ids)))
    if exclude_external_id_prefix:
        session_filters.append(_not_prefixed(exclude_external_id_prefix))
    if start:
        session_filters.append(Session.created_at >= start)
    if end:
        session_filters.append(Session.created_at <= end)
    total_sessions = (
        await db_session.execute(select(func.count(Session.id)).where(*session_filters))
    ).scalar() or 0

    rating_counts = [0] * 5
    for stars, count in rating_rows:
        if 1 <= int(stars) <= 5:
            rating_counts[int(stars) - 1] = int(count)
    rated, positive, negative = (int(value) for value in verdicts)
    up, down, ratings, average, comments = totals
    return FeedbackSummary(
        votes_up=int(up),
        votes_down=int(down),
        ratings=int(ratings),
        rating_average=float(average) if average is not None else None,
        rating_counts=rating_counts,
        comments=int(comments),
        attachments=int(attachments),
        sessions=FeedbackSessionCounts(
            total=int(total_sessions),
            rated=rated,
            positive=positive,
            negative=negative,
            mixed=rated - positive - negative,
        ),
        by_day=[
            FeedbackDay(date=str(row[0])[:10], up=int(row[1]), down=int(row[2]))
            for row in day_rows
        ],
    )


def _apply_report(row: Feedback, report: FeedbackIn) -> None:
    """Copy the values a report carries onto its row; the rest stay."""
    updates = {
        "run_id": report.run_id,
        "vote": vote_value(report.vote),
        "rating": report.rating,
        "comment": report.comment,
        "correction": report.correction,
        "tags": report.tags,
        "source": report.source,
        "author": report.author,
        "extra": report.metadata,
    }
    for field, value in updates.items():
        if value is not None:
            setattr(row, field, value)


def _update_agent(
    agent: Agent,
    description: Optional[str],
    input_schema: Optional[Dict],
    output_schema: Optional[Dict],
    workflow: Optional[Dict],
) -> bool:
    """Apply the non-``None`` values to ``agent``; return whether any changed.

    ``None`` means "not supplied", so a caller that knows only the name never
    blanks the description or workflow another caller recorded.
    """
    updates = {
        "description": description,
        "input_schema": input_schema,
        "output_schema": output_schema,
        "workflow": workflow,
    }
    changed = False
    for field, value in updates.items():
        if value is not None and getattr(agent, field) != value:
            setattr(agent, field, value)
            changed = True
    return changed


def _utc(moment: datetime) -> datetime:
    """``moment`` as an aware time; SQLite hands back naive UTC values."""
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _cached_answer(row: CachedAnswerRow) -> CachedAnswer:
    return CachedAnswer(
        output_data=row.output_data,
        input_data=row.input_data,
        agent_name=row.agent_name,
        scope=row.scope,
        fingerprint=row.fingerprint,
        source_run_id=row.source_run_id,
        created_at=_utc(row.created_at),
        expires_at=_utc(row.expires_at),
    )


class AgentService:
    """Database operations for the agent runtime.

    Manages the core entities (agents, sessions, runs) as well as the history
    data recorded while they execute (chat messages, tasks, model-call stats).
    Works against Postgres and SQLite alike (the models are dialect-agnostic
    and schema-less; the schema comes from the engine's
    ``schema_translate_map``).
    """

    def __init__(self, session_maker: async_sessionmaker[AsyncSession]) -> None:
        self.session_maker = session_maker

    async def get_or_create_agent(
        self,
        name: str,
        description: Optional[str] = None,
        input_schema: Optional[Dict] = None,
        output_schema: Optional[Dict] = None,
        workflow: Optional[Dict] = None,
    ) -> Agent:
        """Finds an agent by name or creates a new one if not found."""
        async with self.session_maker() as session:
            stmt = select(Agent).where(Agent.name == name)
            result = await session.execute(stmt)
            agent = result.scalar_one_or_none()

            if not agent:
                agent = Agent(
                    name=name,
                    description=description,
                    input_schema=input_schema,
                    output_schema=output_schema,
                    workflow=workflow,
                )
                session.add(agent)
                await session.commit()
                await session.refresh(agent)
            elif _update_agent(
                agent, description, input_schema, output_schema, workflow
            ):
                await session.commit()
                await session.refresh(agent)

            return agent

    async def get_or_create_session(
        self,
        agent_id: UUID,
        session_id: Optional[UUID] = None,
        external_id: Optional[str] = None,
    ) -> Optional[Session]:
        """Look up a session by id, or create a new one when no id is given."""
        async with self.session_maker() as session:
            if session_id:
                stmt = select(Session).where(Session.id == session_id)
                result = await session.execute(stmt)
                return result.scalar_one_or_none()

            new_session = Session(agent_id=agent_id, external_id=external_id)
            session.add(new_session)
            await session.commit()
            await session.refresh(new_session)
            return new_session

    async def create_run(
        self,
        session_id: UUID,
        input_data: Optional[Dict] = None,
        context: Optional[Dict] = None,
    ) -> Run:
        """Creates a new run entry for a specific session."""
        async with self.session_maker() as session:
            run = Run(
                session_id=session_id,
                input_data=to_plain(input_data),
                context=to_plain(context),
            )
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return run

    async def initialize_workflow_run(
        self,
        agent_name: str,
        agent_description: Optional[str] = None,
        input_schema: Optional[Dict] = None,
        output_schema: Optional[Dict] = None,
        workflow: Optional[Dict] = None,
        session_id: Optional[UUID] = None,
        external_id: Optional[str] = None,
        input_data: Optional[Dict] = None,
    ) -> tuple[Agent, Session, Run]:
        """Initialize agent, session, and run in a single database transaction.

        One session and one commit instead of three, which matters against a
        remote database.

        ``session_id`` selects an existing session by primary id (raises
        ``ValueError`` if absent). Without it, ``external_id`` reuses the
        agent's most recent session carrying that caller-supplied id — letting
        clients pin a conversation to their own identifier — and a new session
        is created when neither matches. A continued session's ``updated_at``
        is moved to now, so it records the session's last activity.

        Returns:
            tuple of (agent, session, run)
        """
        async with self.session_maker() as db_session:
            # 1. Get or create agent
            stmt = select(Agent).where(Agent.name == agent_name)
            result = await db_session.execute(stmt)
            agent = result.scalar_one_or_none()

            if not agent:
                agent = Agent(
                    name=agent_name,
                    description=agent_description,
                    input_schema=input_schema,
                    output_schema=output_schema,
                    workflow=workflow,
                )
                db_session.add(agent)
                await db_session.flush()  # Get agent.id for session creation
            else:
                _update_agent(
                    agent, agent_description, input_schema, output_schema, workflow
                )

            # 2. Get or create session
            if session_id:
                stmt = select(Session).where(Session.id == session_id)
                result = await db_session.execute(stmt)
                session_obj = result.scalar_one_or_none()
                if not session_obj:
                    raise ValueError(f"Session with ID {session_id} not found")
            else:
                session_obj = None
                if external_id:
                    stmt = (
                        select(Session)
                        .where(
                            Session.agent_id == agent.id,
                            Session.external_id == external_id,
                        )
                        .order_by(Session.created_at.desc())
                        .limit(1)
                    )
                    result = await db_session.execute(stmt)
                    session_obj = result.scalar_one_or_none()
                if session_obj is None:
                    session_obj = Session(agent_id=agent.id, external_id=external_id)
                    db_session.add(session_obj)
                    await db_session.flush()  # Get session_obj.id for run creation
            session_obj.updated_at = datetime.now(timezone.utc)

            # 3. Create run
            run = Run(
                session_id=session_obj.id,
                input_data=to_plain(input_data),
                context=None,
            )
            db_session.add(run)

            # Single commit for all operations
            await db_session.commit()

            # Refresh to get created_at timestamps
            await db_session.refresh(agent)
            await db_session.refresh(session_obj)
            await db_session.refresh(run)

            return (agent, session_obj, run)

    async def update_run(
        self,
        run_id: UUID,
        *,
        output_data: Optional[Dict] = None,
        context: Optional[Dict] = None,
        duration_seconds: Optional[float] = None,
        cached: Optional[bool] = None,
        cache_source_run_id: Optional[UUID] = None,
    ) -> Run:
        """Updates an existing run with its output, context and/or duration.

        Each argument left ``None`` keeps the stored value, so the engine can
        record the output at the end node and the duration in the same call,
        while a failure recording carries the context and duration only.
        ``cached`` and ``cache_source_run_id`` mark a run whose output was
        served from the answer cache.
        """
        async with self.session_maker() as session:
            stmt = select(Run).where(Run.id == run_id)
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            if not run:
                raise ValueError(f"Run not found: {run_id}")
            if output_data is not None:
                run.output_data = to_plain(output_data)
            if context is not None:
                run.context = to_plain(context)
            if duration_seconds is not None:
                run.duration_seconds = duration_seconds
            if cached is not None:
                run.cached = cached
            if cache_source_run_id is not None:
                run.cache_source_run_id = cache_source_run_id
            await session.commit()
            await session.refresh(run)
            return run

    async def get_cached_answer(self, key: str) -> Optional[CachedAnswer]:
        """The answer-cache entry stored under ``key``, expired or not."""
        async with self.session_maker() as session:
            row = (
                await session.execute(
                    select(CachedAnswerRow).where(CachedAnswerRow.key == key)
                )
            ).scalar_one_or_none()
            return _cached_answer(row) if row else None

    async def set_cached_answer(self, key: str, entry: CachedAnswer) -> None:
        """Store ``entry`` under ``key``, replacing the entry there.

        One ``INSERT … ON CONFLICT (key) DO UPDATE``, which PostgreSQL and
        SQLite each apply atomically: runs that store the same answer at once
        all succeed, and the last to commit is the one kept. A delete followed
        by an insert would let two writers both find nothing to delete, and
        the later insert would fail on the unique key.
        """
        values = {
            "key": key,
            "agent_name": entry.agent_name,
            "scope": entry.scope,
            "fingerprint": entry.fingerprint,
            "input_data": to_plain(entry.input_data),
            "output_data": to_plain(entry.output_data),
            "source_run_id": entry.source_run_id,
            "created_at": entry.created_at,
            "expires_at": entry.expires_at,
        }
        async with self.session_maker() as session:
            dialect = session.get_bind().dialect.name
            insert = postgresql.insert if dialect == "postgresql" else sqlite.insert
            statement = insert(CachedAnswerRow).values(id=uuid4(), **values)
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[CachedAnswerRow.key],
                    set_={
                        name: statement.excluded[name]
                        for name in values
                        if name != "key"
                    },
                )
            )
            await session.commit()

    async def delete_cached_answer(self, key: str) -> None:
        """Remove the answer-cache entry under ``key``, if there is one."""
        await self._delete_cached_answers(CachedAnswerRow.key == key)

    async def delete_cached_answers(self, agent_name: str, scope: Optional[str]) -> int:
        """Remove an agent's cached answers of one scope and return how many.

        ``scope`` is an ``external_id``, or ``None`` for the global scope. This
        is the statement an erasure request for one user needs.
        """
        in_scope = (
            CachedAnswerRow.scope.is_(None)
            if scope is None
            else CachedAnswerRow.scope == scope
        )
        return await self._delete_cached_answers(
            CachedAnswerRow.agent_name == agent_name, in_scope
        )

    async def purge_cached_answers(self, before: Optional[datetime] = None) -> int:
        """Remove the cached answers that expired by ``before`` (default: now).

        Expired entries are never served, so this only reclaims space. It is
        not part of :meth:`purge_sessions`: an entry's lifetime is its own.
        """
        before = before or datetime.now(timezone.utc)
        return await self._delete_cached_answers(CachedAnswerRow.expires_at <= before)

    async def _delete_cached_answers(self, *conditions: Any) -> int:
        async with self.session_maker() as session:
            result = await session.execute(delete(CachedAnswerRow).where(*conditions))
            await session.commit()
            return result.rowcount

    async def list_cached_answers(
        self, agent_name: Optional[str] = None, *, limit: int = 100, offset: int = 0
    ) -> list[tuple[str, CachedAnswer]]:
        """Cached answers as ``(key, entry)`` pairs, the newest first.

        Expired entries that have not been purged are included; an entry says
        when it expires.
        """
        stmt = select(CachedAnswerRow).order_by(
            CachedAnswerRow.created_at.desc(), CachedAnswerRow.id
        )
        if agent_name is not None:
            stmt = stmt.where(CachedAnswerRow.agent_name == agent_name)
        async with self.session_maker() as session:
            rows = (await session.execute(stmt.limit(limit).offset(offset))).scalars()
            return [(row.key, _cached_answer(row)) for row in rows]

    async def get_history_value(self, session_id: UUID, key: str) -> Optional[Any]:
        """
        Retrieves a value from the context of previous runs in the same session.

        - If `key` is a dotted path (e.g., "output.search_results"), resolves it as such.
        - If `key` is a plain name (e.g., "search_results"), searches recursively for the
          first matching key in the context dicts of previous runs (newest first).

        Returns the most recent value found for the given key.
        """
        resolve = resolve_path if "." in key else find_key_recursive

        async with self.session_maker() as session:
            stmt = (
                select(Run.context)
                .where(Run.session_id == session_id)
                .order_by(Run.created_at.desc())
            )
            result = await session.execute(stmt)
            for context in result.scalars():
                if not context:
                    continue
                val = resolve(context, key)
                if val is not None:
                    return val
            return None

    async def add_chat_message(
        self,
        agent_id: UUID,
        session_id: UUID,
        role: str,
        content: Optional[str],
        run_id: Optional[UUID] = None,
    ) -> ChatMessage:
        """Helper to append messages to the chat history."""
        async with self.session_maker() as session:
            message = ChatMessage(
                agent_id=agent_id,
                session_id=session_id,
                run_id=run_id,
                role=role,
                content=clean_text(content or ""),
            )
            session.add(message)
            await session.commit()
            await session.refresh(message)
            return message

    async def get_chat_history(
        self,
        session_id: UUID,
        limit: int = 50,
        max_chars: Optional[int] = None,
        exclude_run_id: Optional[UUID] = None,
    ) -> List[ChatMessage]:
        """The most recent messages of a session, ordered oldest to newest.

        Args:
            limit: At most this many messages. A session with more is cut in
                steps, not one message per turn; see
                :func:`history_window_size`.
            max_chars: At most this many characters of content. Whole messages
                are dropped from the oldest end until the rest fits; a message
                is never cut, and one that does not fit ends the window.
            exclude_run_id: Leave out the messages of this run. The engine
                records the user message before the nodes run, so a node that
                already carries the current message in its prompt passes the
                current run and gets the earlier turns only; ``limit`` and
                ``max_chars`` then measure those turns alone.
        """
        in_window = [ChatMessage.session_id == session_id]
        if exclude_run_id is not None:
            in_window.append(
                or_(ChatMessage.run_id.is_(None), ChatMessage.run_id != exclude_run_id)
            )
        async with self.session_maker() as session:
            result = await session.execute(
                select(ChatMessage)
                .where(*in_window)
                .order_by(ChatMessage.created_at.desc())
                .limit(limit)
            )
            newest_first = list(result.scalars().all())
            if limit and len(newest_first) == limit:
                total = await session.scalar(
                    select(func.count()).select_from(ChatMessage).where(*in_window)
                )
                newest_first = newest_first[: history_window_size(total, limit)]

        if max_chars is not None:
            kept, used = [], 0
            for message in newest_first:
                used += len(message.content or "")
                if used > max_chars:
                    break
                kept.append(message)
            newest_first = kept
        return list(reversed(newest_first))

    async def add_task(
        self,
        session_id: UUID,
        run_id: UUID,
        name: Optional[str] = None,
        agent_id: Optional[UUID] = None,
        inputs: Optional[Dict] = None,
        output: Optional[Dict] = None,
        prompt: Optional[str] = None,
        errors: Optional[list[str]] = None,
        duration_seconds: Optional[float] = None,
        node_type: Optional[str] = None,
        seq: Optional[int] = None,
        parent_task_name: Optional[str] = None,
        tool_uri: Optional[str] = None,
    ) -> Task:
        """Records a specific unit of work (Task) performed within a run.

        ``seq`` is the run's execution order, ``parent_task_name`` names the
        node a tool-call row belongs to, and ``tool_uri`` identifies the tool
        that ran. See :class:`kavalai.db.Task` for what they are for.
        """
        async with self.session_maker() as session:
            task = Task(
                agent_id=agent_id,
                session_id=session_id,
                run_id=run_id,
                name=clean_text(name),
                node_type=node_type,
                inputs=to_plain(inputs),
                output=to_plain(output),
                prompt=clean_text(prompt),
                errors=to_plain(errors),
                duration_seconds=duration_seconds,
                seq=seq,
                parent_task_name=clean_text(parent_task_name),
                tool_uri=clean_text(tool_uri),
            )
            session.add(task)
            await session.commit()
            await session.refresh(task)
            return task

    async def add_model_call_stats(
        self,
        stats: Any,
        agent_id: Optional[UUID] = None,
        *,
        session_id: Optional[UUID] = None,
        run_id: Optional[UUID] = None,
    ) -> ModelCallStat:
        """Record one LLM or embedding call.

        Args:
            stats: The Pydantic ``ModelCallStat`` a client reported, or a
                ``model_call_stats`` row built by hand.
            agent_id: The agent the call is attributed to.
            session_id: The session of the run that made the call.
            run_id: The run that made the call.
        """
        row = _orm_stat(stats)
        async with self.session_maker() as session:
            if agent_id:
                row.agent_id = agent_id
            if session_id:
                row.session_id = session_id
            if run_id:
                row.run_id = run_id
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def get_model_call_stats(
        self,
        call_type: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        *,
        agent_id: Optional[UUID] = None,
        session_id: Optional[UUID] = None,
        run_id: Optional[UUID] = None,
        search: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[ModelCallStat]:
        """Model call records, newest first, optionally filtered.

        Args:
            call_type: ``"llm"`` or ``"embedding"``.
            agent_id: Calls attributed to this agent.
            session_id: Calls made by runs of this session.
            run_id: Calls made by this run.
            search: Case-insensitive text in the model name, the request or
                the response.
            start: Calls recorded at or after this time.
            end: Calls recorded at or before this time.
        """
        filters = _model_call_filters(
            call_type=call_type,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            search=search,
            start=start,
            end=end,
        )
        async with self.session_maker() as session:
            stmt = (
                select(ModelCallStat)
                .where(*filters)
                .order_by(ModelCallStat.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def summarise_model_calls(
        self,
        call_type: Optional[str] = None,
        *,
        agent_id: Optional[UUID] = None,
        session_id: Optional[UUID] = None,
        run_id: Optional[UUID] = None,
        search: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> ModelCallSummary:
        """The token usage of the calls :meth:`get_model_call_stats` would
        list with the same filters, all of them rather than one page.

        Tokens are what the providers reported; no cost is derived, since
        cached input is priced differently enough that a total would be wrong.
        """
        filters = _model_call_filters(
            call_type=call_type,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            search=search,
            start=start,
            end=end,
        )
        is_llm = ModelCallStat.call_type == "llm"
        is_embedding = ModelCallStat.call_type == "embedding"
        day = func.date(ModelCallStat.created_at)
        async with self.session_maker() as session:
            totals = (
                await session.execute(select(*_model_call_sums()).where(*filters))
            ).one()
            by_model = (
                await session.execute(
                    select(
                        ModelCallStat.model,
                        ModelCallStat.call_type,
                        *_model_call_sums(),
                    )
                    .where(*filters)
                    .group_by(ModelCallStat.model, ModelCallStat.call_type)
                    .order_by(
                        desc(func.coalesce(func.sum(ModelCallStat.total_tokens), 0)),
                        ModelCallStat.model,
                    )
                )
            ).all()
            by_day = (
                await session.execute(
                    select(
                        day,
                        func.count(ModelCallStat.id),
                        func.coalesce(
                            func.sum(case((is_llm, ModelCallStat.prompt_tokens))), 0
                        ),
                        func.coalesce(
                            func.sum(case((is_llm, ModelCallStat.completion_tokens))),
                            0,
                        ),
                        func.coalesce(
                            func.sum(case((is_embedding, ModelCallStat.total_tokens))),
                            0,
                        ),
                    )
                    .where(*filters)
                    .group_by(day)
                    .order_by(day)
                )
            ).all()
        return ModelCallSummary(
            totals=ModelCallTotals(**_totals(totals)),
            by_model=[
                ModelCallModelTotals(model=row[0], call_type=row[1], **_totals(row[2:]))
                for row in by_model
            ],
            by_day=[
                ModelCallDay(
                    date=str(row[0])[:10],
                    calls=int(row[1]),
                    prompt_tokens=int(row[2]),
                    completion_tokens=int(row[3]),
                    embedding_tokens=int(row[4]),
                )
                for row in by_day
            ],
        )

    async def list_sessions(
        self,
        agent_ids: Optional[Sequence[UUID]] = None,
        *,
        search: Optional[str] = None,
        external_id_prefix: Optional[str] = None,
        exclude_external_id_prefix: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        feedback: Optional[Sequence[str]] = None,
        session_ids: Optional[Sequence[UUID]] = None,
        exclude_session_ids: Optional[Sequence[UUID]] = None,
        cached: Optional[bool] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> SessionsResponse:
        """Sessions, most recently active first, with their counts.

        ``agent_ids`` scopes the list to several agents at once — the agents
        of one tenant, for example — and an empty list lists nothing. See
        :func:`summarise_sessions` for the other filters.
        """
        async with self.session_maker() as session:
            return await summarise_sessions(
                session,
                agent_ids,
                search=search,
                external_id_prefix=external_id_prefix,
                exclude_external_id_prefix=exclude_external_id_prefix,
                start=start,
                end=end,
                feedback=feedback,
                session_ids=session_ids,
                exclude_session_ids=exclude_session_ids,
                cached=cached,
                limit=limit,
                offset=offset,
            )

    async def add_feedback(
        self,
        report: FeedbackIn,
        *,
        agent_name: Optional[str] = None,
        settings: Optional[FeedbackSettings] = None,
    ) -> UUID:
        """Record one feedback report and return the id of its row.

        The report names a run or a session; a run implies its session, and
        a session given beside it must be that one. A report repeated under
        the same ``client_key`` within a session updates the row it created —
        see :class:`~kavalai.feedback.FeedbackIn`.

        Args:
            report: The report as the application sent it.
            agent_name: Refuse a run or session of another agent. An agent
                server passes its workflow's name, so a database shared by
                several agents cannot be written across them.
            settings: Whether attachments are accepted, and how many and how
                large; :class:`~kavalai.feedback.FeedbackSettings` by default,
                which accepts none.

        Raises:
            FeedbackTargetNotFound: The run or session does not exist, or
                belongs to another agent.
            FeedbackError: An attachment is refused.
        """
        settings = settings or FeedbackSettings()
        if report.attachments and not settings.attachments:
            raise FeedbackError("attachments are not accepted here")
        images = [
            (*decode_image(item.data_url, settings.max_attachment_bytes), item.name)
            for item in report.attachments
        ]
        for attempt in range(2):
            async with self.session_maker() as session:
                agent_id, session_id = await self._feedback_target(
                    session, report, agent_name
                )
                row = await self._feedback_row(session, session_id, report.client_key)
                if row is None:
                    row = Feedback(
                        agent_id=agent_id,
                        session_id=session_id,
                        client_key=report.client_key,
                    )
                    session.add(row)
                    existing_attachments = 0
                else:
                    existing_attachments = (
                        await session.execute(
                            select(func.count(FeedbackAttachment.id)).where(
                                FeedbackAttachment.feedback_id == row.id
                            )
                        )
                    ).scalar() or 0
                if existing_attachments + len(images) > settings.max_attachments:
                    raise FeedbackError(
                        f"a feedback holds at most {settings.max_attachments} attachments"
                    )
                _apply_report(row, report)
                try:
                    await session.flush()
                    feedback_id = row.id
                    for media_type, data, name in images:
                        session.add(
                            FeedbackAttachment(
                                feedback_id=feedback_id,
                                media_type=media_type,
                                name=name,
                                size_bytes=len(data),
                                data=data,
                            )
                        )
                    await session.commit()
                except IntegrityError:
                    # Two reports under one new key arrived together and the
                    # other created the row first: update that one instead.
                    await session.rollback()
                    if attempt or report.client_key is None:
                        raise
                    continue
                return feedback_id
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    async def _feedback_target(
        session: AsyncSession, report: FeedbackIn, agent_name: Optional[str]
    ) -> tuple[UUID, UUID]:
        """The agent and session the report is about."""
        if report.run_id is not None:
            stmt = (
                select(Session.agent_id, Session.id, Agent.name)
                .select_from(Run)
                .join(Session, Run.session_id == Session.id)
                .join(Agent, Session.agent_id == Agent.id)
                .where(Run.id == report.run_id)
            )
        else:
            stmt = (
                select(Session.agent_id, Session.id, Agent.name)
                .join(Agent, Session.agent_id == Agent.id)
                .where(Session.id == report.session_id)
            )
        found = (await session.execute(stmt)).first()
        if (
            found is None
            or (report.session_id is not None and found[1] != report.session_id)
            or (agent_name is not None and found[2] != agent_name)
        ):
            target = "run" if report.run_id is not None else "session"
            raise FeedbackTargetNotFound(f"no such {target}")
        return found[0], found[1]

    @staticmethod
    async def _feedback_row(
        session: AsyncSession, session_id: UUID, client_key: Optional[str]
    ) -> Optional[Feedback]:
        if client_key is None:
            return None
        stmt = select(Feedback).where(
            Feedback.session_id == session_id, Feedback.client_key == client_key
        )
        return (await session.execute(stmt)).scalars().first()

    async def list_feedback(
        self, agent_ids: Optional[Sequence[UUID]] = None, **filters: Any
    ) -> FeedbackPage:
        """Recorded feedback, newest first; see :func:`list_feedback`."""
        async with self.session_maker() as session:
            return await list_feedback(session, agent_ids, **filters)

    async def summarise_feedback(
        self, agent_ids: Optional[Sequence[UUID]] = None, **filters: Any
    ) -> FeedbackSummary:
        """Feedback added up; see :func:`summarise_feedback`."""
        async with self.session_maker() as session:
            return await summarise_feedback(session, agent_ids, **filters)

    async def purge_sessions(
        self,
        before: datetime,
        agent_ids: Optional[Sequence[UUID]] = None,
        batch_size: int = 1000,
    ) -> AsyncIterator[list[UUID]]:
        """Delete sessions whose last activity is older than ``before``.

        Deletes in batches of ``batch_size``, one transaction each, and yields
        each batch's session ids once it is committed, so a caller can delete
        rows of its own keyed by session in step. A session's runs, tasks,
        chat messages and feedback go with it through the foreign keys. Its
        model calls stay, with their request and response payloads cleared:
        the token counts are a cost record, the payloads are the conversation
        again.

        Args:
            before: Sessions whose ``updated_at`` (last run) is earlier.
            agent_ids: Only these agents' sessions. ``None`` means every
                agent; an empty list purges nothing.
            batch_size: Sessions per transaction.
        """
        while True:
            async with self.session_maker() as session:
                stmt = select(Session.id).where(Session.updated_at < before)
                if agent_ids is not None:
                    stmt = stmt.where(Session.agent_id.in_(list(agent_ids)))
                stmt = stmt.order_by(Session.updated_at).limit(batch_size)
                ids = list((await session.execute(stmt)).scalars().all())
                if not ids:
                    return
                await self._clear_model_call_payloads(session, ids)
                await session.execute(delete(Session).where(Session.id.in_(ids)))
                await session.commit()
            yield ids

    @staticmethod
    async def _clear_model_call_payloads(
        session: AsyncSession, session_ids: list[UUID]
    ) -> None:
        await session.execute(
            update(ModelCallStat)
            .where(ModelCallStat.session_id.in_(session_ids))
            .values(request_data=null(), response_data=null())
        )

    async def delete_history_for_session(self, session_id: UUID) -> None:
        """Delete a session's chat messages, tasks and feedback.

        Its model calls keep their token counts and lose their payloads, as in
        :meth:`purge_sessions`. Feedback goes because its comments and
        screenshots are the conversation again.
        """
        async with self.session_maker() as session:
            await session.execute(
                delete(ChatMessage).where(ChatMessage.session_id == session_id)
            )
            await session.execute(
                delete(Feedback).where(Feedback.session_id == session_id)
            )
            await session.execute(delete(Task).where(Task.session_id == session_id))
            await self._clear_model_call_payloads(session, [session_id])
            await session.commit()

    async def delete_history_for_agent(self, agent_id: UUID) -> None:
        """Delete all history (chat, tasks, feedback, stats) of an agent."""
        async with self.session_maker() as session:
            await session.execute(
                delete(ChatMessage).where(ChatMessage.agent_id == agent_id)
            )
            await session.execute(delete(Feedback).where(Feedback.agent_id == agent_id))
            await session.execute(delete(Task).where(Task.agent_id == agent_id))
            await session.execute(
                delete(ModelCallStat).where(ModelCallStat.agent_id == agent_id)
            )
            await session.commit()
