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

import os
from datetime import datetime, timezone
from enum import Enum as PyEnum
from uuid import UUID, uuid4

from loguru import logger
from sqlalchemy import Enum, MetaData
from sqlalchemy import TEXT, Boolean, ForeignKey, DateTime, Float, Integer, LargeBinary
from sqlalchemy import select, Index, UniqueConstraint, true
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.pool import NullPool

from kavalai.db import (
    db_manager,
    ensure_async_scheme,
    is_sqlite_uri,
    json_column,
    sqlite_path_from_uri,
    uuid_column,
)


def AsyncBackofficeSession(uri: str | None = None, schema: str | None = None):
    """Create a backoffice DB session.

    ``uri``/``schema`` default to ``KAVALAI_BO_DB_URI``/``KAVALAI_BO_DB_SCHEMA``
    when omitted — the backoffice is an application, so reading its own
    environment at call time is acceptable; library code should always pass
    both explicitly. The schema is applied via ``schema_translate_map``.

    A ``sqlite:///file`` URI is served by the shared SQLite engine of
    :data:`~kavalai.db.db_manager` (one connection, foreign keys on) and the
    schema is ignored, since SQLite has none.
    """
    uri = uri or os.environ["KAVALAI_BO_DB_URI"]
    if schema is None:
        schema = os.environ.get("KAVALAI_BO_DB_SCHEMA")
    if is_sqlite_uri(uri):
        return db_manager.get_sqlite_sessionmaker(db_path=sqlite_path_from_uri(uri))()
    engine = create_async_engine(
        ensure_async_scheme(uri),
        echo=False,
        poolclass=NullPool,
    )
    if schema:
        engine = engine.execution_options(schema_translate_map={None: schema})
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )()


class Base(DeclarativeBase):
    # Schema-less by design: the target schema is applied per-engine via
    # ``schema_translate_map`` (see ``AsyncBackofficeSession``); no env vars
    # are read at import time.
    metadata = MetaData()


class User(Base):
    """A backoffice account.

    ``password_hash`` is a salted scrypt hash in the format of
    ``kavalai.backoffice.users.hash_password``; ``None`` is an account that
    signs in through OAuth only. It never leaves the server — API responses
    are built by ``kavalai.backoffice.server.public_user``.
    """

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    email: Mapped[str] = mapped_column(TEXT, unique=True, nullable=False)
    name: Mapped[str] = mapped_column(TEXT, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    picture: Mapped[str | None] = mapped_column(TEXT)
    password_hash: Mapped[str | None] = mapped_column(TEXT)
    active_project_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    # Relationships
    memberships: Mapped[list["ProjectMembership"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(TEXT, nullable=False)
    description: Mapped[str | None] = mapped_column(TEXT)

    # Connection to the project's own agent database. ``db_type`` selects the
    # backend: ``postgresql`` uses host, port, user, password, database and
    # schema; ``sqlite`` reads ``db_name`` as the file path and ignores the
    # rest. ``rag_schema`` is the schema of the RAG collections when a
    # deployment keeps them apart from the runtime tables; ``None`` means the
    # same schema. ``read_only`` opens every connection to the agent database
    # so that the database itself refuses writes (see
    # ``DatabaseManager.get_sessionmaker``); it is on unless switched off,
    # since the backoffice only reads and the database it is pointed at may
    # be production.
    db_type: Mapped[str] = mapped_column(
        TEXT, nullable=False, default="postgresql", server_default="postgresql"
    )
    db_host: Mapped[str | None] = mapped_column(TEXT)
    db_port: Mapped[int | None] = mapped_column(Integer, default=5432)
    db_user: Mapped[str | None] = mapped_column(TEXT)
    db_password: Mapped[str | None] = mapped_column(TEXT)
    db_name: Mapped[str | None] = mapped_column(TEXT)
    db_schema: Mapped[str | None] = mapped_column(TEXT, default="public")
    rag_schema: Mapped[str | None] = mapped_column(TEXT)
    read_only: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    # Relationships
    members: Mapped[list["ProjectMembership"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", passive_deletes=True
    )
    cache: Mapped[list["ProjectCache"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", passive_deletes=True
    )
    provider_credentials: Mapped[list["ProviderCredential"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", passive_deletes=True
    )


class ProjectRole(str, PyEnum):
    owner = "owner"
    viewer = "viewer"


class ProjectMembership(Base):
    __tablename__ = "project_memberships"

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[ProjectRole] = mapped_column(
        # Stored as plain text with a CHECK constraint instead of a native
        # Postgres ENUM: keeps the model schema-agnostic (no type to place in
        # a schema) and portable across dialects.
        Enum(ProjectRole, name="project_role", native_enum=False),
        nullable=False,
    )

    # Relationship Links
    user: Mapped["User"] = relationship(back_populates="memberships")
    project: Mapped["Project"] = relationship(back_populates="members")


class ProjectCache(Base):
    __tablename__ = "project_cache"

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(TEXT, nullable=False)
    value: Mapped[str | None] = mapped_column(TEXT)

    # Relationships
    project: Mapped["Project"] = relationship(back_populates="cache")

    __table_args__ = (Index("idx_project_cache_name", "name"),)


class ProviderCredential(Base):
    """A model provider's key and settings, stored for one project.

    ``ciphertext`` is the API key sealed by
    :class:`kavalai.backoffice.secrets.SecretBox` under the key ``key_id``
    names, with ``nonce``; all three are ``NULL`` when only settings are
    stored (an Ollama host). ``options`` holds the provider's settings that
    are not secret — a base URL, a Scaleway project id. The key never leaves
    the server: responses are built by
    :func:`kavalai.backoffice.providers.provider_status`.
    """

    __tablename__ = "provider_credentials"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "provider", name="uq_provider_credentials_project_id_provider"
        ),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(TEXT, nullable=False)
    key_id: Mapped[str | None] = mapped_column(TEXT)
    nonce: Mapped[bytes | None] = mapped_column(LargeBinary)
    ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    options: Mapped[dict | None] = mapped_column(json_column())
    updated_by: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    project: Mapped["Project"] = relationship(back_populates="provider_credentials")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ProjectAnalysisSettings(Base):
    """How the backoffice analyses a project's conversations.

    Off until an owner switches it on. ``model`` is a ``provider/model``
    name, called with ``reasoning_effort``. A conversation is analysed once it
    has been idle for ``idle_minutes``; a pass analyses at most
    ``max_sessions_per_pass``, and a day at most ``daily_session_limit``
    (``None``: no limit). ``instructions`` are added to the judge's prompt.
    Sessions whose external id starts with ``exclude_external_id_prefix``
    (evaluation runs, by default) are never analysed.
    """

    __tablename__ = "project_analysis_settings"

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model: Mapped[str | None] = mapped_column(TEXT)
    reasoning_effort: Mapped[str | None] = mapped_column(TEXT)
    idle_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    max_sessions_per_pass: Mapped[int] = mapped_column(
        Integer, nullable=False, default=50
    )
    daily_session_limit: Mapped[int | None] = mapped_column(Integer)
    instructions: Mapped[str | None] = mapped_column(TEXT)
    exclude_external_id_prefix: Mapped[str | None] = mapped_column(
        TEXT, default="eval:"
    )
    updated_by: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )


class AnalysisState(Base):
    """The analysis worker's lease and last outcome for a project.

    A worker analyses a project only while it holds the lease
    (``locked_until`` in the future, taken by a conditional update), so
    several backoffice replicas never analyse the same project at once.
    """

    __tablename__ = "analysis_state"

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(TEXT)
    last_pass_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_pass_sessions: Mapped[int | None] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(TEXT)
    last_error_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SessionAssessment(Base):
    """What the judge model concluded about one conversation.

    ``session_id`` points into the project's agent database, so it has no
    foreign key; assessments of deleted sessions are removed by the worker.
    ``analysed_until`` is the session's last activity when it was analysed —
    a session active since is analysed again. ``issues`` is a list of
    ``{kind, run_id, note}``. The tokens are those of the judge's call.
    """

    __tablename__ = "session_assessments"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "session_id", name="uq_session_assessments_project_session"
        ),
        Index(
            "ix_session_assessments_project_created",
            "project_id",
            "session_created_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(uuid_column(), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    agent_id: Mapped[UUID | None] = mapped_column(uuid_column())
    session_id: Mapped[UUID] = mapped_column(uuid_column(), nullable=False)
    session_created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sentiment: Mapped[str] = mapped_column(TEXT, nullable=False)
    score: Mapped[float | None] = mapped_column(Float)
    outcome: Mapped[str] = mapped_column(TEXT, nullable=False)
    issues: Mapped[list | None] = mapped_column(json_column())
    summary: Mapped[str | None] = mapped_column(TEXT)
    model: Mapped[str] = mapped_column(TEXT, nullable=False)
    reasoning_effort: Mapped[str | None] = mapped_column(TEXT)
    prompt_version: Mapped[int] = mapped_column(Integer, nullable=False)
    analysed_until: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )


async def is_member(db: AsyncSession, user_id: UUID, project_id: UUID) -> bool:
    """Check if a user is any kind of member of a project."""
    stmt = select(ProjectMembership).where(
        ProjectMembership.user_id == user_id, ProjectMembership.project_id == project_id
    )
    result = await db.execute(stmt)
    return result.scalars().first() is not None


async def is_owner(db: AsyncSession, user_id: UUID, project_id: UUID) -> bool:
    """Check if a user has the 'owner' role for a project."""
    stmt = select(ProjectMembership).where(
        ProjectMembership.user_id == user_id,
        ProjectMembership.project_id == project_id,
        ProjectMembership.role == ProjectRole.owner,
    )
    result = await db.execute(stmt)
    return result.scalars().first() is not None


async def resolve_active_project_id(db: AsyncSession, user_id: UUID) -> UUID | None:
    """Return a usable active project for the user, repairing a stale one.

    ``users.active_project_id`` can go stale: the project may have been deleted
    or the user may have lost their membership. Every project-scoped endpoint
    would then answer 403, and nothing would ever clear the bad value. This
    resolves the reference — keeping it when the user is still a member, and
    otherwise falling back to one of their projects (or ``None``) and
    persisting that choice.
    """
    user = await db.get(User, user_id)
    if user is None:
        return None

    if user.active_project_id is not None and await is_member(
        db, user_id, user.active_project_id
    ):
        return user.active_project_id

    stmt = (
        select(ProjectMembership.project_id)
        .join(Project, Project.id == ProjectMembership.project_id)
        .where(ProjectMembership.user_id == user_id)
        .order_by(Project.name)
        .limit(1)
    )
    result = await db.execute(stmt)
    fallback = result.scalars().first()

    if user.active_project_id != fallback:
        logger.info(
            f"Repairing stale active project for user {user_id}: "
            f"{user.active_project_id} -> {fallback}"
        )
        user.active_project_id = fallback
        await db.commit()

    return fallback


async def get_user_projects(
    db: AsyncSession, user_id: UUID
) -> list[tuple[Project, ProjectRole]]:
    """The user's projects, each with the user's role in it.

    Rows, not dicts: what of a project the API may show is decided by
    ``kavalai.backoffice.project_service.public_project``, which leaves the
    database password out.
    """
    stmt = (
        select(Project, ProjectMembership.role)
        .join(ProjectMembership, Project.id == ProjectMembership.project_id)
        .where(ProjectMembership.user_id == user_id)
    )

    result = await db.execute(stmt)
    return [(project, role) for project, role in result.all()]
