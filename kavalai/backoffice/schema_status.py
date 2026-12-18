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

Whether a project's agent database has the schema this backoffice reads.

The backoffice reads agent databases it does not migrate: each belongs to the
deployment that runs the agent server. A database behind the backoffice's
revision lacks tables its pages query, and one ahead of it was migrated by a
newer Kaval.AI. :func:`agent_schema_status` compares the revision Alembic
recorded in the database with the newest one this installation ships, in one
read, and says which command brings the two together. Nothing is changed.

A SQLite file created without Alembic — by ``DatabaseManager.init_sqlite``,
as a browser store or a test database is — has no revision; its
``PRAGMA user_version`` stamp is compared with ``SQLITE_SCHEMA_VERSION``
instead.
"""

from typing import Literal, Optional

from pydantic import BaseModel
from sqlalchemy import Column, MetaData, String, Table, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from kavalai.db import SQLITE_SCHEMA_VERSION
from kavalai.migrate_db import revisions

MIGRATE_COMMAND = "python -m kavalai.migrate_db agents"

# A Table, not a lightweight table(): only a Table is moved to the project's
# schema by the engine's schema_translate_map. Left unqualified, PostgreSQL
# looks for the version table on the search path and finds none.
ALEMBIC_VERSION = Table("alembic_version", MetaData(), Column("version_num", String))


class SchemaStatus(BaseModel):
    """The agent database's revision against the one the backoffice expects.

    ``state`` is ``current``; ``behind`` (migrate the database); ``ahead``
    (the database is newer: upgrade the backoffice); or ``unmigrated`` (no
    revision recorded). ``message`` says what to do, and is ``None`` when
    there is nothing to do.
    """

    state: Literal["current", "behind", "ahead", "unmigrated"]
    revision: Optional[str] = None
    expected: str
    message: Optional[str] = None


def _status(revision: Optional[str], known: list[str]) -> SchemaStatus:
    expected = known[-1]
    if revision is None:
        return SchemaStatus(
            state="unmigrated",
            expected=expected,
            message=(
                "This database has no Kaval.AI tables yet. Run "
                f"`{MIGRATE_COMMAND}` against it."
            ),
        )
    if revision == expected:
        return SchemaStatus(state="current", revision=revision, expected=expected)
    if revision in known:
        return SchemaStatus(
            state="behind",
            revision=revision,
            expected=expected,
            message=(
                f"This database is at revision {revision}; the backoffice "
                f"expects {expected}. Run `{MIGRATE_COMMAND}` against it."
            ),
        )
    return SchemaStatus(
        state="ahead",
        revision=revision,
        expected=expected,
        message=(
            f"This database is at revision {revision}, newer than the "
            f"{expected} this backoffice knows. Upgrade the backoffice."
        ),
    )


async def agent_schema_status(session: AsyncSession) -> SchemaStatus:
    """The schema status of the agent database ``session`` is open on.

    Raises:
        SQLAlchemyError: The database cannot be read at all.
    """
    known = revisions("agents")
    try:
        revision = (
            await session.execute(select(ALEMBIC_VERSION.c.version_num))
        ).scalar()
    except SQLAlchemyError:
        # No version table; the failed statement aborted the transaction.
        await session.rollback()
        revision = None
    if revision is None and session.get_bind().dialect.name == "sqlite":
        return await _sqlite_stamp_status(session, known)
    return _status(revision, known)


async def _sqlite_stamp_status(session: AsyncSession, known: list[str]) -> SchemaStatus:
    """The status of a SQLite file from its ``user_version`` stamp."""
    stamp = (await session.execute(text("PRAGMA user_version"))).scalar()
    if stamp == SQLITE_SCHEMA_VERSION:
        return SchemaStatus(state="current", expected=known[-1])
    if not stamp:
        return _status(None, known)
    state = "behind" if stamp < SQLITE_SCHEMA_VERSION else "ahead"
    return SchemaStatus(
        state=state,
        revision=f"schema {stamp}",
        expected=f"schema {SQLITE_SCHEMA_VERSION}",
        message=(
            f"This SQLite file has schema version {stamp}; the backoffice "
            f"expects {SQLITE_SCHEMA_VERSION}. "
            + (
                "It is recreated by the application that owns it."
                if state == "behind"
                else "Upgrade the backoffice."
            )
        ),
    )
