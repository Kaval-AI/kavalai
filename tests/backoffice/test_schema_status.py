import sqlite3
import uuid
from unittest.mock import patch

import pytest

from kavalai.backoffice import db
from kavalai.backoffice.schema_status import agent_schema_status
from kavalai.db import SQLITE_SCHEMA_VERSION, db_manager
from kavalai.migrate_db import migrate_async, revisions

HEAD = revisions("agents")[-1]


def test_revisions_are_listed_oldest_first():
    assert revisions("agents")[0] == "0001"
    assert revisions("backoffice")[-1] >= "0007"
    with pytest.raises(ValueError, match="Unknown migration set"):
        revisions("nothing")


async def _status(path):
    async with db_manager.get_sqlite_sessionmaker(db_path=str(path))() as session:
        return await agent_schema_status(session)


def _sql(path, statement):
    with sqlite3.connect(path) as connection:
        connection.execute(statement)


@pytest.fixture
async def migrated(tmp_path):
    path = tmp_path / "agents.db"
    await migrate_async("agents", uri=f"sqlite:///{path}")
    return path


async def test_a_migrated_database_is_current(migrated):
    status = await _status(migrated)
    assert (status.state, status.revision, status.expected) == ("current", HEAD, HEAD)
    assert status.message is None


async def test_an_older_revision_is_behind_and_names_the_command(migrated):
    _sql(migrated, "UPDATE alembic_version SET version_num = '0005'")
    status = await _status(migrated)
    assert (status.state, status.revision) == ("behind", "0005")
    assert f"expects {HEAD}" in status.message
    assert "python -m kavalai.migrate_db agents" in status.message


async def test_an_unknown_revision_is_ahead(migrated):
    _sql(migrated, "UPDATE alembic_version SET version_num = '9999'")
    status = await _status(migrated)
    assert status.state == "ahead"
    assert "Upgrade the backoffice" in status.message


async def test_an_empty_database_is_unmigrated(tmp_path):
    path = tmp_path / "empty.db"
    _sql(path, "CREATE TABLE unrelated (id INTEGER)")
    status = await _status(path)
    assert (status.state, status.revision) == ("unmigrated", None)
    assert "no Kaval.AI tables" in status.message


async def test_a_sqlite_store_without_alembic_goes_by_its_stamp(tmp_path):
    path = str(tmp_path / "store.db")
    await db_manager.init_sqlite(db_path=path)
    assert (await _status(path)).state == "current"

    _sql(path, f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION - 1}")
    behind = await _status(path)
    assert (behind.state, behind.expected) == (
        "behind",
        f"schema {SQLITE_SCHEMA_VERSION}",
    )
    assert "recreated by the application" in behind.message

    _sql(path, f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION + 1}")
    ahead = await _status(path)
    assert ahead.state == "ahead"
    assert "Upgrade the backoffice" in ahead.message


async def test_a_postgres_schema_off_the_search_path_is_read(agents_session_maker):
    # A project names its schema, and PostgreSQL does not search it by itself:
    # the version table must be read in the project's schema, not in public.
    async with agents_session_maker() as session:
        status = await agent_schema_status(session)
    assert (status.state, status.revision) == ("current", HEAD)


@pytest.fixture
async def client():
    from httpx import ASGITransport, AsyncClient

    from kavalai.backoffice.server import app

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


async def test_the_api_reports_the_status_and_explains_failing_pages(
    client, backoffice_db, migrated
):
    project = db.Project(
        id=uuid.uuid4(), name="old", db_type="sqlite", db_name=str(migrated)
    )
    backoffice_db.add(project)
    await backoffice_db.commit()
    _sql(migrated, "UPDATE alembic_version SET version_num = '0006'")
    _sql(migrated, "DROP TABLE feedback_attachments")
    _sql(migrated, "DROP TABLE feedback")

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        status = await client.get(f"/projects/{project.id}/schema-status")
        tested = await client.post(f"/projects/test-connection/{project.id}")
        feedback = await client.get(f"/projects/{project.id}/feedback")

    assert status.json()["state"] == "behind"
    assert tested.json()["schema"]["revision"] == "0006"
    assert feedback.status_code == 409
    assert "python -m kavalai.migrate_db agents" in feedback.json()["detail"]


async def test_an_unreachable_database_is_still_a_503(client, backoffice_db):
    project = db.Project(
        id=uuid.uuid4(),
        name="down",
        db_host="127.0.0.1",
        db_port=1,
        db_user="u",
        db_password="p",
        db_name="d",
    )
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        response = await client.get(f"/projects/{project.id}/schema-status")
    assert response.status_code == 503
