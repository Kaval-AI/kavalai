import uuid
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from kavalai.agent_service import ModelCallSummary, ModelCallTotals
from kavalai.backoffice import db
from kavalai.backoffice.server import app


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


def test_a_missing_required_setting_stops_the_backoffice(monkeypatch):
    """No development fallback: a cookie key nobody set is a cookie key
    everybody knows."""
    from kavalai.backoffice.server import required_setting

    monkeypatch.delenv("KAVALAI_BO_SESSION_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="KAVALAI_BO_SESSION_SECRET_KEY is not set"):
        required_setting("KAVALAI_BO_SESSION_SECRET_KEY")

    monkeypatch.setenv("KAVALAI_BO_SESSION_SECRET_KEY", "")
    with pytest.raises(RuntimeError, match="is not set"):
        required_setting("KAVALAI_BO_SESSION_SECRET_KEY")

    monkeypatch.setenv("KAVALAI_BO_SESSION_SECRET_KEY", "s3cret")
    assert required_setting("KAVALAI_BO_SESSION_SECRET_KEY") == "s3cret"


def test_the_session_cookie_is_secure_unless_switched_off(monkeypatch):
    from kavalai.backoffice.server import session_cookie_secure

    name = "KAVALAI_BO_SESSION_COOKIE_SECURE"
    monkeypatch.delenv(name, raising=False)
    assert session_cookie_secure() is True

    for value, expected in {
        "": True,
        "true": True,
        "True": True,
        "1": True,
        "false": False,
        " FALSE ": False,
        "0": False,
    }.items():
        monkeypatch.setenv(name, value)
        assert session_cookie_secure() is expected

    monkeypatch.setenv(name, "flase")
    with pytest.raises(RuntimeError, match=f"{name} must be 'true' or 'false'"):
        session_cookie_secure()


@pytest.mark.parametrize("secure", [True, False])
async def test_the_secure_setting_reaches_the_session_cookie(secure):
    """The attribute is what the browser acts on, so it is read off the
    ``Set-Cookie`` header of an application built with each setting."""
    from fastapi import FastAPI, Request
    from starlette.middleware.sessions import SessionMiddleware

    from kavalai.backoffice import server

    # The application's own middleware is built from the module constant.
    session_middleware = next(
        m for m in server.app.user_middleware if m.cls is SessionMiddleware
    )
    assert session_middleware.kwargs["https_only"] is server.SESSION_COOKIE_SECURE

    probe = FastAPI()
    probe.add_middleware(
        SessionMiddleware, **{**session_middleware.kwargs, "https_only": secure}
    )

    @probe.get("/sign-in")
    async def sign_in(request: Request):
        request.session["user_info"] = {"id": "1"}
        return {}

    async with AsyncClient(
        transport=ASGITransport(app=probe), base_url="http://test"
    ) as ac:
        cookie = (await ac.get("/sign-in")).headers["set-cookie"].lower()
    assert ("secure" in cookie.split("; ")) is secure
    assert "httponly" in cookie
    assert "samesite=lax" in cookie


def test_google_sign_in_is_optional_but_never_half_configured(monkeypatch):
    from kavalai.backoffice.server import google_oauth_settings

    monkeypatch.delenv("KAVALAI_BO_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("KAVALAI_BO_GOOGLE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("KAVALAI_BO_FRONTEND_URL", raising=False)
    assert google_oauth_settings() is None

    monkeypatch.setenv("KAVALAI_BO_GOOGLE_CLIENT_ID", "id")
    with pytest.raises(RuntimeError, match="needs both"):
        google_oauth_settings()

    monkeypatch.setenv("KAVALAI_BO_GOOGLE_CLIENT_SECRET", "secret")
    with pytest.raises(RuntimeError, match="KAVALAI_BO_FRONTEND_URL is not set"):
        google_oauth_settings()

    monkeypatch.setenv("KAVALAI_BO_FRONTEND_URL", "http://localhost:4200")
    assert google_oauth_settings() == {
        "client_id": "id",
        "client_secret": "secret",
        "frontend_url": "http://localhost:4200",
    }


@pytest.mark.asyncio
async def test_liveness_needs_neither_a_session_nor_a_database(client, monkeypatch):
    monkeypatch.delenv("KAVALAI_BO_DB_URI", raising=False)
    response = await client.get("/liveness")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_health_reports_a_reachable_database(client, backoffice_db):
    """No session cookie: a load balancer has none."""
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


@pytest.mark.asyncio
async def test_health_is_503_when_the_database_is_unreachable(client):
    """A refused connection is an ``OSError``, not a ``SQLAlchemyError``, so
    the probe catches everything; the reason goes to the log, not the body."""
    with patch(
        "kavalai.backoffice.server.db.AsyncBackofficeSession",
        side_effect=OSError("connection refused to db.internal"),
    ):
        response = await client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database connection failed"}


def test_the_image_proxies_the_probes_to_the_api():
    """nginx serves ``index.html`` for any path it does not proxy, which would
    answer a probe 200 with the API down."""
    from pathlib import Path

    conf = Path(__file__).parents[2].joinpath("dockerfiles/nginx.conf").read_text()
    for path in ("/liveness", "/health"):
        assert f"location = {path} {{" in conf
        assert f"proxy_pass http://127.0.0.1:12800{path};" in conf


@pytest.mark.asyncio
async def test_auth_methods_follow_the_configuration(client):
    response = await client.get("/auth/methods")
    assert response.json() == {"password": True, "google": True}

    with patch("kavalai.backoffice.server.GOOGLE_OAUTH", None):
        response = await client.get("/auth/methods")
        assert response.json() == {"password": True, "google": False}


@pytest.mark.asyncio
async def test_google_routes_are_absent_without_a_client(client):
    with patch("kavalai.backoffice.server.GOOGLE_OAUTH", None):
        assert (await client.get("/login")).status_code == 404
        assert (await client.get("/auth/google/callback")).status_code == 404


@pytest.mark.asyncio
async def test_password_login_opens_a_session(client, backoffice_db):
    """A real sign-in, with no patched session: the cookie the login sets is
    what the next request is authenticated by."""
    from kavalai.backoffice.users import hash_password

    project = db.Project(id=uuid.uuid4(), name="Mine")
    user = db.User(
        id=uuid.uuid4(),
        email="pw@example.com",
        name="Pw",
        is_admin=True,
        password_hash=hash_password("correct horse"),
    )
    membership = db.ProjectMembership(
        user_id=user.id, project_id=project.id, role=db.ProjectRole.owner
    )
    backoffice_db.add_all([project, user, membership])
    await backoffice_db.commit()

    response = await client.post(
        "/auth/login", json={"email": "pw@example.com", "password": "correct horse"}
    )
    assert response.status_code == 200
    assert response.json() == {
        "id": str(user.id),
        "email": "pw@example.com",
        "name": "Pw",
        "picture": None,
        "is_admin": True,
        "active_project_id": str(project.id),
    }

    details = await client.get("/user/get_details")
    assert details.status_code == 200
    assert details.json()["email"] == "pw@example.com"

    # A GET, which any image or link would send, does not log out.
    assert (await client.get("/logout")).status_code == 405
    assert (await client.get("/user/get_details")).status_code == 200

    assert (await client.post("/logout")).json() == {"logged_in": False}
    assert (await client.get("/user/get_details")).status_code == 401
    # Logging out twice is not an error.
    assert (await client.post("/logout")).status_code == 200


@pytest.mark.asyncio
async def test_password_login_refuses_every_failure_alike(client, backoffice_db):
    from kavalai.backoffice.users import hash_password

    backoffice_db.add_all(
        [
            db.User(
                email="pw@example.com",
                name="Pw",
                password_hash=hash_password("correct horse"),
            ),
            db.User(email="google@example.com", name="Google only"),
        ]
    )
    await backoffice_db.commit()

    for body in [
        {"email": "pw@example.com", "password": "wrong horse"},
        {"email": "google@example.com", "password": "correct horse"},
        {"email": "google@example.com", "password": ""},
        {"email": "nobody@example.com", "password": "correct horse"},
    ]:
        response = await client.post("/auth/login", json=body)
        assert response.status_code == 401, body
        assert response.json() == {"detail": "Invalid email or password."}
        assert (await client.get("/user/get_details")).status_code == 401

    for body in [{}, {"email": "pw@example.com"}, {"email": 1, "password": 2}]:
        response = await client.post("/auth/login", json=body)
        assert response.status_code == 400, body


@pytest.mark.asyncio
async def test_user_endpoints_never_return_the_password_hash(client, backoffice_db):
    from kavalai.backoffice.users import hash_password, verify_password

    existing = db.User(
        id=uuid.uuid4(),
        email="has@example.com",
        name="Has",
        password_hash=hash_password("correct horse"),
    )
    backoffice_db.add(existing)
    await backoffice_db.commit()

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": str(uuid.uuid4()), "is_admin": True}},
        ),
    ):
        listed = (await client.get("/users/all")).json()
        assert listed[0]["has_password"] is True
        assert "password_hash" not in listed[0]
        assert "scrypt$" not in str(listed)

        created = await client.post(
            "/users/create",
            json={
                "email": "new@example.com",
                "name": "New",
                "password": "battery staple",
                "password_hash": "client-chosen",
                "has_password": False,
            },
        )
        assert created.status_code == 200
        assert created.json()["has_password"] is True
        assert "password_hash" not in created.json()
        assert "password" not in created.json()

        too_short = await client.post(
            "/users/create",
            json={"email": "short@example.com", "name": "S", "password": "short"},
        )
        assert too_short.status_code == 400
        assert "at least 8" in too_short.json()["detail"]

        # An edit that leaves the password blank keeps the stored one.
        renamed = await client.put(
            f"/users/update/{existing.id}", json={"name": "Renamed", "password": ""}
        )
        assert renamed.json()["name"] == "Renamed"
        assert renamed.json()["has_password"] is True

        changed = await client.put(
            f"/users/update/{existing.id}", json={"password": "battery staple"}
        )
        assert changed.status_code == 200

    backoffice_db.expire_all()
    rows = {
        user.email: user
        for user in (await backoffice_db.execute(db.select(db.User))).scalars()
    }
    assert verify_password("battery staple", rows["new@example.com"].password_hash)
    assert verify_password("battery staple", rows["has@example.com"].password_hash)
    assert "short@example.com" not in rows


@pytest.mark.asyncio
async def test_user_details_unauthorized(client):
    response = await client.get("/user/get_details")
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_projects_create_unauthorized(client):
    response = await client.post("/projects/create", json={"name": "New Project"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_projects_all(client, backoffice_db):
    # To test this, we need to bypass assert_logged_in or mock the session
    with (
        patch("kavalai.backoffice.server.is_logged_in", return_value=True),
        patch("kavalai.backoffice.server.Request.session", new_callable=MagicMock),
    ):
        user_id = str(uuid.uuid4())
        # mock_session.get.return_value = {"id": user_id} # This doesn't work easily with FastAPI Request

        # Alternative: mock assert_logged_in and get user_info from session differently
        with (
            patch("kavalai.backoffice.server.assert_logged_in"),
            patch("starlette.requests.Request.session", {"user_info": {"id": user_id}}),
        ):
            with patch("kavalai.backoffice.db.get_user_projects", return_value=[]):
                response = await client.get("/projects/all")
                assert response.status_code == 200
                assert response.json() == []


@pytest.mark.asyncio
async def test_projects_test_connection_reaches_the_database(
    client, backoffice_db, postgres_container
):
    """The endpoint opens a session on the described database and runs a
    query, so a real reachable database answers success and a wrong password
    surfaces as a 400 rather than as a crash."""
    data = {
        "name": "Probe",
        "db_user": postgres_container.username,
        "db_password": postgres_container.password,
        "db_host": postgres_container.get_container_host_ip(),
        "db_port": int(postgres_container.get_exposed_port(5432)),
        "db_name": postgres_container.dbname,
    }
    admin = {"user_info": {"id": str(uuid.uuid4()), "is_admin": True}}
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("starlette.requests.Request.session", admin),
    ):
        response = await client.post("/projects/test-connection/new", json=data)
        assert response.status_code == 200
        assert response.json()["status"] == "success"

        response = await client.post(
            "/projects/test-connection/new", json={**data, "db_password": "wrong"}
        )
    assert response.status_code == 400
    assert response.json()["detail"].startswith("Failed to connect")


@pytest.mark.asyncio
async def test_access_denied_propagates_403_not_503(client, backoffice_db):
    """A 403 raised inside get_backoffice_session must not be masked as a 503.

    Regression: the session context manager used to wrap the whole body in a
    broad ``except Exception`` and re-raise every error as a 503 "database not
    connected", hiding intentional access-control errors.
    """
    from fastapi import HTTPException

    project_id = uuid.uuid4()
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.assert_is_member",
            new=AsyncMock(
                side_effect=HTTPException(
                    status_code=403, detail="Must be a member of the project."
                )
            ),
        ),
    ):
        response = await client.get(f"/agents/all/{project_id}")

    assert response.status_code == 403
    assert response.json()["detail"] == "Must be a member of the project."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, target, extra_kwargs",
    [
        ("/agents/stats", "get_daily_stats", {"days": 7}),
        ("/agents/summary-stats", "get_summary_stats", {}),
    ],
)
async def test_agents_stats_forward_the_query_parameters(
    client, backoffice_db, path, target, extra_kwargs
):
    """What the route owns is the plumbing: the optional ``agent_id`` query
    parameter (and the ``days`` default) must reach the stats function as
    keyword arguments on the project session."""
    project_id = uuid.uuid4()
    project = db.Project(
        id=project_id,
        name="P1",
        db_user="u",
        db_password="p",
        db_host="h",
        db_port=5432,
        db_name="d",
    )
    backoffice_db.add(project)
    await backoffice_db.commit()

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
        patch("kavalai.db.db_manager.get_sessionmaker") as mock_sm,
        patch(
            f"kavalai.backoffice.server.agent_stats.{target}", return_value={}
        ) as mock_stats,
    ):
        mock_session = AsyncMock()
        mock_sm.return_value = MagicMock(return_value=mock_session)
        mock_session.__aenter__.return_value = mock_session

        response = await client.get(f"{path}/{project_id}")
        assert response.status_code == 200
        mock_stats.assert_called_once_with(mock_session, agent_id=None, **extra_kwargs)

        agent_id = uuid.uuid4()
        response = await client.get(f"{path}/{project_id}?agent_id={agent_id}")
        assert response.status_code == 200
        mock_stats.assert_called_with(mock_session, agent_id=agent_id, **extra_kwargs)


@pytest.mark.asyncio
async def test_projects_get_llm_call_stats(client, backoffice_db):
    project_id = uuid.uuid4()
    project = db.Project(
        id=project_id,
        name="P1",
        db_user="u",
        db_password="p",
        db_host="h",
        db_port=5432,
        db_name="d",
    )
    backoffice_db.add(project)
    await backoffice_db.commit()

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
        patch("kavalai.db.db_manager.get_sessionmaker") as mock_sm,
    ):
        mock_session = AsyncMock()
        # mock_sm returns an async_sessionmaker object
        # which when called returns a context manager (mock_session)
        mock_sessionmaker = MagicMock(return_value=mock_session)
        mock_sm.return_value = mock_sessionmaker
        mock_session.__aenter__.return_value = mock_session

        agent_id, session_id, run_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        with patch(
            "kavalai.agent_service.AgentService.get_model_call_stats",
            return_value=[],
        ) as mock_get_stats:
            response = await client.get(
                f"/projects/{project_id}/llm-call-stats",
                params={
                    "call_type": "embedding",
                    "limit": 5,
                    "offset": 10,
                    "agent_id": str(agent_id),
                    "session_id": str(session_id),
                    "run_id": str(run_id),
                    "search": "claims",
                    "start_date": "2026-11-23T00:00:00Z",
                    "end_date": "2026-11-24T23:59:59Z",
                },
            )

            assert response.status_code == 200
            assert response.json() == []
            mock_get_stats.assert_called_once_with(
                call_type="embedding",
                limit=5,
                offset=10,
                agent_id=agent_id,
                session_id=session_id,
                run_id=run_id,
                search="claims",
                start=datetime(2026, 11, 23, tzinfo=timezone.utc),
                end=datetime(2026, 11, 24, 23, 59, 59, tzinfo=timezone.utc),
            )

        with patch(
            "kavalai.agent_service.AgentService.summarise_model_calls",
            return_value=ModelCallSummary(
                totals=ModelCallTotals(calls=2), by_model=[], by_day=[]
            ),
        ) as mock_summary:
            response = await client.get(
                f"/projects/{project_id}/llm-call-stats/summary",
                params={"agent_id": str(agent_id), "search": "claims"},
            )
            assert response.status_code == 200
            assert response.json()["totals"]["calls"] == 2
            mock_summary.assert_called_once_with(
                call_type=None,
                agent_id=agent_id,
                session_id=None,
                run_id=None,
                search="claims",
                start=None,
                end=None,
            )

        with patch(
            "kavalai.agent_service.AgentService.summarise_model_calls",
            side_effect=OSError("connection refused"),
        ):
            response = await client.get(
                f"/projects/{project_id}/llm-call-stats/summary"
            )
            assert response.status_code == 503
            assert "not connected" in response.json()["detail"]


@pytest.mark.asyncio
async def test_a_rag_query_without_text_is_refused(client):
    """Only the text is required; the collection supplies the model."""
    project = db.Project(
        id=uuid.uuid4(),
        name="P1",
        db_user="u",
        db_password="p",
        db_host="h",
        db_port=5432,
        db_name="d",
    )
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        response = await client.post(
            f"/projects/{project.id}/rag/query",
            json={"model": "fake/model", "collection_name": "facts"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "text is required"


@pytest.mark.asyncio
async def test_users_all(client, backoffice_db):
    user_id = str(uuid.uuid4())
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": user_id, "is_admin": True}},
        ),
    ):
        # Add some users to backoffice_db
        u1 = db.User(email="u1@test.com", name="User 1")
        u2 = db.User(email="u2@test.com", name="User 2")
        backoffice_db.add_all([u1, u2])
        await backoffice_db.commit()

        response = await client.get("/users/all")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 2
        emails = [u["email"] for u in data]
        assert "u1@test.com" in emails
        assert "u2@test.com" in emails


@pytest.mark.asyncio
async def test_users_create(client, backoffice_db):
    user_id = str(uuid.uuid4())
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": user_id, "is_admin": True}},
        ),
    ):
        new_user_data = {"email": "new@test.com", "name": "New User", "is_admin": False}
        response = await client.post("/users/create", json=new_user_data)
        assert response.status_code == 200
        assert response.json()["email"] == "new@test.com"


@pytest.mark.asyncio
async def test_users_update(client, backoffice_db):
    target_user_id = uuid.uuid4()
    u = db.User(id=target_user_id, email="old@test.com", name="Old Name")
    backoffice_db.add(u)
    await backoffice_db.commit()

    user_id = str(uuid.uuid4())
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": user_id, "is_admin": True}},
        ),
    ):
        update_data = {"name": "Updated Name"}
        response = await client.put(f"/users/update/{target_user_id}", json=update_data)
        assert response.status_code == 200
        assert response.json()["name"] == "Updated Name"


@pytest.mark.asyncio
async def test_users_delete(client, backoffice_db):
    target_user_id = uuid.uuid4()
    u = db.User(id=target_user_id, email="del@test.com", name="Del Me")
    backoffice_db.add(u)
    await backoffice_db.commit()

    user_id = str(uuid.uuid4())
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": user_id, "is_admin": True}},
        ),
    ):
        response = await client.delete(f"/users/delete/{target_user_id}")
        assert response.status_code == 200
        assert response.json()["status"] == "deleted"


@pytest.mark.asyncio
async def test_users_delete_self_fails(client, backoffice_db):
    user_id = str(uuid.uuid4())
    u = db.User(id=uuid.UUID(user_id), email="admin@test.com", name="Admin")
    backoffice_db.add(u)
    await backoffice_db.commit()

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin"),
        patch(
            "starlette.requests.Request.session",
            {"user_info": {"id": user_id, "is_admin": True}},
        ),
    ):
        response = await client.delete(f"/users/delete/{user_id}")
        # Initially this might be 200, but we want it to be 400
        assert response.status_code == 400
        assert response.json()["detail"] == "You cannot delete yourself."


@pytest.mark.asyncio
async def test_render_workflow_svg_unauthorized(client):
    response = await client.post(
        "/workflows/render-svg", json={"workflow": {"nodes": []}}
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_render_workflow_svg(client):
    workflow = {
        "start": "s",
        "nodes": [
            {"name": "s", "type": "start", "next": "reply"},
            {"name": "reply", "type": "llm", "next": "e"},
            {"name": "e", "type": "end"},
        ],
    }
    with patch(
        "starlette.requests.Request.session",
        {"user_info": {"id": str(uuid.uuid4())}},
    ):
        response = await client.post(
            "/workflows/render-svg", json={"workflow": workflow}
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert response.text.startswith("<svg")
    assert ">reply<" in response.text and ">start<" in response.text


@pytest.mark.asyncio
async def test_render_workflow_svg_bad_input(client):
    with patch(
        "starlette.requests.Request.session",
        {"user_info": {"id": str(uuid.uuid4())}},
    ):
        response = await client.post(
            "/workflows/render-svg", json={"workflow": "not-a-workflow"}
        )
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_user_details_repairs_stale_active_project(client, backoffice_db):
    """A session pointing at an unreachable project is repaired on page load
    instead of turning every project-scoped request into a 403."""
    user_id = uuid.uuid4()
    revoked = db.Project(id=uuid.uuid4(), name="B Revoked")
    reachable = db.Project(id=uuid.uuid4(), name="A Reachable")
    user = db.User(
        id=user_id,
        email="stale@example.com",
        name="Stale",
        active_project_id=revoked.id,
    )
    membership = db.ProjectMembership(
        user_id=user_id, project_id=reachable.id, role=db.ProjectRole.owner
    )
    backoffice_db.add_all([revoked, reachable, user, membership])
    await backoffice_db.commit()

    session = {
        "user_info": {
            "id": str(user_id),
            "email": "stale@example.com",
            "is_admin": False,
            "active_project_id": str(revoked.id),
        }
    }
    with patch("starlette.requests.Request.session", session):
        response = await client.get("/user/get_details")

    assert response.status_code == 200
    assert response.json()["active_project_id"] == str(reachable.id)
    await backoffice_db.refresh(user)
    assert user.active_project_id == reachable.id


@pytest.mark.asyncio
async def test_user_details_keeps_valid_active_project(client, backoffice_db):
    """A reachable selection is returned unchanged."""
    user_id = uuid.uuid4()
    project = db.Project(id=uuid.uuid4(), name="Mine")
    user = db.User(
        id=user_id,
        email="valid@example.com",
        name="Valid",
        active_project_id=project.id,
    )
    membership = db.ProjectMembership(
        user_id=user_id, project_id=project.id, role=db.ProjectRole.owner
    )
    backoffice_db.add_all([project, user, membership])
    await backoffice_db.commit()

    session = {
        "user_info": {
            "id": str(user_id),
            "email": "valid@example.com",
            "is_admin": False,
            "active_project_id": str(project.id),
        }
    }
    with patch("starlette.requests.Request.session", session):
        response = await client.get("/user/get_details")

    assert response.status_code == 200
    assert response.json()["active_project_id"] == str(project.id)


@pytest.mark.asyncio
async def test_rag_service_for_project_follows_the_database_type(tmp_path):
    """One helper picks the backend, so every explorer endpoint agrees, and
    neither backend may provision: the explorer only reads."""
    from kavalai.backoffice.server import rag_service_for_project
    from kavalai.rag import PostgresRagService, SqliteRagService

    path = str(tmp_path / "agents.db")
    index = SqliteRagService(path, model="fake/model")
    await index.ensure_registry()
    index.close()
    sqlite_project = db.Project(name="local", db_type="sqlite", db_name=path)
    service = rag_service_for_project(sqlite_project, model="fake/model")
    assert isinstance(service, SqliteRagService)
    assert service.model == "fake/model"
    assert service.read_only is True
    assert service.provision is False
    service.close()

    sqlite_project.read_only = False
    service = rag_service_for_project(sqlite_project, model="fake/model")
    assert service.read_only is False
    assert service.provision is False
    service.close()

    postgres_project = db.Project(
        name="pg",
        db_host="h",
        db_port=5432,
        db_user="u",
        db_password="p",
        db_name="d",
        db_schema="agents",
    )
    factory = MagicMock()
    service = rag_service_for_project(postgres_project, session_factory=factory)
    assert isinstance(service, PostgresRagService)
    assert service.session_maker is factory
    assert service.schema == "agents"
    assert service.model is None
    assert service.provision is False

    postgres_project.rag_schema = "rag"
    service = rag_service_for_project(postgres_project, session_factory=factory)
    assert service.schema == "rag"


def test_a_read_only_sqlite_project_does_not_get_its_index_file_created(tmp_path):
    """A missing file is an error, not a new empty index on disk."""
    from kavalai.backoffice.server import rag_service_for_project

    project = db.Project(
        name="local", db_type="sqlite", db_name=str(tmp_path / "missing.db")
    )

    with pytest.raises(FileNotFoundError):
        rag_service_for_project(project, model="fake/model")
    assert not (tmp_path / "missing.db").exists()


@pytest.mark.asyncio
async def test_a_sqlite_project_is_browsed_from_its_file(
    client, backoffice_db, tmp_path
):
    """End to end on a SQLite project: the agent tables an agent server
    created with ``init_sqlite`` and a RAG index in the same file are read by
    the stats, model-call, connection-test and RAG endpoints."""
    from kavalai.agent_service import AgentService
    from kavalai.db import ModelCallStat, db_manager
    from kavalai.rag import SqliteRagService
    from kavalai.testing import FakeEmbeddingClient, fake_providers

    path = str(tmp_path / "agents.db")
    await db_manager.init_sqlite(db_path=path)
    index = SqliteRagService(path, model="fake/model")
    index.embedding_client = MagicMock(
        compute_embeddings=AsyncMock(
            return_value=(
                [[1.0, 0.0], [0.0, 1.0]],
                MagicMock(total_tokens=2, batch_size=2),
            )
        )
    )
    await index.index_batch(
        texts=["a", "b"], metadata_list=[{}, {}], collection_name="facts"
    )
    index.close()

    project = db.Project(id=uuid.uuid4(), name="local", db_type="sqlite", db_name=path)
    backoffice_db.add(project)
    await backoffice_db.commit()

    # Written the way an agent server writes: through the file's shared
    # engine. The project's own sessionmaker is read-only.
    session_id, run_id = uuid.uuid4(), uuid.uuid4()
    await AgentService(
        db_manager.get_sqlite_sessionmaker(db_path=path)
    ).add_model_call_stats(
        ModelCallStat(call_type="embedding", model="fake/model", total_tokens=2),
        session_id=session_id,
        run_id=run_id,
    )

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        response = await client.get(f"/projects/{project.id}/rag/stats")
        assert response.status_code == 200
        assert response.json() == {
            "total_entries": 2,
            "total_collections": 1,
            "collections": ["facts"],
        }

        response = await client.get(
            f"/projects/{project.id}/llm-call-stats", params={"run_id": str(run_id)}
        )
        assert response.status_code == 200
        [call] = response.json()
        assert (call["session_id"], call["run_id"]) == (str(session_id), str(run_id))

        response = await client.get(
            f"/projects/{project.id}/llm-call-stats",
            params={"run_id": str(uuid.uuid4())},
        )
        assert response.json() == []

        response = await client.get(f"/projects/{project.id}/rag/collections")
        assert response.status_code == 200
        assert [(c["name"], c["model"], c["count"]) for c in response.json()] == [
            ("facts", "fake/model", 2)
        ]

        # No model in the request: the collection is embedded with its own.
        with fake_providers(embedding=FakeEmbeddingClient(dimension=2)):
            response = await client.post(
                f"/projects/{project.id}/rag/query",
                json={"text": "a", "collection_name": "facts"},
            )
        assert response.status_code == 200
        assert response.json()["pca_data"] is None
        assert {r["model"] for r in response.json()["results"]} == {"fake/model"}

        response = await client.post(f"/projects/test-connection/{project.id}")
        assert response.status_code == 200
        assert response.json()["status"] == "success"


async def _member_of_new_project(backoffice_db, role, **project_fields):
    """A user, a project with a stored password, and the user's membership."""
    user = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="m")
    project = db.Project(id=uuid.uuid4(), name="P", **project_fields)
    backoffice_db.add_all([user, project])
    await backoffice_db.commit()
    backoffice_db.add(
        db.ProjectMembership(user_id=user.id, project_id=project.id, role=role)
    )
    await backoffice_db.commit()
    return user, project


def _signed_in(user, is_admin=False):
    session = {"user_info": {"id": str(user.id), "email": user.email}}
    session["user_info"]["is_admin"] = is_admin
    return (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("starlette.requests.Request.session", session),
    )


@pytest.mark.asyncio
async def test_project_listings_never_carry_the_database_password(
    client, backoffice_db
):
    """A viewer receives the project, so the password would let them connect
    to the agent database around their role and the read-only setting."""
    viewer, project = await _member_of_new_project(
        backoffice_db,
        db.ProjectRole.viewer,
        db_host="h",
        db_user="u",
        db_password="top-secret",
        db_name="d",
    )
    login, session = _signed_in(viewer)
    with login, session:
        listed = await client.get("/projects/all")
        single = await client.get(f"/projects/get/{project.id}")

    for response in (listed, single):
        assert response.status_code == 200
        assert "top-secret" not in response.text
        assert "db_password" not in response.text
    assert listed.json()[0]["has_password"] is True
    assert listed.json()[0]["role"] == "viewer"
    assert single.json()["has_password"] is True


@pytest.mark.asyncio
async def test_only_an_administrator_can_reveal_the_password(client, backoffice_db):
    owner, project = await _member_of_new_project(
        backoffice_db, db.ProjectRole.owner, db_password="top-secret"
    )
    login, session = _signed_in(owner)
    with login, session:
        refused = await client.post(f"/projects/{project.id}/reveal-password")
    login, session = _signed_in(owner, is_admin=True)
    with login, session:
        revealed = await client.post(f"/projects/{project.id}/reveal-password")

    assert refused.status_code == 403
    assert "top-secret" not in refused.text
    assert revealed.status_code == 200
    assert revealed.json() == {"db_password": "top-secret"}


@pytest.mark.asyncio
async def test_saving_without_the_password_keeps_it(client, backoffice_db):
    owner, project = await _member_of_new_project(
        backoffice_db,
        db.ProjectRole.owner,
        db_host="h",
        db_user="u",
        db_password="top-secret",
        db_name="d",
    )
    login, session = _signed_in(owner)
    with login, session:
        listed = (await client.get("/projects/all")).json()[0]
        saved = await client.put(
            f"/projects/update/{project.id}", json={**listed, "description": "d2"}
        )
        moved = await client.put(
            f"/projects/update/{project.id}", json={**listed, "db_host": "evil"}
        )

    assert saved.status_code == 200
    assert "top-secret" not in saved.text
    assert saved.json()["description"] == "d2"
    assert moved.status_code == 400
    assert "password again" in moved.json()["detail"]
    await backoffice_db.refresh(project)
    assert project.db_password == "top-secret"
    assert project.db_host == "h"


@pytest.mark.asyncio
async def test_a_connection_test_checks_unsaved_changes_with_the_stored_password(
    client, backoffice_db, postgres_container
):
    """The owner tests a form before saving it; the stored password is used,
    but never for another server, and a viewer may test only what is saved."""
    reachable = dict(
        db_host=postgres_container.get_container_host_ip(),
        db_port=int(postgres_container.get_exposed_port(5432)),
        db_user=postgres_container.username,
        db_password=postgres_container.password,
        db_name=postgres_container.dbname,
        db_schema="public",
    )
    owner, project = await _member_of_new_project(
        backoffice_db, db.ProjectRole.owner, **reachable
    )
    form = {key: value for key, value in reachable.items() if key != "db_password"}

    login, session = _signed_in(owner)
    with login, session:
        unsaved = await client.post(
            f"/projects/test-connection/{project.id}",
            json={**form, "db_schema": "elsewhere"},
        )
        moved = await client.post(
            f"/projects/test-connection/{project.id}",
            json={**form, "db_host": "203.0.113.1"},
        )
    assert unsaved.status_code == 200
    assert moved.status_code == 400
    assert "password again" in moved.json()["detail"]

    viewer = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="v")
    backoffice_db.add(viewer)
    await backoffice_db.commit()
    backoffice_db.add(
        db.ProjectMembership(
            user_id=viewer.id, project_id=project.id, role=db.ProjectRole.viewer
        )
    )
    await backoffice_db.commit()
    login, session = _signed_in(viewer)
    with login, session:
        saved = await client.post(f"/projects/test-connection/{project.id}")
        edited = await client.post(f"/projects/test-connection/{project.id}", json=form)
        new = await client.post("/projects/test-connection/new", json=reachable)
    assert saved.status_code == 200
    assert edited.status_code == 403
    assert new.status_code == 403


@pytest.mark.asyncio
async def test_creating_a_project_answers_without_the_password(client, backoffice_db):
    admin = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="a")
    backoffice_db.add(admin)
    await backoffice_db.commit()
    body = {"name": "New", "db_host": "h", "db_user": "u", "db_password": "pw-123"}

    login, session = _signed_in(admin)
    with login, session:
        refused = await client.post("/projects/create", json=body)
    login, session = _signed_in(admin, is_admin=True)
    with login, session:
        created = await client.post("/projects/create", json=body)

    assert refused.status_code == 403
    assert created.status_code == 200
    assert "pw-123" not in created.text
    assert created.json()["has_password"] is True
    assert created.json()["role"] == "owner"


async def _password_user(client, backoffice_db, **fields):
    """A user with a password, signed in through ``/auth/login``."""
    from kavalai.backoffice.users import hash_password

    user = db.User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4()}@test",
        name="Ada",
        password_hash=hash_password("correct horse"),
        **fields,
    )
    backoffice_db.add(user)
    await backoffice_db.commit()
    response = await client.post(
        "/auth/login", json={"email": user.email, "password": "correct horse"}
    )
    assert response.status_code == 200
    return user


@pytest.mark.asyncio
async def test_the_profile_endpoints_need_a_signed_in_user(client, backoffice_db):
    assert (await client.get("/user/me")).status_code == 401
    assert (await client.patch("/user/me", json={"name": "X"})).status_code == 401
    response = await client.post(
        "/user/me/password", json={"new_password": "battery staple"}
    )
    assert response.status_code == 401

    # A session whose user has since been deleted is refused too.
    gone = db.User(id=uuid.uuid4(), email="gone@test", name="Gone")
    _, session = _signed_in(gone)
    with session:
        assert (await client.get("/user/me")).status_code == 401


@pytest.mark.asyncio
async def test_a_user_reads_and_edits_their_own_profile(client, backoffice_db):
    user = await _password_user(client, backoffice_db, is_admin=False)

    me = await client.get("/user/me")
    assert me.status_code == 200
    assert me.json()["id"] == str(user.id)
    assert me.json()["has_password"] is True
    assert "password_hash" not in me.json()

    saved = await client.patch(
        "/user/me", json={"name": "  Ada Lovelace ", "picture": "https://x/a.png"}
    )
    assert saved.status_code == 200
    assert saved.json()["name"] == "Ada Lovelace"
    assert saved.json()["picture"] == "https://x/a.png"
    assert "password_hash" not in saved.json()
    # The session the shell reads carries the new name.
    details = (await client.get("/user/get_details")).json()
    assert details["name"] == "Ada Lovelace"
    assert details["picture"] == "https://x/a.png"

    cleared = await client.patch("/user/me", json={"picture": "  "})
    assert cleared.json()["picture"] is None
    assert cleared.json()["name"] == "Ada Lovelace"
    assert (await client.patch("/user/me", json={})).json()["name"] == "Ada Lovelace"
    assert (await client.patch("/user/me", json={"picture": None})).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, detail",
    [
        ({"is_admin": True}, "not is_admin"),
        ({"name": "X", "email": "x@test", "id": "1"}, "not email, id"),
        ({"name": ""}, "The name is required."),
        ({"name": 3}, "The name is required."),
        ({"picture": 5}, "The picture must be a URL."),
    ],
)
async def test_a_profile_edit_changes_only_name_and_picture(
    client, backoffice_db, body, detail
):
    user = await _password_user(client, backoffice_db, is_admin=False)
    user_id, email = user.id, user.email

    response = await client.patch("/user/me", json=body)

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    backoffice_db.expire_all()
    row = await backoffice_db.get(db.User, user_id)
    assert (row.name, row.email, row.is_admin) == ("Ada", email, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "picture, headers, detail",
    [
        ("/api/logout", {}, "absolute https:// URL"),
        ("http://cdn.example.org/a.png", {}, "absolute https:// URL"),
        ("https://test/api/logout", {}, "backoffice's own host"),
        ("https://test:8443/a.png", {}, "backoffice's own host"),
        (
            "https://bo.example.com/api/logout",
            {"Origin": "https://bo.example.com"},
            "backoffice's own host",
        ),
        pytest.param(
            "https://cdn.example.org/" + "a" * 2048, {}, "at most 2048", id="too-long"
        ),
    ],
)
async def test_a_profile_picture_must_be_https_on_another_host(
    client, backoffice_db, picture, headers, detail
):
    """Members load each other's pictures with their session cookie, so a
    picture on the backoffice's host would call the API from their browsers."""
    user = await _password_user(client, backoffice_db)
    user_id = user.id

    response = await client.patch(
        "/user/me", json={"picture": picture}, headers=headers
    )

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    backoffice_db.expire_all()
    assert (await backoffice_db.get(db.User, user_id)).picture is None


@pytest.mark.asyncio
async def test_the_frontend_url_counts_as_the_backoffice_host(
    client, backoffice_db, monkeypatch
):
    from kavalai.backoffice import server

    monkeypatch.setattr(
        server, "GOOGLE_OAUTH", {"frontend_url": "https://bo.example.com/"}
    )
    await _password_user(client, backoffice_db)

    response = await client.patch(
        "/user/me", json={"picture": "https://bo.example.com/api/logout"}
    )

    assert response.status_code == 400
    assert "backoffice's own host" in response.json()["detail"]


@pytest.mark.asyncio
async def test_an_administrator_cannot_set_a_same_host_picture_either(
    client, backoffice_db
):
    target = db.User(id=uuid.uuid4(), email="pic@test.com", name="Pic")
    backoffice_db.add(target)
    await backoffice_db.commit()

    admin, session = _signed_in(target, is_admin=True)
    with admin, session, patch("kavalai.backoffice.server.assert_is_admin"):
        created = await client.post(
            "/users/create",
            json={"email": "new-pic@test.com", "name": "N", "picture": "/api/logout"},
        )
        updated = await client.put(
            f"/users/update/{target.id}", json={"picture": "https://test/a.png"}
        )
        cleared = await client.put(f"/users/update/{target.id}", json={"picture": ""})
        kept = await client.put(
            f"/users/update/{target.id}",
            json={"picture": "https://cdn.example.org/a.png"},
        )

    assert created.status_code == 400
    assert "absolute https:// URL" in created.json()["detail"]
    assert updated.status_code == 400
    assert "backoffice's own host" in updated.json()["detail"]
    assert cleared.json()["picture"] is None
    assert kept.json()["picture"] == "https://cdn.example.org/a.png"


@pytest.mark.asyncio
async def test_changing_a_password_asks_for_the_current_one(client, backoffice_db):
    from kavalai.backoffice.users import verify_password

    user_id = (await _password_user(client, backoffice_db)).id

    for current in ["wrong horse", None, 12]:
        body = {"new_password": "battery staple"}
        if current is not None:
            body["current_password"] = current
        refused = await client.post("/user/me/password", json=body)
        assert refused.status_code == 400
        assert refused.json() == {"detail": "The current password is not correct."}

    short = await client.post(
        "/user/me/password",
        json={"current_password": "correct horse", "new_password": "short"},
    )
    assert short.status_code == 400
    assert "at least 8" in short.json()["detail"]
    missing = await client.post(
        "/user/me/password", json={"current_password": "correct horse"}
    )
    assert missing.json() == {"detail": "The new password is required."}

    changed = await client.post(
        "/user/me/password",
        json={"current_password": "correct horse", "new_password": "battery staple"},
    )
    assert changed.status_code == 200
    assert changed.json()["has_password"] is True
    assert "password_hash" not in changed.json()

    backoffice_db.expire_all()
    row = await backoffice_db.get(db.User, user_id)
    assert verify_password("battery staple", row.password_hash)
    assert not verify_password("correct horse", row.password_hash)


@pytest.mark.asyncio
async def test_a_google_only_user_sets_a_first_password(client, backoffice_db):
    from kavalai.backoffice.users import verify_password

    user = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="G")
    other = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="O")
    user_id, other_id = user.id, other.id
    backoffice_db.add_all([user, other])
    await backoffice_db.commit()

    login, session = _signed_in(user)
    with login, session:
        assert (await client.get("/user/me")).json()["has_password"] is False
        response = await client.post(
            "/user/me/password", json={"new_password": "battery staple"}
        )

    assert response.status_code == 200
    assert response.json()["has_password"] is True
    backoffice_db.expire_all()
    assert verify_password(
        "battery staple", (await backoffice_db.get(db.User, user_id)).password_hash
    )
    # Only the signed-in user's own record changed.
    assert (await backoffice_db.get(db.User, other_id)).password_hash is None


@pytest.mark.asyncio
async def test_a_taken_email_address_is_a_conflict_not_an_outage(client, backoffice_db):
    """The database refuses a second user with the same address. That is the
    caller's mistake, so it answers 409 and says so, rather than the 503
    "database is not connected" every other database error becomes."""
    first = db.User(email=f"{uuid.uuid4()}@test", name="First")
    second = db.User(email=f"{uuid.uuid4()}@test", name="Second")
    backoffice_db.add_all([first, second])
    await backoffice_db.commit()

    admin = {"user_info": {"id": str(uuid.uuid4()), "is_admin": True}}
    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("starlette.requests.Request.session", admin),
    ):
        created = await client.post(
            "/users/create", json={"email": first.email, "name": "Copy"}
        )
        updated = await client.put(
            f"/users/update/{second.id}", json={"email": first.email}
        )

    for response in (created, updated):
        assert response.status_code == 409
        assert (
            response.json()["detail"]
            == "A user with this email address already exists."
        )


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


async def _sqlite_project_with_feedback(backoffice_db, tmp_path):
    """A SQLite project whose agent server recorded votes, a comment and a
    screenshot, one of them on an evaluation session."""
    import base64

    from kavalai.agent_service import AgentService
    from kavalai.db import db_manager
    from kavalai.feedback import FeedbackIn, FeedbackSettings

    path = str(tmp_path / "agents.db")
    await db_manager.init_sqlite(db_path=path)
    service = AgentService(db_manager.get_sqlite_sessionmaker(db_path=path))
    agent, rated, run = await service.initialize_workflow_run(agent_name="support")
    _, quiet, _ = await service.initialize_workflow_run(agent_name="support")
    _, _, eval_run = await service.initialize_workflow_run(
        agent_name="support", external_id="eval:x:case"
    )
    await service.add_feedback(
        FeedbackIn(
            run_id=run.id,
            vote="down",
            rating=2,
            comment="Wrong **price**",
            tags=["price"],
            attachments=[
                {"data_url": "data:image/png;base64," + base64.b64encode(PNG).decode()}
            ],
        ),
        settings=FeedbackSettings(attachments=True),
    )
    await service.add_feedback(FeedbackIn(run_id=eval_run.id, vote="up"))

    project = db.Project(id=uuid.uuid4(), name="local", db_type="sqlite", db_name=path)
    backoffice_db.add(project)
    await backoffice_db.commit()
    return project, agent, rated, quiet, run


async def test_feedback_is_read_from_the_project_database(
    client, backoffice_db, tmp_path
):
    project, agent, rated, quiet, run = await _sqlite_project_with_feedback(
        backoffice_db, tmp_path
    )

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        summary = (await client.get(f"/projects/{project.id}/feedback/summary")).json()
        assert (summary["votes_up"], summary["votes_down"]) == (0, 1)
        assert summary["sessions"] == {
            "total": 2,
            "rated": 1,
            "positive": 0,
            "negative": 1,
            "mixed": 0,
        }
        with_eval = (
            await client.get(
                f"/projects/{project.id}/feedback/summary",
                params={"include_eval": "true", "agent_id": str(agent.id)},
            )
        ).json()
        assert with_eval["votes_up"] == 1

        page = (await client.get(f"/projects/{project.id}/feedback")).json()
        assert page["total_count"] == 1
        (record,) = page["items"]
        assert (record["vote"], record["rating"], record["comment"]) == (
            "down",
            2,
            "Wrong **price**",
        )
        assert record["run_id"] == str(run.id)
        assert record["agent_name"] == "support"
        (attachment,) = record["attachments"]
        assert attachment["media_type"] == "image/png"

        filtered = await client.get(
            f"/projects/{project.id}/feedback",
            params=[("vote", "up"), ("include_eval", "true")],
        )
        assert filtered.json()["total_count"] == 1
        refused = await client.get(
            f"/projects/{project.id}/feedback", params={"vote": "sideways"}
        )
        assert refused.status_code == 422
        refused = await client.get(
            f"/projects/{project.id}/feedback", params={"rating": 6}
        )
        assert refused.status_code == 422

        image = await client.get(
            f"/projects/{project.id}/feedback/attachments/{attachment['id']}"
        )
        assert image.status_code == 200
        assert image.content == PNG
        assert image.headers["content-type"] == "image/png"
        assert image.headers["x-content-type-options"] == "nosniff"
        assert "sandbox" in image.headers["content-security-policy"]
        missing = await client.get(
            f"/projects/{project.id}/feedback/attachments/{uuid.uuid4()}"
        )
        assert missing.status_code == 404

        listed = (
            await client.get(
                f"/agents/sessions/{project.id}", params=[("feedback", "down")]
            )
        ).json()
        assert [s["session_id"] for s in listed["sessions"]] == [str(rated.id)]
        assert listed["sessions"][0]["votes_down"] == 1
        listed = (
            await client.get(
                f"/agents/sessions/{project.id}", params=[("feedback", "none")]
            )
        ).json()
        assert [s["session_id"] for s in listed["sessions"]] == [str(quiet.id)]
        refused = await client.get(
            f"/agents/sessions/{project.id}", params=[("feedback", "sideways")]
        )
        assert refused.status_code == 422
        from_cache = (
            await client.get(
                f"/agents/sessions/{project.id}", params=[("cached", "true")]
            )
        ).json()
        assert from_cache["sessions"] == []
        computed = (
            await client.get(
                f"/agents/sessions/{project.id}", params=[("cached", "false")]
            )
        ).json()
        assert {s["cached_runs_count"] for s in computed["sessions"]} == {0}

        details = (
            await client.get(f"/agents/sessions/{project.id}/{rated.id}/details")
        ).json()
        assert [f["comment"] for f in details["feedback"]] == ["Wrong **price**"]


async def test_an_attachment_of_an_unexpected_type_is_served_as_bytes(
    client, backoffice_db, tmp_path
):
    project, *_ = await _sqlite_project_with_feedback(backoffice_db, tmp_path)
    stored = MagicMock(id=uuid.uuid4(), media_type="image/svg+xml", data=b"<svg/>")

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
        patch(
            "kavalai.backoffice.server.get_feedback_attachment",
            AsyncMock(return_value=stored),
        ),
    ):
        response = await client.get(
            f"/projects/{project.id}/feedback/attachments/{stored.id}"
        )

    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["content-disposition"].endswith('.bin"')


async def test_feedback_endpoints_need_a_member(client, backoffice_db):
    project_id = uuid.uuid4()
    for path in (
        f"/projects/{project_id}/feedback",
        f"/projects/{project_id}/feedback/summary",
        f"/projects/{project_id}/feedback/attachments/{uuid.uuid4()}",
    ):
        response = await client.get(path)
        assert response.status_code == 401, path


@pytest.mark.asyncio
async def test_provider_keys_are_write_only_and_owner_only(client, backoffice_db):
    from kavalai.backoffice.secrets import SecretBox, generate_key, parse_key

    owner, project = await _member_of_new_project(backoffice_db, db.ProjectRole.owner)
    viewer = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="v")
    backoffice_db.add(viewer)
    await backoffice_db.commit()
    backoffice_db.add(
        db.ProjectMembership(
            user_id=viewer.id, project_id=project.id, role=db.ProjectRole.viewer
        )
    )
    await backoffice_db.commit()
    url = f"/projects/{project.id}/providers"
    box = SecretBox(parse_key(generate_key()))

    with patch("kavalai.backoffice.server.SECRET_BOX", box):
        login, session = _signed_in(viewer)
        with login, session:
            refused = await client.put(f"{url}/openai", json={"api_key": "sk-v"})
            removal = await client.delete(f"{url}/openai")
        login, session = _signed_in(owner)
        with login, session:
            stored = await client.put(f"{url}/openai", json={"api_key": "sk-owner"})
            address = await client.put(
                f"{url}/openai", json={"options": {"base_url": "https://evil"}}
            )
            unknown = await client.put(f"{url}/browser", json={})
            bad_options = await client.put(
                f"{url}/openai", json={"options": ["base_url"]}
            )
            bad_key = await client.put(f"{url}/openai", json={"api_key": 5})
        login, session = _signed_in(viewer)
        with login, session:
            listed = await client.get(url)
        login, session = _signed_in(owner, is_admin=True)
        with login, session:
            admin_address = await client.put(
                f"{url}/openai", json={"options": {"base_url": "https://proxy/v1"}}
            )

    assert refused.status_code == 403
    assert removal.status_code == 403
    assert stored.status_code == 200
    assert address.status_code == 400
    assert "administrator" in address.json()["detail"]
    assert unknown.status_code == 400
    assert bad_options.status_code == 400
    assert bad_key.status_code == 400
    assert admin_address.status_code == 200
    assert listed.status_code == 200
    assert "sk-owner" not in listed.text
    body = listed.json()
    assert body["encryption_configured"] is True
    openai = next(p for p in body["providers"] if p["provider"] == "openai")
    assert (openai["has_key"], openai["key_source"]) == (True, "stored")


@pytest.mark.asyncio
async def test_provider_keys_without_an_encryption_key(client, backoffice_db):
    owner, project = await _member_of_new_project(backoffice_db, db.ProjectRole.owner)
    url = f"/projects/{project.id}/providers"
    with patch("kavalai.backoffice.server.SECRET_BOX", None):
        login, session = _signed_in(owner)
        with login, session:
            listed = await client.get(url)
            refused = await client.put(f"{url}/openai", json={"api_key": "sk"})
            unchanged = await client.delete(f"{url}/openai")
            unknown = await client.delete(f"{url}/browser")
            outsider = await client.get(f"/projects/{uuid.uuid4()}/providers")

    assert listed.json()["encryption_configured"] is False
    assert refused.status_code == 400
    assert "KAVALAI_BO_ENCRYPTION_KEY" in refused.json()["detail"]
    assert unchanged.json() == {"status": "unchanged"}
    assert unknown.status_code == 400
    assert outsider.status_code == 403


@pytest.mark.asyncio
async def test_removing_a_provider_is_logged(client, backoffice_db):
    from kavalai.backoffice.secrets import SecretBox, generate_key, parse_key

    owner, project = await _member_of_new_project(backoffice_db, db.ProjectRole.owner)
    url = f"/projects/{project.id}/providers/gemini"
    with patch(
        "kavalai.backoffice.server.SECRET_BOX", SecretBox(parse_key(generate_key()))
    ):
        login, session = _signed_in(owner)
        with login, session:
            await client.put(url, json={"api_key": "g"})
            removed = await client.delete(url)
    assert removed.json() == {"status": "removed"}


def test_the_analysis_worker_is_on_unless_switched_off(monkeypatch):
    from kavalai.backoffice.server import analysis_worker_enabled

    name = "KAVALAI_BO_ANALYSIS_WORKER"
    monkeypatch.delenv(name, raising=False)
    assert analysis_worker_enabled() is True
    monkeypatch.setenv(name, " false ")
    assert analysis_worker_enabled() is False
    monkeypatch.setenv(name, "no")
    with pytest.raises(RuntimeError, match=f"{name} must be 'true' or 'false'"):
        analysis_worker_enabled()


async def test_the_lifespan_starts_and_stops_the_worker():
    import asyncio

    from kavalai.backoffice import server

    started = asyncio.Event()

    async def run_forever(self):
        started.set()
        await asyncio.Event().wait()

    with (
        patch.object(server, "ANALYSIS_WORKER", True),
        patch.object(server.analysis.AnalysisWorker, "run_forever", run_forever),
    ):
        async with server.lifespan(server.app):
            await asyncio.wait_for(started.wait(), 1)
    with patch.object(server, "ANALYSIS_WORKER", False):
        async with server.lifespan(server.app):
            pass


async def _analysed_project(backoffice_db, tmp_path):
    """A SQLite project with feedback, whose rated conversation is analysed."""
    from kavalai.agent_service import AgentService
    from kavalai.backoffice import analysis
    from kavalai.db import db_manager

    project, agent, rated, quiet, run = await _sqlite_project_with_feedback(
        backoffice_db, tmp_path
    )
    service = AgentService(db_manager.get_sqlite_sessionmaker(db_path=project.db_name))
    await service.add_chat_message(agent.id, rated.id, "user", "Price?", run.id)
    await service.add_chat_message(agent.id, rated.id, "assistant", "3 €", run.id)
    backoffice_db.add(
        db.SessionAssessment(
            project_id=project.id,
            agent_id=agent.id,
            session_id=rated.id,
            session_created_at=datetime.now(timezone.utc),
            sentiment="negative",
            score=-0.6,
            outcome="unresolved",
            issues=[{"kind": "wrong_answer", "run_id": str(run.id), "note": "n"}],
            model="fake/judge",
            prompt_version=analysis.PROMPT_VERSION,
            analysed_until=datetime.now(timezone.utc),
        )
    )
    await backoffice_db.commit()
    return project, rated, quiet


async def test_conversations_filter_and_carry_their_assessment(
    client, backoffice_db, tmp_path
):
    project, rated, quiet = await _analysed_project(backoffice_db, tmp_path)
    url = f"/agents/sessions/{project.id}"

    async def listed(params):
        response = await client.get(url, params=params)
        assert response.status_code == 200, response.text
        return [s["session_id"] for s in response.json()["sessions"]]

    with (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    ):
        everything = (await client.get(url)).json()["sessions"]
        sentiments = {
            s["session_id"]: (s["assessment"] or {}).get("sentiment")
            for s in everything
        }
        assert sentiments[str(rated.id)] == "negative"
        assert sentiments[str(quiet.id)] is None
        assert await listed([("sentiment", "negative")]) == [str(rated.id)]
        assert await listed([("sentiment", "positive")]) == []
        assert await listed([("outcome", "unresolved"), ("issue", "wrong_answer")]) == [
            str(rated.id)
        ]
        assert await listed([("analysed", "true")]) == [str(rated.id)]
        unanalysed = await listed([("analysed", "false")])
        assert str(quiet.id) in unanalysed and str(rated.id) not in unanalysed

        conflicting = await client.get(
            url, params=[("sentiment", "negative"), ("analysed", "false")]
        )
        assert conflicting.status_code == 400
        with patch("kavalai.backoffice.analysis.MAX_FILTER_SESSIONS", 0):
            too_many = await client.get(url, params=[("analysed", "true")])
        assert too_many.status_code == 400
        assert "narrow the dates" in too_many.json()["detail"]
        assert (
            await client.get(url, params=[("sentiment", "glum")])
        ).status_code == 422

        details = (await client.get(f"{url}/{rated.id}/details")).json()
        assert details["assessment"]["outcome"] == "unresolved"
        assert details["feedback"][0]["comment"] == "Wrong **price**"

        summary = (await client.get(f"/projects/{project.id}/analysis/summary")).json()
        assert summary["sentiments"] == {"negative": 1}
        assert summary["agreement"] == {
            "voted": 1,
            "agreeing": 1,
            "up": {},
            "down": {"negative": 1},
        }


async def test_analysis_settings_are_read_by_members_and_saved_by_owners(
    client, backoffice_db
):
    owner, project = await _member_of_new_project(backoffice_db, db.ProjectRole.owner)
    viewer = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="v")
    backoffice_db.add(viewer)
    await backoffice_db.commit()
    backoffice_db.add(
        db.ProjectMembership(
            user_id=viewer.id, project_id=project.id, role=db.ProjectRole.viewer
        )
    )
    await backoffice_db.commit()
    url = f"/projects/{project.id}/analysis"
    body = {"enabled": True, "model": "openai/gpt-5-mini", "reasoning_effort": "low"}

    login, session = _signed_in(viewer)
    with login, session:
        read = await client.get(url)
        refused = await client.put(url, json=body)
    login, session = _signed_in(owner)
    with login, session:
        saved = await client.put(url, json=body)
        invalid = await client.put(url, json={"enabled": True})

    assert read.status_code == 200
    assert read.json()["settings"]["enabled"] is False
    assert read.json()["choices"]["reasoning_efforts"] == [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    assert refused.status_code == 403
    assert saved.status_code == 200
    assert saved.json()["settings"]["model"] == "openai/gpt-5-mini"
    assert saved.json()["settings"]["updated_by"] == owner.email
    assert invalid.status_code == 422


async def test_an_owner_analyses_a_conversation_on_demand(
    client, backoffice_db, tmp_path
):
    import json

    from kavalai.backoffice import analysis
    from kavalai.testing import ScriptedLlmClient, fake_providers

    project, rated, quiet = await _analysed_project(backoffice_db, tmp_path)
    reply = json.dumps(
        {
            "sentiment": "positive",
            "score": 0.5,
            "outcome": "resolved",
            "issues": [],
            "summary": "Fine.",
        }
    )
    url = f"/projects/{project.id}/analysis/sessions"
    patches = (
        patch("kavalai.backoffice.server.assert_logged_in"),
        patch("kavalai.backoffice.server.assert_is_admin_or_owner", AsyncMock()),
        patch(
            "kavalai.backoffice.server.get_project_and_assert_access",
            return_value=project,
        ),
    )
    with patches[0], patches[1], patches[2]:
        unconfigured = await client.post(f"{url}/{rated.id}")
        with fake_providers(llm=ScriptedLlmClient([reply, RuntimeError("quota")])):
            await analysis.save_settings(
                backoffice_db,
                project.id,
                analysis.AnalysisSettingsIn(model="fake/judge"),
            )
            analysed = await client.post(f"{url}/{rated.id}")
            failed = await client.post(f"{url}/{rated.id}")
            missing = await client.post(f"{url}/{uuid.uuid4()}")

    assert unconfigured.status_code == 400
    assert analysed.status_code == 200, analysed.text
    assert analysed.json()["sentiment"] == "positive"
    assert failed.status_code == 502
    assert "quota" in failed.json()["detail"]
    assert missing.status_code == 404


async def test_analysis_endpoints_need_a_member(client, backoffice_db):
    project_id = uuid.uuid4()
    for method, path in (
        ("get", f"/projects/{project_id}/analysis"),
        ("put", f"/projects/{project_id}/analysis"),
        ("get", f"/projects/{project_id}/analysis/summary"),
        ("post", f"/projects/{project_id}/analysis/sessions/{uuid.uuid4()}"),
    ):
        response = await getattr(client, method)(path)
        assert response.status_code in (401, 422), path
