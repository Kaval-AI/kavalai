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

import asyncio
import base64
import json
import os
import pickle
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

import numpy as np
from loguru import logger
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

try:
    import uvicorn
    from authlib.integrations.starlette_client import OAuth
    from fastapi import Body, FastAPI, HTTPException, Query, Request, status
    from sse_starlette.sse import EventSourceResponse
    from starlette.middleware.sessions import SessionMiddleware
    from starlette.responses import JSONResponse, RedirectResponse, Response
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
except ImportError as exc:
    raise ImportError(
        f"The backoffice requires the optional '{exc.name}' package. "
        'Install it with: pip install "kavalai[runtime,backoffice]"'
    ) from exc

from kavalai import stats as agent_stats
from kavalai.agent_service import (
    AgentService,
    get_feedback_attachment,
    list_feedback,
    summarise_feedback,
)
from kavalai.backoffice import db
from kavalai.backoffice import analysis
from kavalai.backoffice import providers as provider_keys
from kavalai.backoffice import sessions as agent_sessions
from kavalai.backoffice.db import is_member, is_owner
from kavalai.backoffice.embedding_projector import train_pca
from kavalai.backoffice.schema_status import SchemaStatus, agent_schema_status
from kavalai.backoffice.secrets import SecretBox, secret_box_from_env
from kavalai.backoffice.users import (
    hash_password,
    validate_password,
    validate_picture_url,
    verify_password,
)
from kavalai.backoffice.project_service import (
    ProjectService,
    connection_fields,
    merged_project,
    project_fields,
    public_project,
    project_rag_schema,
    project_read_only,
    project_sessionmaker,
)
from kavalai.crud import delete, get_all, get_one, insert, select, update
from kavalai.db import Agent, db_manager
from kavalai.feedback import FEEDBACK_MEDIA_TYPES, FeedbackPage, FeedbackSummary
from kavalai.llm_clients.streamer import StreamContent, Streamer
from kavalai.rag import CollectionRagService, PostgresRagService, SqliteRagService


def analysis_worker_enabled() -> bool:
    """Whether this process runs the analysis worker.

    On unless ``KAVALAI_BO_ANALYSIS_WORKER`` says ``false``: a deployment
    that runs several replicas may keep it to some of them, although the
    project lease already keeps two from analysing one project at once.
    """
    setting = os.environ.get("KAVALAI_BO_ANALYSIS_WORKER", "")
    value = setting.strip().lower()
    if value in ("", "true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise RuntimeError(
        f"KAVALAI_BO_ANALYSIS_WORKER must be 'true' or 'false', not {setting!r}."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = None
    if ANALYSIS_WORKER:
        worker = analysis.AnalysisWorker(
            db.AsyncBackofficeSession, project_sessionmaker, box=SECRET_BOX
        )
        task = asyncio.create_task(worker.run_forever())
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(lifespan=lifespan)
ANALYSIS_WORKER = analysis_worker_enabled()

# Sessions recorded by evaluation runs; feedback figures leave them out unless
# asked, since an evaluation is not a person's opinion.
EVAL_EXTERNAL_ID_PREFIX = "eval:"

FeedbackCondition = Literal["up", "down", "any", "none", "comment", "attachment"]


@asynccontextmanager
async def get_backoffice_session():
    """
    Context manager to provide a session for the backoffice database.
    Handles connection errors gracefully.
    """
    try:
        async with db.AsyncBackofficeSession() as session:
            yield session
    except HTTPException:
        # Intentional API errors raised inside the block (e.g. a 403/404 from an
        # access check) must propagate unchanged, not be masked as a 503.
        raise
    except SQLAlchemyError as e:
        logger.error(f"Failed to connect to backoffice database: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Backoffice database is not connected. Please check your database settings.",
        )


@asynccontextmanager
async def get_project_session(project: db.Project):
    """
    Context manager to provide a session for a specific project's agent database.
    Handles connection errors gracefully.
    """
    sessionmaker = project_sessionmaker(project)
    try:
        async with sessionmaker() as session:
            yield session
    except HTTPException:
        # Let intentional API errors from inside the block propagate unchanged.
        raise
    except (SQLAlchemyError, OSError) as e:
        logger.error(f"Failed to connect to project database for {project.name}: {e}")
        outdated = await outdated_schema(project)
        if outdated is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=outdated)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database is not connected for project '{project.name}'. Please check your database settings.",
        )


async def outdated_schema(project: db.Project) -> str | None:
    """What to do when a query failed because the project's database is not at
    the backoffice's revision, or ``None`` when that is not the reason."""
    try:
        async with project_sessionmaker(project)() as session:
            return (await agent_schema_status(session)).message
    except (SQLAlchemyError, OSError):
        return None


oauth = OAuth()


def required_setting(name: str) -> str:
    """A setting the backoffice cannot run without.

    There is no development fallback on purpose: a cookie signed with a
    well-known key is a backoffice that looks as if it works right up to the
    moment it is exposed.
    """
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(
            f"{name} is not set. The backoffice needs "
            "KAVALAI_BO_SESSION_SECRET_KEY, and KAVALAI_BO_FRONTEND_URL when "
            "Google sign-in is configured — see .env.example."
        )
    return value


def google_oauth_settings() -> dict[str, str] | None:
    """The Google OAuth client, or ``None`` when Google sign-in is not configured.

    Google sign-in is optional: with neither ``KAVALAI_BO_GOOGLE_CLIENT_ID``
    nor ``KAVALAI_BO_GOOGLE_CLIENT_SECRET`` set, users sign in with a
    password only. One without the other is a mistake rather than a choice,
    and so is a client with nowhere to redirect to; both stop the start-up.
    """
    client_id = os.environ.get("KAVALAI_BO_GOOGLE_CLIENT_ID", "")
    client_secret = os.environ.get("KAVALAI_BO_GOOGLE_CLIENT_SECRET", "")
    if not client_id and not client_secret:
        return None
    if not client_id or not client_secret:
        raise RuntimeError(
            "Google sign-in needs both KAVALAI_BO_GOOGLE_CLIENT_ID and "
            "KAVALAI_BO_GOOGLE_CLIENT_SECRET; set both, or neither to sign in "
            "with passwords only."
        )
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "frontend_url": required_setting("KAVALAI_BO_FRONTEND_URL"),
    }


def session_cookie_secure() -> bool:
    """Whether the session cookie carries the ``Secure`` attribute.

    On unless ``KAVALAI_BO_SESSION_COOKIE_SECURE`` says ``false``: a browser
    then sends the cookie over HTTPS only, so a plain-HTTP request to the
    same host cannot leak it to the network. Off is for a backoffice served
    over plain HTTP, where a browser would otherwise refuse the cookie and
    nobody could sign in. A value that is neither true nor false stops the
    start-up, since a mistyped ``false`` must not be read as either.
    """
    setting = os.environ.get("KAVALAI_BO_SESSION_COOKIE_SECURE", "")
    value = setting.strip().lower()
    if value in ("", "true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise RuntimeError(
        f"KAVALAI_BO_SESSION_COOKIE_SECURE must be 'true' or 'false', not {setting!r}."
    )


# Trust X-Forwarded-* headers from the reverse proxy / Docker network.
app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

GOOGLE_OAUTH = google_oauth_settings()

if GOOGLE_OAUTH is not None:
    oauth.register(
        name="google",
        client_id=GOOGLE_OAUTH["client_id"],
        client_secret=GOOGLE_OAUTH["client_secret"],
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile"},
    )

SESSION_COOKIE_SECURE = session_cookie_secure()
if not SESSION_COOKIE_SECURE:
    logger.warning(
        "KAVALAI_BO_SESSION_COOKIE_SECURE is false: the session cookie is "
        "also sent over plain HTTP. Use this for local development only."
    )

app.add_middleware(
    SessionMiddleware,
    secret_key=required_setting("KAVALAI_BO_SESSION_SECRET_KEY"),
    same_site="lax",
    https_only=SESSION_COOKIE_SECURE,
    domain=None,  # Should be None for localhost/development
    path="/",
)


# Read at import, so a malformed key stops the start-up.
SECRET_BOX: SecretBox | None = secret_box_from_env()
if SECRET_BOX is None:
    logger.info(
        "KAVALAI_BO_ENCRYPTION_KEY is not set: provider API keys cannot be "
        "stored in the backoffice; keys from the environment still apply."
    )


def session_user_info(user: db.User) -> dict:
    """What the session cookie carries about a signed-in user."""
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.name,
        "picture": user.picture,
        "is_admin": user.is_admin,
        "active_project_id": str(user.active_project_id)
        if user.active_project_id
        else None,
    }


def public_user(user: db.User) -> dict:
    """A user as the API returns it: every column except the password hash."""
    return {
        "id": str(user.id),
        "email": user.email,
        "name": user.name,
        "is_admin": user.is_admin,
        "picture": user.picture,
        "active_project_id": str(user.active_project_id)
        if user.active_project_id
        else None,
        "has_password": user.password_hash is not None,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }


def backoffice_hosts(request: Request) -> list[str]:
    """The host names the backoffice is reached under, as far as a request shows.

    The host the request was addressed to (the nginx in front forwards
    ``Host``), the page that sent it (``Origin``) and the frontend URL that
    Google sign-in configures.
    """
    urls = [str(request.base_url), request.headers.get("origin", "")]
    if GOOGLE_OAUTH:
        urls.append(GOOGLE_OAUTH["frontend_url"])
    hosts = []
    for url in urls:
        try:
            host = urlsplit(url).hostname
        except ValueError:
            continue
        if host:
            hosts.append(host)
    return hosts


def checked_picture(value: object, request: Request) -> str | None:
    """A picture from a request body as it may be stored (see
    :func:`~kavalai.backoffice.users.validate_picture_url`); 400 otherwise."""
    if value is not None and not isinstance(value, str):
        raise HTTPException(status_code=400, detail="The picture must be a URL.")
    try:
        return validate_picture_url(value, backoffice_hosts(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def user_fields(data: dict, request: Request) -> dict:
    """The columns a create/update body may set on a user.

    ``password`` is hashed into ``password_hash`` (an empty one is left out,
    so an edit form that does not touch the password keeps it); a
    ``password_hash`` sent by the client is dropped, as is ``has_password``,
    which :func:`public_user` adds and a form may send back. ``picture`` is
    checked by :func:`checked_picture`.
    """
    fields = {
        key: value
        for key, value in data.items()
        if key not in ("password", "password_hash", "has_password")
    }
    if "picture" in data:
        fields["picture"] = checked_picture(data["picture"], request)
    password = data.get("password")
    if password:
        try:
            validate_password(password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        fields["password_hash"] = hash_password(password)
    return fields


async def authenticate_and_sync_user(user_info: dict):
    async with get_backoffice_session() as session:
        email = user_info.get("email")
        stmt = select(db.User).where(db.User.email == email)
        user = (await session.execute(stmt)).scalars().first()
        if not user:
            logger.warning(f"Unauthorized login attempt: {email}")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User not registered in the system.",
            )

        # Update picture and name
        user.name = user_info.get("name", user.name)
        user.picture = user_info.get("picture", user.picture)

        await session.commit()
        await session.refresh(user)

        # Drop an active project the user can no longer access, so the login
        # never seeds the session with an id that only yields 403s.
        await db.resolve_active_project_id(session, user.id)
        await session.refresh(user)
        return user


def is_logged_in(request: Request):
    return request.session.get("user_info") is not None


def assert_logged_in(request: Request):
    if not is_logged_in(request):
        raise HTTPException(status_code=401, detail="Unauthorized.")


def assert_is_admin(
    request: Request, detail: str = "Only administrators can do this."
) -> None:
    user_session = request.session.get("user_info")
    if not user_session.get("is_admin"):
        raise HTTPException(status_code=403, detail=detail)


async def assert_is_owner(session: db.AsyncSession, request: Request, project_id: UUID):
    if not await is_owner(
        session, UUID(request.session.get("user_info")["id"]), project_id
    ):
        raise HTTPException(status_code=403, detail="Only project owners can do this.")


async def assert_is_admin_or_owner(
    session: db.AsyncSession, request: Request, project_id: UUID
):
    if not request.session.get("user_info").get("is_admin"):
        await assert_is_owner(session, request, project_id)


async def assert_is_member(
    session: db.AsyncSession, request: Request, project_id: UUID
):
    if not await is_member(
        session, UUID(request.session.get("user_info")["id"]), project_id
    ):
        raise HTTPException(status_code=403, detail="Must be a member of the project.")


async def get_project_and_assert_access(
    request: Request, project_id: UUID
) -> db.Project:
    """Fetch project and assert user is a member."""
    async with get_backoffice_session() as session:
        await assert_is_member(session, request, project_id)
        project = await get_one(session, db.Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
        return project


def assert_google_sign_in() -> None:
    if GOOGLE_OAUTH is None:
        raise HTTPException(status_code=404, detail="Google sign-in is not configured.")


@app.get("/liveness")
async def liveness():
    """Liveness probe: the process answers. Touches neither the session nor
    the database, so a database outage does not restart the container."""
    return {"status": "ok"}


@app.get("/health")
async def health():
    """Readiness probe: the process answers and the backoffice database does.

    Unauthenticated, as a load balancer carries no session, and it says
    nothing beyond reachable or not. The project databases are not checked:
    one project's unreachable database is not an outage of the backoffice.
    """
    try:
        async with db.AsyncBackofficeSession() as session:
            await session.execute(text("SELECT 1"))
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection failed",
        )
    return {"status": "ok", "database": "connected"}


@app.get("/auth/methods")
async def auth_methods():
    """The sign-in methods this installation offers; read by the login page."""
    return {"password": True, "google": GOOGLE_OAUTH is not None}


@app.post("/auth/login")
async def password_login(request: Request, data: dict = Body(...)):
    """Sign in with an address and a password.

    Every failure — unknown address, no password set, wrong password —
    answers the same 401, so the endpoint does not reveal which addresses
    are registered.
    """
    email = data.get("email")
    password = data.get("password")
    if not isinstance(email, str) or not isinstance(password, str):
        raise HTTPException(status_code=400, detail="Email and password are required.")

    async with get_backoffice_session() as session:
        stmt = select(db.User).where(db.User.email == email)
        user = (await session.execute(stmt)).scalars().first()
        stored = user.password_hash if user else None
        # scrypt is deliberately slow; keep it off the event loop.
        if not await asyncio.to_thread(verify_password, password, stored):
            logger.warning(f"Failed password login attempt: {email}")
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        await db.resolve_active_project_id(session, user.id)
        await session.refresh(user)

    request.session["user_info"] = session_user_info(user)
    return request.session["user_info"]


@app.get("/login")
async def login(request: Request):
    assert_google_sign_in()
    redirect_uri = request.url_for("google_auth_callback")
    return await oauth.google.authorize_redirect(request, redirect_uri)


@app.post("/logout")
async def logout(request: Request):
    """End the session.

    A POST, because a GET would be sent by any image or link pointing at it,
    with the session cookie, and log the viewer out.
    """
    request.session.pop("user_info", None)
    return JSONResponse({"logged_in": is_logged_in(request)})


@app.get("/user/get_details")
async def user_details(request: Request):
    assert_logged_in(request)
    user_info = request.session.get("user_info")

    # The cookie may still carry an active project the user can no longer
    # reach (deleted project, revoked membership), which would make every
    # project-scoped page fail with 403. Re-resolve it on each page load so a
    # session that went stale repairs itself without a re-login.
    async with get_backoffice_session() as session:
        active_project_id = await db.resolve_active_project_id(
            session, UUID(user_info["id"])
        )

    resolved = str(active_project_id) if active_project_id else None
    if user_info.get("active_project_id") != resolved:
        user_info["active_project_id"] = resolved
        request.session["user_info"] = user_info
    return user_info


@app.get("/auth/google/callback")
async def google_auth_callback(request: Request):
    assert_google_sign_in()
    try:
        token = await oauth.google.authorize_access_token(request)
        user_info = await oauth.google.userinfo(token=token)
        db_user = await authenticate_and_sync_user(user_info)
        request.session["user_info"] = session_user_info(db_user)
        # Clear OAuth state from session after successful login
        if "_google_authlib_state_" in request.session:
            del request.session["_google_authlib_state_"]

        return RedirectResponse(url=GOOGLE_OAUTH["frontend_url"])
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Auth error: {e}")
        # If it's a mismatching state error, it might be due to stale session
        if "mismatching_state" in str(e):
            return RedirectResponse(url="/login")
        raise HTTPException(status_code=400, detail="Authentication failed.")


@app.post("/user/set_active_project/{project_id}")
async def set_active_project(project_id: UUID, request: Request):
    assert_logged_in(request)
    user_id = UUID(request.session.get("user_info")["id"])
    async with get_backoffice_session() as session:
        await assert_is_member(session, request, project_id)
        await update(session, db.User, user_id, {"active_project_id": project_id})

        user_info = request.session.get("user_info", {})
        user_info["active_project_id"] = str(project_id)
        request.session["user_info"] = user_info
        return {"status": "ok", "active_project_id": project_id}


PROFILE_FIELDS = ("name", "picture")
"""What a signed-in user may change on their own record through ``PATCH /user/me``."""

WRONG_CURRENT_PASSWORD = "The current password is not correct."


async def signed_in_user(session: db.AsyncSession, request: Request) -> db.User:
    """The signed-in user's own row; a session whose user was deleted is refused."""
    assert_logged_in(request)
    user = await get_one(session, db.User, UUID(request.session["user_info"]["id"]))
    if user is None:
        raise HTTPException(status_code=401, detail="Unauthorized.")
    return user


def profile_fields(data: dict, request: Request) -> dict:
    """The name and picture from a profile body, checked.

    Any other key is refused rather than ignored, so a client that tries to
    change its address or its administrator flag here learns that it cannot.
    An empty picture clears it; any other goes through :func:`checked_picture`.
    """
    unknown = sorted(set(data) - set(PROFILE_FIELDS))
    if unknown:
        refused = ", ".join(unknown)
        raise HTTPException(
            status_code=400,
            detail=f"Only the name and the picture can be changed here, not {refused}.",
        )
    fields: dict = {}
    if "name" in data:
        name = data["name"]
        if not isinstance(name, str) or not name.strip():
            raise HTTPException(status_code=400, detail="The name is required.")
        fields["name"] = name.strip()
    if "picture" in data:
        fields["picture"] = checked_picture(data["picture"], request)
    return fields


@app.get("/user/me")
async def user_me(request: Request):
    """The signed-in user's own record, including ``has_password``."""
    async with get_backoffice_session() as session:
        return public_user(await signed_in_user(session, request))


@app.patch("/user/me")
async def user_me_update(request: Request, data: dict = Body(...)):
    """Change the signed-in user's own name and picture.

    The session carries the name and picture the shell shows, so it is
    refreshed with the saved values.
    """
    async with get_backoffice_session() as session:
        user = await signed_in_user(session, request)
        fields = profile_fields(data, request)
        if fields:
            user = await update(session, db.User, user.id, fields)
    user_info = request.session["user_info"]
    user_info["name"] = user.name
    user_info["picture"] = user.picture
    request.session["user_info"] = user_info
    return public_user(user)


@app.post("/user/me/password")
async def user_me_password(request: Request, data: dict = Body(...)):
    """Set or change the signed-in user's own password.

    A user who has a password must give it; a missing and a wrong one get the
    same answer. A user who signs in through Google only has none to give and
    may set a first one.
    """
    current = data.get("current_password")
    new = data.get("new_password")
    if not isinstance(new, str):
        raise HTTPException(status_code=400, detail="The new password is required.")
    try:
        validate_password(new)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    async with get_backoffice_session() as session:
        user = await signed_in_user(session, request)
        if user.password_hash is not None:
            given = current if isinstance(current, str) else ""
            # scrypt is deliberately slow; keep it off the event loop.
            if not await asyncio.to_thread(verify_password, given, user.password_hash):
                logger.warning(f"Failed password change by {user.email}")
                raise HTTPException(status_code=400, detail=WRONG_CURRENT_PASSWORD)
        password_hash = await asyncio.to_thread(hash_password, new)
        user = await update(session, db.User, user.id, {"password_hash": password_hash})
    logger.info(f"Password changed by {user.email}")
    return public_user(user)


@app.post("/projects/create")
async def projects_create(request: Request, data: dict = Body(...)):
    assert_logged_in(request)
    assert_is_admin(request, "Only administrators can create new projects.")
    user_session = request.session.get("user_info")
    service = ProjectService(db.AsyncBackofficeSession)
    project = await service.create_project(data, UUID(user_session["id"]))
    return public_project(project, db.ProjectRole.owner.value)


@app.get("/projects/get/{project_id}")
async def projects_get_by_id(project_id: UUID, request: Request):
    assert_logged_in(request)
    return public_project(await get_project_and_assert_access(request, project_id))


@app.get("/projects/all")
async def projects_get_all(request: Request):
    assert_logged_in(request)
    user_id = UUID(request.session.get("user_info")["id"])
    service = ProjectService(db.AsyncBackofficeSession)
    return await service.get_user_projects(user_id)


@app.put("/projects/update/{project_id}")
async def projects_update(project_id: UUID, request: Request, data: dict = Body(...)):
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_owner(session, request, project_id)
    service = ProjectService(db.AsyncBackofficeSession)
    updated = await service.update_project(project_id, data)
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found.")
    return public_project(updated, db.ProjectRole.owner.value)


@app.post("/projects/{project_id}/reveal-password")
async def projects_reveal_password(project_id: UUID, request: Request):
    """The project's database password, for an administrator who asks for it.

    Project listings never carry it (:func:`public_project`). An administrator
    can create projects and so may see their credentials; the request is a POST
    so nothing caches or prefetches it, and each one is logged.
    """
    assert_logged_in(request)
    assert_is_admin(
        request, "Only administrators can see a project's database password."
    )
    project = await get_project_and_assert_access(request, project_id)
    user_email = request.session.get("user_info", {}).get("email")
    logger.info(f"Database password of project {project_id} revealed to {user_email}.")
    return {"db_password": project.db_password}


@app.delete("/projects/delete/{project_id}")
async def projects_delete(project_id: UUID, request: Request):
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_owner(session, request, project_id)
    service = ProjectService(db.AsyncBackofficeSession)
    success = await service.delete_project(project_id)
    if not success:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"status": "deleted"}


@app.get("/users/all")
async def users_get_all(request: Request):
    assert_logged_in(request)
    assert_is_admin(request)
    async with get_backoffice_session() as session:
        return [public_user(user) for user in await get_all(session, db.User)]


DUPLICATE_EMAIL = "A user with this email address already exists."


@app.post("/users/create")
async def users_create(request: Request, data: dict = Body(...)):
    assert_logged_in(request)
    assert_is_admin(request)
    async with get_backoffice_session() as session:
        try:
            return public_user(
                await insert(session, db.User, user_fields(data, request))
            )
        except IntegrityError:
            # Caught here, inside the session block: get_backoffice_session
            # would otherwise report it as an unreachable database.
            raise HTTPException(status_code=409, detail=DUPLICATE_EMAIL)


@app.put("/users/update/{user_id}")
async def users_update(user_id: UUID, request: Request, data: dict = Body(...)):
    assert_logged_in(request)
    assert_is_admin(request)
    async with get_backoffice_session() as session:
        try:
            updated = await update(
                session, db.User, user_id, user_fields(data, request)
            )
        except IntegrityError:
            raise HTTPException(status_code=409, detail=DUPLICATE_EMAIL)
        if not updated:
            raise HTTPException(status_code=404, detail="User not found.")
        return public_user(updated)


@app.delete("/users/delete/{user_id}")
async def users_delete(user_id: UUID, request: Request):
    assert_logged_in(request)
    assert_is_admin(request)
    if str(user_id) == request.session.get("user_info")["id"]:
        raise HTTPException(status_code=400, detail="You cannot delete yourself.")
    async with get_backoffice_session() as session:
        success = await delete(session, db.User, user_id)
        if not success:
            raise HTTPException(status_code=404, detail="User not found")
        return {"status": "deleted"}


@app.get("/agents/get/{project_id}/{agent_id}")
async def agents_get_by_id(project_id: UUID, agent_id: UUID, request: Request):
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        agent = await get_one(session, Agent, agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        return agent


@app.post("/workflows/render-svg")
async def workflows_render_svg(request: Request, data: dict = Body(...)):
    """Render a workflow graph to an SVG diagram.

    Accepts ``{"workflow": {...}}`` (or a bare workflow dict) and returns an
    ``image/svg+xml`` document. The agents page uses this to show an agent's
    workflow as a backend-generated diagram (replacing the client-side build).
    """
    assert_logged_in(request)
    from kavalai.workflow import render_workflow_svg

    workflow = data.get("workflow", data)
    try:
        svg = render_workflow_svg(workflow)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not render workflow: {exc}")
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/agents/all/{project_id}")
async def agents_get_all(project_id: UUID, request: Request):
    """Fetch all agents belonging to a specific project."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        return await get_all(session, Agent)


@app.get("/agents/stats/{project_id}")
async def agents_get_stats(
    project_id: UUID, request: Request, days: int = 7, agent_id: UUID | None = None
):
    """Fetch daily stats for agents in a specific project."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        return await agent_stats.get_daily_stats(session, days=days, agent_id=agent_id)


@app.get("/agents/summary-stats/{project_id}")
async def agents_get_summary_stats(
    project_id: UUID, request: Request, agent_id: UUID | None = None
):
    """Fetch summary stats (last 30 days) for agents in a specific project."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        return await agent_stats.get_summary_stats(session, agent_id=agent_id)


@app.get("/agents/sessions/{project_id}")
async def agents_get_sessions(
    project_id: UUID,
    request: Request,
    agent_id: UUID | None = None,
    search: str | None = None,
    external_id: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    feedback: list[FeedbackCondition] | None = Query(None),
    sentiment: list[analysis.Sentiment] | None = Query(None),
    outcome: list[analysis.Outcome] | None = Query(None),
    issue: list[analysis.IssueKind] | None = Query(None),
    analysed: bool | None = None,
    cached: bool | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """Fetch session summaries for a specific project.

    ``external_id`` matches the session's caller-supplied key as a prefix.
    Evaluation runs record their sessions as ``eval:{tag}:{case}``, so this is
    the click-through from a failing case to the conversation that produced it.
    ``feedback`` (repeatable) keeps the sessions whose feedback matches any of
    the conditions — ``up``, ``down``, ``any``, ``none``, ``comment``,
    ``attachment``. ``sentiment``, ``outcome`` and ``issue`` keep the sessions
    whose assessment matches, ``analysed`` those with (or without) one; the
    assessments are in the backoffice database, so their session ids are
    passed to the project's query, and a filter matching more than
    ``analysis.MAX_FILTER_SESSIONS`` of them is refused. Each row carries its
    ``assessment``, or ``None``. ``cached`` keeps the sessions with a run
    served from the answer cache (``true``) or those without one (``false``).
    """
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    by_assessment = bool(sentiment or outcome or issue)
    if by_assessment and analysed is False:
        raise HTTPException(
            status_code=400,
            detail="A sentiment, outcome or issue filter selects analysed conversations.",
        )

    session_ids = exclude_session_ids = None
    if by_assessment or analysed is not None:
        async with get_backoffice_session() as bo:
            try:
                ids = await analysis.matching_session_ids(
                    bo,
                    project_id,
                    sentiments=sentiment,
                    outcomes=outcome,
                    issues=issue,
                    agent_id=agent_id,
                    start=start_date,
                    end=end_date,
                )
            except analysis.TooManySessions as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        if analysed is False:
            exclude_session_ids = ids
        else:
            session_ids = ids

    async with get_project_session(project) as session:
        result = await agent_sessions.get_sessions_summary(
            session,
            agent_id=agent_id,
            search=search,
            external_id=external_id,
            start_date=start_date,
            end_date=end_date,
            feedback=feedback,
            session_ids=session_ids,
            exclude_session_ids=exclude_session_ids,
            cached=cached,
            limit=limit,
            offset=offset,
        )
    async with get_backoffice_session() as bo:
        assessments = await analysis.assessments_for(
            bo, project_id, [row.session_id for row in result["sessions"]]
        )
    return {
        "sessions": [
            {**row.model_dump(), "assessment": assessments.get(row.session_id)}
            for row in result["sessions"]
        ],
        "total_count": result["total_count"],
    }


@app.get("/agents/sessions/{project_id}/{session_id}/details")
async def agents_get_session_details(
    project_id: UUID,
    session_id: UUID,
    request: Request,
):
    """Fetch all details (messages, runs, tasks, feedback) of a session, and
    its assessment from the backoffice database (``None`` when not analysed)."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        details = await agent_sessions.get_session_details(session, session_id)
    async with get_backoffice_session() as bo:
        assessments = await analysis.assessments_for(bo, project_id, [session_id])
    return {**details.model_dump(), "assessment": assessments.get(session_id)}


@app.get("/projects/{project_id}/feedback/summary", response_model=FeedbackSummary)
async def projects_feedback_summary(
    project_id: UUID,
    request: Request,
    agent_id: UUID | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    include_eval: bool = False,
):
    """Feedback added up: votes, ratings, conversation verdicts and votes per
    day. Sessions recorded by evaluation runs are left out unless
    ``include_eval``."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    async with get_project_session(project) as session:
        return await summarise_feedback(
            session,
            [agent_id] if agent_id else None,
            exclude_external_id_prefix=None
            if include_eval
            else EVAL_EXTERNAL_ID_PREFIX,
            start=start_date,
            end=end_date,
        )


@app.get("/projects/{project_id}/feedback", response_model=FeedbackPage)
async def projects_feedback(
    project_id: UUID,
    request: Request,
    agent_id: UUID | None = None,
    session_id: UUID | None = None,
    run_id: UUID | None = None,
    vote: list[Literal["up", "down"]] | None = Query(None),
    rating: int | None = Query(None, ge=1, le=5),
    has_comment: bool | None = None,
    has_attachments: bool | None = None,
    tag: str | None = None,
    search: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    include_eval: bool = False,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Recorded feedback, newest first, with the attachments listed but not
    their bytes. ``vote`` is repeatable; ``search`` matches the comment and
    the correction."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    async with get_project_session(project) as session:
        return await list_feedback(
            session,
            [agent_id] if agent_id else None,
            session_id=session_id,
            run_id=run_id,
            votes=vote,
            rating=rating,
            has_comment=has_comment,
            has_attachments=has_attachments,
            tag=tag,
            search=search,
            exclude_external_id_prefix=None
            if include_eval
            else EVAL_EXTERNAL_ID_PREFIX,
            start=start_date,
            end=end_date,
            limit=limit,
            offset=offset,
        )


ATTACHMENT_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}


@app.get("/projects/{project_id}/feedback/attachments/{attachment_id}")
async def projects_feedback_attachment(
    project_id: UUID, attachment_id: UUID, request: Request
):
    """The bytes of one feedback attachment.

    Served under the type that was checked when it was recorded, never
    sniffed, with a policy that lets the browser display the image and do
    nothing else: the file came from whoever could reach the chat.
    """
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    async with get_project_session(project) as session:
        attachment = await get_feedback_attachment(session, attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    media_type = attachment.media_type
    if media_type not in FEEDBACK_MEDIA_TYPES:
        media_type = "application/octet-stream"
    extension = ATTACHMENT_EXTENSIONS.get(media_type, "bin")
    return Response(
        content=attachment.data,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Content-Disposition": f'inline; filename="attachment-{attachment.id}.{extension}"',
            "Cache-Control": "private, max-age=3600",
        },
    )


async def _query_model_calls(project: db.Project, query):
    """Run ``query`` on an ``AgentService`` over the project's database.

    AgentService opens its own sessions, so a database that cannot be reached
    surfaces here, and answers 503 like every other project page.
    """
    try:
        return await query(AgentService(project_sessionmaker(project)))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to connect to project database for {project.name}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database is not connected for project '{project.name}'. Please check your database settings.",
        )


@app.get("/projects/{project_id}/llm-call-stats")
async def projects_get_llm_call_stats(
    project_id: UUID,
    request: Request,
    call_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
    agent_id: UUID | None = None,
    session_id: UUID | None = None,
    run_id: UUID | None = None,
    search: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
):
    """Fetch paginated model call stats for a specific project.

    ``agent_id``, ``session_id`` and ``run_id`` narrow the list to the calls
    attributed to that agent, conversation or run — the run's own calls are
    what the task debugger shows beside its tasks. ``search`` matches the
    model name and the request and response text; ``start_date`` and
    ``end_date`` bound when the call was recorded.
    """
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    return await _query_model_calls(
        project,
        lambda service: service.get_model_call_stats(
            call_type=call_type,
            limit=limit,
            offset=offset,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            search=search,
            start=start_date,
            end=end_date,
        ),
    )


@app.get("/projects/{project_id}/llm-call-stats/summary")
async def projects_get_llm_call_summary(
    project_id: UUID,
    request: Request,
    call_type: str | None = None,
    agent_id: UUID | None = None,
    session_id: UUID | None = None,
    run_id: UUID | None = None,
    search: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
):
    """The token usage of the calls the list endpoint would return with the
    same filters — totals, per model and per day — across all of them, not
    one page."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    return await _query_model_calls(
        project,
        lambda service: service.summarise_model_calls(
            call_type=call_type,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            search=search,
            start=start_date,
            end=end_date,
        ),
    )


def _reuse_session(session: AsyncSession):
    """A session factory that hands out one already-open session."""

    @asynccontextmanager
    async def factory():
        yield session

    return factory


def rag_service_for_project(
    project: db.Project,
    model: str | None = None,
    normalizer=None,
    session_factory=None,
) -> CollectionRagService:
    """The RAG service over the project's agent database.

    Both backends share one storage model, so the explorer endpoints only
    differ in how they reach the database: a SQLite project's index lives in
    the same file as its agent tables, a PostgreSQL project's in the project's
    ``rag_schema`` (its agent schema unless one is set), reached through
    ``session_factory`` (the project's sessionmaker unless one is given).

    The service never provisions: the explorer only reads, and a registry or
    collection it would create is a write to a database that may be
    production. A read-only project's SQLite file is opened with
    ``PRAGMA query_only`` besides.
    """
    if project.db_type == "sqlite":
        return SqliteRagService(
            project.db_name,
            model=model,
            normalizer=normalizer,
            provision=False,
            read_only=project_read_only(project),
        )
    return PostgresRagService(
        session_factory or project_sessionmaker(project),
        model,
        normalizer=normalizer,
        schema=project_rag_schema(project),
        provision=False,
    )


async def _cache_value(
    bo_session: db.AsyncSession, project_id: UUID, name: str
) -> str | None:
    stmt = select(db.ProjectCache).where(
        db.ProjectCache.project_id == project_id, db.ProjectCache.name == name
    )
    entry = (await bo_session.execute(stmt)).scalar_one_or_none()
    return entry.value if entry else None


async def _collection_model(
    rag_service: CollectionRagService, collection_name: str, results
) -> str | None:
    """The embedding model the collection was indexed with.

    Every hit carries it, so only a query without hits consults the registry.
    """
    if results:
        return results[0].model
    for collection in await rag_service.list_collections():
        if collection["name"] == collection_name:
            return collection["model"]
    return None


async def _pca_projection(
    project_id: UUID,
    collection_name: str,
    rag_service: CollectionRagService,
    text: str,
    normalizer,
    results,
) -> dict | None:
    """Project the query and its results onto the collection's trained PCA plane.

    Returns ``None`` when no model has been trained for the collection or the
    projection fails — the query results are still worth returning on their
    own.
    """
    async with get_backoffice_session() as bo_session:
        model_data = await _cache_value(
            bo_session, project_id, f"pca_model_{collection_name}"
        )
        if model_data is None:
            return None
        try:
            ipca = pickle.loads(base64.b64decode(model_data))  # nosec B301

            # The PCA was fitted on the stored embeddings, so the query is
            # projected from the collection's model whatever the request
            # named; the service's embedding client follows its ``model``.
            rag_service.model = (
                await _collection_model(rag_service, collection_name, results)
                or rag_service.model
            )
            embeddings, _ = await rag_service.embedding_client.compute_embeddings(
                texts=[text], normalize=normalizer is not None, normalizer=normalizer
            )
            query_point = ipca.transform(np.array(embeddings))[0]

            # RagServiceResult carries no embedding; fetch them through the
            # service, which owns the storage.
            id_to_embedding = await rag_service.get_embeddings_by_ids(
                collection_name, [r.id for r in results]
            )
            result_points = []
            for r in results:
                emb = id_to_embedding.get(r.id)
                if emb is None:
                    continue
                try:
                    pt = ipca.transform(np.array([emb]))[0]
                except Exception as e:
                    logger.error(
                        f"Failed to transform embedding for result {r.id}: {e}"
                    )
                    continue
                result_points.append(
                    {"label": r.content[:100], "x": float(pt[0]), "y": float(pt[1])}
                )

            sample_data = await _cache_value(
                bo_session, project_id, f"pca_sample_train_data_{collection_name}"
            )
            return {
                "query": {
                    "label": text,
                    "x": float(query_point[0]),
                    "y": float(query_point[1]),
                },
                "results": result_points,
                "samples": json.loads(sample_data) if sample_data else [],
            }
        except Exception as e:
            logger.error(f"Failed to process PCA data: {e}")
            return None


@app.post("/projects/{project_id}/rag/query")
async def projects_rag_query(
    project_id: UUID,
    request: Request,
    query_data: dict = Body(...),
):
    """Execute a RAG query for a specific project.

    ``model`` is optional: an existing collection is embedded with the model
    recorded for it, so a query needs only ``text``.
    """
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    model = query_data.get("model") or None
    text = query_data.get("text")
    collection_name = query_data.get("collection_name")
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    normalizer = None
    if normalizer_yaml := query_data.get("normalizer_yaml"):
        from kavalai.normalizer import Normalizer

        try:
            normalizer = Normalizer.from_yaml(normalizer_yaml)
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Invalid normalizer YAML: {str(e)}"
            )

    async with get_project_session(project) as session:
        rag_service = rag_service_for_project(
            project, model, normalizer, session_factory=_reuse_session(session)
        )
        results = await rag_service.query(
            text=text,
            top_k=query_data.get("top_k", 5),
            collection_name=collection_name,
            source_ids=query_data.get("source_ids"),
            keep_best=query_data.get("keep_best", False),
        )

        pca_data = None
        if collection_name:
            pca_data = await _pca_projection(
                project_id, collection_name, rag_service, text, normalizer, results
            )

        return {"results": results, "pca_data": pca_data}


@app.get("/projects/{project_id}/rag/stats")
async def projects_rag_stats(project_id: UUID, request: Request):
    """Fetch RAG statistics for a specific project."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    # Stats come from the collection registry, so no embedding model is needed.
    async with get_project_session(project) as session:
        rag_service = rag_service_for_project(
            project, session_factory=_reuse_session(session)
        )
        return await rag_service.get_stats()


@app.get("/projects/{project_id}/rag/collections")
async def projects_rag_collections(project_id: UUID, request: Request):
    """List a project's RAG collections with their model, dimension and size.

    The explorer takes the model a query is embedded with from here.
    """
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)

    async with get_project_session(project) as session:
        rag_service = rag_service_for_project(
            project, session_factory=_reuse_session(session)
        )
        return await rag_service.list_collections()


@app.post("/projects/{project_id}/rag/train-pca")
async def projects_train_pca(
    project_id: UUID, request: Request, data: dict = Body(...)
):
    """Train the PCA projection of a collection, streaming progress as SSE.

    The body is ``{"collection_name": ...}``. A POST, because training is
    expensive and writes to the backoffice database, and a GET would be
    started by any image pointing at it.
    """
    assert_logged_in(request)
    collection_name = data.get("collection_name")
    if not isinstance(collection_name, str) or not collection_name:
        raise HTTPException(status_code=400, detail="A collection name is required.")
    project = await get_project_and_assert_access(request, project_id)

    streamer = Streamer(stream_delta=True)

    # Export-only: PCA training never computes embeddings, so no model.
    rag_service = rag_service_for_project(
        project, session_factory=lambda: get_project_session(project)
    )

    async def run_training():
        try:
            await train_pca(
                bo_session_maker=get_backoffice_session,
                rag_service=rag_service,
                project_id=project.id,
                collection_name=collection_name,
                streamer=streamer.get_value_streamer("pca_streamer"),
            )
        except Exception as e:
            logger.error(f"PCA training failed: {e}")
            await streamer.stream_error(e)

    async def event_generator():
        pca_task = asyncio.create_task(run_training())
        try:
            async for chunk in streamer:
                yield {"data": chunk.model_dump_json()}
            await pca_task
        except Exception as e:
            logger.error(f"Error in PCA event generator: {e}")
            yield {
                "data": StreamContent(
                    type="error", name="error", value=str(e)
                ).model_dump_json()
            }

    return EventSourceResponse(event_generator())


@app.post("/projects/test-connection/{project_id}")
async def projects_test_connection(
    project_id: str, request: Request, data: dict = Body(default={})
):
    """Test the connection to a project's database.

    For ``new`` the body describes the database, and only administrators —
    who can create projects — may have the backoffice connect to an address
    of their choosing. For an existing project an empty body tests the saved
    settings, open to any member; a body tests those settings with the body's
    changes applied, before they are saved, which only an owner — who can save
    them — may do. The stored password is reused under the rules of
    :func:`connection_fields`, so a changed host cannot be sent it.
    """
    assert_logged_in(request)

    if project_id == "new":
        assert_is_admin(
            request, "Only administrators can test a new project's connection."
        )
        project = db.Project(**project_fields(data))
    else:
        project = await get_project_and_assert_access(request, UUID(project_id))
        if project_fields(data):
            async with get_backoffice_session() as session:
                await assert_is_owner(session, request, project.id)
            project = merged_project(project, connection_fields(project, data))

    service = ProjectService(db.AsyncBackofficeSession)
    return await service.test_connection(project)


@app.get("/projects/{project_id}/schema-status", response_model=SchemaStatus)
async def projects_schema_status(project_id: UUID, request: Request):
    """Whether the project's agent database is at the revision this backoffice
    reads, and the command that brings it there. Any member may ask."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    async with get_project_session(project) as session:
        return await agent_schema_status(session)


@app.get("/projects/{project_id}/members")
async def projects_get_members(project_id: UUID, request: Request):
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_member(session, request, project_id)
    service = ProjectService(db.AsyncBackofficeSession)
    return await service.get_members(project_id)


@app.post("/projects/{project_id}/members/add")
async def projects_add_member(
    project_id: UUID, request: Request, data: dict = Body(...)
):
    assert_logged_in(request)
    user_id = UUID(data["user_id"])
    role = db.ProjectRole(data["role"])

    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)

    service = ProjectService(db.AsyncBackofficeSession)
    await service.add_member(project_id, user_id, role)
    return {"status": "added"}


@app.put("/projects/{project_id}/members/update")
async def projects_update_member(
    project_id: UUID, request: Request, data: dict = Body(...)
):
    assert_logged_in(request)
    user_id = UUID(data["user_id"])
    new_role = db.ProjectRole(data["role"])

    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)

    service = ProjectService(db.AsyncBackofficeSession)
    await service.update_member_role(project_id, user_id, new_role)
    return {"status": "updated"}


@app.delete("/projects/{project_id}/members/remove/{user_id}")
async def projects_remove_member(project_id: UUID, user_id: UUID, request: Request):
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)

    service = ProjectService(db.AsyncBackofficeSession)
    await service.remove_member(project_id, user_id)
    return {"status": "removed"}


@app.get("/projects/{project_id}/analysis", response_model=analysis.AnalysisOverview)
async def project_analysis(project_id: UUID, request: Request):
    """The analysis settings of a project, the worker's last pass and the last
    30 days' usage. Any member may read them."""
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_member(session, request, project_id)
        return await analysis.overview(
            session, project_id, worker_enabled=ANALYSIS_WORKER
        )


@app.put("/projects/{project_id}/analysis", response_model=analysis.AnalysisOverview)
async def project_save_analysis(
    project_id: UUID, request: Request, settings: analysis.AnalysisSettingsIn
):
    """Save a project's analysis settings. Owners and administrators only."""
    assert_logged_in(request)
    user_info = request.session.get("user_info")
    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)
        await analysis.save_settings(
            session, project_id, settings, UUID(user_info["id"])
        )
        logger.info(
            f"Analysis settings of project {project_id} changed by "
            f"{user_info.get('email')} (enabled={settings.enabled}, "
            f"model={settings.model})."
        )
        return await analysis.overview(
            session, project_id, worker_enabled=ANALYSIS_WORKER
        )


@app.post(
    "/projects/{project_id}/analysis/sessions/{session_id}",
    response_model=analysis.SessionAssessmentOut,
)
async def project_analyse_session(project_id: UUID, session_id: UUID, request: Request):
    """Analyse one conversation now, with the project's model, whether or not
    the analysis is switched on. Owners and administrators only: the call is
    billed to the project's key."""
    assert_logged_in(request)
    async with get_backoffice_session() as bo:
        await assert_is_admin_or_owner(bo, request, project_id)
    project = await get_project_and_assert_access(request, project_id)
    async with get_backoffice_session() as bo:
        settings = await analysis.load_settings(bo, project_id)
        async with get_project_session(project) as project_db:
            try:
                return await analysis.analyse_session(
                    bo, project_db, project_id, session_id, settings, box=SECRET_BOX
                )
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.warning(f"Analysis of session {session_id} failed: {exc}")
                raise HTTPException(
                    status_code=502,
                    detail=f"The model call failed: {exc}",
                )


@app.get(
    "/projects/{project_id}/analysis/summary", response_model=analysis.AnalysisSummary
)
async def project_analysis_summary(
    project_id: UUID,
    request: Request,
    agent_id: UUID | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
):
    """The assessments of the conversations started in the range: sentiments,
    outcomes, issues, and their agreement with people's votes."""
    assert_logged_in(request)
    project = await get_project_and_assert_access(request, project_id)
    async with get_backoffice_session() as bo:
        async with get_project_session(project) as project_db:
            return await analysis.summarise(
                bo,
                project_db,
                project_id,
                agent_id=agent_id,
                start=start_date,
                end=end_date,
            )


@app.get("/projects/{project_id}/providers")
async def project_providers(project_id: UUID, request: Request):
    """The model providers of a project: whether a key is set and where from.

    Any member may see this; no key ever leaves the server.
    """
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_member(session, request, project_id)
        statuses = await provider_keys.provider_status(session, project_id, os.environ)
    return {"encryption_configured": SECRET_BOX is not None, "providers": statuses}


@app.put("/projects/{project_id}/providers/{provider}")
async def project_store_provider(
    project_id: UUID, provider: str, request: Request, data: dict = Body(...)
):
    """Store a provider's API key and/or settings for a project.

    Owners and administrators only; an address the key would be sent to (a
    base URL, an Ollama host) administrators only. An empty or missing
    ``api_key`` keeps the stored key.
    """
    assert_logged_in(request)
    user_info = request.session.get("user_info")
    options = data.get("options") or {}
    if not isinstance(options, dict):
        raise HTTPException(status_code=400, detail="options must be an object.")
    api_key = data.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise HTTPException(status_code=400, detail="api_key must be a string.")
    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)
        try:
            await provider_keys.store_provider(
                session,
                project_id,
                provider,
                box=SECRET_BOX,
                api_key=api_key,
                options=options,
                is_admin=bool(user_info.get("is_admin")),
                user_id=UUID(user_info["id"]),
            )
        except provider_keys.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    logger.info(
        f"Provider {provider} of project {project_id} changed by "
        f"{user_info.get('email')} (key {'replaced' if api_key else 'kept'})."
    )
    return {"status": "stored"}


@app.delete("/projects/{project_id}/providers/{provider}")
async def project_remove_provider(project_id: UUID, provider: str, request: Request):
    """Remove a project's stored key and settings of a provider; the
    backoffice's environment then applies. Owners and administrators only."""
    assert_logged_in(request)
    async with get_backoffice_session() as session:
        await assert_is_admin_or_owner(session, request, project_id)
        try:
            removed = await provider_keys.remove_provider(session, project_id, provider)
        except provider_keys.ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if removed:
        logger.info(
            f"Provider {provider} of project {project_id} cleared by "
            f"{request.session.get('user_info').get('email')}."
        )
    return {"status": "removed" if removed else "unchanged"}


if __name__ == "__main__":
    # Only the entry point reads the environment; the rest of the module takes
    # its configuration from arguments.
    config = uvicorn.Config(
        "kavalai.backoffice.server:app",
        host=os.environ.get("KAVALAI_BO_HOST", "127.0.0.1"),
        port=int(os.environ.get("KAVALAI_BO_PORT", "12800")),
        log_level="info",
        reload=True,
        access_log=True,
    )
    server = uvicorn.Server(config)
    server.run()
