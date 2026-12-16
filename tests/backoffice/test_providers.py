import uuid

import pytest

from kavalai.backoffice import db, providers
from kavalai.backoffice.providers import ProviderError
from kavalai.backoffice.secrets import SecretBox, SecretError, generate_key, parse_key


def _box(key=None):
    return SecretBox(key or parse_key(generate_key()))


async def _project(backoffice_db):
    user = db.User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@test", name="u")
    project = db.Project(id=uuid.uuid4(), name="P")
    backoffice_db.add_all([user, project])
    await backoffice_db.commit()
    return project, user


def _status(statuses, name):
    return next(s for s in statuses if s.provider == name)


def test_unknown_providers_are_refused():
    with pytest.raises(ProviderError, match="unknown provider 'browser'"):
        providers.spec_of("browser")


@pytest.mark.asyncio
async def test_without_anything_stored_the_environment_supplies_the_keys(
    backoffice_db,
):
    project, _ = await _project(backoffice_db)
    statuses = await providers.provider_status(
        backoffice_db, project.id, {"GEMINI_API_KEY": "g", "OLLAMA_HOST": "h"}
    )
    assert [s.provider for s in statuses] == list(providers.PROVIDERS)
    gemini, openai, ollama = (
        _status(statuses, "gemini"),
        _status(statuses, "openai"),
        _status(statuses, "ollama"),
    )
    assert (gemini.has_key, gemini.key_source, gemini.key_env) == (
        True,
        "environment",
        "GEMINI_API_KEY",
    )
    assert (openai.has_key, openai.key_source) == (False, None)
    assert ollama.needs_key is False
    assert ollama.options[0].from_environment is True
    assert ollama.options[0].admin_only is True
    assert (
        await providers.client_options(backoffice_db, project.id, "openai", _box())
        == {}
    )


@pytest.mark.asyncio
async def test_a_stored_key_beats_the_environment_and_never_shows(backoffice_db):
    project, user = await _project(backoffice_db)
    box = _box()
    await providers.store_provider(
        backoffice_db,
        project.id,
        "scaleway",
        box=box,
        api_key=" scw-secret ",
        options={"project_id": "proj"},
        is_admin=False,
        user_id=user.id,
    )
    statuses = await providers.provider_status(
        backoffice_db, project.id, {"SCW_SECRET_KEY": "env"}
    )
    scaleway = _status(statuses, "scaleway")

    assert "scw-secret" not in scaleway.model_dump_json()
    assert (scaleway.has_key, scaleway.key_source) == (True, "stored")
    assert scaleway.updated_by == user.email
    assert scaleway.updated_at is not None
    assert {o.name: o.value for o in scaleway.options} == {
        "project_id": "proj",
        "base_url": None,
    }
    assert await providers.client_options(
        backoffice_db, project.id, "scaleway", box
    ) == {"api_key": "scw-secret", "project_id": "proj"}
    assert (
        await providers.client_options(backoffice_db, project.id, "unknown", box) == {}
    )


@pytest.mark.asyncio
async def test_saving_without_a_key_keeps_it_and_options_merge(backoffice_db):
    project, _ = await _project(backoffice_db)
    box = _box()
    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=box,
        api_key="sk-1",
        options={"base_url": "https://a.example/v1"},
        is_admin=True,
    )
    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=box,
        api_key="",
        options={},
        is_admin=False,
    )
    assert await providers.client_options(backoffice_db, project.id, "openai", box) == {
        "api_key": "sk-1",
        "base_url": "https://a.example/v1",
    }

    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=box,
        options={"base_url": None},
        is_admin=True,
    )
    assert await providers.client_options(backoffice_db, project.id, "openai", box) == {
        "api_key": "sk-1"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, arguments, message",
    [
        ("openai", {"options": {"base_url": "https://evil"}}, "only an administrator"),
        ("openai", {"options": {"colour": "red"}}, "has no setting 'colour'"),
        ("gemini", {"options": {"base_url": "x"}}, "it has none"),
        ("ollama", {"api_key": "k"}, "takes no API key"),
        ("unknown", {}, "unknown provider"),
    ],
)
async def test_refused_changes(backoffice_db, provider, arguments, message):
    project, _ = await _project(backoffice_db)
    with pytest.raises(ProviderError, match=message):
        await providers.store_provider(
            backoffice_db,
            project.id,
            provider,
            box=_box(),
            is_admin=False,
            **arguments,
        )


@pytest.mark.asyncio
async def test_a_key_cannot_be_stored_without_an_encryption_key(backoffice_db):
    project, _ = await _project(backoffice_db)
    with pytest.raises(ProviderError, match="KAVALAI_BO_ENCRYPTION_KEY"):
        await providers.store_provider(
            backoffice_db,
            project.id,
            "openai",
            box=None,
            api_key="sk",
            is_admin=True,
        )
    await providers.store_provider(
        backoffice_db,
        project.id,
        "ollama",
        box=None,
        options={"host": "http://gpu:11434"},
        is_admin=True,
    )
    assert await providers.client_options(
        backoffice_db, project.id, "ollama", None
    ) == {"host": "http://gpu:11434"}


@pytest.mark.asyncio
async def test_a_stored_key_needs_the_encryption_key_to_open(backoffice_db):
    project, _ = await _project(backoffice_db)
    await providers.store_provider(
        backoffice_db,
        project.id,
        "anthropic",
        box=_box(),
        api_key="sk",
        is_admin=False,
    )
    with pytest.raises(SecretError, match="not set"):
        await providers.client_options(backoffice_db, project.id, "anthropic", None)
    with pytest.raises(SecretError, match="not configured"):
        await providers.client_options(backoffice_db, project.id, "anthropic", _box())


@pytest.mark.asyncio
async def test_removing_falls_back_to_the_environment(backoffice_db):
    project, _ = await _project(backoffice_db)
    box = _box()
    await providers.store_provider(
        backoffice_db, project.id, "openai", box=box, api_key="sk", is_admin=False
    )
    assert await providers.remove_provider(backoffice_db, project.id, "openai")
    assert not await providers.remove_provider(backoffice_db, project.id, "openai")
    assert (
        await providers.client_options(backoffice_db, project.id, "openai", box) == {}
    )


@pytest.mark.asyncio
async def test_reseal_skips_current_values_and_keeps_the_rest_readable(
    backoffice_db,
):
    project, _ = await _project(backoffice_db)
    old, new = parse_key(generate_key()), parse_key(generate_key())
    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=SecretBox(old),
        api_key="sk-o",
        is_admin=False,
    )
    await providers.store_provider(
        backoffice_db,
        project.id,
        "gemini",
        box=SecretBox(new),
        api_key="g-n",
        is_admin=False,
    )
    rotated = SecretBox(new, [old])

    assert await providers.reseal_all(backoffice_db, rotated) == 1
    assert await providers.reseal_all(backoffice_db, rotated) == 0
    for provider, key in (("openai", "sk-o"), ("gemini", "g-n")):
        assert (
            await providers.client_options(
                backoffice_db, project.id, provider, SecretBox(new)
            )
        )["api_key"] == key


@pytest.mark.asyncio
async def test_deleting_the_project_deletes_its_keys(backoffice_db):
    project, _ = await _project(backoffice_db)
    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=_box(),
        api_key="sk",
        is_admin=False,
    )
    await backoffice_db.delete(project)
    await backoffice_db.commit()
    remaining = (
        (await backoffice_db.execute(db.select(db.ProviderCredential))).scalars().all()
    )
    assert remaining == []
