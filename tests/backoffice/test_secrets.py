import base64

import pytest

from kavalai.backoffice import secrets
from kavalai.backoffice.secrets import (
    Sealed,
    SecretBox,
    SecretError,
    generate_key,
    key_id,
    parse_key,
    secret_box_from_settings,
)


def test_a_generated_key_parses_to_32_bytes():
    key = generate_key()
    assert len(parse_key(key)) == 32
    assert generate_key() != key


@pytest.mark.parametrize(
    "text, message",
    [
        ("not base64!!", "base64"),
        (base64.urlsafe_b64encode(b"short").decode(), "32 bytes"),
    ],
)
def test_a_malformed_key_is_refused(text, message):
    with pytest.raises(SecretError, match=message):
        parse_key(text)


def test_a_value_opens_only_in_the_row_it_was_sealed_for():
    box = SecretBox(parse_key(generate_key()))
    sealed = box.seal("sk-secret", "provider-credential:p1:openai")

    assert b"sk-secret" not in sealed.ciphertext
    assert sealed.key_id == box.current_id
    assert box.open(sealed, "provider-credential:p1:openai") == "sk-secret"
    with pytest.raises(SecretError, match="altered or misplaced"):
        box.open(sealed, "provider-credential:p2:openai")


def test_an_altered_value_does_not_open():
    box = SecretBox(parse_key(generate_key()))
    sealed = box.seal("sk-secret", "ctx")
    tampered = Sealed(sealed.key_id, sealed.nonce, sealed.ciphertext[:-1] + b"\0")
    with pytest.raises(SecretError, match="altered"):
        box.open(tampered, "ctx")


def test_a_previous_key_opens_but_never_seals():
    old, new = parse_key(generate_key()), parse_key(generate_key())
    sealed = SecretBox(old).seal("sk-old", "ctx")
    box = SecretBox(new, [old])

    assert not box.is_current(sealed)
    assert box.open(sealed, "ctx") == "sk-old"
    assert box.seal("x", "ctx").key_id == key_id(new)
    with pytest.raises(SecretError, match="KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS"):
        SecretBox(new).open(sealed, "ctx")


def test_the_settings_describe_the_box():
    current, previous = generate_key(), generate_key()
    assert secret_box_from_settings(None) is None
    assert secret_box_from_settings("  ") is None
    box = secret_box_from_settings(current, f"{previous}, ")
    sealed = SecretBox(parse_key(previous)).seal("v", "ctx")
    assert box.current_id == key_id(parse_key(current))
    assert box.open(sealed, "ctx") == "v"
    with pytest.raises(SecretError):
        secret_box_from_settings(current, "bad")


def test_the_box_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("KAVALAI_BO_ENCRYPTION_KEY", raising=False)
    assert secrets.secret_box_from_env() is None
    key = generate_key()
    monkeypatch.setenv("KAVALAI_BO_ENCRYPTION_KEY", key)
    monkeypatch.delenv("KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS", raising=False)
    assert secrets.secret_box_from_env().current_id == key_id(parse_key(key))


def test_generate_key_prints_a_key(capsys):
    assert secrets.main(["generate-key"]) == 0
    assert len(parse_key(capsys.readouterr().out)) == 32


def test_rotate_needs_a_valid_key(monkeypatch, capsys):
    monkeypatch.delenv("KAVALAI_BO_ENCRYPTION_KEY", raising=False)
    assert secrets.main(["rotate"]) == 2
    assert "not set" in capsys.readouterr().err
    monkeypatch.setenv("KAVALAI_BO_ENCRYPTION_KEY", "bad")
    assert secrets.main(["rotate"]) == 2
    assert "base64" in capsys.readouterr().err


def test_rotate_reports_what_it_re_encrypted(monkeypatch, capsys):
    monkeypatch.setenv("KAVALAI_BO_ENCRYPTION_KEY", generate_key())

    async def rotated(box):
        return 3

    monkeypatch.setattr(secrets, "rotate", rotated)
    assert secrets.main(["rotate"]) == 0
    assert "Re-encrypted 3 stored secret(s)" in capsys.readouterr().out


def test_rotate_fails_when_a_value_does_not_open(monkeypatch, capsys):
    monkeypatch.setenv("KAVALAI_BO_ENCRYPTION_KEY", generate_key())

    async def refused(box):
        raise SecretError("sealed with key abc")

    monkeypatch.setattr(secrets, "rotate", refused)
    assert secrets.main(["rotate"]) == 1
    assert "sealed with key abc" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_rotate_re_seals_the_stored_keys(backoffice_db):
    from kavalai.backoffice import db, providers

    old, new = parse_key(generate_key()), parse_key(generate_key())
    project = db.Project(name="P")
    backoffice_db.add(project)
    await backoffice_db.commit()
    await providers.store_provider(
        backoffice_db,
        project.id,
        "openai",
        box=SecretBox(old),
        api_key="sk-old",
        is_admin=False,
    )

    assert await secrets.rotate(SecretBox(new, [old])) == 1
    assert await providers.client_options(
        backoffice_db, project.id, "openai", SecretBox(new)
    ) == {"api_key": "sk-old"}
