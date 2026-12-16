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

The model-provider keys the backoffice uses for its own model calls.

The backoffice calls a model when it analyses the sentiment of conversations.
Those calls are the operator's, billed to an account the operator chooses per
project, so a project may store a provider's API key — sealed with
:mod:`kavalai.backoffice.secrets` — and settings such as a base URL. A project
without a stored key uses the key in the backoffice's own environment
(``OPENAI_API_KEY`` and the like), which the provider client reads by itself.

A stored key never leaves the server. :func:`provider_status` reports whether a
key is set and where it comes from; :func:`client_options` hands the opened key
to the client constructor and to nothing else.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Optional
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kavalai.backoffice.db import ProviderCredential, User
from kavalai.backoffice.secrets import Sealed, SecretBox, SecretError


@dataclass(frozen=True)
class ProviderOption:
    """A setting of a provider that is not secret.

    ``argument`` is the client constructor's keyword. ``admin_only`` marks an
    address the backoffice would send the key to: whoever may set it could
    otherwise send a stored key to a server of their choosing, so only an
    administrator may.
    """

    name: str
    label: str
    argument: str
    env: Optional[str] = None
    admin_only: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    """A provider whose key and settings a project may store."""

    name: str
    label: str
    key_env: Optional[str]
    options: tuple[ProviderOption, ...] = field(default_factory=tuple)

    def option(self, name: str) -> Optional[ProviderOption]:
        return next((option for option in self.options if option.name == name), None)


# The built-in providers with a key or an address; ``browser`` has neither.
PROVIDERS: dict[str, ProviderSpec] = {
    spec.name: spec
    for spec in (
        ProviderSpec(
            "openai",
            "OpenAI",
            "OPENAI_API_KEY",
            (ProviderOption("base_url", "Base URL", "base_url", admin_only=True),),
        ),
        ProviderSpec(
            "anthropic",
            "Anthropic",
            "ANTHROPIC_API_KEY",
            (ProviderOption("base_url", "Base URL", "base_url", admin_only=True),),
        ),
        ProviderSpec("gemini", "Google Gemini", "GEMINI_API_KEY"),
        ProviderSpec(
            "scaleway",
            "Scaleway",
            "SCW_SECRET_KEY",
            (
                ProviderOption(
                    "project_id",
                    "Project ID",
                    "project_id",
                    env="SCW_DEFAULT_PROJECT_ID",
                ),
                ProviderOption("base_url", "Base URL", "base_url", admin_only=True),
            ),
        ),
        ProviderSpec(
            "ollama",
            "Ollama",
            None,
            (
                ProviderOption(
                    "host", "Host", "host", env="OLLAMA_HOST", admin_only=True
                ),
            ),
        ),
    )
}


class ProviderError(ValueError):
    """A provider, an option or a value is refused; the message says why."""


class ProviderOptionStatus(BaseModel):
    """One setting: its stored value, and whether the environment sets it."""

    name: str
    label: str
    value: Optional[str] = None
    from_environment: bool = False
    admin_only: bool = False


class ProviderStatus(BaseModel):
    """What the API tells about a provider of a project.

    ``key_source`` is ``stored`` when the project stores a key, ``environment``
    when the backoffice's environment supplies one, and ``None`` when neither
    does. ``needs_key`` is false for a provider that takes none.
    """

    provider: str
    label: str
    needs_key: bool
    has_key: bool
    key_source: Optional[str] = None
    key_env: Optional[str] = None
    options: list[ProviderOptionStatus]
    updated_at: Optional[datetime] = None
    updated_by: Optional[str] = None


def _context(project_id: UUID, provider: str) -> str:
    """What a sealed key is bound to: its project and provider."""
    return f"provider-credential:{project_id}:{provider}"


def spec_of(provider: str) -> ProviderSpec:
    """The provider's specification.

    Raises:
        ProviderError: The provider is not one a key may be stored for.
    """
    spec = PROVIDERS.get(provider)
    if spec is None:
        known = ", ".join(PROVIDERS)
        raise ProviderError(f"unknown provider {provider!r}; expected one of {known}")
    return spec


async def _rows(session: AsyncSession, project_id: UUID) -> dict[str, Any]:
    stmt = (
        select(ProviderCredential, User.email)
        .outerjoin(User, ProviderCredential.updated_by == User.id)
        .where(ProviderCredential.project_id == project_id)
    )
    return {
        row.provider: (row, email) for row, email in (await session.execute(stmt)).all()
    }


async def provider_status(
    session: AsyncSession, project_id: UUID, environ: Mapping[str, str]
) -> list[ProviderStatus]:
    """Every provider of the catalogue as the project sees it, without the key."""
    rows = await _rows(session, project_id)
    statuses = []
    for spec in PROVIDERS.values():
        row, email = rows.get(spec.name, (None, None))
        stored_key = row is not None and row.ciphertext is not None
        env_key = bool(spec.key_env and environ.get(spec.key_env))
        stored_options = (row.options if row is not None else None) or {}
        statuses.append(
            ProviderStatus(
                provider=spec.name,
                label=spec.label,
                needs_key=spec.key_env is not None,
                has_key=stored_key or env_key,
                key_source="stored"
                if stored_key
                else ("environment" if env_key else None),
                key_env=spec.key_env,
                options=[
                    ProviderOptionStatus(
                        name=option.name,
                        label=option.label,
                        value=stored_options.get(option.name),
                        from_environment=bool(option.env and environ.get(option.env)),
                        admin_only=option.admin_only,
                    )
                    for option in spec.options
                ],
                updated_at=row.updated_at if row is not None else None,
                updated_by=email,
            )
        )
    return statuses


async def store_provider(
    session: AsyncSession,
    project_id: UUID,
    provider: str,
    *,
    box: Optional[SecretBox],
    api_key: Optional[str] = None,
    options: Optional[Mapping[str, Optional[str]]] = None,
    is_admin: bool,
    user_id: Optional[UUID] = None,
) -> None:
    """Store a provider's key and/or settings for a project.

    ``api_key`` replaces the stored key when given and not blank; omitted, the
    stored key is kept. ``options`` replaces the named settings; ``None`` or
    an empty string clears one, a setting not named is kept.

    Raises:
        ProviderError: The provider or an option is unknown, the provider
            takes no key, an address is set by someone other than an
            administrator, or there is no encryption key to seal a key with.
    """
    spec = spec_of(provider)
    options = dict(options or {})
    for name in options:
        option = spec.option(name)
        if option is None:
            known = ", ".join(o.name for o in spec.options) or "none"
            raise ProviderError(f"{spec.label} has no setting {name!r}; it has {known}")
        if option.admin_only and not is_admin:
            raise ProviderError(f"only an administrator may set the {option.label}")
    key = (api_key or "").strip()
    if key and spec.key_env is None:
        raise ProviderError(f"{spec.label} takes no API key")
    if key and box is None:
        raise ProviderError(
            "API keys cannot be stored: set KAVALAI_BO_ENCRYPTION_KEY on the "
            "backoffice (python -m kavalai.backoffice.secrets generate-key)"
        )

    row = (
        await session.execute(
            select(ProviderCredential).where(
                ProviderCredential.project_id == project_id,
                ProviderCredential.provider == provider,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ProviderCredential(project_id=project_id, provider=provider)
        session.add(row)
    if key:
        sealed = box.seal(key, _context(project_id, provider))
        row.key_id, row.nonce, row.ciphertext = (
            sealed.key_id,
            sealed.nonce,
            sealed.ciphertext,
        )
    merged = dict(row.options or {})
    for name, value in options.items():
        value = (value or "").strip()
        if value:
            merged[name] = value
        else:
            merged.pop(name, None)
    row.options = merged or None
    row.updated_by = user_id
    await session.commit()


async def remove_provider(
    session: AsyncSession, project_id: UUID, provider: str
) -> bool:
    """Remove a project's stored key and settings of a provider.

    Returns whether anything was stored. The provider then falls back to the
    backoffice's environment.
    """
    spec_of(provider)
    row = (
        await session.execute(
            select(ProviderCredential).where(
                ProviderCredential.project_id == project_id,
                ProviderCredential.provider == provider,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return False
    await session.delete(row)
    await session.commit()
    return True


async def client_options(
    session: AsyncSession,
    project_id: UUID,
    provider: str,
    box: Optional[SecretBox],
) -> dict[str, str]:
    """The constructor arguments of the provider's client for this project.

    The opened API key under ``api_key`` and the stored settings under their
    constructor names. What is not stored is left out, so the client falls
    back to the backoffice's environment.

    Raises:
        SecretError: A key is stored but cannot be opened — no encryption key
            is configured, or not the one that sealed it.
    """
    spec = PROVIDERS.get(provider)
    if spec is None:
        return {}
    row = (
        await session.execute(
            select(ProviderCredential).where(
                ProviderCredential.project_id == project_id,
                ProviderCredential.provider == provider,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return {}
    arguments: dict[str, str] = {}
    for name, value in (row.options or {}).items():
        option = spec.option(name)
        if option is not None and value:
            arguments[option.argument] = value
    if row.ciphertext is not None:
        if box is None:
            raise SecretError(
                f"the {spec.label} key of this project is stored encrypted, and "
                "KAVALAI_BO_ENCRYPTION_KEY is not set"
            )
        arguments["api_key"] = box.open(
            Sealed(row.key_id or "", row.nonce or b"", row.ciphertext),
            _context(project_id, provider),
        )
    return arguments


async def reseal_all(session: AsyncSession, box: SecretBox) -> int:
    """Re-seal every stored key under the box's current key; return how many.

    Raises:
        SecretError: A key cannot be opened with the keys the box holds;
            nothing is changed then.
    """
    rows = (
        (
            await session.execute(
                select(ProviderCredential).where(
                    ProviderCredential.ciphertext.is_not(None)
                )
            )
        )
        .scalars()
        .all()
    )
    count = 0
    for row in rows:
        sealed = Sealed(row.key_id or "", row.nonce or b"", row.ciphertext)
        if box.is_current(sealed):
            continue
        context = _context(row.project_id, row.provider)
        fresh = box.seal(box.open(sealed, context), context)
        row.key_id, row.nonce, row.ciphertext = (
            fresh.key_id,
            fresh.nonce,
            fresh.ciphertext,
        )
        count += 1
    await session.commit()
    return count
