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

Encryption of the secrets the backoffice stores, such as provider API keys.

Each value is sealed with AES-256-GCM under the **encryption key** the
deployment supplies in ``KAVALAI_BO_ENCRYPTION_KEY``. The key is not the
session-cookie secret: rotating the cookie key signs everyone out, and must not
also make every stored secret unreadable. A sealed value carries the id of the
key that sealed it, so a deployment can introduce a new key while the old one
is still listed in ``KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS``, and
``python -m kavalai.backoffice.secrets rotate`` re-seals every value under the
new key. Each value is bound to the row it belongs to — the project and the
provider — so a sealed key copied into another row does not open there.

Usage::

    python -m kavalai.backoffice.secrets generate-key
    python -m kavalai.backoffice.secrets rotate
"""

import argparse
import asyncio
import base64
import binascii
import hashlib
import os
import secrets as token_source
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_BYTES = 32
NONCE_BYTES = 12


class SecretError(ValueError):
    """A key is malformed, or a sealed value cannot be opened with the keys held."""


@dataclass(frozen=True)
class Sealed:
    """A value sealed by :meth:`SecretBox.seal`: the key's id, nonce and ciphertext."""

    key_id: str
    nonce: bytes
    ciphertext: bytes


def generate_key() -> str:
    """A new encryption key, as ``KAVALAI_BO_ENCRYPTION_KEY`` takes it."""
    return base64.urlsafe_b64encode(token_source.token_bytes(KEY_BYTES)).decode()


def parse_key(text: str) -> bytes:
    """The 32 bytes a base64 key stands for.

    Raises:
        SecretError: The text is not base64 of exactly 32 bytes.
    """
    try:
        key = base64.urlsafe_b64decode(text.strip().encode())
    except (binascii.Error, ValueError):
        raise SecretError("an encryption key must be base64") from None
    if len(key) != KEY_BYTES:
        raise SecretError(
            f"an encryption key must be {KEY_BYTES} bytes, base64-encoded; "
            "generate one with python -m kavalai.backoffice.secrets generate-key"
        )
    return key


def key_id(key: bytes) -> str:
    """A short, stable name for a key that reveals nothing about it."""
    return hashlib.sha256(b"kavalai-key-id:" + key).hexdigest()[:16]


class SecretBox:
    """Seals and opens values with the current key and any previous ones.

    Args:
        current: The key new values are sealed with.
        previous: Keys values sealed earlier may still be under; they open
            values and never seal them.
    """

    def __init__(self, current: bytes, previous: Iterable[bytes] = ()) -> None:
        self.current_id = key_id(current)
        self._keys = {key_id(key): AESGCM(key) for key in previous}
        self._keys[self.current_id] = AESGCM(current)

    def seal(self, plaintext: str, context: str) -> Sealed:
        """Seal ``plaintext`` for the row ``context`` names."""
        nonce = token_source.token_bytes(NONCE_BYTES)
        ciphertext = self._keys[self.current_id].encrypt(
            nonce, plaintext.encode(), context.encode()
        )
        return Sealed(self.current_id, nonce, ciphertext)

    def open(self, sealed: Sealed, context: str) -> str:
        """The plaintext of a value sealed for the row ``context`` names.

        Raises:
            SecretError: The key that sealed it is not held, or the value was
                altered or belongs to another row.
        """
        cipher = self._keys.get(sealed.key_id)
        if cipher is None:
            raise SecretError(
                f"the value was sealed with key {sealed.key_id}, which is not "
                "configured; list it in KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS"
            )
        try:
            return cipher.decrypt(
                sealed.nonce, sealed.ciphertext, context.encode()
            ).decode()
        except InvalidTag:
            raise SecretError(
                "the value cannot be opened: altered or misplaced"
            ) from None

    def is_current(self, sealed: Sealed) -> bool:
        """Whether the value is sealed with the current key."""
        return sealed.key_id == self.current_id


def secret_box_from_settings(
    current: Optional[str], previous: Optional[str] = None
) -> Optional[SecretBox]:
    """The box the settings describe, or ``None`` without a current key.

    ``previous`` is a comma-separated list of earlier keys.

    Raises:
        SecretError: A key is malformed.
    """
    if not current or not current.strip():
        return None
    earlier = [parse_key(part) for part in (previous or "").split(",") if part.strip()]
    return SecretBox(parse_key(current), earlier)


def secret_box_from_env() -> Optional[SecretBox]:
    """The box ``KAVALAI_BO_ENCRYPTION_KEY`` and ``…_PREVIOUS`` describe."""
    return secret_box_from_settings(
        os.environ.get("KAVALAI_BO_ENCRYPTION_KEY"),
        os.environ.get("KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS"),
    )


async def rotate(box: SecretBox) -> int:
    """Re-seal every stored secret under the current key; return how many."""
    from kavalai.backoffice import providers
    from kavalai.backoffice.db import AsyncBackofficeSession

    async with AsyncBackofficeSession() as session:
        return await providers.reseal_all(session, box)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kavalai.backoffice.secrets",
        description="Manage the key the backoffice encrypts stored secrets with.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate-key", help="Print a new encryption key.")
    commands.add_parser(
        "rotate",
        help=(
            "Re-encrypt every stored secret under KAVALAI_BO_ENCRYPTION_KEY. "
            "List the key it replaces in KAVALAI_BO_ENCRYPTION_KEY_PREVIOUS."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "generate-key":
        print(generate_key())
        return 0
    try:
        box = secret_box_from_env()
    except SecretError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if box is None:
        print("error: KAVALAI_BO_ENCRYPTION_KEY is not set", file=sys.stderr)
        return 2
    try:
        count = asyncio.run(rotate(box))
    except SecretError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Re-encrypted {count} stored secret(s) under key {box.current_id}.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
