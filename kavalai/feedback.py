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

What a chat application reports about the answers it received.

A person rates an answer with a thumb or with one to five stars, writes a
comment in markdown, and — in an internal testing tool — attaches screenshots.
:class:`FeedbackIn` is that report as it arrives over HTTP;
:meth:`kavalai.agent_service.AgentService.add_feedback` records it in the
agent database beside the run it is about, and the backoffice reads it from
there.

The module uses the standard library and Pydantic only, so it is importable
under Pyodide, where the same service records feedback into the browser's
SQLite store.
"""

import base64
import binascii
from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

FEEDBACK_MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
"""The image types an attachment may have.

SVG is not among them: an SVG document can carry script, and the backoffice
displays attachments to every member of the project.
"""

VOTES = {"up": 1, "down": -1}
"""A vote as it travels (``up``/``down``) and as it is stored (``1``/``-1``)."""

MAX_TEXT_CHARS = 20_000
MAX_TAGS = 20
MAX_TAG_CHARS = 64


class FeedbackError(ValueError):
    """The feedback cannot be recorded as sent: the message says why."""


class FeedbackTargetNotFound(LookupError):
    """The run or session the feedback names does not exist for this agent."""


class FeedbackSettings(BaseModel):
    """What an agent server accepts as feedback.

    ``enabled`` serves ``POST /feedback``; the route is mounted only when the
    engine records into an agent database, since there is nowhere else to put
    the feedback. ``attachments`` accepts image attachments. It is off by
    default: anyone who can reach the chat could then store images in the
    operator's database, which suits an internal testing tool and not a public
    website. ``max_attachments`` bounds the attachments of one feedback,
    counted over every report sent under one ``client_key``, and
    ``max_attachment_bytes`` the decoded size of each.
    """

    enabled: bool = True
    attachments: bool = False
    max_attachments: int = Field(default=5, ge=0)
    max_attachment_bytes: int = Field(default=2_000_000, ge=1)


class FeedbackAttachmentIn(BaseModel):
    """An image sent as a ``data:`` URL, e.g. ``data:image/png;base64,…``."""

    data_url: str
    name: Optional[str] = Field(default=None, max_length=200)


class FeedbackIn(BaseModel):
    """One feedback report, the body of ``POST /feedback``.

    ``run_id`` names the answer being rated and ``session_id`` a whole
    conversation; at least one is required, and a run implies its session.
    A report repeated under the same ``client_key`` within one session updates
    the recorded feedback instead of adding another: the values it carries
    replace the stored ones, the values it leaves out keep theirs, and its
    attachments are added. That is how a vote followed by a comment stays one
    record, and how a changed vote replaces the earlier one.

    ``vote`` is ``up`` or ``down`` and ``rating`` one to five stars.
    ``comment`` is what the person wrote, in markdown; ``correction`` what the
    answer should have been — the material of an evaluation case. ``tags`` are
    the application's own categories, such as ``wrong-price``; ``source``
    names the application, ``author`` is its own opaque identifier of the
    person, and ``metadata`` holds anything else it wants kept with the report,
    such as the page or the application's version.
    """

    run_id: Optional[UUID] = None
    session_id: Optional[UUID] = None
    client_key: Optional[str] = Field(default=None, min_length=1, max_length=200)
    vote: Optional[Literal["up", "down"]] = None
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    comment: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)
    correction: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)
    tags: Optional[list[str]] = Field(default=None, max_length=MAX_TAGS)
    source: Optional[str] = Field(default=None, max_length=100)
    author: Optional[str] = Field(default=None, max_length=200)
    metadata: Optional[dict[str, Any]] = None
    attachments: list[FeedbackAttachmentIn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "FeedbackIn":
        if self.run_id is None and self.session_id is None:
            raise ValueError("name the run_id or the session_id the feedback is about")
        for name in ("comment", "correction"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                setattr(self, name, None)
        if self.tags is not None:
            self.tags = [tag.strip() for tag in self.tags if tag.strip()]
            if any(len(tag) > MAX_TAG_CHARS for tag in self.tags):
                raise ValueError(f"a tag is at most {MAX_TAG_CHARS} characters")
        if not (
            self.vote
            or self.rating
            or self.comment
            or self.correction
            or self.tags
            or self.attachments
        ):
            raise ValueError(
                "the feedback is empty: send a vote, a rating, a comment, "
                "a correction, tags or an attachment"
            )
        return self


def _sniff_image(data: bytes) -> Optional[str]:
    """The media type the bytes begin like, among :data:`FEEDBACK_MEDIA_TYPES`."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode_image(data_url: str, max_bytes: int) -> tuple[str, bytes]:
    """The media type and bytes of a base64 ``data:`` URL holding an image.

    The declared type must be one of :data:`FEEDBACK_MEDIA_TYPES` and the bytes
    must begin like it: a declaration alone is not trusted, because the
    backoffice serves the file under the recorded type.

    Raises:
        FeedbackError: The URL is not a base64 image of an accepted type, or
            it decodes to more than ``max_bytes``.
    """
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:"):
        raise FeedbackError("an attachment must be a data: URL")
    parameters = header[len("data:") :].split(";")
    declared = parameters[0].strip().lower()
    if "base64" not in (p.strip().lower() for p in parameters[1:]):
        raise FeedbackError("an attachment must be base64-encoded")
    if declared not in FEEDBACK_MEDIA_TYPES:
        accepted = ", ".join(FEEDBACK_MEDIA_TYPES)
        raise FeedbackError(f"an attachment must be one of {accepted}")
    if len(payload) > (max_bytes * 4) // 3 + 4:
        raise FeedbackError(f"an attachment is at most {max_bytes} bytes")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise FeedbackError("an attachment is not valid base64") from None
    if len(data) > max_bytes:
        raise FeedbackError(f"an attachment is at most {max_bytes} bytes")
    if _sniff_image(data) != declared:
        raise FeedbackError(f"the attachment is not a {declared} image")
    return declared, data


def vote_value(vote: Optional[str]) -> Optional[int]:
    """The stored value of a vote."""
    return VOTES[vote] if vote else None


def vote_name(value: Optional[int]) -> Optional[Literal["up", "down"]]:
    """The vote a stored value stands for."""
    if value is None:
        return None
    return "up" if value > 0 else "down"


class FeedbackAttachmentInfo(BaseModel):
    """An attachment without its bytes, as a list of feedback shows it."""

    id: UUID
    media_type: str
    name: Optional[str] = None
    size_bytes: int


class FeedbackRecord(BaseModel):
    """One recorded feedback, as the backoffice lists it."""

    id: UUID
    agent_id: UUID
    agent_name: Optional[str] = None
    session_id: UUID
    run_id: Optional[UUID] = None
    external_id: Optional[str] = None
    vote: Optional[Literal["up", "down"]] = None
    rating: Optional[int] = None
    comment: Optional[str] = None
    correction: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    source: Optional[str] = None
    author: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None
    attachments: list[FeedbackAttachmentInfo] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class FeedbackPage(BaseModel):
    """A page of :class:`FeedbackRecord`, newest first, and how many match."""

    items: list[FeedbackRecord]
    total_count: int


class FeedbackDay(BaseModel):
    """The votes of one day; ``date`` is ``YYYY-MM-DD`` in the database's zone."""

    date: str
    up: int
    down: int


class FeedbackSessionCounts(BaseModel):
    """Conversations by what their votes say.

    ``total`` counts the conversations started in the range, ``rated`` those
    with at least one vote in it. A rated conversation is ``positive`` when
    every vote is up, ``negative`` when every vote is down and ``mixed``
    otherwise. Coverage — ``rated / total`` — is worth reading beside the
    ratio: people rate rarely, and more readily when something went wrong.
    """

    total: int = 0
    rated: int = 0
    positive: int = 0
    negative: int = 0
    mixed: int = 0


class FeedbackSummary(BaseModel):
    """Feedback added up over a period.

    ``rating_counts`` holds how many ratings gave one to five stars, at
    indexes 0 to 4; ``rating_average`` is ``None`` without ratings.
    """

    votes_up: int = 0
    votes_down: int = 0
    ratings: int = 0
    rating_average: Optional[float] = None
    rating_counts: list[int] = Field(default_factory=lambda: [0] * 5)
    comments: int = 0
    attachments: int = 0
    sessions: FeedbackSessionCounts = Field(default_factory=FeedbackSessionCounts)
    by_day: list[FeedbackDay] = Field(default_factory=list)
