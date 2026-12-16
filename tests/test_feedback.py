import base64
from uuid import uuid4

import pytest
from pydantic import ValidationError

from kavalai.feedback import (
    FeedbackError,
    FeedbackIn,
    FeedbackSettings,
    decode_image,
    vote_name,
    vote_value,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
GIF = b"GIF89a" + b"\x00" * 16
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 8


def data_url(data: bytes, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"


class TestFeedbackIn:
    def test_a_vote_on_a_run(self):
        report = FeedbackIn(run_id=uuid4(), vote="up")
        assert report.vote == "up"
        assert report.attachments == []

    def test_names_a_run_or_a_session(self):
        with pytest.raises(ValidationError, match="run_id or the session_id"):
            FeedbackIn(vote="up")

    def test_refuses_an_empty_report(self):
        with pytest.raises(ValidationError, match="the feedback is empty"):
            FeedbackIn(session_id=uuid4(), comment="   ", tags=[" "])

    def test_blank_text_is_no_text(self):
        report = FeedbackIn(session_id=uuid4(), vote="down", comment="  ")
        assert report.comment is None

    def test_tags_are_trimmed_and_bounded(self):
        report = FeedbackIn(session_id=uuid4(), tags=[" slow ", ""])
        assert report.tags == ["slow"]
        with pytest.raises(ValidationError, match="at most 64"):
            FeedbackIn(session_id=uuid4(), tags=["x" * 65])
        with pytest.raises(ValidationError):
            FeedbackIn(session_id=uuid4(), tags=["t"] * 21)

    @pytest.mark.parametrize("rating", [0, 6])
    def test_rating_is_one_to_five(self, rating):
        with pytest.raises(ValidationError):
            FeedbackIn(session_id=uuid4(), rating=rating)

    def test_refuses_an_unknown_vote(self):
        with pytest.raises(ValidationError):
            FeedbackIn(session_id=uuid4(), vote="meh")

    def test_an_attachment_alone_is_feedback(self):
        report = FeedbackIn(
            session_id=uuid4(), attachments=[{"data_url": data_url(PNG)}]
        )
        assert report.attachments[0].data_url.startswith("data:image/png")


class TestDecodeImage:
    @pytest.mark.parametrize(
        ("data", "media_type"),
        [
            (PNG, "image/png"),
            (JPEG, "image/jpeg"),
            (GIF, "image/gif"),
            (WEBP, "image/webp"),
        ],
    )
    def test_accepts_the_listed_images(self, data, media_type):
        assert decode_image(data_url(data, media_type), 1000) == (media_type, data)

    def test_the_bytes_must_match_the_declared_type(self):
        with pytest.raises(FeedbackError, match="not a image/jpeg image"):
            decode_image(data_url(PNG, "image/jpeg"), 1000)

    def test_refuses_svg(self):
        svg = b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>"
        with pytest.raises(FeedbackError, match="must be one of"):
            decode_image(data_url(svg, "image/svg+xml"), 1000)

    def test_refuses_a_plain_url(self):
        with pytest.raises(FeedbackError, match="data: URL"):
            decode_image("https://example.com/shot.png", 1000)

    def test_refuses_url_encoding(self):
        with pytest.raises(FeedbackError, match="base64"):
            decode_image("data:image/png,%89PNG", 1000)

    def test_refuses_broken_base64(self):
        with pytest.raises(FeedbackError, match="not valid base64"):
            decode_image("data:image/png;base64,@@@@", 1000)

    def test_refuses_an_image_over_the_limit(self):
        with pytest.raises(FeedbackError, match="at most 20 bytes"):
            decode_image(data_url(PNG + b"\x00" * 10), 20)
        with pytest.raises(FeedbackError, match="at most 4 bytes"):
            decode_image(data_url(PNG), 4)

    def test_media_type_is_case_insensitive(self):
        url = data_url(PNG).replace("image/png;base64", "IMAGE/PNG;Base64")
        assert decode_image(url, 1000) == ("image/png", PNG)


def test_votes_round_trip():
    assert vote_value("up") == 1
    assert vote_value("down") == -1
    assert vote_value(None) is None
    assert vote_name(1) == "up"
    assert vote_name(-1) == "down"
    assert vote_name(None) is None


def test_settings_accept_no_attachments_by_default():
    settings = FeedbackSettings()
    assert settings.enabled
    assert not settings.attachments
    assert settings.max_attachments == 5
