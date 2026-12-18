import json
import os
from pathlib import Path

import pytest
import httpx
from pydantic import BaseModel

from kavalai.llm_clients.base_client import (
    ChatHistory,
    ChatMessage,
    LlmClientParameters,
    ModelStatsReceiver,
    OutputTruncatedError,
)
from kavalai.llm_clients.ollama_client import OllamaClient
from tests.llm_clients.cache_cases import ask_twice_with_a_long_shared_prefix
from tests.llm_clients.truncation_cases import (
    StatsCollector,
    streamed_text_over_the_cap_raises,
    structured_answer_fits_the_cap,
    structured_answer_over_the_cap_raises,
)


class SimpleResponse(BaseModel):
    answer: str


OLLAMA_IMAGE = "ollama/ollama:0.40.16"
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_HOME = Path.home() / ".cache" / "kavalai-tests" / "ollama"


def is_ollama_running(host):
    url = f"http://{host}/api/tags" if "://" not in host else f"{host}/api/tags"
    try:
        response = httpx.get(url, timeout=2.0)
        return response.status_code == 200
    except Exception:
        return False


def requires_ollama(test):
    """A live test: it needs a model server, which a container provides."""
    return pytest.mark.integration(pytest.mark.costly(test))

USER_HISTORY = ChatHistory(messages=[ChatMessage(role="user", content="Say 'Hello'")])


class FakeOllamaClient:
    """Stands in for ``ollama.AsyncClient``: records the call, replays chunks."""

    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or []
        self.error = error
        self.call_kwargs = None

    async def chat(self, **kwargs):
        self.call_kwargs = kwargs
        if self.error is not None:
            raise self.error

        async def stream():
            for chunk in self.chunks:
                yield chunk

        return stream()


class CollectingStats(ModelStatsReceiver):
    def __init__(self):
        self.stats = []

    def receive_model_stats(self, stats):
        self.stats.append(stats)


def make_client(chunks=None, error=None, parameters=None, stats_receiver=None):
    """An OllamaClient talking to a fake Ollama instead of a live server."""
    client = OllamaClient(
        model="llama3.2:1b",
        llm_client_parameters=parameters,
        model_stats_receiver=stats_receiver,
    )
    client.client = FakeOllamaClient(chunks=chunks, error=error)
    return client


# Unit tests (no Ollama server required)


@pytest.mark.asyncio
async def test_streams_deltas_and_reports_token_stats():
    stats_receiver = CollectingStats()
    client = make_client(
        chunks=[
            {"message": {"content": "Hel"}},
            {"message": {"content": "lo"}},
            {"done": True, "prompt_eval_count": 7, "eval_count": 3},
        ],
        stats_receiver=stats_receiver,
    )

    streamer = await client.stream_chat_completions(chat_history=USER_HISTORY)
    contents = [content async for content in streamer]

    assert [c.value for c in contents] == ["Hel", "Hello", "Hello"]
    assert contents[-1].type == "complete"

    (stats,) = stats_receiver.stats
    assert stats.model == "ollama/llama3.2:1b"
    assert (stats.prompt_tokens, stats.completion_tokens, stats.total_tokens) == (
        7,
        3,
        10,
    )
    assert stats.response_data == "Hello"


@pytest.mark.asyncio
async def test_sampling_parameters_are_sent_as_options():
    client = make_client(
        chunks=[{"message": {"content": "hi"}}, {"done": True}],
        parameters=LlmClientParameters(temperature=0.25, top_p=0.9),
    )

    streamer = await client.stream_chat_completions(chat_history=USER_HISTORY)
    [_ async for _ in streamer]

    assert client.client.call_kwargs["options"] == {"temperature": 0.25, "top_p": 0.9}
    assert client.client.call_kwargs["stream"] is True
    assert "format" not in client.client.call_kwargs


@pytest.mark.asyncio
async def test_unset_parameters_send_no_options():
    client = make_client(chunks=[{"message": {"content": "hi"}}, {"done": True}])

    streamer = await client.stream_chat_completions(chat_history=USER_HISTORY)
    [_ async for _ in streamer]

    assert client.client.call_kwargs["options"] == {}
    assert "think" not in client.client.call_kwargs
    assert client.client.call_kwargs["messages"] == [
        {"role": "user", "content": "Say 'Hello'"}
    ]


@pytest.mark.asyncio
async def test_the_output_cap_is_sent_as_num_predict():
    client = make_client(
        chunks=[{"message": {"content": "hi"}}, {"done": True}],
        parameters=LlmClientParameters(max_output_tokens=300),
    )

    await client.chat_completions(chat_history=USER_HISTORY)

    assert client.client.call_kwargs["options"] == {"num_predict": 300}


@pytest.mark.parametrize(
    ("effort", "think"), [("high", "high"), ("low", "low"), ("none", False)]
)
@pytest.mark.asyncio
async def test_reasoning_effort_is_sent_as_think(effort, think):
    client = make_client(
        chunks=[{"message": {"content": "hi"}}, {"done": True}],
        parameters=LlmClientParameters(reasoning_effort=effort),
    )

    await client.chat_completions(chat_history=USER_HISTORY)

    assert client.client.call_kwargs["think"] == think


@pytest.mark.asyncio
async def test_a_stop_at_the_length_limit_raises_and_is_recorded():
    stats_receiver = CollectingStats()
    client = make_client(
        chunks=[
            {"message": {"content": '{"answer": "Pa'}},
            {
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 7,
                "eval_count": 16,
            },
        ],
        parameters=LlmClientParameters(max_output_tokens=16),
        stats_receiver=stats_receiver,
    )

    with pytest.raises(OutputTruncatedError) as caught:
        await client.chat_completions(
            chat_history=USER_HISTORY, response_model=SimpleResponse
        )

    assert (caught.value.reason, caught.value.max_output_tokens) == ("length", 16)
    assert caught.value.partial_output == '{"answer": "Pa'
    (stat,) = stats_receiver.stats
    assert (stat.prompt_tokens, stat.completion_tokens) == (7, 16)


@pytest.mark.asyncio
async def test_response_model_requests_the_json_schema():
    """The response model's schema is sent, not the legacy `format="json"`.

    Plain JSON mode only constrains the output to *valid* JSON, so a small
    model can satisfy it with an object of an entirely different shape.
    """
    payload = '{"answer": "Paris"}'
    client = make_client(
        chunks=[{"message": {"content": payload}}, {"done": True}],
    )

    result = await client.chat_completions(
        chat_history=USER_HISTORY, response_model=SimpleResponse
    )

    assert client.client.call_kwargs["format"] == SimpleResponse.model_json_schema()
    assert result == SimpleResponse(answer="Paris")


@pytest.mark.asyncio
async def test_provider_error_surfaces_on_the_stream():
    client = make_client(error=ValueError("ollama exploded"))

    with pytest.raises(RuntimeError, match="ollama exploded"):
        streamer = await client.stream_chat_completions(chat_history=USER_HISTORY)
        async for _ in streamer:
            pass


def test_host_and_timeout_defaults(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    client = OllamaClient(model="llama3.2:1b")
    assert client.host == "http://localhost:11434"
    assert client.timeout == 30.0


def test_ollama_parameters():
    params = LlmClientParameters(temperature=0.0, top_p=1.0, timeout_seconds=45.0)
    client = OllamaClient(model="llama3.2:1b", llm_client_parameters=params)

    assert client.timeout == 45.0
    assert client.model == "llama3.2:1b"


# Integration tests: a real Ollama server, in a container unless one is named


@pytest.fixture(scope="module")
def ollama_host():
    """The address of an Ollama server that has the test model.

    The server ``OLLAMA_HOST`` names when one answers there, otherwise a
    container of a pinned image. The container keeps its models in
    ``~/.cache/kavalai-tests/ollama``, so the model is downloaded once and not
    on every run.
    """
    configured = os.getenv("OLLAMA_HOST")
    if configured and is_ollama_running(configured):
        yield configured
        return
    from testcontainers.ollama import OllamaContainer

    OLLAMA_HOME.mkdir(parents=True, exist_ok=True)
    container = OllamaContainer(OLLAMA_IMAGE, ollama_home=OLLAMA_HOME)
    try:
        container.start()
    except Exception as error:
        pytest.skip(f"No Ollama server: Docker could not start one ({error})")
    try:
        if OLLAMA_MODEL not in {model["name"] for model in container.list_models()}:
            container.pull_model(OLLAMA_MODEL)
        yield container.get_endpoint()
    finally:
        container.stop()


@pytest.fixture
def ollama_client(ollama_host):
    return OllamaClient(model=OLLAMA_MODEL, host=ollama_host)


@pytest.fixture
def real_client(ollama_host):
    def build(stats, **parameters):
        return OllamaClient(
            model=OLLAMA_MODEL,
            llm_client_parameters=LlmClientParameters(
                timeout_seconds=300.0, **parameters
            ),
            model_stats_receiver=stats,
            host=ollama_host,
        )

    return build


@requires_ollama
async def test_ollama_structured_answer_within_a_generous_cap(real_client):
    stats = StatsCollector()
    client = real_client(stats, max_output_tokens=1024)
    await structured_answer_fits_the_cap(client, stats, cap=1024)


@requires_ollama
async def test_ollama_structured_answer_over_the_cap_raises(real_client):
    stats = StatsCollector()
    client = real_client(stats, max_output_tokens=40)
    error = await structured_answer_over_the_cap_raises(client, stats, cap=40)
    assert error.reason == "length"


@requires_ollama
async def test_ollama_streamed_text_over_the_cap_raises(real_client):
    stats = StatsCollector()
    client = real_client(stats, max_output_tokens=40)
    await streamed_text_over_the_cap_raises(client, stats, cap=40)


@requires_ollama
@pytest.mark.asyncio
async def test_ollama_chat_completions(ollama_client):
    streamer = await ollama_client.stream_chat_completions(chat_history=USER_HISTORY)

    contents = [content async for content in streamer]

    assert len(contents) >= 2
    assert any(c.type == "partial" for c in contents)
    assert contents[-1].type == "complete"
    assert "Hello" in contents[-1].value


@requires_ollama
@pytest.mark.asyncio
async def test_ollama_structured_output(ollama_client):
    chat_history = ChatHistory(
        messages=[
            ChatMessage(
                role="user",
                content="What is the capital of France? Respond in JSON format with field 'answer'.",
            )
        ]
    )

    streamer = await ollama_client.stream_chat_completions(
        chat_history=chat_history, response_model=SimpleResponse
    )

    contents = [content async for content in streamer]

    assert contents[-1].type == "complete"
    data = json.loads(contents[-1].value)
    assert "Paris" in data["answer"]


@pytest.mark.asyncio
async def test_system_only_history_is_sent_as_a_user_turn():
    """Ollama passes roles through, so the normalisation has to happen first."""
    client = make_client(chunks=[{"message": {"content": "hi"}}, {"done": True}])

    streamer = await client.stream_chat_completions(
        chat_history=ChatHistory(
            messages=[ChatMessage(role="system", content="Say 'Hello'")]
        )
    )
    [_ async for _ in streamer]

    assert client.client.call_kwargs["messages"] == [
        {"role": "user", "content": "Say 'Hello'"}
    ]


@requires_ollama
async def test_ollama_reuses_a_repeated_prompt_without_reporting_it(real_client):
    """Ollama keeps a repeated prefix by itself but reports no cache read.

    Each call records its whole input and no cached count, and
    ``prompt_cache`` sends nothing. The prefix is kept below the model's
    default context window, which Ollama would otherwise truncate.
    """
    stats = StatsCollector()
    await ask_twice_with_a_long_shared_prefix(
        real_client(stats, prompt_cache="short"), rules=80
    )

    first, second = stats.calls
    assert first.prompt_tokens > 1000
    assert abs(second.prompt_tokens - first.prompt_tokens) < 50
    assert second.cached_prompt_tokens is None


def test_prompt_cache_sends_nothing_to_ollama():
    cached = make_client(
        parameters=LlmClientParameters(prompt_cache="long", prompt_cache_key="k")
    )

    assert cached._call_kwargs(USER_HISTORY, None) == make_client()._call_kwargs(
        USER_HISTORY, None
    )
