"""What an evaluator grades: a running agent server, or an engine in-process."""

from kavalai.eval import AgentServerTarget, EngineTarget, SimpleEvaluator
from kavalai.testing import ScriptedLlmClient
from kavalai.workflow import WorkflowBuilder


def reply_engine(replies, stream_output=True):
    """An engine of one model step, answered from a script."""
    return (
        WorkflowBuilder("demo", llm_model="fake/scripted")
        .data_type("input", {"user_message": str})
        .data_type("output", {"agent_response": str})
        .start("reply")
        .llm(
            "reply",
            prompt="Answer: {{ context.input.user_message }}",
            output="output",
            next="end",
            stream_output=stream_output,
        )
        .end()
        .build_engine(client_factory=ScriptedLlmClient(replies))
    )


async def test_an_engine_is_graded_in_process():
    target = EngineTarget(reply_engine([{"agent_response": "Hello world"}]))

    result = await SimpleEvaluator(target=target).evaluate(
        {"user_message": "Hi"},
        {"agent_response": {"contains": "hello"}},
        name="greeting",
    )

    assert result.passed, result.reason
    assert result.output == {"agent_response": "Hello world"}


async def test_an_engine_run_is_measured():
    target = EngineTarget(reply_engine([{"agent_response": "Hello world"}]))

    result = await SimpleEvaluator(target=target).evaluate({"user_message": "Hi"})

    assert result.duration_seconds > 0
    # The step streams its answer, so there is a moment the first of it showed.
    assert 0 < result.first_event_seconds <= result.duration_seconds
    assert result.model_calls == 1
    assert result.prompt_tokens > 0
    assert result.completion_tokens > 0


async def test_an_engine_that_streams_nothing_has_no_first_event():
    target = EngineTarget(
        reply_engine([{"agent_response": "Hello world"}], stream_output=False)
    )

    result = await SimpleEvaluator(target=target).evaluate({"user_message": "Hi"})

    assert result.passed
    assert result.first_event_seconds is None


async def test_a_failed_engine_run_fails_its_case():
    target = EngineTarget(reply_engine([RuntimeError("the model is down")]))

    result = await SimpleEvaluator(target=target).evaluate(
        {"user_message": "Hi"}, name="greeting"
    )

    assert not result.passed
    assert "the agent run failed" in result.reason
    assert result.output is None


async def test_an_engine_run_is_recorded_under_the_case(monkeypatch):
    engine = reply_engine([{"agent_response": "Hello world"}])
    seen = {}
    run_stream = engine.run_stream

    def record(input_data, **options):
        seen.update(options)
        return run_stream(input_data, **options)

    monkeypatch.setattr(engine, "run_stream", record)

    await SimpleEvaluator(target=EngineTarget(engine), tag="b").evaluate(
        {"user_message": "Hi"}, name="greeting"
    )

    assert seen["external_id"] == "eval:b:greeting"


async def test_an_agent_server_run_is_timed(transport):
    target = AgentServerTarget("http://agent", transport=transport)

    result = await SimpleEvaluator(target=target).evaluate({"user_message": "Hi"})

    assert result.passed
    assert result.duration_seconds > 0
    # One response carries the whole answer, and no token counts.
    assert result.first_event_seconds is None
    assert result.prompt_tokens is None


async def test_a_base_url_still_names_an_agent_server(transport):
    result = await SimpleEvaluator("http://agent", transport=transport).evaluate(
        {"user_message": "Hi"}, {"agent_response": "Hello world"}
    )

    assert result.passed, result.reason
    assert result.duration_seconds > 0
