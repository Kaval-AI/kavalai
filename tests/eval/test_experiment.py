"""An experiment: the same cases on several variants, and how they compare."""

import pytest
from pydantic import ValidationError

from kavalai.eval import (
    EvalCase,
    EvalResult,
    EvalSuite,
    TargetRun,
    compare_variants,
    format_comparison,
    run_experiment,
)
from kavalai.eval.judge_evaluator import JudgeVerdict
from tests.eval.conftest import FakeJudge

SUITE = EvalSuite(
    name="demo",
    cases=[
        EvalCase(
            name="greets",
            input={"user_message": "Hi"},
            expected={"agent_response": {"contains": "hello"}},
        ),
        EvalCase(
            name="polite",
            type="judge",
            input={"user_message": "Hi"},
            expected="The answer greets the user back.",
        ),
    ],
)


class FixedTarget:
    """A variant that always answers the same, in a known time."""

    def __init__(self, response, seconds=1.0, tokens=100):
        self.response = response
        self.seconds = seconds
        self.tokens = tokens
        self.external_ids = []

    async def run(self, inputs, external_id=None):
        self.external_ids.append(external_id)
        return TargetRun(
            output={"agent_response": self.response},
            duration_seconds=self.seconds,
            first_event_seconds=self.seconds / 2,
            model_calls=2,
            prompt_tokens=self.tokens,
            completion_tokens=self.tokens // 10,
        )


@pytest.fixture
def fake_judge(monkeypatch):
    judge = FakeJudge(verdict=JudgeVerdict(passed=True))
    monkeypatch.setattr(
        "kavalai.eval.judge_evaluator.make_client", lambda model, parameters=None: judge
    )
    return judge


def result(name, variant, passed=True, seconds=1.0, **measurements):
    return EvalResult(
        name=name,
        variant=variant,
        passed=passed,
        duration_seconds=seconds,
        **measurements,
    )


def test_a_case_may_carry_meta_the_evaluator_ignores():
    case = EvalCase(name="c", input={}, meta={"source": "feedback", "source_run": 7})

    assert case.meta == {"source": "feedback", "source_run": 7}
    assert EvalCase(name="c", input={}).meta == {}
    with pytest.raises(ValidationError):
        EvalCase(name="c", input={}, notes="not a key")


async def test_every_case_runs_on_every_variant(fake_judge):
    variants = {"fast": FixedTarget("Hello"), "wrong": FixedTarget("Goodbye")}
    seen = []

    results = await run_experiment(SUITE, variants, on_result=seen.append)

    assert list(results) == ["fast", "wrong"]
    assert [(r.name, r.passed) for r in results["fast"]] == [
        ("greets", True),
        ("polite", True),
    ]
    assert [(r.name, r.passed) for r in results["wrong"]] == [
        ("greets", False),
        ("polite", True),
    ]
    assert {r.variant for r in results["wrong"]} == {"wrong"}
    assert len(seen) == 4
    # The judged case is judged once per variant.
    assert len(fake_judge.prompts) == 2


async def test_repeat_runs_every_case_that_many_times(fake_judge):
    results = await run_experiment(SUITE, {"fast": FixedTarget("Hello")}, repeat=3)

    assert [r.name for r in results["fast"]] == ["greets", "polite"] * 3


async def test_repeat_must_be_at_least_one():
    with pytest.raises(ValueError, match="repeat"):
        await run_experiment(SUITE, {"fast": FixedTarget("Hello")}, repeat=0)


async def test_an_experiment_needs_a_variant():
    with pytest.raises(ValueError, match="variant"):
        await run_experiment(SUITE, {})


async def test_a_session_is_recorded_under_its_variant(fake_judge):
    target = FixedTarget("Hello")

    await run_experiment(SUITE, {"fast": target}, tag="december")

    assert target.external_ids == [
        "eval:december:fast:greets",
        "eval:december:fast:polite",
    ]


def test_a_comparison_summarises_each_variant():
    results = {
        "fast": [
            result(
                "a",
                "fast",
                seconds=1.0,
                first_event_seconds=0.5,
                model_calls=2,
                prompt_tokens=100,
                completion_tokens=10,
            ),
            result(
                "b",
                "fast",
                seconds=3.0,
                first_event_seconds=1.5,
                model_calls=4,
                prompt_tokens=300,
                completion_tokens=30,
            ),
            result(
                "c",
                "fast",
                passed=False,
                seconds=2.0,
                first_event_seconds=1.0,
                model_calls=3,
                prompt_tokens=200,
                completion_tokens=20,
            ),
        ],
    }

    (summary,) = compare_variants(results).variants

    assert summary.name == "fast"
    assert (summary.runs, summary.passed) == (3, 2)
    assert summary.pass_rate == pytest.approx(2 / 3)
    assert summary.median_seconds == 2.0
    assert summary.p95_seconds == 3.0
    assert summary.median_first_event_seconds == 1.0
    assert summary.model_calls == 3.0
    assert summary.prompt_tokens == 200.0
    assert summary.completion_tokens == 20.0


def test_a_run_that_failed_adds_no_time_to_the_summary():
    results = {
        "v": [
            result("a", "v", seconds=4.0),
            EvalResult(
                name="b", variant="v", passed=False, reason="the agent run failed"
            ),
        ]
    }

    (summary,) = compare_variants(results).variants

    assert (summary.runs, summary.passed) == (2, 1)
    assert summary.median_seconds == 4.0
    # Nothing was measured, which is not the same as zero.
    assert summary.prompt_tokens is None
    assert summary.median_first_event_seconds is None


def test_a_comparison_counts_each_case_per_variant():
    results = {
        "one": [result("a", "one"), result("a", "one"), result("b", "one")],
        "two": [
            result("a", "two"),
            result("a", "two", passed=False),
            result("b", "two"),
        ],
    }

    cases = compare_variants(results).cases

    assert [case.name for case in cases] == ["a", "b"]
    assert cases[0].passed == {"one": 2, "two": 1}
    assert cases[0].runs == {"one": 2, "two": 2}
    assert cases[1].passed == {"one": 1, "two": 1}


def test_a_comparison_is_printed_as_two_tables():
    results = {
        "one": [
            result(
                "a",
                "one",
                seconds=1.3,
                prompt_tokens=1200,
                completion_tokens=80,
                model_calls=2,
                first_event_seconds=0.4,
            )
        ],
        "two": [result("a", "two", passed=False, seconds=7.5)],
    }

    text = format_comparison(compare_variants(results))

    lines = text.splitlines()
    assert lines[0].split() == [
        "variant",
        "passed",
        "median",
        "p95",
        "first",
        "calls",
        "prompt",
        "completion",
    ]
    assert lines[1].split() == [
        "one",
        "1/1",
        "1.3s",
        "1.3s",
        "0.4s",
        "2.0",
        "1200",
        "80",
    ]
    # What was not measured shows as a dash.
    assert lines[2].split() == ["two", "0/1", "7.5s", "7.5s", "-", "-", "-", "-"]
    assert lines[4].split() == ["case", "one", "two"]
    assert lines[5].split() == ["a", "1/1", "0/1"]
