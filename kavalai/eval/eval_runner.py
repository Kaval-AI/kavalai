"""Run a YAML file of cases against a running agent server.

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

The file looks like this::

    name: green-village
    judge_model: openai/gpt-5.6-luna   # optional
    cases:
      - name: president
        input: {user_message: Who is the president of Green Village?}
        expected:
          agent_response: {contains: Thomas Cook}
      - name: no_budget
        type: judge
        input: {user_message: What is the village's annual budget?}
        expected: The answer says it does not know instead of inventing one.

The file says nothing about which server to run against — that is named on
the command line, so the same cases can be pointed at a laptop, a staging
deployment or two model versions in turn without being edited::

    uv run --env-file .env kavalai-eval cases.yaml --port 25000 --tag gpt-5.6-luna
"""

import argparse
import asyncio
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from kavalai.eval.base import EvalResult, EvalTarget
from kavalai.eval.judge_evaluator import DEFAULT_JUDGE_MODEL, JudgeEvaluator
from kavalai.settings import llm_parameters_from_env
from kavalai.eval.simple_evaluator import SimpleEvaluator

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_ERROR = 2


class EvalCase(BaseModel):
    """One input, and what its answer has to look like.

    Attributes:
        name: How the case is reported.
        type: ``simple`` compares the answer with expected values;
            ``judge`` asks a model whether the answer is acceptable.
        input: Field values for the agent's input type.
        expected: A mapping of output field to expected value or matcher for
            a simple case; a plain-language criterion for a judged one.
        meta: Anything the application wants to keep with the case: where
            it came from, what its expected value was computed from. The
            evaluators never read it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["simple", "judge"] = "simple"
    input: dict[str, Any]
    expected: Optional[Union[dict[str, Any], str]] = None
    meta: dict[str, Any] = {}

    @model_validator(mode="after")
    def _expectation_fits_the_type(self) -> "EvalCase":
        """Reject an expectation the chosen evaluator cannot read.

        A judged case without a criterion, or one whose criterion was written
        as a mapping, would otherwise pass on any answer whatsoever.
        """
        if self.type == "judge" and not isinstance(self.expected, str):
            raise ValueError(
                f"Case '{self.name}' is judged, so `expected` must be a "
                "plain-language criterion."
            )
        if self.type == "simple" and isinstance(self.expected, str):
            raise ValueError(
                f"Case '{self.name}' is simple, so `expected` must map output "
                "fields to expected values. Use `type: judge` to grade a "
                "plain-language criterion."
            )
        return self


class EvalSuite(BaseModel):
    """A named list of cases, and the model that judges the judged ones.

    Deliberately no ``base_url``: which agent a suite is run against is a
    property of the run, not of the cases.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    judge_model: str = DEFAULT_JUDGE_MODEL
    cases: list[EvalCase]


def load_suite(path: Union[str, Path]) -> EvalSuite:
    """Read and validate a suite file.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed :class:`EvalSuite`.

    Raises:
        pydantic.ValidationError: The file does not describe a suite.
    """
    with open(path, "r", encoding="utf-8") as f:
        return EvalSuite.model_validate(yaml.safe_load(f))


async def run_suite(
    suite: EvalSuite,
    base_url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
    timeout: float = 120.0,
    judge_model: Optional[str] = None,
    judge_parameters: Optional[dict] = None,
    tag: Optional[str] = None,
    transport: Optional[Any] = None,
    on_result: Optional[Callable[[EvalResult], None]] = None,
) -> list[EvalResult]:
    """Run every case in ``suite``, in order, against a running agent.

    The cases run one at a time: an evaluation that is easy to read while it
    runs is worth more than one that finishes a few seconds sooner.

    Args:
        suite: The cases to run.
        base_url: Where the agent server listens.
        username: HTTP Basic Auth user, if the server requires one.
        password: HTTP Basic Auth password.
        timeout: Seconds to wait for one agent run.
        judge_model: ``provider/model`` of the judge, overriding the suite's.
        judge_parameters: ``llm_kwargs`` for the judge.
        tag: Names this run inside each case's ``external_id``, so the
            sessions of two runs — two model versions, two prompts — can be
            told apart in the agent database afterwards.
        transport: Optional httpx transport, used by tests.
        on_result: Called with each result as it arrives, for progress
            output.

    Returns:
        One :class:`~kavalai.eval.base.EvalResult` per case, in file order.
    """
    connection = dict(
        base_url=base_url,
        username=username,
        password=password,
        timeout=timeout,
        tag=tag,
        transport=transport,
    )
    evaluators = {
        "simple": SimpleEvaluator(**connection),
        "judge": JudgeEvaluator(
            **connection,
            model=judge_model or suite.judge_model,
            llm_parameters=judge_parameters,
        ),
    }

    results = []
    for case in suite.cases:
        result = await evaluators[case.type].evaluate(
            case.input, case.expected, name=case.name
        )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


async def run_experiment(
    suite: EvalSuite,
    variants: dict[str, EvalTarget],
    repeat: int = 1,
    judge_model: Optional[str] = None,
    judge_parameters: Optional[dict] = None,
    tag: Optional[str] = None,
    on_result: Optional[Callable[[EvalResult], None]] = None,
) -> dict[str, list[EvalResult]]:
    """Run every case in ``suite`` on every variant, and keep the results apart.

    A variant is a named target: usually an
    :class:`~kavalai.eval.base.EngineTarget` around one version of a workflow
    — another model, other parameters, another prompt, another graph. The
    variants run one after the other and the cases one at a time, so the
    measurements of one run are not skewed by another running beside it.

    Args:
        suite: The cases to run.
        variants: Variant name to the target that answers for it.
        repeat: How many times each case runs on each variant. A model's
            speed varies from call to call; more runs make the median mean
            something.
        judge_model: ``provider/model`` of the judge, overriding the suite's.
        judge_parameters: ``llm_kwargs`` for the judge.
        tag: Names this experiment inside each case's ``external_id``, which
            is ``eval:{tag}:{variant}:{case}``.
        on_result: Called with each result as it arrives.

    Returns:
        The results per variant, in the order given: for each, ``repeat``
        rounds of the cases in file order, every result naming its variant.
        Pass them to :func:`compare_variants`.

    Raises:
        ValueError: There is no variant, or ``repeat`` is below one.
    """
    if not variants:
        raise ValueError("An experiment needs at least one variant.")
    if repeat < 1:
        raise ValueError(f"repeat must be at least 1, got {repeat}.")

    results: dict[str, list[EvalResult]] = {}
    for variant, target in variants.items():
        variant_tag = ":".join(part for part in (tag, variant) if part)
        evaluators = {
            "simple": SimpleEvaluator(target=target, tag=variant_tag),
            "judge": JudgeEvaluator(
                target=target,
                tag=variant_tag,
                model=judge_model or suite.judge_model,
                llm_parameters=judge_parameters,
            ),
        }
        results[variant] = []
        for _ in range(repeat):
            for case in suite.cases:
                result = await evaluators[case.type].evaluate(
                    case.input, case.expected, name=case.name
                )
                result.variant = variant
                results[variant].append(result)
                if on_result is not None:
                    on_result(result)
    return results


class VariantSummary(BaseModel):
    """How one variant did over all its runs.

    Attributes:
        name: The variant.
        runs: How many case runs it made.
        passed: How many of them passed.
        pass_rate: ``passed / runs``.
        median_seconds: The median duration of a run.
        p95_seconds: The duration 95% of the runs stayed within.
        median_first_event_seconds: The median time to the first streamed
            content.
        model_calls: Model calls per run, on average.
        prompt_tokens: Input tokens per run, on average.
        completion_tokens: Output tokens per run, on average.

    A measurement is ``None`` when no run of the variant reported it; runs
    that did not report it are left out of it.
    """

    name: str
    runs: int
    passed: int
    pass_rate: float
    median_seconds: Optional[float] = None
    p95_seconds: Optional[float] = None
    median_first_event_seconds: Optional[float] = None
    model_calls: Optional[float] = None
    prompt_tokens: Optional[float] = None
    completion_tokens: Optional[float] = None


class CaseComparison(BaseModel):
    """How one case did under each variant.

    Attributes:
        name: The case.
        passed: Variant name to how many of its runs of this case passed.
        runs: Variant name to how many times it ran this case.
    """

    name: str
    passed: dict[str, int]
    runs: dict[str, int]


class Comparison(BaseModel):
    """The outcome of an experiment: a line per variant and a line per case."""

    variants: list[VariantSummary]
    cases: list[CaseComparison]


def _measured(results: list[EvalResult], field: str) -> list[float]:
    """The values of one measurement, from the runs that reported it."""
    values = (getattr(result, field) for result in results)
    return [value for value in values if value is not None]


def _percentile_95(values: list[float]) -> float:
    """The smallest value at least 95% of the values do not exceed."""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _summarise(name: str, results: list[EvalResult]) -> VariantSummary:
    """One variant's results as a summary line."""
    passed = sum(1 for result in results if result.passed)
    seconds = _measured(results, "duration_seconds")
    first = _measured(results, "first_event_seconds")
    averages = {
        field: statistics.fmean(values) if values else None
        for field in ("model_calls", "prompt_tokens", "completion_tokens")
        for values in [_measured(results, field)]
    }
    return VariantSummary(
        name=name,
        runs=len(results),
        passed=passed,
        pass_rate=passed / len(results) if results else 0.0,
        median_seconds=statistics.median(seconds) if seconds else None,
        p95_seconds=_percentile_95(seconds) if seconds else None,
        median_first_event_seconds=statistics.median(first) if first else None,
        **averages,
    )


def compare_variants(results: dict[str, list[EvalResult]]) -> Comparison:
    """Summarise the results of :func:`run_experiment`.

    Args:
        results: Variant name to its results.

    Returns:
        Per variant the pass rate, the durations and the tokens; per case how
        often it passed under each variant, in the order the cases first ran.
    """
    names: list[str] = []
    for variant_results in results.values():
        for result in variant_results:
            if result.name not in names:
                names.append(result.name)
    cases = [
        CaseComparison(
            name=name,
            passed={
                variant: sum(1 for r in variant_results if r.name == name and r.passed)
                for variant, variant_results in results.items()
            },
            runs={
                variant: sum(1 for r in variant_results if r.name == name)
                for variant, variant_results in results.items()
            },
        )
        for name in names
    ]
    return Comparison(
        variants=[_summarise(variant, rs) for variant, rs in results.items()],
        cases=cases,
    )


def _format_table(rows: list[list[str]]) -> str:
    """Rows as left-aligned columns, each as wide as its widest cell."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in rows
    )


def format_comparison(comparison: Comparison) -> str:
    """A comparison as two tables: the variants, then the cases.

    A measurement no run reported shows as a dash. A case's cell is how many
    of its runs passed under that variant, so a case one variant fails
    stands out in its row.
    """

    def seconds(value: Optional[float]) -> str:
        return "-" if value is None else f"{value:.1f}s"

    def count(value: Optional[float], digits: int = 0) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    variant_rows = [
        ["variant", "passed", "median", "p95", "first", "calls", "prompt", "completion"]
    ] + [
        [
            v.name,
            f"{v.passed}/{v.runs}",
            seconds(v.median_seconds),
            seconds(v.p95_seconds),
            seconds(v.median_first_event_seconds),
            count(v.model_calls, 1),
            count(v.prompt_tokens),
            count(v.completion_tokens),
        ]
        for v in comparison.variants
    ]
    names = [v.name for v in comparison.variants]
    case_rows = [["case"] + names] + [
        [case.name] + [f"{case.passed[name]}/{case.runs[name]}" for name in names]
        for case in comparison.cases
    ]
    return f"{_format_table(variant_rows)}\n\n{_format_table(case_rows)}"


def format_result(result: EvalResult) -> str:
    """One result as a single report line."""
    status = "PASS" if result.passed else "FAIL"
    return f"{status}  {result.name}" + (
        f"  — {result.reason}" if result.reason else ""
    )


def format_summary(results: list[EvalResult]) -> str:
    """The closing line of a run."""
    passed = sum(1 for r in results if r.passed)
    return f"{passed}/{len(results)} passed"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        prog="kavalai-eval",
        description="Run a YAML file of cases against a running agent server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("suite", help="Path to the YAML file of cases.")
    parser.add_argument(
        "--host",
        default="localhost",
        help="Agent server host (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="Agent server port. Required: which agent is being evaluated is "
        "never left to a default.",
    )
    parser.add_argument(
        "--tag",
        help="Names this run in each case's external_id, e.g. the model "
        "version or prompt variant under test. Without it the sessions of "
        "two runs cannot be told apart afterwards.",
    )
    parser.add_argument(
        "--auth",
        metavar="USER:PASSWORD",
        help="HTTP basic auth, if the server has it configured.",
    )
    parser.add_argument(
        "--judge-model",
        help="Model grading the judged cases, overriding the suite's setting.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for one agent run (default: %(default)s).",
    )
    return parser.parse_args(argv)


def resolve_base_url(host: str, port: int) -> str:
    """Build a base URL from the host and port flags."""
    return f"http://{host}:{port}"


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point of the ``kavalai-eval`` console script.

    Returns:
        ``0`` when every case passed, ``1`` when a case failed, and ``2``
        when the run never reached a verdict — a CI job needs the third to
        tell "the suite is broken" from "the agent is wrong".
    """
    args = parse_args(argv)

    try:
        suite = load_suite(args.suite)
    except Exception as e:
        print(f"Cannot run {args.suite}: {e}", file=sys.stderr)
        return EXIT_ERROR

    username, _, password = (args.auth or "").partition(":")
    base_url = resolve_base_url(args.host, args.port)

    tagged = f" tagged {args.tag}" if args.tag else ""
    print(f"{suite.name}: {len(suite.cases)} cases{tagged} against {base_url}\n")
    try:
        results = asyncio.run(
            run_suite(
                suite,
                base_url=base_url,
                username=username or None,
                password=password or None,
                timeout=args.timeout,
                judge_model=args.judge_model,
                judge_parameters=llm_parameters_from_env(),
                tag=args.tag,
                on_result=lambda result: print(format_result(result)),
            )
        )
    except Exception as e:
        print(f"The run broke: {e}", file=sys.stderr)
        return EXIT_ERROR

    print(f"\n{format_summary(results)}")
    return EXIT_PASSED if all(r.passed for r in results) else EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover - script entry point
    sys.exit(main())
