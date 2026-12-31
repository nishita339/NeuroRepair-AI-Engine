"""Structured feedback from restricted behavioral verification.

Expected outputs originate only from supplied numeric cases.
No model inference or arbitrary source execution.
"""

import math

from dataclasses import dataclass

from ai_engine.sandbox.behavioral import (
    MAX_CASES,
    MAX_ARGUMENTS,
    NumericCase,
    CaseResult,
    BehavioralResult,
    UnsupportedBehavior,
    number,
)


MAX_CANDIDATE_ATTEMPTS = 3


@dataclass(frozen=True)
class FeedbackCase:
    args: tuple
    expected: int | float
    baseline_actual: int | float | None
    candidate_actual: int | float | None
    baseline_passed: bool
    candidate_passed: bool
    candidate_reason: str


@dataclass(frozen=True)
class RepairFeedback:
    cases: tuple[FeedbackCase, ...]
    failed_count: int
    passed_count: int


def validate_result(result, expected):

    if type(result) is not CaseResult:
        raise UnsupportedBehavior("Invalid case result.")

    if type(result.passed) is not bool:
        raise UnsupportedBehavior("Invalid result status.")

    if result.actual is None:

        if result.passed or result.reason != "zero_division":
            raise UnsupportedBehavior("Invalid missing result.")

        return

    actual = number(result.actual)

    if type(actual) is int and type(expected) is int:
        matched = actual == expected
    else:
        matched = math.isclose(
            actual,
            expected,
            rel_tol=0,
            abs_tol=1e-9,
        )

    if result.passed != matched:
        raise UnsupportedBehavior("Inconsistent numeric result.")

    expected_reason = (
        "matched" if matched else "incorrect_value"
    )

    if result.reason != expected_reason:
        raise UnsupportedBehavior("Inconsistent result reason.")


def build_repair_feedback(cases, result):

    if type(result) is not BehavioralResult:
        raise UnsupportedBehavior("Invalid behavioral result.")

    if result.execution_verified is not False:
        raise UnsupportedBehavior("Unexpected execution claim.")

    if result.status != "failed":
        return None

    if result.behavior_checks_passed is not False:
        raise UnsupportedBehavior("Inconsistent verification status.")

    if (
        type(cases) not in (tuple, list)
        or not 2 <= len(cases) <= MAX_CASES
    ):
        raise UnsupportedBehavior("Invalid test case count.")

    if (
        len(result.baseline) != len(cases)
        or len(result.patched) != len(cases)
    ):
        raise UnsupportedBehavior("Incomplete behavioral evidence.")

    rows = []
    seen = set()
    arity = None

    for case, baseline, candidate in zip(
        cases,
        result.baseline,
        result.patched,
    ):

        if type(case) is not NumericCase:
            raise UnsupportedBehavior("Invalid numeric case.")

        if (
            type(case.args) is not tuple
            or not 1 <= len(case.args) <= MAX_ARGUMENTS
        ):
            raise UnsupportedBehavior("Invalid arguments.")

        if arity is None:
            arity = len(case.args)

        if len(case.args) != arity:
            raise UnsupportedBehavior("Inconsistent argument count.")

        for value in case.args:
            number(value)

        expected = number(case.expected)

        if case.args in seen:
            raise UnsupportedBehavior("Duplicate test inputs.")

        seen.add(case.args)

        validate_result(baseline, expected)
        validate_result(candidate, expected)

        rows.append(
            FeedbackCase(
                args=case.args,
                expected=expected,
                baseline_actual=baseline.actual,
                candidate_actual=candidate.actual,
                baseline_passed=baseline.passed,
                candidate_passed=candidate.passed,
                candidate_reason=candidate.reason,
            )
        )

    if all(row.baseline_passed for row in rows):
        raise UnsupportedBehavior("Baseline defect not reproduced.")

    failed_count = sum(
        not row.candidate_passed for row in rows
    )

    if failed_count == 0:
        raise UnsupportedBehavior("No candidate failure found.")

    return RepairFeedback(
        cases=tuple(rows),
        failed_count=failed_count,
        passed_count=len(rows) - failed_count,
    )


def can_retry(attempt_count):

    if (
        type(attempt_count) is not int
        or not 1 <= attempt_count <= MAX_CANDIDATE_ATTEMPTS
    ):
        raise UnsupportedBehavior("Invalid attempt count.")

    return attempt_count < MAX_CANDIDATE_ATTEMPTS
