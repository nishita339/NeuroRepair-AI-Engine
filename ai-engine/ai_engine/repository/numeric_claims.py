"""Bounded verification of explicit numeric equality claims.

Supports arithmetic expressions and positional numeric
function examples against supplied source.

No arbitrary Python execution.
No inference of business requirements.
"""

import ast
import math
import re

from dataclasses import dataclass

from ai_engine.sandbox.behavioral import (
    MAX_ARGUMENTS,
    UnsupportedBehavior,
    NumericCase,
    number,
    prepare,
    run_case,
    validate_expression,
    expression,
)


MAX_CLAIM_BYTES = 512
MAX_CLAIM_NODES = 128
MAX_CLAIMS = 16


@dataclass(frozen=True)
class NumericClaimResult:

    status: str
    reason: str

    expected: int | float | None = None
    actual: int | float | None = None


def parse_expression(text):

    try:

        tree = ast.parse(
            text.strip(),
            mode="eval",
        )

    except (
        SyntaxError,
        ValueError,
        RecursionError,
        OverflowError,
    ):

        raise UnsupportedBehavior(
            "Invalid claim expression."
        ) from None

    if sum(1 for _ in ast.walk(tree)) > MAX_CLAIM_NODES:

        raise UnsupportedBehavior(
            "Claim AST exceeds limit."
        )

    return tree.body


def numeric_literal(node):

    if isinstance(node, ast.Constant):

        return number(node.value)

    if (
        isinstance(node, ast.UnaryOp)
        and type(node.op) in (ast.UAdd, ast.USub)
        and isinstance(node.operand, ast.Constant)
    ):

        value = number(node.operand.value)

        return number(
            -value
            if isinstance(node.op, ast.USub)
            else value
        )

    raise UnsupportedBehavior(
        "Only numeric literals are supported."
    )


def numerically_equal(actual, expected):

    if type(actual) is int and type(expected) is int:

        return actual == expected

    return math.isclose(
        actual,
        expected,
        rel_tol=0,
        abs_tol=1e-9,
    )


def verify_numeric_claim(
    claim: str,
    source: str | None = None,
) -> NumericClaimResult:

    if not isinstance(claim, str):

        return NumericClaimResult(
            "inconclusive",
            "invalid_claim",
        )

    try:

        if (
            not claim.strip()
            or len(claim.encode("utf-8")) > MAX_CLAIM_BYTES
            or "\n" in claim
            or "\r" in claim
        ):

            return NumericClaimResult(
                "inconclusive",
                "invalid_claim",
            )

    except UnicodeError:

        return NumericClaimResult(
            "inconclusive",
            "invalid_claim",
        )

    parts = re.split(r"==|=", claim)

    if len(parts) != 2:

        return NumericClaimResult(
            "inconclusive",
            "unsupported_claim_format",
        )

    expected = None

    try:

        left = parse_expression(parts[0])
        right = parse_expression(parts[1])

        expected = numeric_literal(right)

        if isinstance(left, ast.Call):

            if (
                not isinstance(left.func, ast.Name)
                or left.keywords
                or not 1 <= len(left.args) <= MAX_ARGUMENTS
            ):

                raise UnsupportedBehavior(
                    "Unsupported function claim."
                )

            arguments = tuple(
                numeric_literal(item)
                for item in left.args
            )

            if not isinstance(source, str):

                return NumericClaimResult(
                    "inconclusive",
                    "missing_source",
                    expected=expected,
                )

            _, _, parameters, body = prepare(
                source,
                left.func.id,
            )

            if len(arguments) != len(parameters):

                return NumericClaimResult(
                    "inconclusive",
                    "argument_count_mismatch",
                    expected=expected,
                )

            outcome = run_case(
                parameters,
                body,
                NumericCase(
                    args=arguments,
                    expected=expected,
                ),
            )

            if outcome.reason == "zero_division":

                return NumericClaimResult(
                    "contradicted",
                    "zero_division",
                    expected=expected,
                )

            actual = outcome.actual

            passed = outcome.passed

        else:

            validate_expression(
                left,
                (),
            )

            actual = expression(
                left,
                {},
            )

            passed = numerically_equal(
                actual,
                expected,
            )

        return NumericClaimResult(
            status=(
                "supported"
                if passed
                else "contradicted"
            ),
            reason=(
                "numeric_match"
                if passed
                else "numeric_mismatch"
            ),
            expected=expected,
            actual=actual,
        )

    except ZeroDivisionError:

        return NumericClaimResult(
            "contradicted",
            "zero_division",
            expected=expected,
        )

    except (
        UnsupportedBehavior,
        SyntaxError,
        ValueError,
        TypeError,
        RecursionError,
        OverflowError,
        UnicodeError,
    ):

        return NumericClaimResult(
            "inconclusive",
            "unsupported_numeric_claim",
            expected=expected,
        )


def verify_numeric_claims(
    claims,
    source: str | None = None,
) -> tuple[NumericClaimResult, ...]:

    if (
        not isinstance(claims, (list, tuple))
        or len(claims) > MAX_CLAIMS
    ):

        raise ValueError(
            "Claim batch exceeds verification limits."
        )

    return tuple(
        verify_numeric_claim(claim, source)
        for claim in claims
    )
