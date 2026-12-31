"""Extract explicit numeric requirements for human review.

Expected results must originate from user-stated requirements.
No model inference, source execution or patch-derived oracle.
"""

import ast
import re

from dataclasses import dataclass, replace

from ai_engine.repository.numeric_claims import (
    parse_expression,
    numeric_literal,
)

from ai_engine.sandbox.behavioral import (
    MAX_CASES,
    MAX_ARGUMENTS,
    UnsupportedBehavior,
    prepare,
)


MAX_REPORT_LENGTH = 6000
MAX_REQUIREMENT_LENGTH = 512


@dataclass(frozen=True)
class RequirementCase:

    function_name: str
    args: tuple[int | float, ...]
    expected: int | float
    source_line: int


@dataclass(frozen=True)
class RequirementIssue:

    source_line: int
    reason: str


@dataclass(frozen=True)
class RequirementExtraction:

    status: str
    cases: tuple[RequirementCase, ...] = ()
    issues: tuple[RequirementIssue, ...] = ()
    requires_human_review: bool = True


PATTERNS = (
    re.compile(
        r"Expected:\s*(.+?)\s*=\s*(.+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(.+?)\s+should return\s+(.+)",
        re.IGNORECASE,
    ),
)


def extract_requirement_cases(
    description,
    target_function,
):

    if (
        not isinstance(description, str)
        or len(description) > MAX_REPORT_LENGTH
        or not isinstance(target_function, str)
        or not target_function.isidentifier()
    ):
        raise ValueError("Invalid requirement extraction input.")

    cases = []
    issues = []
    seen = {}

    fence = None

    for line_number, raw_line in enumerate(
        description.splitlines(),
        start=1,
    ):

        line = raw_line.strip()

        if line.startswith(("```", "~~~")):

            delimiter = line[:3]

            if fence is None:
                fence = delimiter
            elif fence == delimiter:
                fence = None

            continue

        if fence is not None or not line:
            continue

        # Quoted material is not treated as a requirement.
        if line.startswith(">"):
            continue

        if line.startswith("- "):
            line = line[2:].strip()

        match = None

        for pattern in PATTERNS:

            match = pattern.fullmatch(line)

            if match is not None:
                break

        if match is None:
            continue

        try:

            if (
                len(line.encode("utf-8"))
                > MAX_REQUIREMENT_LENGTH
            ):

                raise UnsupportedBehavior(
                    "Requirement exceeds length limit."
                )

            left, right = match.groups()

            call = parse_expression(left)
            expected = numeric_literal(
                parse_expression(right)
            )

            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.keywords
                or not 1 <= len(call.args) <= MAX_ARGUMENTS
            ):

                raise UnsupportedBehavior(
                    "Unsupported requirement call."
                )

            if call.func.id != target_function:

                issues.append(
                    RequirementIssue(
                        line_number,
                        "different_target_function",
                    )
                )

                continue

            args = tuple(
                numeric_literal(argument)
                for argument in call.args
            )

            if args in seen:

                if seen[args] != expected:

                    return RequirementExtraction(
                        "conflicting_requirements",
                        issues=(
                            RequirementIssue(
                                line_number,
                                "conflicting_expected_output",
                            ),
                        ),
                    )

                continue

            if len(cases) >= MAX_CASES:

                return RequirementExtraction(
                    "case_limit_exceeded",
                    issues=(
                        RequirementIssue(
                            line_number,
                            "too_many_requirements",
                        ),
                    ),
                )

            seen[args] = expected

            cases.append(
                RequirementCase(
                    function_name=target_function,
                    args=args,
                    expected=expected,
                    source_line=line_number,
                )
            )

        except (
            UnsupportedBehavior,
            ValueError,
            TypeError,
            SyntaxError,
            OverflowError,
            RecursionError,
            UnicodeError,
        ):

            issues.append(
                RequirementIssue(
                    line_number,
                    "unsupported_numeric_requirement",
                )
            )

    return RequirementExtraction(
        status=(
            "review_required"
            if cases
            else "no_explicit_requirements"
        ),
        cases=tuple(cases),
        issues=tuple(issues[:MAX_CASES]),
    )


def extract_target_requirements(
    description,
    source,
    target_function,
):

    """Extract cases for an eligible original target."""

    try:

        _, _, parameters, _ = prepare(
            source,
            target_function,
        )

    except (
        UnsupportedBehavior,
        ValueError,
        TypeError,
        SyntaxError,
        UnicodeError,
        RecursionError,
    ):

        return None

    result = extract_requirement_cases(
        description,
        target_function,
    )

    if result.status != "review_required":
        return result

    accepted = []
    issues = list(result.issues)

    for case in result.cases:

        if len(case.args) != len(parameters):

            issues.append(
                RequirementIssue(
                    case.source_line,
                    "argument_count_mismatch",
                )
            )

            continue

        accepted.append(case)

    return replace(
        result,
        status=(
            "review_required"
            if accepted
            else "no_explicit_requirements"
        ),
        cases=tuple(accepted),
        issues=tuple(issues[:MAX_CASES]),
    )
