"""Audit explicit numeric claims against selected repository evidence."""

import ast
import re

from dataclasses import dataclass

from ai_engine.repository.numeric_claims import (
    MAX_CLAIMS,
    MAX_CLAIM_BYTES,
    NumericClaimResult,
    parse_expression,
    verify_numeric_claim,
)

from ai_engine.sandbox.behavioral import (
    UnsupportedBehavior,
    prepare,
)


MAX_ANSWER_CHARS = 32768

CLAIM_PATTERN = re.compile(
    r"^\s*(?:-\s+)?Numeric claim:\s*"
    r"(.+?)\s+\[(E[0-9]+)\]\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericClaimAudit:

    claim: str
    evidence_id: str
    scope: str
    status: str
    reason: str

    claimed_value: int | float | None
    actual: int | float | None


def verify_evidence_claim(claim, chunk, index):

    def inconclusive(reason):

        return NumericClaimResult(
            "inconclusive",
            reason,
        )

    try:

        parts = re.split(r"==|=", claim)

        if len(parts) != 2:

            return (
                "unknown",
                inconclusive("unsupported_claim_format"),
            )

        left = parse_expression(parts[0])

        if not isinstance(left, ast.Call):

            return (
                "arithmetic",
                verify_numeric_claim(claim),
            )

        if not isinstance(left.func, ast.Name):

            return (
                "original_source",
                inconclusive("unsupported_function_claim"),
            )

        # Resolve only the file represented by this evidence.
        # Never open arbitrary filesystem paths.

        document = index.get_document(
            chunk.relative_path
        )

        if document is None:

            return (
                "original_source",
                inconclusive("missing_source_evidence"),
            )

        source = document.content

        _, function, _, _ = prepare(
            source,
            left.func.id,
        )

        # Numerical results are only attributed to a cited
        # function when its complete definition is in evidence.

        if (
            function.end_lineno is None
            or function.lineno < chunk.start_line
            or function.end_lineno > chunk.end_line
        ):

            return (
                "original_source",
                inconclusive("incomplete_function_evidence"),
            )

        normalized = (
            source.replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        lines = normalized.split("\n")

        selected = "\n".join(
            lines[
                chunk.start_line - 1:chunk.end_line
            ]
        )

        if selected != chunk.content:

            return (
                "original_source",
                inconclusive("source_evidence_mismatch"),
            )

        return (
            "original_source",
            verify_numeric_claim(
                claim,
                source,
            ),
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

        return (
            "unknown",
            inconclusive("unsupported_numeric_claim"),
        )


def audit_numeric_claims(answer, chunks, index):

    if not isinstance(answer, str):

        return ()

    evidence = {
        f"E{number}": chunk

        for number, chunk in enumerate(
            chunks,
            start=1,
        )
    }

    audits = []
    seen = set()

    inside_fence = False

    for line in answer[:MAX_ANSWER_CHARS].splitlines():

        stripped = line.strip()

        if (
            stripped.startswith("```")
            or stripped.startswith("~~~")
        ):

            inside_fence = not inside_fence

            continue

        if inside_fence:

            continue

        match = CLAIM_PATTERN.fullmatch(line)

        if match is None:

            continue

        claim, evidence_id = match.groups()

        evidence_id = evidence_id.upper()

        if evidence_id not in evidence:

            continue

        try:

            if len(claim.encode("utf-8")) > MAX_CLAIM_BYTES:

                continue

        except UnicodeError:

            continue

        key = (
            claim,
            evidence_id,
        )

        if key in seen:

            continue

        seen.add(key)

        scope, result = verify_evidence_claim(
            claim,
            evidence[evidence_id],
            index,
        )

        audits.append(
            NumericClaimAudit(
                claim=claim,
                evidence_id=evidence_id,
                scope=scope,
                status=result.status,
                reason=result.reason,
                claimed_value=result.expected,
                actual=result.actual,
            )
        )

        if len(audits) >= MAX_CLAIMS:

            break

    return tuple(audits)
