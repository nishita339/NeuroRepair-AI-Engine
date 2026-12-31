"""Conservative direct evaluation of explicit numeric questions."""

import re

from pathlib import PurePosixPath

from ai_engine.repository.reasoning_audit import (
    verify_evidence_claim,
)


CALL = (
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"\(\s*[+\-0-9.eE,\s]+\)"
)

PATH = (
    r"(?:[A-Za-z0-9_.-]+/)*"
    r"[A-Za-z0-9_.-]+\.py"
)

SUFFIX = r"(?:\s+Numeric claim with citation\.)?"

PATTERNS = (
    re.compile(
        rf"What does ({CALL}) return in ({PATH})\?"
        rf"{SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"Calculate ({CALL}) in ({PATH})\."
        rf"{SUFFIX}",
        re.IGNORECASE,
    ),
)


def answer_numeric_question(question, chunks, index):

    if (
        not isinstance(question, str)
        or len(question) > 1000
    ):
        return None

    match = None

    for pattern in PATTERNS:

        match = pattern.fullmatch(question.strip())

        if match:
            break

    if match is None:
        return None

    call, path = match.groups()

    if (
        ".." in PurePosixPath(path).parts
        or len(call.encode("utf-8")) > 480
    ):
        return None

    candidates = [
        (number, chunk)
        for number, chunk in enumerate(chunks, start=1)
        if chunk.relative_path == path
    ]

    if len(candidates) != 1:
        return None

    number, chunk = candidates[0]

    # Internal comparison probe. Only the independently
    # evaluated actual output is returned to the user.
    scope, result = verify_evidence_claim(
        call + " = 0",
        chunk,
        index,
    )

    if scope != "original_source":
        return None

    if result.reason == "zero_division":

        answer = (
            "Restricted numeric AST interpretation "
            "(no source execution or LLM inference).\n\n"
            f"`{call}` raises ZeroDivisionError "
            f"under supported numeric semantics. [E{number}]"
        )

        return answer, f"E{number}"

    if (
        result.status not in {"supported", "contradicted"}
        or result.actual is None
    ):
        return None

    answer = (
        "Restricted numeric AST interpretation "
        "(no source execution or LLM inference).\n\n"
        f"The original function `{call}` returns "
        f"`{result.actual}`. [E{number}]\n\n"
        "This describes original source behavior, "
        "not intended business requirements."
    )

    return answer, f"E{number}"
