"""Bounded orchestration of restricted behavioral repair.

Verification and refinement are server-owned callbacks.
The original source, target and reviewed cases remain fixed.
No source execution, automatic application or approval.
"""

import re

from dataclasses import dataclass

from ai_engine.patch_generation.service import PatchProposal

from ai_engine.sandbox.behavioral import (
    MAX_CASES,
    MAX_ARGUMENTS,
    NumericCase,
    BehavioralResult,
    UnsupportedBehavior,
    number,
)

from ai_engine.sandbox.repair_feedback import (
    build_repair_feedback,
    validate_result,
    can_retry,
)


SAFE_REFINEMENT_REASONS = (
    "Failure feedback cannot be independently reproduced.",
    "Original source unavailable.",
    "Original source fingerprint changed.",
    "Original target function changed.",
    "Stored candidate validation mismatch.",
    "Target exceeds refinement context limits.",
    "Refinement context budget exceeded.",
    "Unable to reproduce original repair evidence.",
    "Incomplete refinement response.",
    "Model abstained from refinement.",
    "Refinement changed repair scope.",
    "Model did not return the required replacement JSON.",
    "Refined patch failed static validation.",
)


@dataclass(frozen=True)
class RepairAttempt:

    attempt: int
    proposal: PatchProposal
    verification: BehavioralResult
    origin: str = "initial"


@dataclass(frozen=True)
class AdaptiveRepairResult:

    status: str
    reason: str
    attempts: tuple[RepairAttempt, ...]
    refinement_requests: int
    behavior_checks_passed: bool = False
    execution_verified: bool = False
    applied: bool = False
    symbolic_requests: int = 0


def freeze_cases(cases):

    if (
        type(cases) not in (list, tuple)
        or not 2 <= len(cases) <= MAX_CASES
    ):
        raise UnsupportedBehavior("Invalid test case count.")

    frozen = []
    seen = set()
    arity = None

    for case in cases:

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
            raise UnsupportedBehavior("Inconsistent arity.")

        args = tuple(number(value) for value in case.args)
        expected = number(case.expected)

        if args in seen:
            raise UnsupportedBehavior("Duplicate test inputs.")

        seen.add(args)

        frozen.append(NumericCase(args, expected))

    return tuple(frozen)


def candidate_identity(proposal):

    return (
        proposal.relative_path,
        proposal.source_sha256,
        proposal.symbol_id,
        proposal.body_start_line,
        proposal.body_end_line,
        proposal.target_function,
    )


def validate_candidate(proposal):

    if type(proposal) is not PatchProposal:
        raise UnsupportedBehavior("Invalid proposal type.")

    if (
        proposal.status != "proposed"
        or proposal.syntax_valid is not True
        or proposal.execution_verified is not False
        or not proposal.relative_path
        or not proposal.symbol_id
        or not proposal.target_function
        or not proposal.replacement
        or not proposal.diff
    ):
        raise UnsupportedBehavior("Ineligible patch candidate.")

    if not re.fullmatch(
        r"[0-9a-f]{64}",
        proposal.source_sha256 or "",
    ):
        raise UnsupportedBehavior("Invalid source fingerprint.")

    if (
        type(proposal.body_start_line) is not int
        or type(proposal.body_end_line) is not int
        or proposal.body_start_line < 1
        or proposal.body_end_line < proposal.body_start_line
    ):
        raise UnsupportedBehavior("Invalid target body range.")


def validate_verification(cases, result):

    if type(result) is not BehavioralResult:
        raise UnsupportedBehavior("Invalid verification result.")

    if result.execution_verified is not False:
        raise UnsupportedBehavior("Unexpected execution claim.")

    if result.status == "inconclusive":

        if result.behavior_checks_passed is not False:
            raise UnsupportedBehavior("Invalid inconclusive result.")

        return

    if result.status not in (
        "failed",
        "behavior_passed",
        "not_reproduced",
    ):
        raise UnsupportedBehavior("Unknown verification status.")

    if (
        len(result.baseline) != len(cases)
        or len(result.patched) != len(cases)
    ):
        raise UnsupportedBehavior("Incomplete test evidence.")

    for case, before, after in zip(
        cases, result.baseline, result.patched
    ):
        validate_result(before, case.expected)
        validate_result(after, case.expected)

    if all(row.passed for row in result.baseline):
        expected_status = "not_reproduced"

    elif all(row.passed for row in result.patched):
        expected_status = "behavior_passed"

    else:
        expected_status = "failed"

    if result.status != expected_status:
        raise UnsupportedBehavior("Inconsistent verification status.")

    if result.behavior_checks_passed is not (
        expected_status == "behavior_passed"
    ):
        raise UnsupportedBehavior("Inconsistent verification claim.")


def run_adaptive_repair(
    initial_proposal,
    cases,
    verify,
    refine,
    *,
    symbolic=None,
):

    fixed_cases = freeze_cases(cases)

    validate_candidate(initial_proposal)

    identity = candidate_identity(initial_proposal)

    candidate = initial_proposal
    history = []
    replacements = set()
    diffs = set()
    original_baseline = None
    refinement_requests = 0
    symbolic_requests = 0
    candidate_origin = "initial"
    last_failed = None

    def budget_available():

        return (
            can_retry(len(history))
            and can_retry(
                refinement_requests + symbolic_requests + 1
            )
        )

    def try_symbolic():

        nonlocal candidate
        nonlocal candidate_origin
        nonlocal symbolic_requests

        if (
            symbolic is None
            or symbolic_requests != 0
            or last_failed is None
            or not budget_available()
        ):
            return False

        previous, feedback = last_failed

        symbolic_requests += 1

        candidate_origin = "symbolic"

        candidate = symbolic(
            previous,
            feedback,
        )

        return True

    def finish(status, reason):

        return AdaptiveRepairResult(
            status=status,
            reason=reason,
            attempts=tuple(history),
            refinement_requests=refinement_requests,
            symbolic_requests=symbolic_requests,
            behavior_checks_passed=(
                status == "behavior_passed"
            ),
        )

    while True:

        try:

            validate_candidate(candidate)

            if candidate_identity(candidate) != identity:
                raise UnsupportedBehavior(
                    "Repair target or original source changed."
                )

        except UnsupportedBehavior:

            reason = "Refined candidate violates repair scope."

            if (
                type(candidate) is PatchProposal
                and candidate.status in ("rejected", "abstained")
                and candidate.reason in SAFE_REFINEMENT_REASONS
            ):
                reason = candidate.reason

            if (
                candidate_origin == "neural"
                and reason in (
                    "Model abstained from refinement.",
                    "Incomplete refinement response.",
                    "Model did not return the required replacement JSON.",
                    "Refined patch failed static validation.",
                )
                and try_symbolic()
            ):
                continue

            if (
                candidate_origin == "symbolic"
                and candidate is None
            ):
                reason = "No supported symbolic repair found."

            return finish(
                "candidate_rejected",
                reason,
            )

        if (
            candidate.replacement in replacements
            or candidate.diff in diffs
        ):

            if (
                candidate_origin == "neural"
                and try_symbolic()
            ):
                continue

            return finish(
                "duplicate_candidate",
                "Refinement repeated an earlier candidate.",
            )

        replacements.add(candidate.replacement)
        diffs.add(candidate.diff)

        verification = verify(candidate, fixed_cases)

        try:

            validate_verification(
                fixed_cases, verification
            )

            if (
                verification.status != "inconclusive"
                and original_baseline is not None
                and verification.baseline != original_baseline
            ):
                raise UnsupportedBehavior(
                    "Original baseline evidence changed."
                )

        except UnsupportedBehavior:

            return finish(
                "inconclusive",
                "Invalid or inconsistent verification evidence.",
            )

        if (
            original_baseline is None
            and verification.status != "inconclusive"
        ):
            original_baseline = verification.baseline

        history.append(
            RepairAttempt(
                attempt=len(history) + 1,
                proposal=candidate,
                verification=verification,
                origin=candidate_origin,
            )
        )

        if verification.status != "failed":
            return finish(
                verification.status,
                verification.reason,
            )

        if not budget_available():

            return finish(
                "exhausted",
                "Maximum candidate budget reached.",
            )

        feedback = build_repair_feedback(
            fixed_cases, verification
        )

        if feedback is None:

            return finish(
                "inconclusive",
                "No eligible failure feedback.",
            )

        last_failed = (candidate, feedback)

        if (
            candidate_origin == "neural"
            and try_symbolic()
        ):
            continue

        refinement_requests += 1

        candidate_origin = "neural"

        candidate = refine(candidate, feedback)
