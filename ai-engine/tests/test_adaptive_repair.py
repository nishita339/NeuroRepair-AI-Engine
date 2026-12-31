import hashlib
import unittest

from dataclasses import replace
from unittest.mock import Mock

from ai_engine.patch_generation.service import PatchProposal

from ai_engine.sandbox.behavioral import (
    NumericCase,
    BehavioralResult,
    UnsupportedBehavior,
    verify_numeric_behavior,
)

from ai_engine.sandbox.adaptive_repair import (
    run_adaptive_repair,
)


ORIGINAL = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)

CASES = (
    NumericCase((200, 20), 160),
    NumericCase((500, 10), 450),
    NumericCase((800, 0), 800),
)


def proposal(divisor):

    body = (
        "    return price * "
        f"(1 - percent / {divisor})\n"
    )

    return PatchProposal(
        status="proposed",
        reason="Synthetic test candidate.",
        relative_path="shared.py",
        source_sha256=hashlib.sha256(
            ORIGINAL.encode()
        ).hexdigest(),
        symbol_id="discount-symbol",
        body_start_line=2,
        body_end_line=2,
        target_function="discount",
        replacement=body,
        diff="candidate:" + body,
        changed_lines=2,
        syntax_valid=True,
        execution_verified=False,
    )


def verify(candidate, cases):

    patched = (
        "def discount(price, percent):\n"
        + candidate.replacement
    )

    return verify_numeric_behavior(
        ORIGINAL,
        patched,
        "discount",
        cases,
    )


class AdaptiveRepairTests(unittest.TestCase):

    def test_initial_success_without_refinement(self):

        refine = Mock()

        result = run_adaptive_repair(
            proposal(100),
            CASES,
            verify,
            refine,
        )

        self.assertEqual(result.status, "behavior_passed")
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.refinement_requests, 0)
        refine.assert_not_called()

    def test_success_after_one_refinement(self):

        refine = Mock(return_value=proposal(100))

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            refine,
        )

        self.assertEqual(result.status, "behavior_passed")
        self.assertEqual(len(result.attempts), 2)
        self.assertTrue(result.behavior_checks_passed)
        self.assertFalse(result.execution_verified)
        self.assertFalse(result.applied)
        refine.assert_called_once()

    def test_success_on_third_candidate(self):

        refine = Mock(
            side_effect=[
                proposal(300),
                proposal(100),
            ]
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            refine,
        )

        self.assertEqual(result.status, "behavior_passed")
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual(refine.call_count, 2)

    def test_budget_exhaustion(self):

        refine = Mock(
            side_effect=[
                proposal(300),
                proposal(400),
            ]
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            refine,
        )

        self.assertEqual(result.status, "exhausted")
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual(refine.call_count, 2)
        self.assertFalse(result.behavior_checks_passed)

    def test_duplicate_candidate_stops(self):

        candidate = proposal(200)

        result = run_adaptive_repair(
            candidate,
            CASES,
            verify,
            Mock(return_value=candidate),
        )

        self.assertEqual(
            result.status, "duplicate_candidate"
        )

        self.assertEqual(result.refinement_requests, 1)
        self.assertEqual(len(result.attempts), 1)

    def test_target_change_rejected(self):

        changed = replace(
            proposal(100),
            relative_path="other.py",
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            Mock(return_value=changed),
        )

        self.assertEqual(
            result.status, "candidate_rejected"
        )

        self.assertEqual(len(result.attempts), 1)

    def test_fingerprint_change_rejected(self):

        changed = replace(
            proposal(100),
            source_sha256="a" * 64,
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            Mock(return_value=changed),
        )

        self.assertEqual(
            result.status, "candidate_rejected"
        )

    def test_invalid_refinement_rejected(self):

        invalid = PatchProposal(
            status="rejected",
            reason="Invalid generated patch.",
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            Mock(return_value=invalid),
        )

        self.assertEqual(
            result.status, "candidate_rejected"
        )

    def test_safe_rejection_reason_preserved(self):

        rejected = PatchProposal(
            status="rejected",
            reason=(
                "Model did not return the required replacement JSON."
            ),
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            Mock(return_value=rejected),
        )

        self.assertEqual(result.status, "candidate_rejected")

        self.assertEqual(
            result.reason,
            rejected.reason,
        )

    def test_untrusted_rejection_reason_not_exposed(self):

        rejected = PatchProposal(
            status="rejected",
            reason="Untrusted internal diagnostic text.",
        )

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            Mock(return_value=rejected),
        )

        self.assertEqual(
            result.reason,
            "Refined candidate violates repair scope.",
        )

    def test_same_reviewed_cases_used_every_time(self):

        received = []

        def tracked_verify(candidate, cases):

            received.append(cases)

            return verify(candidate, cases)

        result = run_adaptive_repair(
            proposal(200),
            list(CASES),
            tracked_verify,
            Mock(return_value=proposal(100)),
        )

        self.assertEqual(result.status, "behavior_passed")
        self.assertIs(received[0], received[1])
        self.assertEqual(received[0], CASES)

    def test_feedback_keeps_passed_cases(self):

        refine = Mock(return_value=proposal(100))

        run_adaptive_repair(
            proposal(200),
            CASES,
            verify,
            refine,
        )

        feedback = refine.call_args.args[1]

        self.assertEqual(len(feedback.cases), 3)
        self.assertEqual(feedback.passed_count, 1)
        self.assertEqual(feedback.failed_count, 2)

    def test_inconclusive_stops(self):

        refine = Mock()

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            Mock(
                return_value=BehavioralResult(
                    "inconclusive",
                    "Unsupported behavior.",
                )
            ),
            refine,
        )

        self.assertEqual(result.status, "inconclusive")
        refine.assert_not_called()

    def test_invalid_success_evidence_rejected(self):

        result = run_adaptive_repair(
            proposal(200),
            CASES,
            Mock(
                return_value=BehavioralResult(
                    "behavior_passed",
                    "Unsupported success claim.",
                    behavior_checks_passed=True,
                )
            ),
            Mock(),
        )

        self.assertEqual(result.status, "inconclusive")
        self.assertFalse(result.behavior_checks_passed)

    def test_duplicate_inputs_rejected_before_verification(self):

        verify_callback = Mock()

        with self.assertRaises(UnsupportedBehavior):

            run_adaptive_repair(
                proposal(200),
                (CASES[0], CASES[0]),
                verify_callback,
                Mock(),
            )

        verify_callback.assert_not_called()

    def test_execution_verified_candidate_rejected(self):

        invalid = replace(
            proposal(200),
            execution_verified=True,
        )

        with self.assertRaises(UnsupportedBehavior):

            run_adaptive_repair(
                invalid,
                CASES,
                Mock(),
                Mock(),
            )


if __name__ == "__main__":
    unittest.main()
