import unittest

from dataclasses import replace
from unittest.mock import Mock

import test_adaptive_repair as adaptive
import test_patch_refinement as fixtures

from ai_engine.patch_generation.service import PatchProposal

from ai_engine.sandbox.adaptive_repair import (
    run_adaptive_repair,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.symbolic_repair import (
    synthesize_project_patch,
)


class HybridRepairTests(unittest.TestCase):

    def run_hybrid(self, initial, neural, symbolic):

        return run_adaptive_repair(
            initial,
            adaptive.CASES,
            adaptive.verify,
            neural,
            symbolic=symbolic,
        )

    def test_initial_success_skips_refinement(self):

        neural = Mock()
        symbolic = Mock()

        result = self.run_hybrid(
            adaptive.proposal(100),
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        self.assertEqual(result.refinement_requests, 0)
        self.assertEqual(result.symbolic_requests, 0)

        neural.assert_not_called()
        symbolic.assert_not_called()

    def test_neural_success_skips_symbolic(self):

        neural = Mock(
            return_value=adaptive.proposal(100)
        )

        symbolic = Mock()

        result = self.run_hybrid(
            adaptive.proposal(200),
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        self.assertEqual(
            [item.origin for item in result.attempts],
            ["initial", "neural"],
        )

        self.assertEqual(result.refinement_requests, 1)
        self.assertEqual(result.symbolic_requests, 0)

        symbolic.assert_not_called()

    def test_neural_duplicate_triggers_symbolic(self):

        initial = adaptive.proposal(200)

        neural = Mock(return_value=initial)

        symbolic = Mock(
            return_value=adaptive.proposal(100)
        )

        result = self.run_hybrid(
            initial,
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        self.assertEqual(
            [item.origin for item in result.attempts],
            ["initial", "symbolic"],
        )

        neural.assert_called_once()
        symbolic.assert_called_once()

        self.assertEqual(result.refinement_requests, 1)
        self.assertEqual(result.symbolic_requests, 1)

    def test_failed_neural_candidate_triggers_symbolic(self):

        neural = Mock(
            return_value=adaptive.proposal(300)
        )

        symbolic = Mock(
            return_value=adaptive.proposal(100)
        )

        result = self.run_hybrid(
            adaptive.proposal(200),
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        self.assertEqual(
            [item.origin for item in result.attempts],
            ["initial", "neural", "symbolic"],
        )

        self.assertEqual(len(result.attempts), 3)

        self.assertEqual(
            result.refinement_requests
            + result.symbolic_requests,
            2,
        )

        self.assertEqual(
            symbolic.call_args.args[0],
            adaptive.proposal(300),
        )

    def test_format_rejection_triggers_symbolic(self):

        neural = Mock(
            return_value=PatchProposal(
                status="rejected",
                reason=(
                    "Model did not return the required "
                    "replacement JSON."
                ),
            )
        )

        symbolic = Mock(
            return_value=adaptive.proposal(100)
        )

        result = self.run_hybrid(
            adaptive.proposal(200),
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        symbolic.assert_called_once()

    def test_scope_violation_stops_without_fallback(self):

        changed = replace(
            adaptive.proposal(100),
            source_sha256="a" * 64,
        )

        symbolic = Mock()

        result = self.run_hybrid(
            adaptive.proposal(200),
            Mock(return_value=changed),
            symbolic,
        )

        self.assertEqual(result.status, "candidate_rejected")

        symbolic.assert_not_called()

    def test_symbolic_abstention_stops(self):

        initial = adaptive.proposal(200)

        result = self.run_hybrid(
            initial,
            Mock(return_value=initial),
            Mock(return_value=None),
        )

        self.assertEqual(result.status, "candidate_rejected")

        self.assertEqual(
            result.reason,
            "No supported symbolic repair found.",
        )

        self.assertEqual(result.symbolic_requests, 1)

        self.assertFalse(result.behavior_checks_passed)

    def test_symbolic_duplicate_stops(self):

        initial = adaptive.proposal(200)

        neural = Mock(return_value=initial)
        symbolic = Mock(return_value=initial)

        result = self.run_hybrid(
            initial,
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "duplicate_candidate")

        self.assertEqual(len(result.attempts), 1)

        neural.assert_called_once()
        symbolic.assert_called_once()

    def test_combined_budget_exhaustion(self):

        neural = Mock(
            return_value=adaptive.proposal(300)
        )

        symbolic = Mock(
            return_value=adaptive.proposal(400)
        )

        result = self.run_hybrid(
            adaptive.proposal(200),
            neural,
            symbolic,
        )

        self.assertEqual(result.status, "exhausted")

        self.assertEqual(len(result.attempts), 3)

        neural.assert_called_once()
        symbolic.assert_called_once()

    def test_real_symbolic_engine_integration(self):

        fixture = fixtures.PatchRefinementTests()

        fixture.setUp()

        self.addCleanup(fixture.doCleanups)

        source = fixture.root / "shared.py"

        original = source.read_bytes()

        initial = fixture.make_proposal(
            "    return price - (price * (percent / 100))\n"
        )

        cases = (
            NumericCase((200, 20), 160),
            NumericCase((500, 10), 450),
            NumericCase((250, 120), 0),
            NumericCase((800, -10), 800),
        )

        def verify(candidate, fixed_cases):

            return verify_project_proposal(
                fixture.root,
                candidate,
                fixed_cases,
            )

        def symbolic(candidate, feedback):

            return synthesize_project_patch(
                fixture.root,
                candidate,
                feedback,
            )

        neural = Mock(return_value=initial)

        result = run_adaptive_repair(
            initial,
            cases,
            verify,
            neural,
            symbolic=symbolic,
        )

        self.assertEqual(result.status, "behavior_passed")

        self.assertEqual(
            [item.origin for item in result.attempts],
            ["initial", "symbolic"],
        )

        self.assertEqual(result.refinement_requests, 1)
        self.assertEqual(result.symbolic_requests, 1)

        self.assertFalse(result.execution_verified)
        self.assertFalse(result.applied)

        self.assertEqual(
            source.read_bytes(),
            original,
        )


if __name__ == "__main__":
    unittest.main()
