import unittest

from dataclasses import replace

import test_patch_refinement as fixtures

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.repair_feedback import (
    build_repair_feedback,
)

from ai_engine.sandbox.adaptive_repair import (
    candidate_identity,
)

from ai_engine.sandbox.symbolic_repair import (
    synthesize_project_patch,
)


CASES = (
    NumericCase((200, 20), 160),
    NumericCase((500, 10), 450),
    NumericCase((250, 120), 0),
    NumericCase((800, -10), 800),
)


HELD_OUT = (
    NumericCase((100, 150), 0),
    NumericCase((100, -5), 100),
    NumericCase((160, 25), 120),
    NumericCase((125, 100), 0),
    NumericCase((300, 0), 300),
    NumericCase((0, 50), 0),
    NumericCase((5, 50), 2.5),
)


class SymbolicRepairTests(unittest.TestCase):

    def setUp(self):

        self.fixture = fixtures.PatchRefinementTests()

        self.fixture.setUp()

        self.addCleanup(self.fixture.doCleanups)

        self.root = self.fixture.root

        self.proposal = self.fixture.make_proposal(
            "    return price - (price * (percent / 100))\n"
        )

        self.feedback = self.make_feedback(
            self.proposal,
            CASES,
        )

        self.assertIsNotNone(self.feedback)

    def make_feedback(self, proposal, cases):

        return build_repair_feedback(
            cases,
            verify_project_proposal(
                self.root,
                proposal,
                cases,
            ),
        )

    def synthesize(self):

        return synthesize_project_patch(
            self.root,
            self.proposal,
            self.feedback,
        )

    def test_symbolic_candidate_passes_requirements(self):

        candidate = self.synthesize()

        self.assertIsNotNone(candidate)

        result = verify_project_proposal(
            self.root,
            candidate,
            CASES,
        )

        self.assertEqual(result.status, "behavior_passed")

    def test_symbolic_candidate_passes_held_out_cases(self):

        candidate = self.synthesize()

        self.assertIsNotNone(candidate)

        result = verify_project_proposal(
            self.root,
            candidate,
            HELD_OUT,
        )

        self.assertEqual(result.status, "behavior_passed")

    def test_original_source_preserved(self):

        path = self.root / "shared.py"

        original = path.read_bytes()

        self.synthesize()

        self.assertEqual(
            path.read_bytes(),
            original,
        )

    def test_candidate_identity_preserved(self):

        candidate = self.synthesize()

        self.assertIsNotNone(candidate)

        self.assertEqual(
            candidate_identity(candidate),
            candidate_identity(self.proposal),
        )

    def test_execution_verification_not_claimed(self):

        candidate = self.synthesize()

        self.assertIsNotNone(candidate)
        self.assertFalse(candidate.execution_verified)

    def test_tampered_feedback_rejected(self):

        invalid = replace(
            self.feedback,
            failed_count=0,
        )

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                self.proposal,
                invalid,
            )
        )

    def test_wrong_fingerprint_rejected(self):

        invalid = replace(
            self.proposal,
            source_sha256="a" * 64,
        )

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                invalid,
                self.feedback,
            )
        )

    def test_incompatible_requirements_abstained(self):

        cases = (
            NumericCase((250, 120), 1),
            NumericCase((800, -10), 800),
        )

        feedback = self.make_feedback(
            self.proposal,
            cases,
        )

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                self.proposal,
                feedback,
            )
        )

    def test_single_boundary_failure_abstained(self):

        cases = (
            NumericCase((200, 20), 160),
            NumericCase((250, 120), 0),
        )

        feedback = self.make_feedback(
            self.proposal,
            cases,
        )

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                self.proposal,
                feedback,
            )
        )

    def test_ambiguous_upper_bound_abstained(self):

        candidate = self.fixture.make_proposal(
            "    return 30 - price * 2\n"
        )

        cases = (
            NumericCase((20, 20), 0),
            NumericCase((5, 5), 5),
        )

        feedback = self.make_feedback(
            candidate,
            cases,
        )

        self.assertIsNotNone(feedback)

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                candidate,
                feedback,
            )
        )

    def test_successful_candidate_not_refined(self):

        candidate = self.synthesize()

        self.assertIsNotNone(candidate)

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                candidate,
                self.feedback,
            )
        )

    def test_invalid_feedback_type_rejected(self):

        self.assertIsNone(
            synthesize_project_patch(
                self.root,
                self.proposal,
                {},
            )
        )


if __name__ == "__main__":
    unittest.main()
