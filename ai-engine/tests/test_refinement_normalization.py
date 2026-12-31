import hashlib
import tempfile
import unittest

from pathlib import Path

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.patch_generation.refinement import (
    refine_project_patch,
)

from ai_engine.bug_localization.schemas import BugReport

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

from test_numeric_scope import RecordingProvider


class RefinementNormalizationTests(unittest.TestCase):

    def setUp(self):

        folder = tempfile.TemporaryDirectory()

        self.addCleanup(folder.cleanup)

        self.root = folder.name

        self.path = Path(self.root) / "target.py"

        self.original = (
            "def difference(a, b):\n"
            "    return a - b\n"
        )

        self.path.write_text(self.original)

        self.fingerprint = hashlib.sha256(
            self.path.read_bytes()
        ).hexdigest()

        self.cases = (
            NumericCase((9, 2), 7),
            NumericCase((2, 9), 7),
            NumericCase((4, 4), 0),
            NumericCase((-8, -2), 6),
        )

        provider = RecordingProvider(
            "    return a - b if a >= b else 0\n"
        )

        self.proposal = PatchGenerationService(
            provider,
            numeric_scope=True,
        ).propose(
            self.root,
            BugReport(
                title="Fix difference in target.py",
                description=(
                    "Return the nonnegative distance "
                    "between the arguments."
                ),
            ),
        )

        self.assertEqual(
            self.proposal.status,
            "proposed",
        )

        initial = verify_project_proposal(
            self.root,
            self.proposal,
            self.cases,
        )

        self.assertEqual(initial.status, "failed")

        self.feedback = build_repair_feedback(
            self.cases,
            initial,
        )

        self.assertIsNotNone(self.feedback)

    def refine(self, replacement, normalize=False):

        provider = RecordingProvider(replacement)

        result = refine_project_patch(
            provider,
            self.root,
            self.proposal,
            self.feedback,
            normalize_numeric_calls=normalize,
        )

        self.assertEqual(len(provider.calls), 1)

        self.assertEqual(
            hashlib.sha256(
                self.path.read_bytes()
            ).hexdigest(),
            self.fingerprint,
        )

        return result

    def test_default_refinement_unchanged(self):

        result = self.refine(
            "    return abs(a - b)\n"
        )

        self.assertEqual(result.status, "proposed")

        verification = verify_project_proposal(
            self.root,
            result,
            self.cases,
        )

        self.assertEqual(
            verification.status,
            "inconclusive",
        )

    def test_normalized_refinement_passes(self):

        result = self.refine(
            "    return abs(a - b)\n",
            normalize=True,
        )

        self.assertEqual(result.status, "proposed")

        self.assertNotIn(
            "abs(",
            result.replacement,
        )

        verification = verify_project_proposal(
            self.root,
            result,
            self.cases,
        )

        self.assertEqual(
            verification.status,
            "behavior_passed",
        )

        self.assertFalse(
            verification.execution_verified
        )

    def test_identity_preserved(self):

        result = self.refine(
            "    return abs(a - b)\n",
            normalize=True,
        )

        self.assertEqual(
            candidate_identity(result),
            candidate_identity(self.proposal),
        )

    def test_normalization_provenance(self):

        result = self.refine(
            "    return abs(a - b)\n",
            normalize=True,
        )

        self.assertIn(
            "after numeric normalization",
            result.reason,
        )

        self.assertTrue(
            result.normalization_applied
        )

        expected_body = (
            "    return abs(a - b)"
            + chr(10)
        )

        self.assertEqual(
            result.normalization_input_sha256,
            hashlib.sha256(
                expected_body.encode("utf-8")
            ).hexdigest(),
        )

    def test_compatible_candidate_unchanged(self):

        body = "    return a - b if a >= b else b - a\n"

        result = self.refine(
            body,
            normalize=True,
        )

        self.assertEqual(result.status, "proposed")

        self.assertEqual(
            result.replacement,
            body,
        )

        self.assertFalse(
            result.normalization_applied
        )

        self.assertIsNone(
            result.normalization_input_sha256
        )

    def test_arbitrary_call_rejected(self):

        result = self.refine(
            "    return arbitrary(a, b)\n",
            normalize=True,
        )

        self.assertEqual(result.status, "rejected")

    def test_attribute_call_rejected(self):

        result = self.refine(
            "    return a.method(b)\n",
            normalize=True,
        )

        self.assertEqual(result.status, "rejected")

    def test_execution_verification_not_claimed(self):

        result = self.refine(
            "    return abs(a - b)\n",
            normalize=True,
        )

        self.assertFalse(result.execution_verified)


if __name__ == "__main__":
    unittest.main()
