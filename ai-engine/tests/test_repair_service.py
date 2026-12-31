import unittest

from types import SimpleNamespace
from unittest.mock import Mock

from ai_engine.repair.service import RepairService

from ai_engine.sandbox.verifier import (
    VerificationResult,
)


class TestRepairService(unittest.TestCase):

    def setUp(self):

        self.proposer = Mock()
        self.verifier = Mock()

        self.service = RepairService(
            provider=Mock(),
            proposer=self.proposer,
            verifier=self.verifier,
        )

        self.proposal = SimpleNamespace(
            status="proposed",
            syntax_valid=True,
            reason="Static checks passed.",
            relative_path="calculator.py",
            diff="example diff",
        )

        self.proposer.propose.return_value = (
            self.proposal
        )

    def test_verified_repair(self):

        self.verifier.verify.return_value = (
            VerificationResult(
                "verified",
                "Tests passed.",
                True,
            )
        )

        result = self.service.repair(
            "/test-repository",
            Mock(),
        )

        data = result.to_dict()

        self.assertEqual(data["status"], "verified")
        self.assertTrue(data["execution_verified"])
        self.assertFalse(data["applied"])

    def test_rejected_patch_not_executed(self):

        self.proposal.status = "rejected"

        result = self.service.repair(
            "/test-repository",
            Mock(),
        )

        self.assertEqual(
            result.status,
            "not_proposed",
        )

        self.verifier.verify.assert_not_called()

    def test_invalid_syntax_not_executed(self):

        self.proposal.syntax_valid = False

        result = self.service.repair(
            "/test-repository",
            Mock(),
        )

        self.assertEqual(
            result.status,
            "not_proposed",
        )

        self.verifier.verify.assert_not_called()

    def test_failed_verification(self):

        self.verifier.verify.return_value = (
            VerificationResult(
                "failed",
                "Tests failed.",
            )
        )

        result = self.service.repair(
            "/test-repository",
            Mock(),
        ).to_dict()

        self.assertFalse(
            result["execution_verified"],
        )

        self.assertFalse(result["applied"])

    def test_unconfirmed_verification(self):

        self.verifier.verify.return_value = (
            VerificationResult(
                "verified",
                "Invalid verification claim.",
                False,
            )
        )

        result = self.service.repair(
            "/test-repository",
            Mock(),
        ).to_dict()

        self.assertEqual(
            result["status"],
            "inconclusive",
        )

        self.assertFalse(
            result["execution_verified"],
        )


if __name__ == "__main__":
    unittest.main()
