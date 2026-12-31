import os
import tempfile
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from api_server import app
from repair_api import REPAIR_LOCK

from ai_engine.repair.service import RepairResult

from ai_engine.sandbox.verifier import (
    VerificationResult,
)


class TestRepairAPI(unittest.TestCase):

    def setUp(self):

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.environment = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN": "repair-test-token",
                "NEUROREPAIR_ENABLE_EXECUTION": "1",
                "NEUROREPAIR_REPOSITORY_ROOT": temp.name,
            },
        )

        self.environment.start()
        self.addCleanup(self.environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token":
                "repair-test-token"
        }

        self.payload = {
            "report": {
                "title": "Division by zero",
                "description": (
                    "Fix the division by zero error."
                ),
            },
            "verify": True,
        }

        self.endpoint = "/api/repository/repair"

    def test_missing_token(self):

        response = self.client.post(
            self.endpoint,
            json=self.payload,
        )

        self.assertEqual(
            response.status_code,
            401,
        )

    @patch("repair_api.RepairService")
    def test_execution_disabled(self, service):

        with patch.dict(
            os.environ,
            {"NEUROREPAIR_ENABLE_EXECUTION": "0"},
        ):

            response = self.client.post(
                self.endpoint,
                headers=self.headers,
                json=self.payload,
            )

        self.assertEqual(response.status_code, 503)

        self.assertEqual(
            response.json()["detail"]["code"],
            "EXECUTION_DISABLED",
        )

        service.assert_not_called()

    def test_explicit_verification_required(self):

        self.payload["verify"] = False

        response = self.client.post(
            self.endpoint,
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_arbitrary_repository_rejected(self):

        self.payload["root"] = "/etc"

        response = self.client.post(
            self.endpoint,
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_arbitrary_command_rejected(self):

        self.payload["command"] = "custom command"

        response = self.client.post(
            self.endpoint,
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_concurrent_repair_rejected(self):

        REPAIR_LOCK.acquire()

        try:

            response = self.client.post(
                self.endpoint,
                headers=self.headers,
                json=self.payload,
            )

            self.assertEqual(
                response.status_code,
                409,
            )

        finally:

            REPAIR_LOCK.release()

    @patch("repair_api.RepairService")
    def test_successful_repair(self, service):

        proposal = SimpleNamespace(
            status="proposed",
            syntax_valid=True,
            diff="example diff",
        )

        result = RepairResult(
            status="verified",
            reason="Tests passed.",
            proposal=proposal,
            verification=VerificationResult(
                "verified",
                "Tests passed.",
                True,
            ),
        )

        service.return_value.repair.return_value = (
            result
        )

        response = self.client.post(
            self.endpoint,
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 200)

        self.assertTrue(
            response.json()["execution_verified"],
        )

        self.assertFalse(response.json()["applied"])


if __name__ == "__main__":
    unittest.main()
