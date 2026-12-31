import hashlib
import json
import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from patch_api import build_patch_router

from ai_engine.repository.project_registry import ProjectRegistry


TOKEN = "adaptive-test-token"

ORIGINAL = (
    b"def discount(price, percent):\n"
    b"    return price - percent\n"
)

REPORT = {
    "title": "Incorrect percentage discount",
    "description": (
        "Fix discount in shared.py. "
        "Percent represents a percentage."
    ),
}

CASES = [
    {"args": [200, 20], "expected": 160},
    {"args": [500, 10], "expected": 450},
    {"args": [800, 0], "expected": 800},
]


def response(divisor):

    return SimpleNamespace(
        answer=json.dumps({
            "replacement": (
                "    return price * "
                f"(1 - percent / {divisor})\n"
            )
        }),
        done=True,
        done_reason="stop",
    )


class AdaptiveRepairAPITests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        self.first = self.registry.register(
            "Adaptive project",
            [("shared.py", ORIGINAL)],
        )

        self.second = self.registry.register(
            "Other project",
            [
                (
                    "shared.py",
                    ORIGINAL.replace(b" - ", b" + "),
                ),
            ],
        )

        environment = patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": TOKEN},
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.provider = Mock()

        self.provider.chat.side_effect = [
            response(200),
            response(100),
        ]

        app = FastAPI()

        app.include_router(
            build_patch_router(
                self.provider,
                self.registry,
            )
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": TOKEN
        }

    def endpoint(self, project, action):

        return (
            "/api/repository/projects/"
            f"{project.repository_id}/{action}"
        )

    def propose(self):

        result = self.client.post(
            self.endpoint(
                self.first,
                "propose-patch",
            ),
            headers=self.headers,
            json=REPORT,
        )

        self.assertEqual(
            result.status_code,
            200,
            result.text,
        )

        self.assertEqual(
            result.json()["status"],
            "proposed",
        )

        return result.json()["proposal_id"]

    def adaptive(
        self,
        proposal_id,
        project=None,
        **changes,
    ):

        body = {
            "proposal_id": proposal_id,
            "confirmed": True,
            "cases": deepcopy(CASES),
        }

        body.update(changes)

        return self.client.post(
            self.endpoint(
                project or self.first,
                "adaptive-repair",
            ),
            headers=self.headers,
            json=body,
        )

    def test_two_attempt_repair_success(self):

        proposal_id = self.propose()

        result = self.adaptive(proposal_id)

        self.assertEqual(
            result.status_code,
            200,
            result.text,
        )

        data = result.json()

        self.assertEqual(data["status"], "behavior_passed")
        self.assertEqual(data["proposal_id"], proposal_id)
        self.assertEqual(len(data["attempts"]), 2)
        self.assertEqual(data["refinement_requests"], 1)
        self.assertTrue(data["behavior_checks_passed"])
        self.assertFalse(data["execution_verified"])
        self.assertFalse(data["applied"])

        self.assertEqual(
            data["cases"],
            CASES,
        )

        self.assertEqual(
            data["source_sha256"],
            hashlib.sha256(ORIGINAL).hexdigest(),
        )

        self.assertEqual(
            data["attempts"][0]["verification"]["status"],
            "failed",
        )

        self.assertEqual(
            data["attempts"][1]["verification"]["status"],
            "behavior_passed",
        )

        self.assertEqual(
            self.provider.chat.call_count, 2
        )

    def test_repeat_run_rejected(self):

        proposal_id = self.propose()

        self.assertEqual(
            self.adaptive(proposal_id).status_code,
            200,
        )

        self.assertEqual(
            self.adaptive(proposal_id).status_code,
            409,
        )

        self.assertEqual(
            self.provider.chat.call_count, 2
        )

    def test_explicit_confirmation_required(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            confirmed=False,
        )

        self.assertEqual(result.status_code, 422)
        self.provider.chat.assert_called_once()

    def test_numeric_confirmation_rejected(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            confirmed=1,
        )

        self.assertEqual(result.status_code, 422)
        self.provider.chat.assert_called_once()

    def test_cross_project_proposal_rejected(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            project=self.second,
        )

        self.assertEqual(result.status_code, 404)
        self.provider.chat.assert_called_once()

    def test_unknown_proposal_rejected(self):

        result = self.adaptive("0" * 32)

        self.assertEqual(result.status_code, 404)
        self.provider.chat.assert_not_called()

    def test_client_supplied_patch_rejected(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            replacement="    return 0\n",
        )

        self.assertEqual(result.status_code, 422)
        self.provider.chat.assert_called_once()

    def test_client_supplied_feedback_rejected(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            feedback={"actual": 100},
        )

        self.assertEqual(result.status_code, 422)
        self.provider.chat.assert_called_once()

    def test_duplicate_inputs_rejected(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            cases=[CASES[0], CASES[0]],
        )

        self.assertEqual(result.status_code, 422)
        self.provider.chat.assert_called_once()

    def test_authorization_required(self):

        result = self.client.post(
            self.endpoint(
                self.first,
                "adaptive-repair",
            ),
            json={
                "proposal_id": "a" * 32,
                "confirmed": True,
                "cases": CASES,
            },
        )

        self.assertEqual(result.status_code, 401)
        self.provider.chat.assert_not_called()

    def test_original_source_preserved(self):

        proposal_id = self.propose()

        result = self.adaptive(proposal_id)

        self.assertEqual(result.status_code, 200)

        root = self.registry.root_for_analysis(
            self.first.repository_id
        )

        self.assertEqual(
            (root / "shared.py").read_bytes(),
            ORIGINAL,
        )

    def test_maximum_three_candidates(self):

        self.provider.chat.side_effect = [
            response(200),
            response(100),
        ]

        proposal_id = self.propose()

        cases = CASES + [
            {"args": [250, 120], "expected": 0},
            {"args": [800, -10], "expected": 800},
        ]

        result = self.adaptive(
            proposal_id,
            cases=cases,
        )

        self.assertEqual(
            result.status_code,
            200,
            result.text,
        )

        data = result.json()

        self.assertEqual(data["status"], "behavior_passed")
        self.assertEqual(len(data["attempts"]), 3)

        self.assertEqual(
            [item["origin"] for item in data["attempts"]],
            ["initial", "neural", "symbolic"],
        )

        self.assertEqual(data["refinement_requests"], 1)
        self.assertEqual(data["symbolic_requests"], 1)

        self.assertEqual(self.provider.chat.call_count, 2)

    def test_duplicate_neural_candidate_uses_symbolic(self):

        self.provider.chat.side_effect = [
            response(100),
            response(100),
        ]

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            cases=CASES + [
                {"args": [250, 120], "expected": 0},
                {"args": [800, -10], "expected": 800},
            ],
        )

        self.assertEqual(
            result.status_code,
            200,
            result.text,
        )

        data = result.json()

        self.assertEqual(data["status"], "behavior_passed")

        self.assertEqual(
            [item["origin"] for item in data["attempts"]],
            ["initial", "symbolic"],
        )

        self.assertEqual(data["refinement_requests"], 1)
        self.assertEqual(data["symbolic_requests"], 1)

        self.assertTrue(data["behavior_checks_passed"])
        self.assertFalse(data["execution_verified"])
        self.assertFalse(data["applied"])

    def test_symbolic_abstention_preserves_budget(self):

        self.provider.chat.side_effect = [
            response(200),
            response(300),
        ]

        proposal_id = self.propose()

        result = self.adaptive(proposal_id)

        self.assertEqual(result.status_code, 200)

        data = result.json()

        self.assertEqual(data["status"], "candidate_rejected")

        self.assertEqual(data["refinement_requests"], 1)
        self.assertEqual(data["symbolic_requests"], 1)

        self.assertFalse(data["behavior_checks_passed"])

        self.assertEqual(self.provider.chat.call_count, 2)

    def test_client_cannot_supply_symbolic_budget(self):

        proposal_id = self.propose()

        result = self.adaptive(
            proposal_id,
            symbolic_requests=100,
        )

        self.assertEqual(result.status_code, 422)

        self.provider.chat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
