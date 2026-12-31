import hashlib
import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from patch_api import build_patch_router

from ai_engine.repository.project_registry import ProjectRegistry


TOKEN = "behavior-test-token"

ORIGINAL = (
    b"def discount(price, percent):\n"
    b"    return price - percent\n"
)

OTHER = (
    b"def discount(price, percent):\n"
    b"    return price + percent\n"
)

REPORT = {
    "title": "Incorrect discount calculation",
    "description": (
        "Fix discount in pricing.py. "
        "The percent argument represents a percentage."
    ),
}

CASES = [
    {"args": [200, 20], "expected": 160},
    {"args": [500, 10], "expected": 450},
    {"args": [250, 100], "expected": 0},
    {"args": [800, 0], "expected": 800},
]


class ProjectBehaviorTests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()

        self.addCleanup(self.registry.close)

        self.first = self.registry.register(
            "First project",
            [("pricing.py", ORIGINAL)],
        )

        self.second = self.registry.register(
            "Second project",
            [("pricing.py", OTHER)],
        )

        self.provider = Mock()

        self.provider.chat.return_value = SimpleNamespace(
            answer=json.dumps({
                "replacement": (
                    "    return price * (100 - percent) / 100\n"
                )
            }),
            done=True,
            done_reason="stop",
        )

        environment = patch.dict(
            "os.environ",
            {
                "NEUROREPAIR_LAB_TOKEN": TOKEN,
                "NEUROREPAIR_REPOSITORY_ROOT": str(
                    self.registry.root_for_analysis(
                        self.second.repository_id
                    )
                ),
            },
        )

        environment.start()
        self.addCleanup(environment.stop)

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
            f"/api/repository/projects/"
            f"{project.repository_id}/{action}"
        )

    def propose(self, project=None):

        response = self.client.post(
            self.endpoint(
                project or self.first,
                "propose-patch",
            ),
            headers=self.headers,
            json=REPORT,
        )

        self.assertEqual(
            response.status_code, 200, response.text
        )

        result = response.json()

        self.assertEqual(result["status"], "proposed")
        self.assertRegex(
            result["proposal_id"], r"^[0-9a-f]{32}$"
        )

        return result

    def verify(self, proposal_id, project=None, cases=None):

        return self.client.post(
            self.endpoint(
                project or self.first,
                "verify-behavior",
            ),
            headers=self.headers,
            json={
                "proposal_id": proposal_id,
                "cases": CASES if cases is None else cases,
            },
        )

    def review_proposal(self, description, project=None):

        response = self.client.post(
            self.endpoint(
                project or self.first,
                "propose-patch",
            ),
            headers=self.headers,
            json={
                "title": REPORT["title"],
                "description": description,
            },
        )

        self.assertEqual(
            response.status_code, 200, response.text
        )

        result = response.json()

        self.assertEqual(
            result["status"], "proposed"
        )

        return result

    def test_requirements_bound_to_exact_proposal(self):

        result = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(200,20) should return 160\n"
            "discount(500,10) should return 450"
        )

        review = result["requirement_review"]

        self.assertEqual(
            review["repository_id"],
            self.first.repository_id,
        )

        self.assertEqual(
            review["proposal_id"],
            result["proposal_id"],
        )

        self.assertEqual(
            review["source_sha256"],
            result["source_sha256"],
        )

        self.assertEqual(
            review["relative_path"],
            "pricing.py",
        )

        self.assertEqual(
            review["target_function"],
            "discount",
        )

        self.assertEqual(
            len(review["cases"]), 2
        )

        self.assertEqual(
            review["cases"][0]["expected"], 160
        )

        self.assertEqual(
            review["status"], "review_required"
        )

        self.assertTrue(review["requires_human_review"])
        self.assertFalse(result["execution_verified"])

    def test_requirements_not_derived_from_patch(self):

        result = self.review_proposal(
            "Fix discount in pricing.py."
        )

        review = result["requirement_review"]

        self.assertEqual(
            review["status"],
            "no_explicit_requirements",
        )

        self.assertEqual(review["cases"], [])

    def test_conflicting_requirements_not_returned_as_cases(self):

        result = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(200,20) should return 160\n"
            "discount(200,20) should return 180"
        )

        review = result["requirement_review"]

        self.assertEqual(
            review["status"],
            "conflicting_requirements",
        )

        self.assertEqual(review["cases"], [])

    def test_wrong_arity_removed_from_review(self):

        result = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(200) should return 160\n"
            "discount(500,10) should return 450"
        )

        review = result["requirement_review"]

        self.assertEqual(len(review["cases"]), 1)

        self.assertEqual(
            review["cases"][0]["args"],
            [500, 10],
        )

        self.assertIn(
            "argument_count_mismatch",
            [
                issue["reason"]
                for issue in review["issues"]
            ],
        )

    def test_new_proposal_has_new_review_identity(self):

        first = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(200,20) should return 160"
        )

        second = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(500,10) should return 450"
        )

        self.assertNotEqual(
            first["proposal_id"],
            second["proposal_id"],
        )

        self.assertEqual(
            second["requirement_review"]["proposal_id"],
            second["proposal_id"],
        )

        self.assertEqual(
            second["requirement_review"]["cases"][0]["args"],
            [500, 10],
        )

    def test_review_isolation_between_projects(self):

        first = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(200,20) should return 160",
            self.first,
        )

        second = self.review_proposal(
            "Fix discount in pricing.py.\n"
            "discount(500,10) should return 450",
            self.second,
        )

        self.assertNotEqual(
            first["requirement_review"]["repository_id"],
            second["requirement_review"]["repository_id"],
        )

        self.assertNotEqual(
            first["requirement_review"]["source_sha256"],
            second["requirement_review"]["source_sha256"],
        )

    def test_exact_project_behavior_verified(self):

        proposal = self.propose()

        response = self.verify(
            proposal["proposal_id"]
        )

        self.assertEqual(
            response.status_code, 200, response.text
        )

        result = response.json()

        self.assertEqual(
            result["status"], "behavior_passed"
        )

        self.assertTrue(result["behavior_checks_passed"])
        self.assertFalse(result["execution_verified"])

        self.assertEqual(
            result["repository_id"],
            self.first.repository_id,
        )

        self.assertEqual(
            result["proposal_id"],
            proposal["proposal_id"],
        )

        self.assertEqual(
            result["source_sha256"],
            hashlib.sha256(ORIGINAL).hexdigest(),
        )

        self.assertEqual(
            sum(case["passed"] for case in result["baseline"]),
            1,
        )

        self.assertTrue(
            all(case["passed"] for case in result["patched"])
        )

        # Behavioral verification makes no new AI call.
        self.provider.chat.assert_called_once()

    def test_original_projects_remain_unchanged(self):

        proposal = self.propose()

        response = self.verify(proposal["proposal_id"])

        self.assertEqual(response.status_code, 200)

        for project, expected in (
            (self.first, ORIGINAL),
            (self.second, OTHER),
        ):

            root = self.registry.root_for_analysis(
                project.repository_id
            )

            self.assertEqual(
                (root / "pricing.py").read_bytes(),
                expected,
            )

    def test_cross_project_proposal_rejected(self):

        proposal = self.propose()

        response = self.verify(
            proposal["proposal_id"],
            self.second,
        )

        self.assertEqual(response.status_code, 404)

    def test_unknown_proposal_rejected(self):

        response = self.verify("0" * 32)

        self.assertEqual(response.status_code, 404)

        self.provider.chat.assert_not_called()

    def test_new_proposal_invalidates_previous(self):

        old = self.propose()
        new = self.propose()

        self.assertNotEqual(
            old["proposal_id"],
            new["proposal_id"],
        )

        self.assertEqual(
            self.verify(old["proposal_id"]).status_code,
            404,
        )

        self.assertEqual(
            self.verify(new["proposal_id"]).status_code,
            200,
        )

    def test_source_fingerprint_mismatch(self):

        proposal = self.propose()

        root = self.registry.root_for_analysis(
            self.first.repository_id
        )

        # Controlled tampering in a temporary test fixture.
        (root / "pricing.py").write_bytes(OTHER)

        response = self.verify(
            proposal["proposal_id"]
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "inconclusive")
        self.assertFalse(result["behavior_checks_passed"])
        self.assertFalse(result["execution_verified"])

    def test_wrong_expected_output_fails(self):

        proposal = self.propose()

        response = self.verify(
            proposal["proposal_id"],
            cases=[
                {"args": [200, 20], "expected": 100},
                {"args": [500, 10], "expected": 450},
            ],
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["behavior_checks_passed"])

    def test_client_supplied_patch_rejected(self):

        proposal = self.propose()

        response = self.client.post(
            self.endpoint(self.first, "verify-behavior"),
            headers=self.headers,
            json={
                "proposal_id": proposal["proposal_id"],
                "cases": CASES,
                "replacement": "    return 0\n",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_numeric_cases_rejected(self):

        proposal = self.propose()

        response = self.verify(
            proposal["proposal_id"],
            cases=[
                {"args": [True, 10], "expected": 0},
                CASES[1],
            ],
        )

        self.assertEqual(response.status_code, 422)

    def test_too_few_cases_rejected(self):

        proposal = self.propose()

        response = self.verify(
            proposal["proposal_id"],
            cases=[CASES[0]],
        )

        self.assertEqual(response.status_code, 422)

    def test_authorization_required(self):

        response = self.client.post(
            self.endpoint(self.first, "verify-behavior"),
            json={
                "proposal_id": "a" * 32,
                "cases": CASES,
            },
        )

        self.assertEqual(response.status_code, 401)

    def test_unknown_project_does_not_fallback(self):

        proposal = self.propose()

        response = self.client.post(
            "/api/repository/projects/"
            + "0" * 32
            + "/verify-behavior",
            headers=self.headers,
            json={
                "proposal_id": proposal["proposal_id"],
                "cases": CASES,
            },
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
