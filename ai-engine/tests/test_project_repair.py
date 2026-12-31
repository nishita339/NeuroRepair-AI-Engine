import hashlib
import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bug_localization_api import build_bug_localization_router
from patch_api import build_patch_router

from ai_engine.repository.project_registry import ProjectRegistry


TOKEN = "project-repair-test-token"

DIVISION = (
    b"def calculate(a, b):\n"
    b"    return a / b\n"
)

ADDITION = (
    b"def calculate(a, b):\n"
    b"    return a + b\n"
)

REPORT = {
    "title": "Division by zero in calculate",
    "description": (
        "Fix calculate in shared.py. "
        "Return zero when the divisor is zero."
    ),
    "traceback": (
        "Traceback (most recent call last):\n"
        '  File "shared.py", line 2, in calculate\n'
        "    return a / b\n"
        "ZeroDivisionError: division by zero"
    ),
}


class ProjectRepairTests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        self.provider = Mock()

        self.division = self.registry.register(
            "Division Project",
            [("shared.py", DIVISION)],
        )

        self.addition = self.registry.register(
            "Addition Project",
            [("shared.py", ADDITION)],
        )

        app = FastAPI()

        app.include_router(
            build_bug_localization_router(
                self.provider,
                self.registry,
            )
        )

        app.include_router(
            build_patch_router(
                self.provider,
                self.registry,
            )
        )

        environment = patch.dict(
            "os.environ",
            {
                "NEUROREPAIR_LAB_TOKEN": TOKEN,
                "NEUROREPAIR_REPOSITORY_ROOT": str(
                    self.registry.root_for_analysis(
                        self.addition.repository_id
                    )
                ),
            },
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": TOKEN
        }

    def endpoint(self, action, project=None):

        repository_id = (
            project or self.division
        ).repository_id

        return (
            f"/api/repository/projects/"
            f"{repository_id}/{action}"
        )

    def test_registered_project_localization(self):

        response = self.client.post(
            self.endpoint("localize"),
            headers=self.headers,
            json={
                **REPORT,
                "explain": False,
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["functions"][0]["qualified_name"],
            "calculate",
        )

        self.assertEqual(
            data["functions"][0]["relative_path"],
            "shared.py",
        )

        self.assertFalse(data["diagnosis_verified"])

        self.provider.chat.assert_not_called()

    def test_imported_history_is_disabled(self):

        with patch(
            "ai_engine.bug_localization.service."
            "GitHistoryAnalyzer.collect"
        ) as history:

            response = self.client.post(
                self.endpoint("localize"),
                headers=self.headers,
                json={
                    **REPORT,
                    "explain": False,
                    "use_history": True,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["history"], [])

        history.assert_not_called()

    def test_patch_uses_exact_selected_project(self):

        self.provider.chat.return_value = SimpleNamespace(
            answer=json.dumps({
                "replacement": (
                    "    return a / b if b != 0 else 0\n"
                )
            }),
            done=True,
            done_reason="stop",
        )

        response = self.client.post(
            self.endpoint("propose-patch"),
            headers=self.headers,
            json=REPORT,
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text,
        )

        result = response.json()

        self.assertEqual(result["status"], "proposed")

        self.assertEqual(
            result["source_sha256"],
            hashlib.sha256(DIVISION).hexdigest(),
        )

        self.assertIn(
            "-    return a / b",
            result["diff"],
        )

        self.assertNotIn(
            "return a + b",
            result["diff"],
        )

        self.assertTrue(result["syntax_valid"])
        self.assertFalse(result["execution_verified"])

        self.provider.chat.assert_called_once()

        for project, expected in (
            (self.division, DIVISION),
            (self.addition, ADDITION),
        ):

            root = self.registry.root_for_analysis(
                project.repository_id
            )

            self.assertEqual(
                (root / "shared.py").read_bytes(),
                expected,
            )

    def test_unknown_project_never_falls_back(self):

        for action in ("localize", "propose-patch"):

            response = self.client.post(
                "/api/repository/projects/"
                + "0" * 32
                + "/"
                + action,
                headers=self.headers,
                json=REPORT,
            )

            self.assertEqual(response.status_code, 404)

        self.provider.chat.assert_not_called()

    def test_invalid_project_id_rejected(self):

        response = self.client.post(
            "/api/repository/projects/invalid/localize",
            headers=self.headers,
            json=REPORT,
        )

        self.assertEqual(response.status_code, 404)

    def test_internal_authorization_required(self):

        for action in ("localize", "propose-patch"):

            response = self.client.post(
                self.endpoint(action),
                json=REPORT,
            )

            self.assertEqual(response.status_code, 401)

        self.provider.chat.assert_not_called()

    def test_arbitrary_repository_root_rejected(self):

        response = self.client.post(
            self.endpoint("propose-patch"),
            headers=self.headers,
            json={
                **REPORT,
                "repository_root": "/tmp",
            },
        )

        self.assertEqual(response.status_code, 422)

        self.provider.chat.assert_not_called()

    def test_unsafe_patch_rejected(self):

        self.provider.chat.return_value = SimpleNamespace(
            answer=json.dumps({
                "replacement": (
                    "    return 0\n"
                    "\ndef unrelated():\n"
                    "    return 1\n"
                )
            }),
            done=True,
            done_reason="stop",
        )

        response = self.client.post(
            self.endpoint("propose-patch"),
            headers=self.headers,
            json=REPORT,
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["status"],
            "rejected",
        )

        root = self.registry.root_for_analysis(
            self.division.repository_id
        )

        self.assertEqual(
            (root / "shared.py").read_bytes(),
            DIVISION,
        )


if __name__ == "__main__":
    unittest.main()
