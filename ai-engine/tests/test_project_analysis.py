import unittest

from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from repository_api import build_repository_router
from ai_engine.repository.project_registry import ProjectRegistry


class ProjectAnalysisTests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        self.provider = Mock()

        environment = patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": "test-token"}
        )

        environment.start()
        self.addCleanup(environment.stop)

        app = FastAPI()

        app.include_router(
            build_repository_router(
                self.provider,
                self.registry,
            )
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": "test-token"
        }

        self.question = {
            "question": (
                "Explain every function in shared.py "
                "and identify potential defects in each function."
            )
        }

        self.addition = self.registry.register(
            "Addition",
            [
                (
                    "shared.py",
                    b"def calculate(a, b):\n    return a + b\n"
                )
            ],
        )

        self.division = self.registry.register(
            "Division",
            [
                (
                    "shared.py",
                    b"def calculate(a, b):\n    return a / b\n"
                )
            ],
        )

    def endpoint(self, project):
        return (
            "/api/repository/projects/"
            + project.repository_id
            + "/analyze"
        )

    def test_same_filename_projects_remain_isolated(self):

        addition = self.client.post(
            self.endpoint(self.addition),
            json=self.question,
            headers=self.headers,
        )

        division = self.client.post(
            self.endpoint(self.division),
            json=self.question,
            headers=self.headers,
        )

        self.assertEqual(addition.status_code, 200)
        self.assertEqual(division.status_code, 200)

        self.assertIn("a + b", addition.json()["answer"])
        self.assertNotIn(
            "ZeroDivisionError", addition.json()["answer"]
        )

        self.assertIn("a / b", division.json()["answer"])
        self.assertIn(
            "ZeroDivisionError", division.json()["answer"]
        )

        self.provider.chat.assert_not_called()

    def test_unknown_project_never_falls_back(self):

        response = self.client.post(
            "/api/repository/projects/" + "0" * 32 + "/analyze",
            json=self.question,
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 404)
        self.provider.chat.assert_not_called()

    def test_unauthenticated_analysis_rejected(self):

        response = self.client.post(
            self.endpoint(self.addition),
            json=self.question,
        )

        self.assertIn(response.status_code, (401, 403))
        self.provider.chat.assert_not_called()

    def test_arbitrary_root_rejected(self):

        response = self.client.post(
            self.endpoint(self.addition),
            json={
                **self.question,
                "repository_path": "/tmp",
            },
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 422)
        self.provider.chat.assert_not_called()

    def test_registered_source_unchanged(self):

        root = self.registry.root_for_analysis(
            self.division.repository_id
        )

        source = root / "shared.py"
        before = source.read_bytes()

        response = self.client.post(
            self.endpoint(self.division),
            json=self.question,
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(source.read_bytes(), before)
