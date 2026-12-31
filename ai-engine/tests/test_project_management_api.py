import unittest

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project_api import build_project_router

from ai_engine.repository.project_registry import (
    ProjectRegistry,
)


class ManagementAPITests(unittest.TestCase):

    def setUp(self):

        environment = patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": "management-test-token"},
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        self.first = self.registry.register(
            "First",
            [("main.py", b"value = 1\n")],
        )

        self.second = self.registry.register(
            "Second",
            [("main.py", b"value = 2\n")],
        )

        app = FastAPI()
        app.include_router(
            build_project_router(self.registry)
        )

        self.client = TestClient(app)

        self.headers = {
            "X-NeuroRepair-Lab-Token":
                "management-test-token"
        }

        self.base = (
            f"/api/projects/{self.first.repository_id}"
        )

    def test_rename_preserves_exact_project(self):

        result = self.client.post(
            self.base + "/rename",
            json={"name": "Renamed"},
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 200)

        self.assertEqual(
            result.json()["repository_id"],
            self.first.repository_id,
        )

        self.assertEqual(result.json()["name"], "Renamed")

        self.assertEqual(
            self.registry.list_projects()[1],
            self.second,
        )

    def test_delete_removes_only_selected_project(self):

        result = self.client.post(
            self.base + "/delete",
            json={
                "confirm_repository_id":
                    self.first.repository_id,
            },
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.json()["deleted"])
        self.assertTrue(result.json()["restart_required"])

        self.assertEqual(
            self.registry.list_projects(),
            (self.second,),
        )

        result = self.client.get(
            self.base + "/files",
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 404)

    def test_mismatched_delete_confirmation_rejected(self):

        result = self.client.post(
            self.base + "/delete",
            json={
                "confirm_repository_id":
                    self.second.repository_id,
            },
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 422)

        self.assertEqual(
            self.registry.list_projects(),
            (self.first, self.second),
        )

    def test_arbitrary_filesystem_path_rejected(self):

        result = self.client.post(
            self.base + "/delete",
            json={
                "confirm_repository_id":
                    self.first.repository_id,
                "path": "/tmp/unrelated",
            },
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 422)
        self.assertEqual(len(self.registry.list_projects()), 2)

    def test_unknown_project_never_falls_back(self):

        unknown = "0" * 32

        for action, body in (
            ("rename", {"name": "Unknown"}),
            ("delete", {"confirm_repository_id": unknown}),
        ):

            result = self.client.post(
                f"/api/projects/{unknown}/{action}",
                json=body,
                headers=self.headers,
            )

            self.assertEqual(result.status_code, 404)

        self.assertEqual(len(self.registry.list_projects()), 2)

    def test_authorization_required_for_both_actions(self):

        for action in ("rename", "delete"):

            result = self.client.post(
                self.base + "/" + action,
                json={},
            )

            self.assertEqual(result.status_code, 401)

        self.assertEqual(len(self.registry.list_projects()), 2)

    def test_oversized_management_body_rejected(self):

        result = self.client.post(
            self.base + "/rename",
            json={"name": "x" * 3000},
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 413)

    def test_invalid_project_name_rejected(self):

        result = self.client.post(
            self.base + "/rename",
            json={"name": "   "},
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 422)

        self.assertEqual(
            self.registry.list_projects()[0],
            self.first,
        )


if __name__ == "__main__":
    unittest.main()
