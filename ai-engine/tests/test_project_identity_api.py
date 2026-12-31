import base64
import io
import unittest
import zipfile

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project_api import build_project_router

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    MAX_PROJECTS,
)


SOURCE = b"def add(a,b):\n    return a+b\n"


class ProjectIdentityAPITests(unittest.TestCase):

    def setUp(self):

        environment = patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": "identity-test-token"},
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        app = FastAPI()

        app.include_router(
            build_project_router(self.registry)
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": "identity-test-token"
        }

        self.payload = {
            "name": "Example",
            "files": [{
                "relative_path": "main.py",
                "content_base64": base64.b64encode(
                    SOURCE
                ).decode("ascii"),
            }],
        }

    def test_duplicate_folder_returns_exact_existing_project(self):

        first = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(first.status_code, 201)

        duplicate = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(duplicate.status_code, 409)

        detail = duplicate.json()["detail"]

        self.assertEqual(detail["code"], "DUPLICATE_PROJECT")

        self.assertEqual(
            detail["existing_projects"],
            [first.json()],
        )

        self.assertEqual(
            len(self.registry.list_projects()),
            1,
        )

        self.assertNotIn(
            "content_base64",
            duplicate.text,
        )

    def test_zip_and_folder_duplicate_identity(self):

        first = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(first.status_code, 201)

        archive = io.BytesIO()

        with zipfile.ZipFile(archive, "w") as output:

            output.writestr("main.py", SOURCE)

        duplicate = self.client.post(
            "/api/projects/register-zip",
            headers=self.headers,
            json={
                "name": "Example",
                "archive_base64": base64.b64encode(
                    archive.getvalue()
                ).decode("ascii"),
            },
        )

        self.assertEqual(duplicate.status_code, 409)

        self.assertEqual(
            duplicate.json()["detail"]["existing_projects"],
            [first.json()],
        )

    def test_capacity_error_is_not_duplicate(self):

        for index in range(MAX_PROJECTS):

            self.registry.register(
                f"Project {index}",
                [("main.py", SOURCE)],
            )

        response = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 409)

        self.assertIsInstance(
            response.json()["detail"],
            str,
        )

    def test_unauthorized_request_cannot_discover_duplicates(self):

        self.registry.register(
            "Example",
            [("main.py", SOURCE)],
        )

        response = self.client.post(
            "/api/projects/register",
            json=self.payload,
        )

        self.assertEqual(response.status_code, 401)

        self.assertNotIn(
            "existing_projects",
            response.text,
        )


if __name__ == "__main__":
    unittest.main()
