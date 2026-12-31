import base64
import hashlib
import os
import unittest

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project_api import (
    build_project_router,
    MAX_UPLOAD_BODY,
)

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
    RegistryLimitError,
    RegistryCapacityError,
    ProjectNotFoundError,
    MAX_PROJECTS,
    MAX_FILES,
    MAX_FILE_BYTES,
    MAX_PROJECT_BYTES,
)


SOURCE = b"def add(a, b):\n    return a + b\n"


class RegistryTestCase(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()

        self.addCleanup(self.registry.close)

    def test_source_bytes_and_fingerprint_preserved(self):

        raw = b"# example\r\ndef add(a, b):\r\n    return a + b\r\n"

        project = self.registry.register(
            "Example",
            [("src/calculator.py", raw)],
        )

        root = self.registry.root_for_analysis(
            project.repository_id
        )

        target = root / "src/calculator.py"

        self.assertEqual(target.read_bytes(), raw)
        self.assertEqual(target.stat().st_nlink, 1)
        self.assertFalse(target.is_symlink())

        file = self.registry.list_files(
            project.repository_id
        )[0]

        self.assertEqual(
            file.sha256,
            hashlib.sha256(raw).hexdigest(),
        )

        self.assertEqual(project.source_bytes, len(raw))
        self.assertEqual(project.mode, "analysis-only")
        self.assertFalse(project.execution_enabled)

    def test_projects_isolated(self):

        first = self.registry.register(
            "First",
            [("calculator.py", SOURCE)],
        )

        second = self.registry.register(
            "Second",
            [("calculator.py", b"x = 2\n")],
        )

        self.assertNotEqual(
            first.repository_id,
            second.repository_id,
        )

        root_a = self.registry.root_for_analysis(
            first.repository_id
        )

        root_b = self.registry.root_for_analysis(
            second.repository_id
        )

        self.assertNotEqual(root_a, root_b)

        self.assertEqual(
            (root_a / "calculator.py").read_bytes(),
            SOURCE,
        )

        self.assertEqual(
            (root_b / "calculator.py").read_bytes(),
            b"x = 2\n",
        )

    def test_unsafe_paths_rejected(self):

        for path in (
            "../outside.py",
            "src/../../outside.py",
            "/etc/example.py",
            "C:/Users/example.py",
            "src\\example.py",
            "src//example.py",
            ".git/example.py",
            ".venv/example.py",
            "node_modules/example.py",
            "src/\x00example.py",
        ):

            with self.subTest(path=path):

                with self.assertRaises(RegistryError):

                    self.registry.register(
                        "Unsafe",
                        [(path, SOURCE)],
                    )

        self.assertEqual(
            self.registry.list_projects(),
            (),
        )

    def test_sensitive_filenames_rejected(self):

        for path in (
            "secrets.py",
            "src/credentials.py",
            "API_KEYS.py",
            "private_key.py",
            "passwords.py",
        ):

            with self.subTest(path=path):

                with self.assertRaises(RegistryError):

                    self.registry.register(
                        "Sensitive",
                        [(path, SOURCE)],
                    )

    def test_unsupported_extensions_rejected(self):

        for path in (
            ".env",
            "config.json",
            "install.sh",
            "program.exe",
        ):

            with self.assertRaises(RegistryError):

                self.registry.register(
                    "Unsupported",
                    [(path, SOURCE)],
                )

    def test_duplicate_paths_rejected(self):

        with self.assertRaises(RegistryError):

            self.registry.register(
                "Duplicate",
                [
                    ("calc.py", SOURCE),
                    ("CALC.py", SOURCE),
                ],
            )

    def test_empty_project_rejected(self):

        with self.assertRaises(RegistryError):
            self.registry.register("Empty", [])

    def test_individual_file_limit(self):

        with self.assertRaises(RegistryLimitError):

            self.registry.register(
                "Too large",
                [("a.py", b"x" * (MAX_FILE_BYTES + 1))],
            )

    def test_total_source_limit(self):

        count = MAX_PROJECT_BYTES // MAX_FILE_BYTES + 1

        with self.assertRaises(RegistryLimitError):

            self.registry.register(
                "Too large",
                [
                    (f"file_{i}.py", b"x" * MAX_FILE_BYTES)
                    for i in range(count)
                ],
            )

    def test_file_count_limit(self):

        with self.assertRaises(RegistryLimitError):

            self.registry.register(
                "Too many files",
                [
                    (f"file_{i}.py", SOURCE)
                    for i in range(MAX_FILES + 1)
                ],
            )

    def test_project_capacity_limit(self):

        for index in range(MAX_PROJECTS):

            self.registry.register(
                f"Project {index}",
                [("calc.py", SOURCE)],
            )

        with self.assertRaises(RegistryCapacityError):

            self.registry.register(
                "Excess project",
                [("calc.py", SOURCE)],
            )

    def test_invalid_content_rolls_back_snapshot(self):

        with self.assertRaises(RegistryError):

            self.registry.register(
                "Invalid project",
                [
                    ("valid.py", SOURCE),
                    ("binary.py", b"\x00\x01"),
                ],
            )

        self.assertEqual(self.registry.list_projects(), ())
        self.assertEqual(list(self.registry._root.iterdir()), [])

    def test_unknown_repository_rejected(self):

        with self.assertRaises(ProjectNotFoundError):

            self.registry.root_for_analysis("../etc")


class ProjectAPITestCase(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()

        self.addCleanup(self.registry.close)

        env = patch.dict(
            os.environ,
            {"NEUROREPAIR_LAB_TOKEN": "registry-test-token"},
        )

        env.start()

        self.addCleanup(env.stop)

        app = FastAPI()

        app.include_router(
            build_project_router(self.registry)
        )

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": "registry-test-token"
        }

        self.payload = {
            "name": "Test project",
            "files": [
                {
                    "relative_path": "src/calculator.py",
                    "content_base64": base64.b64encode(
                        SOURCE
                    ).decode("ascii"),
                }
            ],
        }

    def test_registration_and_inventory(self):

        result = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(result.status_code, 201)

        project = result.json()

        self.assertFalse(project["execution_enabled"])
        self.assertEqual(project["file_count"], 1)

        repository_id = project["repository_id"]

        self.assertNotIn("root", project)
        self.assertNotIn(str(self.registry._root), result.text)

        listing = self.client.get(
            "/api/projects",
            headers=self.headers,
        )

        self.assertEqual(listing.status_code, 200)
        self.assertEqual(len(listing.json()), 1)

        files = self.client.get(
            f"/api/projects/{repository_id}/files",
            headers=self.headers,
        )

        self.assertEqual(files.status_code, 200)
        self.assertEqual(
            files.json()[0]["relative_path"],
            "src/calculator.py",
        )

        self.assertNotIn("content_base64", files.json()[0])
        self.assertEqual(
            files.headers["Cache-Control"],
            "no-store",
        )

    def test_missing_token_rejected(self):

        result = self.client.post(
            "/api/projects/register",
            json=self.payload,
        )

        self.assertEqual(result.status_code, 401)

    def test_wrong_token_rejected(self):

        result = self.client.get(
            "/api/projects",
            headers={"X-NeuroRepair-Lab-Token": "wrong"},
        )

        self.assertEqual(result.status_code, 401)

    def test_unconfigured_token_rejected(self):

        with patch.dict(
            os.environ,
            {"NEUROREPAIR_LAB_TOKEN": ""},
        ):

            result = self.client.get(
                "/api/projects",
                headers=self.headers,
            )

        self.assertEqual(result.status_code, 503)

    def test_arbitrary_repository_root_rejected(self):

        result = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json={
                **self.payload,
                "repository_path": "/etc",
            },
        )

        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.registry.list_projects(), ())

    def test_invalid_base64_rejected(self):

        self.payload["files"][0]["content_base64"] = "!!!"

        result = self.client.post(
            "/api/projects/register",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(result.status_code, 422)

    def test_oversized_http_body_rejected(self):

        result = self.client.post(
            "/api/projects/register",
            headers={
                **self.headers,
                "Content-Type": "application/json",
            },
            content=b"x" * (MAX_UPLOAD_BODY + 1),
        )

        self.assertEqual(result.status_code, 413)
        self.assertEqual(self.registry.list_projects(), ())

    def test_unknown_project_returns_404(self):

        result = self.client.get(
            "/api/projects/unknown/files",
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 404)

    def test_import_does_not_change_configured_repository(self):

        with patch.dict(
            os.environ,
            {
                "NEUROREPAIR_REPOSITORY_ROOT": "/trusted-demo",
                "NEUROREPAIR_ENABLE_EXECUTION": "1",
            },
        ):

            result = self.client.post(
                "/api/projects/register",
                headers=self.headers,
                json=self.payload,
            )

            self.assertEqual(result.status_code, 201)

            self.assertFalse(result.json()["execution_enabled"])

            self.assertEqual(
                os.environ["NEUROREPAIR_REPOSITORY_ROOT"],
                "/trusted-demo",
            )


if __name__ == "__main__":
    unittest.main()
