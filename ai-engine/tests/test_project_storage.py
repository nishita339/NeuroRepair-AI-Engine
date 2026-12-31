import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project_api import build_project_router

from ai_engine.repository.project_registry import (
    ProjectRegistry,
)

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)


class ProjectStorageTests(unittest.TestCase):

    def setUp(self):

        environment = patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": "storage-test-token"},
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.headers = {
            "X-NeuroRepair-Lab-Token": "storage-test-token"
        }

    def get_client(self, registry):

        self.addCleanup(registry.close)

        app = FastAPI()

        app.include_router(
            build_project_router(registry)
        )

        return TestClient(app)

    def test_temporary_storage_status(self):

        client = self.get_client(ProjectRegistry())

        result = client.get(
            "/api/projects/storage",
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 200)

        self.assertEqual(
            result.json(),
            {
                "storage_mode": "temporary",
                "execution_enabled": False,
            },
        )

    def test_persistent_storage_status(self):

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        registry = PersistentProjectRegistry(
            Path(temporary.name) / "projects"
        )

        client = self.get_client(registry)

        result = client.get(
            "/api/projects/storage",
            headers=self.headers,
        )

        self.assertEqual(result.status_code, 200)

        self.assertEqual(
            result.json(),
            {
                "storage_mode": "persistent",
                "execution_enabled": False,
            },
        )

        self.assertEqual(
            result.headers["cache-control"],
            "no-store",
        )

    def test_storage_status_requires_authentication(self):

        client = self.get_client(ProjectRegistry())

        result = client.get("/api/projects/storage")

        self.assertEqual(result.status_code, 401)


if __name__ == "__main__":
    unittest.main()
