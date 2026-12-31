import base64
import io
import stat
import unittest
import zipfile

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project_api import build_project_router

from ai_engine.repository.archive_import import (
    read_python_archive,
    register_zip_project,
    MAX_ZIP_BYTES,
    MAX_ARCHIVE_ENTRIES,
)

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
    RegistryLimitError,
    MAX_FILE_BYTES,
)


SOURCE = b"def divide(a, b):\n    return a / b\n"


def make_zip(entries, compression=zipfile.ZIP_STORED):

    stream = io.BytesIO()

    with zipfile.ZipFile(
        stream, "w", compression=compression
    ) as archive:

        for name, content in entries:
            archive.writestr(name, content)

    return stream.getvalue()


class ArchiveImportTests(unittest.TestCase):

    def test_valid_source_preserved(self):

        data = make_zip([
            ("project/src/calculator.py", SOURCE),
        ])

        self.assertEqual(
            read_python_archive(data),
            [("project/src/calculator.py", SOURCE)],
        )

    def test_sensitive_files_excluded(self):

        data = make_zip([
            ("app.py", SOURCE),
            ("secrets.py", b"fake"),
            (".env", b"fake"),
            (".git/file.py", b"x = 1"),
            ("README.md", b"# Test"),
        ])

        self.assertEqual(
            read_python_archive(data),
            [("app.py", SOURCE)],
        )

    def test_path_traversal_rejected(self):

        for name in [
            "../outside.py",
            "/tmp/outside.py",
            "C:/outside.py",
            "project/../outside.py",
            "project\\outside.py",
        ]:

            with self.subTest(name=name):
                with self.assertRaises(RegistryError):
                    read_python_archive(
                        make_zip([(name, SOURCE)])
                    )

    def test_duplicate_paths_rejected(self):

        with self.assertRaises(RegistryError):
            read_python_archive(
                make_zip([
                    ("app.py", SOURCE),
                    ("APP.py", SOURCE),
                ])
            )

    def test_symlink_rejected(self):

        entry = zipfile.ZipInfo("link.py")

        entry.create_system = 3
        entry.external_attr = (
            stat.S_IFLNK | 0o777
        ) << 16

        with self.assertRaises(RegistryError):
            read_python_archive(
                make_zip([(entry, b"/etc/passwd")])
            )

    def test_compression_bomb_rejected(self):

        data = make_zip(
            [("large.py", b"a" * 200000)],
            zipfile.ZIP_DEFLATED,
        )

        with self.assertRaises(RegistryLimitError):
            read_python_archive(data)

    def test_oversized_source_rejected(self):

        with self.assertRaises(RegistryLimitError):
            read_python_archive(
                make_zip([
                    ("large.py", b"a" * (MAX_FILE_BYTES + 1))
                ])
            )

    def test_oversized_archive_rejected(self):

        with self.assertRaises(RegistryLimitError):
            read_python_archive(
                b"x" * (MAX_ZIP_BYTES + 1)
            )

    def test_too_many_entries_rejected(self):

        data = make_zip([
            (f"entry_{i}.txt", b"x")
            for i in range(MAX_ARCHIVE_ENTRIES + 1)
        ])

        with self.assertRaises(RegistryLimitError):
            read_python_archive(data)

    def test_corrupted_archive_rejected(self):

        with self.assertRaises(RegistryError):
            read_python_archive(b"not a ZIP archive")

    def test_no_python_files_rejected(self):

        with self.assertRaises(RegistryError):
            read_python_archive(
                make_zip([("readme.txt", b"hello")])
            )

    def test_registration_analysis_only(self):

        registry = ProjectRegistry()
        self.addCleanup(registry.close)

        project = register_zip_project(
            registry,
            "Demo",
            make_zip([("calculator.py", SOURCE)]),
        )

        self.assertFalse(project.execution_enabled)

        root = registry.root_for_analysis(
            project.repository_id
        )

        self.assertEqual(
            (root / "calculator.py").read_bytes(),
            SOURCE,
        )

    def test_failed_archive_creates_no_project(self):

        registry = ProjectRegistry()
        self.addCleanup(registry.close)

        with self.assertRaises(RegistryError):

            register_zip_project(
                registry,
                "Invalid",
                make_zip([
                    ("valid.py", SOURCE),
                    ("../outside.py", SOURCE),
                ]),
            )

        self.assertEqual(registry.list_projects(), ())

    def test_archive_api_authorization_and_import(self):

        registry = ProjectRegistry()
        self.addCleanup(registry.close)

        app = FastAPI()
        app.include_router(build_project_router(registry))

        payload = {
            "name": "Demo ZIP",
            "archive_base64": base64.b64encode(
                make_zip([("calculator.py", SOURCE)])
            ).decode("ascii"),
        }

        with patch.dict(
            "os.environ",
            {"NEUROREPAIR_LAB_TOKEN": "test-token"},
        ):

            with TestClient(app) as client:

                denied = client.post(
                    "/api/projects/register-zip",
                    json=payload,
                )

                self.assertEqual(denied.status_code, 401)

                response = client.post(
                    "/api/projects/register-zip",
                    json=payload,
                    headers={
                        "X-NeuroRepair-Lab-Token": "test-token"
                    },
                )

                self.assertEqual(response.status_code, 201)
                self.assertFalse(
                    response.json()["execution_enabled"]
                )
