import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
    RegistryCapacityError,
    MAX_PROJECTS,
)


SOURCE = b"def add(a, b):\n    return a + b\n"


class PersistentRegistryTests(unittest.TestCase):

    def setUp(self):

        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(self.temporary.cleanup)

        self.storage = (
            Path(self.temporary.name) / "projects"
        )

    def open_registry(self):

        registry = PersistentProjectRegistry(self.storage)

        self.addCleanup(registry.close)

        return registry

    def test_project_survives_restart(self):

        registry = self.open_registry()

        original = registry.register(
            "Calculator",
            [("calculator.py", SOURCE)],
        )

        files = registry.list_files(
            original.repository_id
        )

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            restored.list_projects(),
            (original,),
        )

        self.assertEqual(
            restored.list_files(original.repository_id),
            files,
        )

        root = restored.root_for_analysis(
            original.repository_id
        )

        self.assertEqual(
            (root / "calculator.py").read_bytes(),
            SOURCE,
        )

        self.assertFalse(original.execution_enabled)

    def test_multiple_projects_remain_isolated(self):

        registry = self.open_registry()

        first = registry.register(
            "First",
            [("shared.py", SOURCE)],
        )

        second = registry.register(
            "Second",
            [("shared.py", b"value = 2\n")],
        )

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            (
                restored.root_for_analysis(
                    first.repository_id
                ) / "shared.py"
            ).read_bytes(),
            SOURCE,
        )

        self.assertEqual(
            (
                restored.root_for_analysis(
                    second.repository_id
                ) / "shared.py"
            ).read_bytes(),
            b"value = 2\n",
        )

    def test_corrupted_fingerprint_rejected(self):

        registry = self.open_registry()

        project = registry.register(
            "Calculator",
            [("calculator.py", SOURCE)],
        )

        registry.close()

        record = (
            self.storage
            / f"{project.repository_id}.json"
        )

        document = json.loads(record.read_text())

        document["files"][0]["sha256"] = "0" * 64

        record.write_text(json.dumps(document))

        with self.assertRaises(RegistryError):
            self.open_registry()

    def test_unsafe_stored_path_rejected(self):

        registry = self.open_registry()

        project = registry.register(
            "Calculator",
            [("calculator.py", SOURCE)],
        )

        registry.close()

        record = (
            self.storage
            / f"{project.repository_id}.json"
        )

        document = json.loads(record.read_text())

        document["files"][0]["path"] = "../escape.py"

        record.write_text(json.dumps(document))

        with self.assertRaises(RegistryError):
            self.open_registry()

    def test_second_writer_rejected(self):

        registry = self.open_registry()

        with self.assertRaises(RegistryError):
            self.open_registry()

        registry.close()

        self.open_registry()

    def test_public_storage_directory_rejected(self):

        self.storage.mkdir(mode=0o755)
        self.storage.chmod(0o755)

        with self.assertRaises(RegistryError):
            self.open_registry()

    def test_symlink_storage_rejected(self):

        target = (
            Path(self.temporary.name) / "target"
        )

        target.mkdir(mode=0o700)

        self.storage.symlink_to(
            target,
            target_is_directory=True,
        )

        with self.assertRaises(RegistryError):
            self.open_registry()

    def test_storage_failure_rolls_back_project(self):

        registry = self.open_registry()

        with patch.object(
            registry,
            "_save",
            side_effect=OSError("Write failed"),
        ):

            with self.assertRaises(RegistryError):

                registry.register(
                    "Calculator",
                    [("calculator.py", SOURCE)],
                )

        self.assertEqual(
            registry.list_projects(),
            (),
        )

    def test_capacity_survives_restart(self):

        registry = self.open_registry()

        for index in range(MAX_PROJECTS):

            registry.register(
                f"Project {index}",
                [("main.py", SOURCE)],
            )

        registry.close()

        restored = self.open_registry()

        with self.assertRaises(RegistryCapacityError):

            restored.register(
                "Extra",
                [("main.py", SOURCE)],
            )

    def test_original_temporary_registry_preserved(self):

        registry = ProjectRegistry()

        self.addCleanup(registry.close)

        project = registry.register(
            "Temporary",
            [("main.py", SOURCE)],
        )

        snapshot = registry.root_for_analysis(
            project.repository_id
        )

        registry.close()

        self.assertFalse(snapshot.exists())

    def test_close_preserves_saved_records(self):

        registry = self.open_registry()

        project = registry.register(
            "Calculator",
            [("main.py", SOURCE)],
        )

        snapshot = registry.root_for_analysis(
            project.repository_id
        )

        registry.close()

        self.assertFalse(snapshot.exists())

        self.assertTrue(
            (
                self.storage
                / f"{project.repository_id}.json"
            ).is_file()
        )


if __name__ == "__main__":
    unittest.main()
