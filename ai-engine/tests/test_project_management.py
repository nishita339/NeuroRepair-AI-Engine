import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
    RegistryCapacityError,
    ProjectNotFoundError,
    MAX_PROJECTS,
)

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)


SOURCE = b"def add(a, b):\n    return a + b\n"


class ProjectManagementTests(unittest.TestCase):

    def setUp(self):

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        self.storage = Path(self.temporary.name) / "projects"

    def open_registry(self, persistent=True):

        registry = (
            PersistentProjectRegistry(self.storage)
            if persistent
            else ProjectRegistry()
        )

        self.addCleanup(registry.close)

        return registry

    def register(self, registry, name="Original"):

        return registry.register(
            name,
            [("calculator.py", SOURCE)],
        )

    def test_temporary_rename_preserves_identity(self):

        registry = self.open_registry(False)
        original = self.register(registry)

        inventory = registry.list_files(
            original.repository_id
        )

        updated = registry.rename_project(
            original.repository_id,
            "Renamed",
        )

        self.assertEqual(updated.name, "Renamed")

        self.assertEqual(
            updated.repository_id,
            original.repository_id,
        )

        self.assertEqual(
            registry.list_files(original.repository_id),
            inventory,
        )

    def test_invalid_names_are_rejected(self):

        registry = self.open_registry(False)
        original = self.register(registry)

        for name in ("", "   ", "x" * 81, "bad\nname"):

            with self.assertRaises(RegistryError):

                registry.rename_project(
                    original.repository_id,
                    name,
                )

        self.assertEqual(
            registry.list_projects(),
            (original,),
        )

    def test_persistent_rename_survives_restart(self):

        registry = self.open_registry()
        original = self.register(registry)

        inventory = registry.list_files(
            original.repository_id
        )

        updated = registry.rename_project(
            original.repository_id,
            "Updated Calculator",
        )

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            restored.list_projects(),
            (updated,),
        )

        self.assertEqual(
            restored.list_files(original.repository_id),
            inventory,
        )

        root = restored.root_for_analysis(
            original.repository_id
        )

        self.assertEqual(
            (root / "calculator.py").read_bytes(),
            SOURCE,
        )

    def test_rename_failure_preserves_original(self):

        registry = self.open_registry()
        original = self.register(registry)

        with patch.object(
            registry,
            "_save",
            side_effect=OSError("Write failed"),
        ):

            with self.assertRaises(RegistryError):

                registry.rename_project(
                    original.repository_id,
                    "New Name",
                )

        self.assertEqual(
            registry.list_projects(),
            (original,),
        )

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            restored.list_projects(),
            (original,),
        )

    def test_unknown_project_rename_rejected(self):

        registry = self.open_registry(False)

        with self.assertRaises(ProjectNotFoundError):

            registry.rename_project(
                "0" * 32,
                "Unknown",
            )

    def test_delete_removes_registry_access(self):

        registry = self.open_registry(False)
        original = self.register(registry)

        registry.delete_project(
            original.repository_id
        )

        self.assertEqual(registry.list_projects(), ())

        with self.assertRaises(ProjectNotFoundError):

            registry.root_for_analysis(
                original.repository_id
            )

        with self.assertRaises(ProjectNotFoundError):

            registry.list_files(
                original.repository_id
            )

    def test_existing_analysis_snapshot_survives_delete(self):

        registry = self.open_registry(False)
        original = self.register(registry)

        root = registry.root_for_analysis(
            original.repository_id
        )

        registry.delete_project(
            original.repository_id
        )

        self.assertEqual(
            (root / "calculator.py").read_bytes(),
            SOURCE,
        )

        registry.close()

        self.assertFalse(root.exists())

    def test_persistent_delete_survives_restart(self):

        registry = self.open_registry()

        first = self.register(registry, "First")
        second = self.register(registry, "Second")

        registry.delete_project(first.repository_id)

        record = (
            self.storage
            / f"{first.repository_id}.json"
        )

        self.assertFalse(record.exists())

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            restored.list_projects(),
            (second,),
        )

    def test_unknown_project_delete_rejected(self):

        registry = self.open_registry()

        with self.assertRaises(ProjectNotFoundError):

            registry.delete_project("0" * 32)

    def test_delete_failure_preserves_project(self):

        registry = self.open_registry()
        original = self.register(registry)

        with patch.object(
            Path,
            "unlink",
            side_effect=OSError("Removal failed"),
        ):

            with self.assertRaises(RegistryError):

                registry.delete_project(
                    original.repository_id
                )

        self.assertEqual(
            registry.list_projects(),
            (original,),
        )

        registry.close()

        restored = self.open_registry()

        self.assertEqual(
            restored.list_projects(),
            (original,),
        )

    def test_retired_capacity_reclaimed_after_restart(self):

        registry = self.open_registry()

        projects = [
            self.register(registry, f"Project {index}")
            for index in range(MAX_PROJECTS)
        ]

        registry.delete_project(
            projects[0].repository_id
        )

        with self.assertRaises(RegistryCapacityError):

            self.register(registry, "Extra")

        registry.close()

        restored = self.open_registry()

        extra = self.register(
            restored,
            "Replacement",
        )

        self.assertEqual(extra.name, "Replacement")

        self.assertEqual(
            len(restored.list_projects()),
            MAX_PROJECTS,
        )


if __name__ == "__main__":
    unittest.main()
