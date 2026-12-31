import tempfile
import unittest
import uuid

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    DuplicateProjectError,
    RegistryCapacityError,
    RegistryError,
    ProjectNotFoundError,
    MAX_PROJECTS,
)

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)


SOURCE = b"def add(a,b):\n    return a+b\n"

FILES = [
    ("main.py", SOURCE),
    ("utils.py", b"value = 10\n"),
]


class ProjectIdentityTests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        temporary = tempfile.TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        self.storage = Path(temporary.name) / "projects"

    def test_exact_duplicate_rejected(self):

        first = self.registry.register("Example", FILES)

        with self.assertRaises(DuplicateProjectError) as error:

            self.registry.register("Example", FILES)

        self.assertEqual(
            error.exception.existing_projects,
            (first,),
        )

        self.assertEqual(
            self.registry.list_projects(),
            (first,),
        )

    def test_file_order_does_not_change_fingerprint(self):

        first = self.registry.register("Example", FILES)

        with self.assertRaises(DuplicateProjectError):

            self.registry.register(
                "Example",
                list(reversed(FILES)),
            )

        self.assertEqual(
            len(
                self.registry.project_fingerprint(
                    first.repository_id
                )
            ),
            64,
        )

    def test_different_source_creates_distinct_project(self):

        first = self.registry.register("Example", FILES)

        second = self.registry.register(
            "Example",
            [("main.py", b"value = 20\n")],
        )

        self.assertNotEqual(
            first.repository_id,
            second.repository_id,
        )

        self.assertNotEqual(
            self.registry.project_fingerprint(first.repository_id),
            self.registry.project_fingerprint(second.repository_id),
        )

    def test_different_path_changes_fingerprint(self):

        first = self.registry.register(
            "Example",
            [("main.py", SOURCE)],
        )

        second = self.registry.register(
            "Example",
            [("src/main.py", SOURCE)],
        )

        self.assertNotEqual(
            self.registry.project_fingerprint(first.repository_id),
            self.registry.project_fingerprint(second.repository_id),
        )

    def test_different_names_preserve_separate_identity(self):

        first = self.registry.register("First", FILES)

        second = self.registry.register("Second", FILES)

        self.assertNotEqual(
            first.repository_id,
            second.repository_id,
        )

        self.assertEqual(
            self.registry.project_fingerprint(first.repository_id),
            self.registry.project_fingerprint(second.repository_id),
        )

    def test_duplicate_detected_at_full_capacity(self):

        for index in range(MAX_PROJECTS):

            self.registry.register(
                f"Project {index}",
                FILES,
            )

        with self.assertRaises(DuplicateProjectError):

            self.registry.register("Project 0", FILES)

        with self.assertRaises(RegistryCapacityError):

            self.registry.register("Extra", FILES)

    def test_invalid_upload_remains_rejected(self):

        self.registry.register("Example", FILES)

        with self.assertRaises(RegistryError):

            self.registry.register(
                "Example",
                [("../unsafe.py", SOURCE)],
            )

    def test_rename_preserves_fingerprint(self):

        first = self.registry.register("Example", FILES)

        original = self.registry.project_fingerprint(
            first.repository_id
        )

        self.registry.rename_project(
            first.repository_id,
            "Renamed",
        )

        self.assertEqual(
            self.registry.project_fingerprint(
                first.repository_id
            ),
            original,
        )

        with self.assertRaises(DuplicateProjectError):

            self.registry.register("Renamed", FILES)

    def test_deleted_identity_is_not_reused(self):

        first = self.registry.register("Example", FILES)

        self.registry.delete_project(first.repository_id)

        with self.assertRaises(ProjectNotFoundError):

            self.registry.project_fingerprint(
                first.repository_id
            )

        second = self.registry.register("Example", FILES)

        self.assertNotEqual(
            first.repository_id,
            second.repository_id,
        )

    def test_concurrent_duplicates_are_rejected(self):

        def register():

            try:

                self.registry.register("Example", FILES)

                return "registered"

            except DuplicateProjectError:

                return "duplicate"

        with ThreadPoolExecutor(max_workers=8) as pool:

            results = list(pool.map(
                lambda _: register(),
                range(8),
            ))

        self.assertEqual(results.count("registered"), 1)
        self.assertEqual(results.count("duplicate"), 7)

        self.assertEqual(
            len(self.registry.list_projects()),
            1,
        )

    def test_persistent_duplicate_detected_after_restart(self):

        registry = PersistentProjectRegistry(self.storage)

        try:

            original = registry.register("Example", FILES)

            fingerprint = registry.project_fingerprint(
                original.repository_id
            )

            record = self.storage / (
                original.repository_id + ".json"
            )

            saved = record.read_bytes()

        finally:

            registry.close()

        restored = PersistentProjectRegistry(self.storage)

        self.addCleanup(restored.close)

        self.assertEqual(
            restored.project_fingerprint(
                original.repository_id
            ),
            fingerprint,
        )

        with self.assertRaises(DuplicateProjectError):

            restored.register("Example", FILES)

        self.assertEqual(record.read_bytes(), saved)

        self.assertEqual(
            restored.list_projects(),
            (original,),
        )

    def test_legacy_duplicate_records_restore_without_deletion(self):

        registry = PersistentProjectRegistry(self.storage)

        try:

            first = registry.register("Example", FILES)

            second = registry._register(
                "Example",
                FILES,
                uuid.uuid4().hex,
                allow_existing_snapshot=True,
            )

            registry._save(second, FILES)

        finally:

            registry.close()

        restored = PersistentProjectRegistry(self.storage)

        self.addCleanup(restored.close)

        self.assertEqual(
            len(restored.list_projects()),
            2,
        )

        with self.assertRaises(DuplicateProjectError) as error:

            restored.register("Example", FILES)

        self.assertEqual(
            {
                item.repository_id
                for item in error.exception.existing_projects
            },
            {
                first.repository_id,
                second.repository_id,
            },
        )


if __name__ == "__main__":
    unittest.main()
