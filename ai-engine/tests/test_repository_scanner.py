import unittest
import tempfile

from pathlib import Path

from ai_engine.repository.scanner import (
    RepositoryScanner,
)

from ai_engine.repository.exceptions import (
    RepositoryScanError,
    RepositoryLimitError,
)


class TestRepositoryScanner(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(
            directory.cleanup
        )

        self.root = Path(
            directory.name
        )

        self.scanner = RepositoryScanner()

    def make_file(
        self,
        relative_path,
        content="print('hello')",
    ):

        path = self.root / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            content,
            encoding="utf-8",
        )

        return path

    def paths(self, inventory):

        return [
            file.relative_path
            for file in inventory.files
        ]

    def test_python_inventory(self):

        self.make_file("app.py")
        self.make_file("utils/helpers.py")

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            inventory.file_count,
            2,
        )

        self.assertEqual(
            self.paths(inventory),
            ["app.py", "utils/helpers.py"],
        )

        self.assertTrue(
            all(
                file.language == "python"
                for file in inventory.files
            )
        )

    def test_excluded_directories(self):

        self.make_file("main.py")
        self.make_file(".git/example.py")
        self.make_file(".venv/example.py")
        self.make_file("__pycache__/example.py")
        self.make_file("node_modules/example.py")
        self.make_file("uploads/example.py")

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["main.py"],
        )

    def test_sensitive_files_excluded(self):

        self.make_file("main.py")
        self.make_file(".env", "DEMO_SECRET")
        self.make_file("credentials.py")
        self.make_file("utils/secrets.py")
        self.make_file("api_keys.py")

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["main.py"],
        )

    def test_unsupported_extensions(self):

        self.make_file("main.py")
        self.make_file("README.md")
        self.make_file("data.csv")
        self.make_file("app.js")
        self.make_file("requirements.txt")

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["main.py"],
        )

    def test_large_file_excluded(self):

        self.make_file("small.py", "hello")

        self.make_file(
            "large.py",
            "x" * 100,
        )

        scanner = RepositoryScanner(
            max_file_size_bytes=10
        )

        inventory = scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["small.py"],
        )

    def test_symlink_file_excluded(self):

        target = self.make_file("main.py")

        (self.root / "link.py").symlink_to(
            target
        )

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["main.py"],
        )

    def test_symlink_directory_excluded(self):

        self.make_file("package/main.py")

        (self.root / "linked_package").symlink_to(
            self.root / "package",
            target_is_directory=True,
        )

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            self.paths(inventory),
            ["package/main.py"],
        )

    def test_file_count_limit(self):

        self.make_file("a.py")
        self.make_file("b.py")

        scanner = RepositoryScanner(
            max_files=1
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            scanner.scan(self.root)

    def test_entry_count_limit(self):

        self.make_file("a.txt")
        self.make_file("b.txt")

        scanner = RepositoryScanner(
            max_entries=1
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            scanner.scan(self.root)

    def test_depth_limit(self):

        self.make_file("a/b/c/main.py")

        scanner = RepositoryScanner(
            max_depth=1
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            scanner.scan(self.root)

    def test_invalid_repository(self):

        with self.assertRaises(
            RepositoryScanError
        ):

            self.scanner.scan(
                self.root / "missing"
            )

    def test_inventory_metadata_only(self):

        self.make_file(
            "example.py",
            "PRIVATE_DEMO_SOURCE",
        )

        inventory = self.scanner.scan(
            self.root
        )

        self.assertEqual(
            inventory.file_count,
            1,
        )

        self.assertEqual(
            inventory.total_size_bytes,
            len("PRIVATE_DEMO_SOURCE"),
        )

        self.assertNotIn(
            "PRIVATE_DEMO_SOURCE",
            repr(inventory),
        )


if __name__ == "__main__":
    unittest.main()
