import os
import hashlib
import unittest
import tempfile

from pathlib import Path

from ai_engine.repository.schemas import (
    RepositoryFile,
)

from ai_engine.repository.reader import (
    SourceReader,
)

from ai_engine.repository.exceptions import (
    RepositoryReadError,
    RepositoryLimitError,
)


class TestSourceReader(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(
            directory.cleanup
        )

        self.root = Path(directory.name)

        self.reader = SourceReader()

    def make_file(
        self,
        relative_path,
        content=b"print('Hello')\n",
    ):

        path = self.root / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_bytes(content)

        return RepositoryFile(
            relative_path=relative_path,
            size_bytes=len(content),
            language="python",
        )

    def test_read_valid_source(self):

        file = self.make_file("app.py")

        document = self.reader.read_file(
            self.root,
            file,
        )

        self.assertEqual(
            document.content,
            "print('Hello')\n",
        )

        self.assertEqual(
            document.relative_path,
            "app.py",
        )

    def test_source_hash(self):

        raw = b"print('Hello')\n"

        file = self.make_file(
            "app.py",
            raw,
        )

        document = self.reader.read_file(
            self.root,
            file,
        )

        self.assertEqual(
            document.sha256,
            hashlib.sha256(raw).hexdigest(),
        )

    def test_preserve_code_formatting(self):

        raw = (
            b"def hello():\r\n"
            b"    print('Hello')\r\n"
        )

        file = self.make_file(
            "app.py",
            raw,
        )

        document = self.reader.read_file(
            self.root,
            file,
        )

        self.assertEqual(
            document.content,
            raw.decode("utf-8"),
        )

        self.assertEqual(
            document.line_count,
            2,
        )

    def test_python_encoding_cookie(self):

        raw = (
            "# coding: latin-1\n"
            "name = 'café'\n"
        ).encode("latin-1")

        file = self.make_file(
            "app.py",
            raw,
        )

        document = self.reader.read_file(
            self.root,
            file,
        )

        self.assertIn(
            "café",
            document.content,
        )

    def test_path_traversal_rejected(self):

        file = RepositoryFile(
            relative_path="../outside.py",
            size_bytes=10,
            language="python",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_absolute_path_rejected(self):

        file = RepositoryFile(
            relative_path="/outside.py",
            size_bytes=10,
            language="python",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_symlink_file_rejected(self):

        file = self.make_file("app.py")

        (self.root / "link.py").symlink_to(
            self.root / "app.py"
        )

        linked_file = RepositoryFile(
            relative_path="link.py",
            size_bytes=file.size_bytes,
            language="python",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                linked_file,
            )

    def test_symlink_directory_rejected(self):

        file = self.make_file(
            "package/app.py"
        )

        (self.root / "linked").symlink_to(
            self.root / "package",
            target_is_directory=True,
        )

        linked_file = RepositoryFile(
            relative_path="linked/app.py",
            size_bytes=file.size_bytes,
            language="python",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                linked_file,
            )

    def test_hard_link_rejected(self):

        file = self.make_file("app.py")

        os.link(
            self.root / "app.py",
            self.root / "linked.py",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_sensitive_file_rejected(self):

        file = self.make_file(
            "credentials.py"
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_excluded_directory_rejected(self):

        file = self.make_file(
            ".venv/example.py"
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_file_size_limit(self):

        file = self.make_file(
            "large.py",
            b"x" * 100,
        )

        reader = SourceReader(
            max_file_size_bytes=20
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            reader.read_file(
                self.root,
                file,
            )

    def test_changed_file_rejected(self):

        file = self.make_file(
            "app.py",
            b"x",
        )

        (self.root / "app.py").write_bytes(
            b"changed content"
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_binary_file_rejected(self):

        file = self.make_file(
            "binary.py",
            b"\x00\x01\x02",
        )

        with self.assertRaises(
            RepositoryReadError
        ):

            self.reader.read_file(
                self.root,
                file,
            )

    def test_source_content_not_in_repr(self):

        file = self.make_file(
            "app.py",
            b"PRIVATE_DEMO_SOURCE",
        )

        document = self.reader.read_file(
            self.root,
            file,
        )

        self.assertNotIn(
            "PRIVATE_DEMO_SOURCE",
            repr(document),
        )


if __name__ == "__main__":
    unittest.main()
