import ast
import hashlib
import unittest

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.parser import (
    PythonASTParser,
)

from ai_engine.repository.exceptions import (
    SourceParseError,
    RepositoryLimitError,
)


class TestPythonASTParser(unittest.TestCase):

    def setUp(self):

        self.parser = PythonASTParser()

    def document(
        self,
        content,
        language="python",
    ):

        raw = content.encode("utf-8")

        return SourceDocument(
            relative_path="demo.py",
            language=language,
            encoding="utf-8",
            size_bytes=len(raw),
            line_count=len(
                content.splitlines()
            ),
            sha256=hashlib.sha256(
                raw
            ).hexdigest(),
            content=content,
        )

    def test_valid_python_function(self):

        document = self.document(
            "def add(a, b):\n"
            "    return a + b\n"
        )

        parsed = self.parser.parse(
            document
        )

        self.assertIsInstance(
            parsed.tree,
            ast.Module,
        )

        self.assertIsInstance(
            parsed.tree.body[0],
            ast.FunctionDef,
        )

        self.assertGreater(
            parsed.node_count,
            1,
        )

    def test_empty_source(self):

        parsed = self.parser.parse(
            self.document("")
        )

        self.assertEqual(
            parsed.node_count,
            1,
        )

        self.assertEqual(
            parsed.top_level_statement_count,
            0,
        )

    def test_class_and_async_function(self):

        parsed = self.parser.parse(
            self.document(
                "class Example:\n"
                "    async def run(self):\n"
                "        return 1\n"
            )
        )

        nodes = list(
            ast.walk(parsed.tree)
        )

        self.assertTrue(
            any(
                isinstance(node, ast.ClassDef)
                for node in nodes
            )
        )

        self.assertTrue(
            any(
                isinstance(node, ast.AsyncFunctionDef)
                for node in nodes
            )
        )

    def test_import_nodes(self):

        parsed = self.parser.parse(
            self.document(
                "import os\n"
                "from pathlib import Path\n"
            )
        )

        self.assertIsInstance(
            parsed.tree.body[0],
            ast.Import,
        )

        self.assertIsInstance(
            parsed.tree.body[1],
            ast.ImportFrom,
        )

        self.assertEqual(
            parsed.top_level_statement_count,
            2,
        )

    def test_invalid_syntax(self):

        with self.assertRaises(
            SourceParseError
        ):

            self.parser.parse(
                self.document(
                    "def invalid(:\n"
                )
            )

    def test_syntax_error_privacy(self):

        with self.assertRaises(
            SourceParseError
        ) as error:

            self.parser.parse(
                self.document(
                    "PRIVATE_DEMO_SOURCE = (\n"
                )
            )

        self.assertNotIn(
            "PRIVATE_DEMO_SOURCE",
            str(error.exception),
        )

        self.assertIsNotNone(
            error.exception.line
        )

    def test_unsupported_language(self):

        with self.assertRaises(
            SourceParseError
        ):

            self.parser.parse(
                self.document(
                    "console.log('Hello')",
                    language="javascript",
                )
            )

    def test_source_character_limit(self):

        parser = PythonASTParser(
            max_source_characters=5
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            parser.parse(
                self.document(
                    "print('Hello')"
                )
            )

    def test_ast_node_limit(self):

        parser = PythonASTParser(
            max_nodes=3
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            parser.parse(
                self.document(
                    "x = 1 + 2"
                )
            )

    def test_ast_depth_limit(self):

        parser = PythonASTParser(
            max_depth=2
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            parser.parse(
                self.document(
                    "x = 1 + 2"
                )
            )

    def test_source_metadata_preserved(self):

        document = self.document(
            "x = 1\n"
            "y = 2\n"
        )

        parsed = self.parser.parse(
            document
        )

        self.assertEqual(
            parsed.relative_path,
            document.relative_path,
        )

        self.assertEqual(
            parsed.source_sha256,
            document.sha256,
        )

        self.assertEqual(
            parsed.line_count,
            2,
        )

        self.assertEqual(
            parsed.tree.body[1].lineno,
            2,
        )

    def test_source_not_executed(self):

        document = self.document(
            "raise RuntimeError('Do not execute')\n"
        )

        parsed = self.parser.parse(
            document
        )

        self.assertIsInstance(
            parsed.tree.body[0],
            ast.Raise,
        )


if __name__ == "__main__":
    unittest.main()
