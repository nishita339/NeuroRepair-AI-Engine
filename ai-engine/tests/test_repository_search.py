import hashlib
import unittest

from unittest.mock import patch

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.parser import (
    PythonASTParser,
)

from ai_engine.repository.symbol_extractor import (
    SymbolExtractor,
)

from ai_engine.repository.dependency_analyzer import (
    DependencyAnalyzer,
)

from ai_engine.repository.indexer import (
    RepositoryIndex,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class TestRepositorySearch(unittest.TestCase):

    def setUp(self):

        self.parser = PythonASTParser()
        self.extractor = SymbolExtractor()
        self.analyzer = DependencyAnalyzer()

        self.index = RepositoryIndex()

        self.addCleanup(self.index.close)

        self.populate({
            "memory.py":
                "def save_history():\n"
                "    return 'conversation memory'\n",

            "network.py":
                "def handle_timeout():\n"
                "    return 'request timeout'\n",

            "calculator.py":
                "def calculate():\n"
                "    return 42\n",
        })

    def populate(self, files):

        documents = []
        modules = []
        indexes = []

        for path, content in files.items():

            raw = content.encode("utf-8")

            document = SourceDocument(
                relative_path=path,
                language="python",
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

            module = self.parser.parse(
                document
            )

            documents.append(document)
            modules.append(module)

            indexes.append(
                self.extractor.extract(module)
            )

        graph = self.analyzer.build(
            modules
        )

        return self.index.replace_snapshot(
            documents,
            indexes,
            graph,
        )

    def test_file_content_search(self):

        hits = self.index.search_files(
            "conversation memory"
        )

        self.assertTrue(hits)

        self.assertEqual(
            hits[0].relative_path,
            "memory.py",
        )

    def test_filename_search(self):

        hits = self.index.search_files(
            "calculator.py"
        )

        self.assertEqual(
            hits[0].relative_path,
            "calculator.py",
        )

    def test_symbol_name_search(self):

        hits = self.index.search_symbols(
            "handle_timeout"
        )

        self.assertTrue(hits)

        self.assertEqual(
            hits[0].name,
            "handle_timeout",
        )

    def test_symbol_content_search(self):

        hits = self.index.search_symbols(
            "conversation"
        )

        self.assertEqual(
            hits[0].qualified_name,
            "save_history",
        )

    def test_bm25_ordering(self):

        hits = self.index.search_files(
            "conversation timeout"
        )

        self.assertGreaterEqual(
            len(hits),
            2,
        )

        scores = [
            hit.score
            for hit in hits
        ]

        self.assertEqual(
            scores,
            sorted(scores),
        )

    def test_empty_query(self):

        self.assertEqual(
            self.index.search_files(""),
            (),
        )

        self.assertEqual(
            self.index.search_symbols("   "),
            (),
        )

    def test_no_results(self):

        self.assertEqual(
            self.index.search_files(
                "unmatchablewordxyz"
            ),
            (),
        )

    def test_safe_query_normalization(self):

        hits = self.index.search_files(
            '"conversation" NEAR(*)'
        )

        self.assertTrue(hits)

        self.assertEqual(
            self.index.stats().file_count,
            3,
        )

    def test_result_limit(self):

        hits = self.index.search_files(
            "def",
            limit=1,
        )

        self.assertEqual(
            len(hits),
            1,
        )

        with self.assertRaises(ValueError):

            self.index.search_files(
                "def",
                limit=0,
            )

    def test_query_length_limit(self):

        with self.assertRaises(
            RepositoryLimitError
        ):

            self.index.search_files(
                "x" * 1001
            )

    def test_search_snapshot_replacement(self):

        self.populate({
            "new.py":
                "def fresh_function():\n"
                "    return 'freshcontent'\n",
        })

        self.assertEqual(
            self.index.search_files(
                "conversation"
            ),
            (),
        )

        self.assertEqual(
            self.index.search_symbols(
                "save_history"
            ),
            (),
        )

        self.assertEqual(
            self.index.search_files(
                "freshcontent"
            )[0].relative_path,
            "new.py",
        )

    def test_search_transaction_rollback(self):

        def fail_rebuild(connection, docs, indexes):

            connection.execute(
                "DELETE FROM file_search"
            )

            connection.execute(
                "DELETE FROM symbol_search"
            )

            raise RepositoryLimitError(
                "Simulated indexing failure."
            )

        with patch(
            "ai_engine.repository.indexer."
            "rebuild_search_index",
            side_effect=fail_rebuild,
        ):

            with self.assertRaises(
                RepositoryLimitError
            ):

                self.populate({
                    "new.py":
                        "def new_function():\n"
                        "    pass\n"
                })

        hits = self.index.search_files(
            "conversation"
        )

        self.assertEqual(
            hits[0].relative_path,
            "memory.py",
        )

        symbols = self.index.search_symbols(
            "save_history"
        )

        self.assertEqual(
            symbols[0].name,
            "save_history",
        )

        self.assertEqual(
            self.index.stats().file_count,
            3,
        )


if __name__ == "__main__":
    unittest.main()
