import hashlib
import unittest

from dataclasses import replace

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
    RepositoryIndexError,
    RepositoryLimitError,
)


class TestRepositoryIndex(unittest.TestCase):

    def setUp(self):

        self.parser = PythonASTParser()

        self.extractor = SymbolExtractor()

        self.analyzer = DependencyAnalyzer()

        self.index = RepositoryIndex()

        self.addCleanup(
            self.index.close
        )

    def snapshot(self, files):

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

        return documents, indexes, graph

    def populate(self):

        return self.index.replace_snapshot(
            *self.snapshot({
                "app.py":
                    "from service import run\n"
                    "def start():\n"
                    "    return run()\n",

                "service.py":
                    "def run():\n"
                    "    return 1\n",
            })
        )

    def test_index_statistics(self):

        stats = self.populate()

        self.assertEqual(stats.file_count, 2)
        self.assertEqual(stats.symbol_count, 2)

        self.assertEqual(
            stats.dependency_count,
            1,
        )

        self.assertGreater(
            stats.source_bytes,
            0,
        )

    def test_get_source_document(self):

        self.populate()

        document = self.index.get_document(
            "service.py"
        )

        self.assertIn(
            "def run():",
            document.content,
        )

        self.assertEqual(
            document.relative_path,
            "service.py",
        )

    def test_exact_symbol_search(self):

        self.populate()

        symbols = self.index.find_symbols(
            "run"
        )

        self.assertEqual(len(symbols), 1)

        self.assertEqual(
            symbols[0].relative_path,
            "service.py",
        )

    def test_qualified_symbol_search(self):

        self.index.replace_snapshot(
            *self.snapshot({
                "model.py":
                    "class Model:\n"
                    "    def train(self):\n"
                    "        pass\n"
            })
        )

        symbols = self.index.find_symbols(
            "Model.train"
        )

        self.assertEqual(len(symbols), 1)

        self.assertEqual(
            symbols[0].kind,
            "method",
        )

        self.assertEqual(
            symbols[0].arguments,
            ("self",),
        )

    def test_forward_dependencies(self):

        self.populate()

        self.assertEqual(
            self.index.dependencies_of(
                "app.py"
            ),
            ("service.py",),
        )

    def test_reverse_dependencies(self):

        self.populate()

        self.assertEqual(
            self.index.dependents_of(
                "service.py"
            ),
            ("app.py",),
        )

    def test_missing_document(self):

        self.populate()

        self.assertIsNone(
            self.index.get_document(
                "missing.py"
            )
        )

        self.assertEqual(
            self.index.find_symbols("missing"),
            (),
        )

    def test_parameterized_query(self):

        self.populate()

        symbols = self.index.find_symbols(
            "' OR 1=1 --"
        )

        self.assertEqual(symbols, ())

        self.assertEqual(
            self.index.stats().symbol_count,
            2,
        )

    def test_snapshot_replacement(self):

        self.populate()

        self.index.replace_snapshot(
            *self.snapshot({
                "new.py":
                    "def new_function():\n"
                    "    pass\n",
            })
        )

        self.assertEqual(
            self.index.stats().file_count,
            1,
        )

        self.assertIsNone(
            self.index.get_document("app.py")
        )

        self.assertEqual(
            self.index.stats().dependency_count,
            0,
        )

    def test_fingerprint_mismatch(self):

        self.populate()

        docs, indexes, graph = self.snapshot({
            "new.py":
                "def example():\n"
                "    pass\n",
        })

        indexes[0] = replace(
            indexes[0],
            source_sha256="invalid-fingerprint",
        )

        with self.assertRaises(
            RepositoryIndexError
        ):

            self.index.replace_snapshot(
                docs,
                indexes,
                graph,
            )

        self.assertEqual(
            self.index.stats().file_count,
            2,
        )

    def test_transaction_rollback(self):

        self.populate()

        docs, indexes, graph = self.snapshot({
            "new.py":
                "def first():\n"
                "    pass\n"
                "def second():\n"
                "    pass\n",
        })

        first, second = indexes[0].symbols

        indexes[0] = replace(
            indexes[0],
            symbols=(
                first,
                replace(
                    second,
                    symbol_id=first.symbol_id,
                ),
            ),
        )

        with self.assertRaises(
            RepositoryIndexError
        ):

            self.index.replace_snapshot(
                docs,
                indexes,
                graph,
            )

        self.assertIsNotNone(
            self.index.get_document("app.py")
        )

        self.assertEqual(
            self.index.stats().file_count,
            2,
        )

        self.assertEqual(
            self.index.stats().symbol_count,
            2,
        )

    def test_source_size_limit(self):

        with RepositoryIndex(
            max_source_bytes=5
        ) as limited_index:

            with self.assertRaises(
                RepositoryLimitError
            ):

                limited_index.replace_snapshot(
                    *self.snapshot({
                        "app.py":
                            "print('Hello')\n"
                    })
                )


if __name__ == "__main__":
    unittest.main()
