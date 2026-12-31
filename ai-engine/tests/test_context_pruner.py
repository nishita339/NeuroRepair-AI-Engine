import hashlib
import unittest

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

from ai_engine.repository.context_pruner import (
    AdaptiveContextPruner,
)


class TestAdaptiveContextPruner(unittest.TestCase):

    def setUp(self):

        self.index = RepositoryIndex()

        self.addCleanup(self.index.close)

    def populate(self, files):

        parser = PythonASTParser()
        extractor = SymbolExtractor()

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

            module = parser.parse(document)

            documents.append(document)

            modules.append(module)

            indexes.append(
                extractor.extract(module)
            )

        graph = DependencyAnalyzer().build(
            modules
        )

        self.index.replace_snapshot(
            documents,
            indexes,
            graph,
        )

    def select(
        self,
        query,
        budget=2400,
        **options,
    ):

        pruner = AdaptiveContextPruner(
            budget_bytes=budget,
            **options,
        )

        return pruner.select(
            self.index,
            query,
        )

    def test_implementation_priority(self):

        self.populate({
            "service.py":
                "def process_timeout():\n"
                "    return True\n",

            "tests/test_service.py":
                "def test_process_timeout():\n"
                "    assert True\n",
        })

        result = self.select(
            "process timeout"
        )

        self.assertEqual(
            result.chunks[0].relative_path,
            "service.py",
        )

        self.assertFalse(
            result.chunks[0].supporting
        )

    def test_supporting_evidence_included(self):

        self.populate({
            "service.py":
                "def timeout():\n"
                "    return True\n",

            "tests/test_service.py":
                "def test_timeout():\n"
                "    assert True\n",
        })

        result = self.select(
            "timeout"
        )

        self.assertTrue(
            any(
                chunk.supporting
                for chunk in result.chunks
            )
        )

    def test_exact_rendered_byte_budget(self):

        self.populate({
            "app.py":
                "def message():\n"
                "    return 'नमस्ते दुनिया'\n",
        })

        result = self.select(
            "message",
            budget=800,
        )

        self.assertTrue(result.chunks)

        self.assertEqual(
            result.rendered_bytes,
            len(
                result.context.encode("utf-8")
            ),
        )

        self.assertLessEqual(
            result.rendered_bytes,
            800,
        )

    def test_forward_graph_expansion(self):

        self.populate({
            "main.py":
                "import worker\n"
                "def troubleshoot():\n"
                "    return worker.run()\n",

            "worker.py":
                "def run():\n"
                "    return 42\n",
        })

        result = self.select(
            "troubleshoot"
        )

        self.assertIn(
            "worker.py",
            result.selected_files,
        )

        self.assertTrue(
            any(
                chunk.reason == "dependency"
                for chunk in result.chunks
            )
        )

    def test_reverse_graph_expansion(self):

        self.populate({
            "library.py":
                "def diagnose():\n"
                "    return 1\n",

            "consumer.py":
                "import library\n",
        })

        result = self.select(
            "diagnose"
        )

        self.assertIn(
            "consumer.py",
            result.selected_files,
        )

        self.assertTrue(
            any(
                chunk.reason == "dependent"
                for chunk in result.chunks
            )
        )

    def test_cyclic_dependencies(self):

        self.populate({
            "a.py":
                "import b\n"
                "def investigate():\n"
                "    pass\n",

            "b.py":
                "import a\n",
        })

        result = self.select(
            "investigate"
        )

        self.assertEqual(
            len(result.selected_files),
            len(set(result.selected_files)),
        )

        self.assertEqual(
            set(result.selected_files),
            {"a.py", "b.py"},
        )

    def test_no_search_results(self):

        self.populate({
            "app.py":
                "def run():\n"
                "    pass\n",
        })

        result = self.select(
            "unmatchablewordxyz"
        )

        self.assertEqual(
            result.chunks,
            (),
        )

        self.assertEqual(
            result.rendered_bytes,
            0,
        )

    def test_no_duplicate_file_chunks(self):

        self.populate({
            "service.py":
                "class Service:\n"
                "    def save(self):\n"
                "        return 1\n",
        })

        result = self.select(
            "Service save"
        )

        self.assertEqual(
            result.selected_files,
            ("service.py",),
        )

    def test_symbol_range(self):

        self.populate({
            "app.py":
                "x = 1\n"
                "y = 2\n"
                "def investigate():\n"
                "    return 10\n",
        })

        result = self.select(
            "investigate"
        )

        self.assertEqual(
            result.chunks[0].start_line,
            3,
        )

        self.assertEqual(
            result.chunks[0].end_line,
            4,
        )

    def test_long_line_not_truncated(self):

        self.populate({
            "app.py":
                "needle = '"
                + "x" * 3000
                + "'\n",
        })

        result = self.select(
            "needle",
            budget=500,
        )

        self.assertEqual(
            result.chunks,
            (),
        )

    def test_small_budget(self):

        self.populate({
            "app.py":
                "def example():\n"
                "    pass\n",
        })

        result = self.select(
            "example",
            budget=10,
        )

        self.assertEqual(
            result.chunks,
            (),
        )

        self.assertEqual(
            result.rendered_bytes,
            0,
        )

    def test_deterministic_context(self):

        self.populate({
            "app.py":
                "def timeout():\n"
                "    return 1\n",

            "other.py":
                "def timeout():\n"
                "    return 2\n",
        })

        first = self.select("timeout")
        second = self.select("timeout")

        self.assertEqual(
            first.context,
            second.context,
        )


if __name__ == "__main__":
    unittest.main()
