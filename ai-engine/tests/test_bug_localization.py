import tempfile
import unittest

from pathlib import Path

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.traceback_parser import (
    TracebackParser,
)

from ai_engine.bug_localization.evidence import (
    BugEvidenceExtractor,
)

from ai_engine.bug_localization.ranker import BugLocalizer

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.dependency_analyzer import DependencyAnalyzer
from ai_engine.repository.indexer import RepositoryIndex


SAMPLE_TRACEBACK = (
    'Traceback (most recent call last):\n'
    '  File "/project/calculator.py", line 4, in divide\n'
    '    return a / b\n'
    'ZeroDivisionError: division by zero\n'
)


class TestTracebackParser(unittest.TestCase):

    def setUp(self):
        self.parser = TracebackParser()

    def test_valid_traceback(self):

        result = self.parser.parse(SAMPLE_TRACEBACK)

        self.assertEqual(len(result.frames), 1)
        self.assertEqual(result.frames[0].line_number, 4)
        self.assertEqual(
            result.frames[0].function_name,
            "divide"
        )

        self.assertEqual(
            result.exception_type,
            "ZeroDivisionError"
        )

    def test_missing_traceback(self):

        result = self.parser.parse(None)

        self.assertEqual(result.frames, ())
        self.assertIsNone(result.exception_type)

    def test_standalone_exception(self):

        result = self.parser.parse(
            "TypeError: unsupported operation"
        )

        self.assertEqual(result.exception_type, "TypeError")

    def test_multiple_frames(self):

        text = (
            'Traceback (most recent call last):\n'
            '  File "main.py", line 10, in main\n'
            '  File "worker.py", line 8, in process\n'
            'ValueError: invalid input\n'
        )

        result = self.parser.parse(text)

        self.assertEqual(len(result.frames), 2)
        self.assertEqual(
            result.frames[-1].reported_path,
            "worker.py"
        )

    def test_windows_path(self):

        text = (
            'Traceback (most recent call last):\n'
            '  File "C:\\project\\main.py", line 8, in main\n'
            'RuntimeError: failure\n'
        )

        result = self.parser.parse(text)

        self.assertEqual(
            result.frames[0].reported_path,
            "C:\\project\\main.py"
        )

    def test_size_limit(self):

        with self.assertRaises(ValueError):

            self.parser.parse("a" * 16001)

    def test_invalid_frame_line(self):

        text = (
            'Traceback (most recent call last):\n'
            '  File "main.py", line 0, in main\n'
            'ValueError: failure\n'
        )

        with self.assertRaises(ValueError):

            self.parser.parse(text)

    def test_frame_limit(self):

        text = (
            "Traceback (most recent call last):\n"
            + '  File "a.py", line 1, in f\n' * 129
        )

        with self.assertRaises(ValueError):

            self.parser.parse(text)


class TestBugEvidence(unittest.TestCase):

    def test_query_contains_bug_signals(self):

        report = BugReport(
            title="Division failure",
            description="Crash when denominator is zero",
            traceback=SAMPLE_TRACEBACK
        )

        evidence = BugEvidenceExtractor().extract(report)

        self.assertIn("divide", evidence.query)
        self.assertIn("calculator.py", evidence.query)
        self.assertIn("ZeroDivisionError", evidence.query)

    def test_query_limit(self):

        report = BugReport(
            title="Failure",
            description="a" * 6000
        )

        evidence = BugEvidenceExtractor().extract(report)

        self.assertLessEqual(len(evidence.query), 1000)


class TestBugLocalizer(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        (self.root / "calculator.py").write_text(
            "from helper import normalize\n"
            "\n"
            "def divide(a, b):\n"
            "    return a / b\n",
            encoding="utf-8"
        )

        (self.root / "helper.py").write_text(
            "def normalize(value):\n"
            "    return value\n",
            encoding="utf-8"
        )

        (self.root / "unrelated.py").write_text(
            "def greet():\n"
            "    return 'hello'\n",
            encoding="utf-8"
        )

        inventory = RepositoryScanner().scan(
            str(self.root)
        )

        reader = SourceReader()
        parser = PythonASTParser()
        extractor = SymbolExtractor()

        documents = []
        modules = []
        self.symbol_indexes = []

        for file in inventory.files:

            document = reader.read_file(
                str(self.root),
                file
            )

            parsed = parser.parse(document)

            documents.append(document)
            modules.append(parsed)

            self.symbol_indexes.append(
                extractor.extract(parsed)
            )

        self.graph = DependencyAnalyzer().build(modules)

        self.index = RepositoryIndex()

        self.addCleanup(self.index.close)

        self.index.replace_snapshot(
            documents,
            self.symbol_indexes,
            self.graph
        )

        self.localizer = BugLocalizer()

    def localize(self, traceback=SAMPLE_TRACEBACK):

        report = BugReport(
            title="Division error",
            description="Failure in divide function",
            traceback=traceback
        )

        return self.localizer.localize(
            self.index,
            report,
            self.symbol_indexes,
            self.graph
        )

    def test_top_file_localization(self):

        result = self.localize()

        self.assertEqual(
            result.files[0].relative_path,
            "calculator.py"
        )

        self.assertIn(
            "stack_trace_match",
            result.files[0].reasons
        )

    def test_top_function_localization(self):

        result = self.localize()

        self.assertEqual(
            result.functions[0].qualified_name,
            "divide"
        )

        self.assertEqual(
            result.functions[0].start_line,
            3
        )

        self.assertEqual(
            result.functions[0].end_line,
            4
        )

    def test_dependency_expansion(self):

        result = self.localize()

        self.assertTrue(
            any(
                item.relative_path == "helper.py"
                and "dependency_match" in item.reasons
                for item in result.files
            )
        )

    def test_localization_without_traceback(self):

        result = self.localize(traceback=None)

        self.assertEqual(result.matched_frames, 0)

        self.assertEqual(
            result.files[0].relative_path,
            "calculator.py"
        )

    def test_unknown_query_no_results(self):

        report = BugReport(
            title="zzzxqvunknown999",
            description="zzzxqvunknown777"
        )

        result = self.localizer.localize(
            self.index,
            report,
            self.symbol_indexes,
            self.graph
        )

        self.assertEqual(result.files, ())
        self.assertEqual(result.functions, ())

    def test_external_path_not_accessed(self):

        self.assertIsNone(
            self.localizer.match_reported_path(
                "/etc/passwd",
                {"calculator.py"}
            )
        )

    def test_traversal_path_rejected(self):

        self.assertIsNone(
            self.localizer.match_reported_path(
                "../calculator.py",
                {"calculator.py"}
            )
        )

    def test_windows_path_matching(self):

        result = self.localizer.match_reported_path(
            "C:\\project\\calculator.py",
            {"calculator.py"}
        )

        self.assertEqual(result, "calculator.py")

    def test_deterministic_ranking(self):

        first = self.localize()
        second = self.localize()

        self.assertEqual(first, second)

    def test_nested_paths_not_guessed_from_basename(self):

        self.assertIsNone(
            self.localizer.match_reported_path(
                "calculator.py",
                {
                    "module_a/calculator.py",
                    "module_b/calculator.py",
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
