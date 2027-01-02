"""Regression tests for opt-in bounded source admission."""

import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ai_engine.bug_localization.admission import select_source_files
from ai_engine.bug_localization.schemas import BugReport
from ai_engine.bug_localization.service import BugLocalizationService
from ai_engine.repository.exceptions import (
    RepositoryLimitError,
    SourceParseError,
)


class NoModel:
    def chat(self, *args, **kwargs):
        raise AssertionError("Unexpected model request")


class RobustLocalizationTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.report = BugReport(
            title="Calculator bug",
            description="Fix calculate in calculator.py.",
        )
        self.service = BugLocalizationService(NoModel())

    def write(self, relative, source="def calculate(x):\n    return x + 1\n"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def analyze(self, robust=True, service=None):
        return (service or self.service).analyze(
            str(self.root),
            self.report,
            explain=False,
            use_history=False,
            robust=robust,
        )

    def test_strict_mode_rejects_invalid_source(self):
        self.write("calculator.py")
        self.write("tests/data/legacy.py", "def broken(:\n")
        with self.assertRaises(SourceParseError):
            self.analyze(robust=False)

    def test_robust_mode_records_invalid_source(self):
        self.write("calculator.py")
        self.write("tests/data/legacy.py", "def broken(:\n")
        result = self.analyze()
        coverage = result.coverage
        self.assertEqual(coverage.eligible_files, 2)
        self.assertEqual(coverage.admitted_files, 2)
        self.assertEqual(coverage.indexed_files, 1)
        self.assertEqual(
            coverage.parse_skipped,
            ("tests/data/legacy.py",),
        )
        self.assertTrue(result.localization.files)
        self.assertEqual(
            result.localization.files[0].relative_path,
            "calculator.py",
        )

    def test_valid_source_default_behavior_preserved(self):
        self.write("calculator.py")
        strict = self.analyze(robust=False)
        robust = self.analyze()
        self.assertIsNone(strict.coverage)
        self.assertEqual(strict.localization, robust.localization)
        self.assertEqual(robust.coverage.indexed_files, 1)

    def test_no_parseable_source_rejected(self):
        self.write("legacy.py", "def broken(:\n")
        with self.assertRaises(SourceParseError):
            self.analyze()

    def test_metadata_discovery_cap_preserved(self):
        self.write("calculator.py")
        self.write("another.py")
        service = BugLocalizationService(NoModel())
        service.MAX_DISCOVERY_FILES = 1
        with self.assertRaises(RepositoryLimitError):
            self.analyze(service=service)

    def test_file_budget_and_production_priority(self):
        self.write("calculator.py")
        self.write("another.py")
        self.write("tests/test_calculator.py")
        service = BugLocalizationService(NoModel())
        service.MAX_FILES = 1
        coverage = self.analyze(service=service).coverage
        self.assertEqual(coverage.eligible_files, 3)
        self.assertEqual(coverage.admitted_files, 1)
        self.assertEqual(coverage.indexed_files, 1)
        self.assertEqual(
            set(coverage.budget_excluded),
            {"another.py", "tests/test_calculator.py"},
        )

    def test_ast_budget_not_bypassed(self):
        self.write("calculator.py")
        service = BugLocalizationService(NoModel())
        service.MAX_AST_NODES = 1
        with self.assertRaises(RepositoryLimitError):
            self.analyze(service=service)

    def test_parser_limit_not_silently_skipped(self):
        self.write("calculator.py")
        with patch(
            "ai_engine.bug_localization.service.PythonASTParser.parse",
            side_effect=RepositoryLimitError("AST limit"),
        ):
            with self.assertRaises(RepositoryLimitError):
                self.analyze()

    def test_byte_budget_deterministic(self):
        files = [
            SimpleNamespace(relative_path="another.py", size_bytes=8),
            SimpleNamespace(relative_path="calculator.py", size_bytes=5),
            SimpleNamespace(relative_path="tests/test_calc.py", size_bytes=2),
        ]

        def select(items):
            return select_source_files(
                items, self.report,
                max_files=2, max_bytes=7,
            )

        admitted, excluded = select(files)
        self.assertEqual(
            [item.relative_path for item in admitted],
            ["calculator.py", "tests/test_calc.py"],
        )
        self.assertEqual(excluded, ("another.py",))
        self.assertEqual(select(files), select(list(reversed(files))))
        self.assertLessEqual(sum(f.size_bytes for f in admitted), 7)

    def test_robust_mode_rejects_nonstatic_analysis(self):
        self.write("calculator.py")
        for explain, history in [(True, False), (False, True)]:
            with self.subTest(explain=explain, history=history):
                with self.assertRaises(ValueError):
                    self.service.analyze(
                        str(self.root), self.report,
                        explain=explain,
                        use_history=history,
                        robust=True,
                    )

    def test_source_is_not_modified(self):
        source = "def calculate(x):\n    return x + 1\n"
        self.write("calculator.py", source)
        before = (self.root / "calculator.py").read_bytes()
        self.analyze()
        self.assertEqual(
            before, (self.root / "calculator.py").read_bytes()
        )


if __name__ == "__main__":
    unittest.main()
