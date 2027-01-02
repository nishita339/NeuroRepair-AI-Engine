"""Tests for bounded test-guided evidence extraction."""

import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_engine.bug_localization.test_evidence import (
    extract_test_evidence,
    MAX_NEW_TERMS,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class TestEvidenceTests(unittest.TestCase):

    def setUp(self):

        self.tmp = tempfile.TemporaryDirectory()

        self.addCleanup(self.tmp.cleanup)

        self.root = Path(self.tmp.name)

    def write(self, relative, source):

        path = self.root / relative

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(source)

    def extract(self, reference):

        return extract_test_evidence(
            self.root,
            reference,
            ["calculator"],
        )

    def test_import_evidence(self):

        self.write(
            "tests/test_calc.py",
            "from pricing import calculate_discount\n",
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertIn(
            "discount", result.expanded_terms
        )

        self.assertIn(
            "pricing", result.expanded_terms
        )

    def test_call_evidence(self):

        self.write(
            "tests/test_calc.py",
            "def test_calculation():\n"
            "    calculate_discount(100, 20)\n",
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertIn(
            "calculate", result.expanded_terms
        )

    def test_provenance(self):

        self.write(
            "tests/test_calc.py",
            "from pricing import discount\n",
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertTrue(result.additional_evidence)

        for item in result.additional_evidence:

            self.assertEqual(
                item.source_paths,
                ("tests/test_calc.py",),
            )

    def test_missing_test_preserves_query(self):

        result = self.extract(
            "tests/test_missing.py"
        )

        self.assertEqual(
            result.expanded_terms,
            ("calculator",),
        )

        self.assertEqual(
            result.analyzed_paths,
            (),
        )

    def test_multiple_test_references(self):

        self.write(
            "tests/test_calc.py",
            "from pricing import discount\n",
        )

        self.write(
            "tests/test_rate.py",
            "from pricing import interest\n",
        )

        result = self.extract(
            "tests/test_calc.py;tests/test_rate.py"
        )

        self.assertEqual(
            len(result.analyzed_paths), 2
        )

        self.assertIn(
            "discount", result.expanded_terms
        )

        self.assertIn(
            "interest", result.expanded_terms
        )

    def test_fixture_exclusion(self):

        self.write(
            "tests/data/test_sample.py",
            "import unrelated_secret_module\n",
        )

        result = self.extract(
            "tests/data/test_sample.py"
        )

        self.assertEqual(
            result.expanded_terms,
            ("calculator",),
        )

    def test_invalid_syntax(self):

        self.write(
            "tests/test_calc.py",
            "def broken(:\n",
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertEqual(
            result.skipped_paths,
            (("tests/test_calc.py", "invalid_syntax"),),
        )

    def test_path_traversal_rejected(self):

        result = self.extract(
            "../test_private.py"
        )

        self.assertEqual(
            result.analyzed_paths,
            (),
        )

    def test_stdlib_import_excluded(self):

        self.write(
            "tests/test_calc.py",
            "import pathlib\n"
            "import unittest\n",
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertNotIn(
            "pathlib", result.expanded_terms
        )

    def test_expansion_budget(self):

        source = "\n".join(
            f"operation{i}()"
            for i in range(30)
        )

        self.write(
            "tests/test_calc.py", source
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertLessEqual(
            len(result.additional_evidence),
            MAX_NEW_TERMS,
        )

    def test_ast_limit_enforced(self):

        self.write(
            "tests/test_calc.py",
            "calculate_discount(100, 20)\n",
        )

        with patch(
            "ai_engine.bug_localization.test_evidence.MAX_AST_NODES",
            1,
        ):

            with self.assertRaises(RepositoryLimitError):

                self.extract(
                    "tests/test_calc.py"
                )

    def test_source_not_executed(self):

        source = (
            "raise RuntimeError('must not execute')\n"
            "calculate_discount(100, 20)\n"
        )

        self.write(
            "tests/test_calc.py", source
        )

        result = self.extract(
            "tests/test_calc.py"
        )

        self.assertIn(
            "discount", result.expanded_terms
        )

        self.assertEqual(
            (self.root / "tests/test_calc.py").read_text(),
            source,
        )

    def test_deterministic_expansion(self):

        self.write(
            "tests/test_calc.py",
            "from pricing import discount, interest\n",
        )

        self.assertEqual(
            self.extract("tests/test_calc.py"),
            self.extract("tests/test_calc.py"),
        )
