"""Additional resource-limit regression tests."""

import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)

from ai_engine.bug_localization.function_ranking import (
    rank_functions,
)


MODULE = (
    "ai_engine.bug_localization.function_ranking"
)


class FunctionRankingLimitTests(unittest.TestCase):

    def setUp(self):

        self.directory = tempfile.TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

        self.root = Path(self.directory.name)

        (self.root / "target.py").write_text(
            "def calculate(x):\n"
            "    return x + 1\n",
            encoding="utf-8",
        )

    def rank(self):

        return rank_functions(
            self.root,
            ["target.py"],
            ["calculate", "return"],
        )

    def test_ast_limit_enforced(self):

        with patch(MODULE + ".MAX_AST_NODES", 1):

            with self.assertRaises(RepositoryLimitError):
                self.rank()

    def test_function_limit_enforced(self):

        with patch(MODULE + ".MAX_FUNCTIONS", 0):

            with self.assertRaises(RepositoryLimitError):
                self.rank()

    def test_span_limit_enforced(self):

        with patch(MODULE + ".MAX_SPAN_CHARS", 1):

            with self.assertRaises(RepositoryLimitError):
                self.rank()

    def test_deterministic_ranking(self):

        self.assertEqual(
            self.rank(),
            self.rank(),
        )

    def test_unavailable_file_recorded(self):

        result = rank_functions(
            self.root,
            ["missing.py"],
            ["calculate"],
        )

        self.assertEqual(
            result.skipped_files,
            ("missing.py",),
        )

        self.assertEqual(
            result.functions,
            (),
        )
