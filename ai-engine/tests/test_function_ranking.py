"""Tests for hierarchical function localization."""

import tempfile
import unittest

from pathlib import Path

from ai_engine.bug_localization.function_ranking import (
    rank_functions,
)


class FunctionRankingTests(unittest.TestCase):

    def setUp(self):

        self.directory = tempfile.TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

        self.root = Path(self.directory.name)

    def write(self, filename, source):

        (self.root / filename).write_text(
            source,
            encoding="utf-8",
        )

    def test_function_name_match(self):

        self.write(
            "calculator.py",
            "def add(a, b):\n"
            "    return a + b\n\n"
            "def multiply(a, b):\n"
            "    return a * b\n",
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["multiply"],
        )

        self.assertEqual(
            result.functions[0].qualified_name,
            "multiply",
        )

    def test_body_match(self):

        self.write(
            "calculator.py",
            "def calculate(price, discount):\n"
            "    return price - discount\n",
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["discount"],
        )

        self.assertEqual(
            result.functions[0].qualified_name,
            "calculate",
        )

    def test_exact_source_span(self):

        self.write(
            "calculator.py",
            "def calculate(x):\n"
            "    return x + 1\n",
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["calculate"],
        )

        self.assertEqual(
            result.functions[0].start_line, 1
        )

        self.assertEqual(
            result.functions[0].end_line, 2
        )

    def test_no_evidence_abstention(self):

        self.write(
            "calculator.py",
            "def calculate(x):\n"
            "    return x\n",
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["unrelated"],
        )

        self.assertEqual(result.functions, ())

    def test_empty_file_ranking(self):

        result = rank_functions(
            self.root, [], ["calculate"]
        )

        self.assertEqual(result.functions, ())

    def test_invalid_syntax_recorded(self):

        self.write("broken.py", "def broken(:\n")

        self.write(
            "calculator.py",
            "def calculate(x):\n"
            "    return x\n",
        )

        result = rank_functions(
            self.root,
            ["broken.py", "calculator.py"],
            ["calculate"],
        )

        self.assertEqual(
            result.skipped_files,
            ("broken.py",),
        )

        self.assertEqual(result.files_analyzed, 1)

    def test_duplicate_file_rejected(self):

        with self.assertRaises(ValueError):

            rank_functions(
                self.root,
                ["a.py", "a.py"],
                ["calculate"],
            )

    def test_method_localization(self):

        self.write(
            "calculator.py",
            "class Calculator:\n"
            "    def calculate(self, x):\n"
            "        return x\n",
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["calculate"],
        )

        self.assertTrue(
            result.functions[0].qualified_name.endswith(
                "calculate"
            )
        )

    def test_result_budget(self):

        self.write(
            "calculator.py",
            "\n".join(
                f"def calculate_{i}(x):\n"
                "    return x\n"
                for i in range(20)
            ),
        )

        result = rank_functions(
            self.root,
            ["calculator.py"],
            ["calculate"],
        )

        self.assertEqual(len(result.functions), 10)

    def test_source_integrity(self):

        source = (
            "def calculate(x):\n"
            "    return x\n"
        )

        self.write("calculator.py", source)

        rank_functions(
            self.root,
            ["calculator.py"],
            ["calculate"],
        )

        self.assertEqual(
            (self.root / "calculator.py").read_text(),
            source,
        )


if __name__ == "__main__":
    unittest.main()
