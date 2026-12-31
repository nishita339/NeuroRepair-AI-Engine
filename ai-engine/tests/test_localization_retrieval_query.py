import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.service import (
    BugLocalizationService,
)

from ai_engine.repository.assistant import RepositoryAssistant
from ai_engine.repository.search import normalize_query


class TestLocalizationRetrievalQuery(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        (self.root / "calculator.py").write_text(
            "def divide(a, b):\n"
            "    return a / b\n"
            "\n\n"
            "def add(a, b):\n"
            "    return a + b\n"
        )

        (self.root / "health.py").write_text(
            'def health():\n'
            '    return {"status": "ok"}\n'
        )

        tests = self.root / "tests"
        tests.mkdir()

        (tests / "test_calculator.py").write_text(
            "import unittest\n"
            "from calculator import divide\n\n"
            "class TestCalculator(unittest.TestCase):\n"
            "    def test_zero(self):\n"
            "        self.assertEqual(divide(10, 0), 0)\n\n"
            "    def test_normal(self):\n"
            "        self.assertEqual(divide(10, 2), 5)\n"
        )

        self.report = BugReport(
            title="Division by zero",
            description=(
                "Fix calculator.py divide function. "
                "Return 0 for a zero denominator "
                "and preserve normal division."
            ),
            traceback=(
                "Traceback (most recent call last):\n"
                '  File "calculator.py", line 2, in divide\n'
                "    return a / b\n"
                "ZeroDivisionError: division by zero"
            ),
        )

    def test_symbolic_localization_preserved(self):

        result = BugLocalizationService(None).analyze(
            str(self.root),
            self.report,
            explain=False,
        )

        candidate = result.localization.functions[0]

        self.assertEqual(
            candidate.relative_path,
            "calculator.py",
        )

        self.assertEqual(
            candidate.qualified_name,
            "divide",
        )

    def test_query_and_instruction_are_separate(self):

        with patch.object(
            RepositoryAssistant,
            "ask",
            autospec=True,
            return_value=None,
        ) as ask:

            BugLocalizationService(None).analyze(
                str(self.root),
                self.report,
                explain=True,
            )

        ask.assert_called_once()

        question = ask.call_args.args[1]

        query = ask.call_args.kwargs[
            "retrieval_query"
        ]

        self.assertIn(
            "Explain the possible cause",
            question,
        )

        self.assertIn("calculator", query)
        self.assertIn("divide", query)
        self.assertNotIn("Explain", query)

        self.assertLess(len(query), len(question))

        normalize_query(query)

    def test_explanation_reaches_provider(self):

        provider = Mock()

        provider.chat.side_effect = RuntimeError(
            "TEST_PROVIDER_REACHED"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "TEST_PROVIDER_REACHED",
        ):

            BugLocalizationService(provider).analyze(
                str(self.root),
                self.report,
                explain=True,
            )

        provider.chat.assert_called_once()
