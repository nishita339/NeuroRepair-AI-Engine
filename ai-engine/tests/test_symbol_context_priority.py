import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.service import (
    BugLocalizationService,
)

from ai_engine.repository.assistant import (
    RepositoryAssistant,
)


class TestSymbolContextPriority(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp.cleanup
        )

        self.root = Path(self.temp.name)

        (self.root / "inventory.py").write_text(
            "def remaining_stock(total, sold):\n"
            "    return total - sold\n"
            "\n\n"
            "def purchase_price(quantity, unit_price):\n"
            "    return quantity * unit_price\n"
            "\n\n"
            "def average_sales(total_sales, days):\n"
            "    return total_sales / days\n"
        )

        self.report = BugReport(
            title="Average sales division by zero",
            description=(
                "The average_sales function fails "
                "when days is zero. Return 0 for "
                "zero days and preserve normal division."
            ),
            traceback=(
                "Traceback (most recent call last):\n"
                '  File "inventory.py", line 10, in average_sales\n'
                "    return total_sales / days\n"
                "ZeroDivisionError: division by zero"
            ),
        )

    def test_symbolic_target_preserved(self):

        result = BugLocalizationService(None).analyze(
            str(self.root),
            self.report,
            explain=False,
        )

        target = result.localization.functions[0]

        self.assertEqual(
            target.qualified_name,
            "average_sales",
        )

        self.assertEqual(
            target.relative_path,
            "inventory.py",
        )

        self.assertEqual(
            target.start_line,
            9,
        )

    def test_ranked_symbol_reaches_context(self):

        captured = []

        def capture(chunks):

            captured.extend(chunks)

            raise RuntimeError(
                "CONTEXT_CAPTURED"
            )

        service = BugLocalizationService(
            Mock()
        )

        with patch.object(
            RepositoryAssistant,
            "_references",
            side_effect=capture,
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "CONTEXT_CAPTURED",
            ):

                service.analyze(
                    str(self.root),
                    self.report,
                    explain=True,
                )

        self.assertTrue(captured)

        first = captured[0]

        self.assertEqual(
            first.relative_path,
            "inventory.py",
        )

        self.assertEqual(
            first.start_line,
            9,
        )

        self.assertEqual(
            first.end_line,
            10,
        )

        self.assertIn(
            "def average_sales",
            first.content,
        )

        self.assertIn(
            "return total_sales / days",
            first.content,
        )

        rendered_bytes = len(
            "\n\n".join(
                chunk.render()
                for chunk in captured
            ).encode("utf-8")
        )

        self.assertLessEqual(
            rendered_bytes,
            2400,
        )


if __name__ == "__main__":
    unittest.main()
