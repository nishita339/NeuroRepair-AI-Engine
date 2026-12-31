import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from ai_engine.repository.arithmetic_review import (
    review_simple_arithmetic,
)

from ai_engine.repository.context_schemas import (
    ContextChunk,
)

from ai_engine.repository.service import (
    RepositoryAnalysisService,
)


SOURCE = (
    "def remaining_stock(total, sold):\n"
    "    return total - sold\n\n\n"
    "def purchase_price(quantity, unit_price):\n"
    "    return quantity * unit_price\n\n\n"
    "def average_sales(total_sales, days):\n"
    "    return total_sales / days\n"
)

QUESTION = (
    "Explain all functions in inventory.py "
    "and identify their potential bugs."
)


class TestArithmeticReview(unittest.TestCase):

    def chunk(self, source=SOURCE, reason="file_scope"):

        return ContextChunk(
            relative_path="inventory.py",
            start_line=1,
            end_line=len(source.splitlines()),
            reason=reason,
            supporting=False,
            content=source,
        )

    def test_subtraction_has_no_division_claim(self):

        answer = review_simple_arithmetic(
            QUESTION,
            (self.chunk(),),
        )

        row = next(
            line for line in answer.splitlines()
            if "remaining_stock()" in line
        )

        self.assertIn("total - sold", row)
        self.assertNotIn("ZeroDivisionError", row)

    def test_real_division_risk_identified(self):

        answer = review_simple_arithmetic(
            QUESTION,
            (self.chunk(),),
        )

        row = next(
            line for line in answer.splitlines()
            if "average_sales()" in line
        )

        self.assertIn("ZeroDivisionError", row)
        self.assertIn("[E1]", row)

    def test_complex_function_uses_fallback(self):

        code = (
            "def divide(a, b):\n"
            "    if b == 0:\n"
            "        return 0\n"
            "    return a / b\n"
        )

        self.assertIsNone(
            review_simple_arithmetic(
                QUESTION,
                (self.chunk(code),),
            )
        )

    def test_targeted_symbol_uses_fallback(self):

        self.assertIsNone(
            review_simple_arithmetic(
                QUESTION,
                (self.chunk(reason="symbol"),),
            )
        )

    def test_real_service_avoids_unneeded_inference(self):

        with TemporaryDirectory() as directory:

            source = Path(directory) / "inventory.py"
            source.write_text(SOURCE)

            provider = Mock()

            result = RepositoryAnalysisService(
                provider
            ).analyze(
                repository_path=directory,
                question=QUESTION,
            )

            provider.chat.assert_not_called()

            self.assertIsNone(result.model_result)

            self.assertEqual(
                result.cited_evidence_ids,
                ("E1",),
            )

            self.assertEqual(
                result.evidence[0].end_line,
                10,
            )

            self.assertEqual(
                source.read_text(),
                SOURCE,
            )


if __name__ == "__main__":
    unittest.main()
