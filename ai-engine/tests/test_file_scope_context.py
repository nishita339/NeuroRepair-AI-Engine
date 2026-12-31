import unittest

from types import SimpleNamespace
from unittest.mock import Mock

from ai_engine.repository.context_pruner import (
    AdaptiveContextPruner,
)

from ai_engine.repository.indexer import (
    RepositoryIndex,
)


SOURCE = (
    "def remaining_stock(total, sold):\n"
    "    return total - sold\n\n\n"
    "def purchase_price(quantity, unit_price):\n"
    "    return quantity * unit_price\n\n\n"
    "def average_sales(total_sales, days):\n"
    "    return total_sales / days\n"
)


class TestFileScopeContext(unittest.TestCase):

    def setUp(self):

        self.index = Mock(spec=RepositoryIndex)

        self.document = SimpleNamespace(
            content=SOURCE
        )

        self.index.get_document.side_effect = (
            lambda path: self.document
            if path == "inventory.py"
            else None
        )

        self.index.search_files.return_value = [
            SimpleNamespace(
                relative_path="inventory.py"
            )
        ]

        self.index.search_symbols.return_value = [
            SimpleNamespace(
                relative_path="inventory.py",
                start_line=1,
                end_line=2,
            )
        ]

        self.index.dependencies_of.return_value = ()
        self.index.dependents_of.return_value = ()

        self.pruner = AdaptiveContextPruner()

        self.question = (
            "Explain all functions in inventory.py"
        )

    def test_complete_small_file(self):

        result = self.pruner.select(
            self.index,
            self.question,
        )

        chunk = result.chunks[0]

        self.assertEqual(chunk.reason, "file_scope")
        self.assertEqual(chunk.start_line, 1)
        self.assertEqual(chunk.end_line, 10)

        self.assertIn("remaining_stock", chunk.content)
        self.assertIn("purchase_price", chunk.content)
        self.assertIn("average_sales", chunk.content)

    def test_byte_budget_preserved(self):

        result = self.pruner.select(
            self.index,
            self.question,
        )

        self.assertLessEqual(
            result.rendered_bytes,
            result.budget_bytes,
        )

        self.assertLessEqual(
            result.rendered_bytes,
            1600,
        )

    def test_specific_function_query_unchanged(self):

        result = self.pruner.select(
            self.index,
            "Explain remaining_stock",
        )

        self.assertEqual(
            result.chunks[0].reason,
            "symbol",
        )

        self.assertEqual(
            result.chunks[0].end_line,
            2,
        )

    def test_preferred_symbol_preserved(self):

        preferred = SimpleNamespace(
            relative_path="inventory.py",
            start_line=9,
            end_line=10,
        )

        result = self.pruner.select(
            self.index,
            self.question,
            preferred_symbol=preferred,
        )

        self.assertEqual(
            result.chunks[0].start_line,
            9,
        )

        self.assertEqual(
            result.chunks[0].end_line,
            10,
        )

    def test_large_file_uses_bounded_fallback(self):

        self.document.content += "\n# padding" * 500

        result = self.pruner.select(
            self.index,
            self.question,
        )

        self.assertTrue(result.chunks)

        self.assertNotEqual(
            result.chunks[0].reason,
            "file_scope",
        )

        self.assertLessEqual(
            result.rendered_bytes,
            result.budget_bytes,
        )

    def test_multiple_files_do_not_use_full_scope(self):

        result = self.pruner.select(
            self.index,
            "Explain all functions in inventory.py and health.py",
        )

        self.assertNotEqual(
            result.chunks[0].reason,
            "file_scope",
        )

    def test_absolute_path_does_not_use_full_scope(self):

        result = self.pruner.select(
            self.index,
            "Explain all functions in /tmp/inventory.py",
        )

        self.assertNotEqual(
            result.chunks[0].reason,
            "file_scope",
        )


if __name__ == "__main__":
    unittest.main()
