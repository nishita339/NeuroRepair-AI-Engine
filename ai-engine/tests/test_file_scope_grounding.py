import json
import unittest

from ai_engine.repository.assistant import (
    RepositoryAssistant,
)

from ai_engine.repository.context_schemas import (
    ContextChunk,
)


class TestFileScopeGrounding(unittest.TestCase):

    def make_chunk(self, reason):

        return ContextChunk(
            relative_path="inventory.py",
            start_line=1,
            end_line=2,
            reason=reason,
            supporting=False,
            content=(
                "def average_sales(total_sales, days):\n"
                "    return total_sales / days"
            ),
        )

    def test_full_file_review_instructions(self):

        payload = json.loads(
            RepositoryAssistant._payload(
                "Explain all functions in inventory.py",
                (self.make_chunk("file_scope"),),
            )
        )

        self.assertIn(
            "Review every function",
            payload["question"],
        )

        self.assertIn(
            "zero denominators",
            payload["question"],
        )

        self.assertIn(
            "[E1]",
            payload["question"],
        )

    def test_targeted_query_unchanged(self):

        question = "Explain average_sales"

        payload = json.loads(
            RepositoryAssistant._payload(
                question,
                (self.make_chunk("symbol"),),
            )
        )

        self.assertEqual(
            payload["question"],
            question,
        )

    def test_source_evidence_preserved(self):

        chunk = self.make_chunk("file_scope")

        payload = json.loads(
            RepositoryAssistant._payload(
                "Explain all functions",
                (chunk,),
            )
        )

        evidence = payload["evidence"][0]

        self.assertEqual(evidence["id"], "E1")
        self.assertEqual(evidence["source"], chunk.content)
        self.assertEqual(evidence["start_line"], 1)
        self.assertEqual(evidence["end_line"], 2)

    def test_empty_context_unchanged(self):

        payload = json.loads(
            RepositoryAssistant._payload(
                "Explain all functions",
                (),
            )
        )

        self.assertEqual(
            payload["question"],
            "Explain all functions",
        )

        self.assertEqual(payload["evidence"], [])


if __name__ == "__main__":
    unittest.main()
