import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_engine.repository.assistant import RepositoryAssistant

from ai_engine.repository.numeric_question import (
    answer_numeric_question,
)

from ai_engine.repository.context_pruner import (
    bounded_lexical_query,
)

from ai_engine.repository.search import (
    normalize_query,
)

from ai_engine.repository.prompts import (
    REPOSITORY_SYSTEM_PROMPT,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


SOURCE = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)


class NumericQuestionTests(unittest.TestCase):

    def setUp(self):

        self.index = Mock()

        self.index.get_document.return_value = (
            SimpleNamespace(content=SOURCE)
        )

        self.chunk = SimpleNamespace(
            relative_path="shared.py",
            start_line=1,
            end_line=2,
            content=SOURCE.rstrip("\n"),
            reason="symbol",
        )

    def answer(self, question):

        return answer_numeric_question(
            question,
            (self.chunk,),
            self.index,
        )

    def test_original_discount_value(self):

        answer, citation = self.answer(
            "What does discount(200,20) return in shared.py? "
            "Numeric claim with citation."
        )

        self.assertIn("`180`", answer)
        self.assertEqual(citation, "E1")

    def test_second_discount_value(self):

        answer, _ = self.answer(
            "Calculate discount(500,10) in shared.py."
        )

        self.assertIn("`490`", answer)

    def test_wrong_file_never_resolves(self):

        self.assertIsNone(self.answer(
            "Calculate discount(200,20) in other.py."
        ))

        self.index.get_document.assert_not_called()

    def test_unknown_function_is_not_guessed(self):

        self.assertIsNone(self.answer(
            "Calculate calculate(200,20) in shared.py."
        ))

    def test_repair_request_not_intercepted(self):

        self.assertIsNone(self.answer(
            "Fix discount(200,20) in shared.py."
        ))

    def test_wrong_argument_count(self):

        self.assertIsNone(self.answer(
            "Calculate discount(200) in shared.py."
        ))

    def test_arbitrary_argument_expression_rejected(self):

        self.assertIsNone(self.answer(
            "Calculate discount(200,10+10) in shared.py."
        ))

    def test_source_mismatch_rejected(self):

        self.chunk.content = (
            "def discount(price, percent):\n"
            "    return price + percent"
        )

        self.assertIsNone(self.answer(
            "Calculate discount(200,20) in shared.py."
        ))

    def test_incomplete_evidence_rejected(self):

        self.chunk.end_line = 1
        self.chunk.content = "def discount(price, percent):"

        self.assertIsNone(self.answer(
            "Calculate discount(200,20) in shared.py."
        ))

    def test_numeric_question_avoids_model_inference(self):

        provider = Mock()

        assistant = RepositoryAssistant(
            index=self.index,
            provider=provider,
        )

        selection = SimpleNamespace(
            chunks=(self.chunk,),
            rendered_bytes=100,
        )

        with (
            patch(
                "ai_engine.repository.assistant.AdaptiveContextPruner"
            ) as pruner,

            patch.object(
                assistant._builder,
                "build",
                return_value=[],
            ),
        ):

            pruner.return_value.select.return_value = (
                selection
            )

            result = assistant.ask(
                "Calculate discount(500,10) in shared.py."
            )

        self.assertIn("`490`", result.answer)
        self.assertIsNone(result.model_result)
        self.assertEqual(result.cited_evidence_ids, ("E1",))

        provider.chat.assert_not_called()

    def test_short_search_query_unchanged(self):

        query = "Calculate discount in shared.py."

        self.assertEqual(
            bounded_lexical_query(query),
            query,
        )

    def test_long_search_query_compacted(self):

        query = " ".join(
            f"unique{i}" for i in range(40)
        )

        with self.assertRaises(RepositoryLimitError):
            normalize_query(query)

        result = bounded_lexical_query(query)

        self.assertTrue(normalize_query(result))

    def test_explicit_target_preserved_in_long_query(self):

        query = (
            " ".join(f"unique{i}" for i in range(40))
            + " discount(200,20) shared.py"
        )

        result = bounded_lexical_query(query)

        self.assertIn("discount", result.split())
        self.assertIn("shared", result.split())

        self.assertTrue(normalize_query(result))

    def test_hard_character_limit_preserved(self):

        with self.assertRaises(RepositoryLimitError):
            bounded_lexical_query("x" * 1001)

    def test_prompt_does_not_suggest_fake_function(self):

        self.assertNotIn(
            "calculate(2,3)",
            REPOSITORY_SYSTEM_PROMPT,
        )


if __name__ == "__main__":
    unittest.main()
