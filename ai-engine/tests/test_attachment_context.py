import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ai_engine.repository.service import RepositoryAnalysisService
from ai_engine.repository.assistant import RepositoryAssistant
from ai_engine.repository.context_schemas import ContextChunk


SOURCE = (
    "# " + "a" * 800 + "\n\n"
    "def remaining_stock(total, sold):\n"
    "    return total - sold\n\n"
    "def average_sales(total_sales, days):\n"
    "    return total_sales / days\n"
)

QUESTION = (
    "Explain every function in attachment_probe.py "
    "and identify potential defects in each function."
)


class AttachmentContextTests(unittest.TestCase):

    def analyze(self, provider):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "attachment_probe.py"

            path.write_text(SOURCE)

            result = RepositoryAnalysisService(
                provider
            ).analyze(
                repository_path=directory,
                question=QUESTION,
            )

            self.assertEqual(path.read_text(), SOURCE)

            return result

    def test_long_comment_preserves_all_functions(self):

        provider = Mock()

        result = self.analyze(provider)

        self.assertIn("remaining_stock()", result.answer)
        self.assertIn("average_sales()", result.answer)
        self.assertIn("ZeroDivisionError", result.answer)

        self.assertEqual(
            result.evidence[0].reason,
            "file_scope",
        )

        self.assertEqual(result.evidence[0].start_line, 1)
        self.assertEqual(result.evidence[0].end_line, 7)

        self.assertLessEqual(
            result.context_bytes,
            result.selected_context_budget,
        )

        self.assertLessEqual(result.context_bytes, 1600)

        self.assertIsNone(result.model_result)

        provider.chat.assert_not_called()

    def test_static_review_does_not_require_full_model_prompt(self):

        provider = Mock()

        with patch(
            "ai_engine.repository.assistant.PromptBuilder.build",
            side_effect=[
                object(),
                AssertionError(
                    "Static review must not build an LLM evidence prompt."
                ),
            ],
        ) as builder:

            result = self.analyze(provider)

            self.assertIn("average_sales()", result.answer)

            self.assertEqual(builder.call_count, 1)

        provider.chat.assert_not_called()

    def test_review_instructions_are_not_duplicated(self):

        chunk = ContextChunk(
            relative_path="attachment_probe.py",
            start_line=1,
            end_line=7,
            reason="file_scope",
            supporting=False,
            content=SOURCE,
        )

        payload = RepositoryAssistant._payload(
            QUESTION,
            (chunk,),
        )

        self.assertEqual(
            payload.count("Complete-file review instructions:"),
            1,
        )


if __name__ == "__main__":
    unittest.main()
