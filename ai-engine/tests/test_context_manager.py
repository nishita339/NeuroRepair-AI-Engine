
import unittest

from ai_engine.conversation.schemas import ConversationMessage

from ai_engine.conversation.context_manager import (
    ContextManager,
)

from ai_engine.conversation.exceptions import ContextBudgetError


class TestContextManager(unittest.TestCase):

    def setUp(self):
        self.manager = ContextManager()

    def test_default_token_budget(self):
        self.assertEqual(
            self.manager.input_budget,
            2944
        )

    def test_empty_history(self):
        selected = self.manager.select_history(
            system_prompt="You are NeuroRepair.",
            current_message="Hello",
            history=()
        )

        self.assertEqual(selected, ())

    def test_history_within_budget(self):
        history = (
            ConversationMessage(
                role="user",
                content="Hello"
            ),
            ConversationMessage(
                role="assistant",
                content="Hello Nishita!"
            ),
        )

        selected = self.manager.select_history(
            system_prompt="You are NeuroRepair.",
            current_message="What can you do?",
            history=history
        )

        self.assertEqual(selected, history)

    def test_prunes_oldest_complete_turn(self):
        manager = ContextManager(
            context_length=256,
            reserved_output_tokens=64,
            safety_margin=16
        )

        history = (
            ConversationMessage(
                role="user",
                content="A" * 30
            ),
            ConversationMessage(
                role="assistant",
                content="B" * 30
            ),
            ConversationMessage(
                role="user",
                content="C" * 30
            ),
            ConversationMessage(
                role="assistant",
                content="D" * 30
            ),
        )

        selected = manager.select_history(
            system_prompt="AI!",
            current_message="Hello",
            history=history
        )

        self.assertEqual(selected, history[-2:])

    def test_current_message_exceeds_budget(self):
        with self.assertRaises(ContextBudgetError):
            self.manager.select_history(
                system_prompt="You are NeuroRepair.",
                current_message="A" * 5000,
                history=()
            )

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ContextManager(
                context_length=100,
                reserved_output_tokens=200
            )

    def test_multilingual_estimation(self):
        content = "नमस्ते"

        estimated = self.manager.estimate_message_tokens(
            content
        )

        self.assertEqual(
            estimated,
            len(content.encode("utf-8")) + 16
        )

    def test_incomplete_history_rejected(self):
        history = (
            ConversationMessage(
                role="user",
                content="Hello"
            ),
        )

        with self.assertRaises(ValueError):
            self.manager.select_history(
                system_prompt="You are NeuroRepair.",
                current_message="Next question",
                history=history
            )


if __name__ == "__main__":
    unittest.main()
