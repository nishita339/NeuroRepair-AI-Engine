
import unittest

from ai_engine.conversation.schemas import (
    ConversationMessage,
)

from ai_engine.conversation.context_manager import (
    ContextManager,
)

from ai_engine.conversation.prompt_builder import (
    PromptBuilder,
)

from ai_engine.conversation.exceptions import (
    ContextBudgetError,
)


class TestPromptBuilder(unittest.TestCase):

    def setUp(self):
        self.context_manager = ContextManager()

        self.builder = PromptBuilder(
            self.context_manager,
            "You are NeuroRepair."
        )

    def test_without_history(self):
        messages = self.builder.build(
            current_message="Hello"
        )

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].role, "system")
        self.assertEqual(messages[1].role, "user")

        self.assertEqual(
            messages[0].content,
            "You are NeuroRepair."
        )

    def test_with_history(self):
        history = (
            ConversationMessage(
                role="user",
                content="My name is Nishita."
            ),
            ConversationMessage(
                role="assistant",
                content="Hello Nishita!"
            ),
        )

        messages = self.builder.build(
            current_message="What is my name?",
            history=history
        )

        self.assertEqual(
            [message.role for message in messages],
            ["system", "user", "assistant", "user"]
        )

        self.assertEqual(
            messages[1].content,
            "My name is Nishita."
        )

        self.assertEqual(
            messages[2].content,
            "Hello Nishita!"
        )

        self.assertEqual(
            messages[-1].content,
            "What is my name?"
        )

    def test_preserve_code_formatting(self):
        code = "def greet():\n    return 'Hello'\n"

        messages = self.builder.build(
            current_message=code
        )

        self.assertEqual(messages[-1].content, code)

    def test_empty_message_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.build(
                current_message="   "
            )

    def test_pruned_history(self):
        context_manager = ContextManager(
            context_length=256,
            reserved_output_tokens=64,
            safety_margin=16
        )

        builder = PromptBuilder(
            context_manager,
            "AI!"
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

        messages = builder.build(
            current_message="Hello",
            history=history
        )

        self.assertEqual(len(messages), 4)

        self.assertEqual(
            messages[1].content,
            "C" * 30
        )

        self.assertEqual(
            messages[2].content,
            "D" * 30
        )

    def test_context_budget_exceeded(self):
        with self.assertRaises(ContextBudgetError):
            self.builder.build(
                current_message="A" * 5000
            )


if __name__ == "__main__":
    unittest.main()
