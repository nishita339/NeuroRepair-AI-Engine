
import unittest
from unittest.mock import Mock
from uuid import uuid4

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError

from ai_engine.providers.base import BaseModelProvider

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)

from ai_engine.conversation.manager import (
    ConversationManager,
)

from ai_engine.conversation.context_manager import (
    ContextManager,
)

from ai_engine.conversation.prompt_builder import (
    PromptBuilder,
)

from ai_engine.conversation.service import (
    ConversationService,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ContextBudgetError,
)


class TestConversationService(unittest.TestCase):

    def setUp(self):
        self.store = InMemoryConversationStore()

        self.manager = ConversationManager(
            self.store
        )

        self.chat = self.manager.create_conversation()

        self.builder = PromptBuilder(
            ContextManager(),
            "You are NeuroRepair."
        )

        self.provider = Mock(
            spec=BaseModelProvider
        )

        self.provider.chat.return_value = (
            self.make_result("Hello Nishita!")
        )

        self.service = ConversationService(
            manager=self.manager,
            prompt_builder=self.builder,
            provider=self.provider
        )

    @staticmethod
    def make_result(answer: str) -> ChatResult:
        return ChatResult(
            answer=answer,
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=20,
            output_tokens=10,
            total_time=2.0,
            load_time=0.1,
            generation_time=1.0,
            done=True,
            done_reason="stop",
        )

    def test_successful_response(self):
        result = self.service.chat(
            self.chat.conversation_id,
            "Hello"
        )

        self.assertEqual(
            result.answer,
            "Hello Nishita!"
        )

        self.provider.chat.assert_called_once()

    def test_successful_turn_saved(self):
        self.service.chat(
            self.chat.conversation_id,
            "Hello"
        )

        history = self.manager.get_history(
            self.chat.conversation_id
        )

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].content, "Hello")

        self.assertEqual(
            history[1].content,
            "Hello Nishita!"
        )

    def test_multiturn_context_sent_to_provider(self):
        self.service.chat(
            self.chat.conversation_id,
            "My name is Nishita."
        )

        self.provider.chat.return_value = (
            self.make_result("Your name is Nishita.")
        )

        result = self.service.chat(
            self.chat.conversation_id,
            "What is my name?"
        )

        messages = (
            self.provider.chat.call_args.args[0]
        )

        self.assertEqual(len(messages), 4)

        self.assertEqual(
            messages[1].content,
            "My name is Nishita."
        )

        self.assertEqual(
            messages[-1].content,
            "What is my name?"
        )

        self.assertEqual(
            result.answer,
            "Your name is Nishita."
        )

    def test_provider_failure_not_saved(self):
        self.provider.chat.side_effect = ProviderError(
            "REQUEST_TIMEOUT",
            "AI model took too long to respond."
        )

        with self.assertRaises(ProviderError):
            self.service.chat(
                self.chat.conversation_id,
                "Hello"
            )

        history = self.manager.get_history(
            self.chat.conversation_id
        )

        self.assertEqual(len(history), 0)

    def test_missing_conversation(self):
        with self.assertRaises(ConversationNotFoundError):
            self.service.chat(
                uuid4(),
                "Hello"
            )

        self.provider.chat.assert_not_called()

    def test_context_budget_exceeded(self):
        with self.assertRaises(ContextBudgetError):
            self.service.chat(
                self.chat.conversation_id,
                "A" * 5000
            )

        self.provider.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
