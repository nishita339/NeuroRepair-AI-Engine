
import unittest
from uuid import uuid4

from pydantic import ValidationError

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)

from ai_engine.conversation.manager import (
    ConversationManager,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
)


class TestConversationManager(unittest.TestCase):

    def setUp(self):
        self.store = InMemoryConversationStore()
        self.manager = ConversationManager(self.store)
        self.chat = self.manager.create_conversation()
        self.chat_id = self.chat.conversation_id

    def test_create_conversation(self):
        conversation = self.manager.get_conversation(
            self.chat_id
        )

        self.assertEqual(
            conversation.conversation_id,
            self.chat_id
        )
        self.assertEqual(len(conversation.messages), 0)

    def test_save_conversation_turn(self):
        updated = self.manager.record_turn(
            self.chat_id,
            "Hello",
            "Hello Nishita!"
        )

        self.assertEqual(len(updated.messages), 2)
        self.assertEqual(updated.messages[0].role, "user")
        self.assertEqual(
            updated.messages[1].role,
            "assistant"
        )

    def test_multiple_turns(self):
        self.manager.record_turn(
            self.chat_id,
            "My name is Nishita.",
            "Hello Nishita!"
        )

        self.manager.record_turn(
            self.chat_id,
            "What is my name?",
            "Your name is Nishita."
        )

        history = self.manager.get_history(
            self.chat_id
        )

        self.assertEqual(len(history), 4)

        self.assertEqual(
            history[-1].content,
            "Your name is Nishita."
        )

    def test_conversation_isolation(self):
        second = self.manager.create_conversation()

        self.manager.record_turn(
            self.chat_id,
            "First conversation",
            "First answer"
        )

        history = self.manager.get_history(
            second.conversation_id
        )

        self.assertEqual(len(history), 0)

    def test_invalid_turn_not_saved(self):
        with self.assertRaises(ValidationError):
            self.manager.record_turn(
                self.chat_id,
                "Valid question",
                "   "
            )

        self.assertEqual(
            len(self.manager.get_history(self.chat_id)),
            0
        )

    def test_missing_conversation(self):
        with self.assertRaises(ConversationNotFoundError):
            self.manager.get_history(uuid4())

    def test_delete_conversation(self):
        self.manager.delete_conversation(self.chat_id)

        with self.assertRaises(ConversationNotFoundError):
            self.manager.get_history(self.chat_id)

    def test_message_limit(self):
        for _ in range(20):
            self.manager.record_turn(
                self.chat_id,
                "Question",
                "Answer"
            )

        with self.assertRaises(ConversationCapacityError):
            self.manager.record_turn(
                self.chat_id,
                "Extra question",
                "Extra answer"
            )

        self.assertEqual(
            len(self.manager.get_history(self.chat_id)),
            40
        )


if __name__ == "__main__":
    unittest.main()
