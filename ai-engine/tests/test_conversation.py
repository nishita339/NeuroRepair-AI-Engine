
import unittest

from pydantic import ValidationError

from ai_engine.conversation.schemas import (
    Conversation,
    ConversationMessage,
)


class TestConversationSchemas(unittest.TestCase):

    def test_valid_message(self):
        message = ConversationMessage(
            role="user",
            content="Hello NeuroRepair"
        )

        self.assertEqual(message.role, "user")
        self.assertEqual(
            message.content,
            "Hello NeuroRepair"
        )

    def test_empty_message(self):
        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="user",
                content="   "
            )

    def test_invalid_role(self):
        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="admin",
                content="Hello"
            )

    def test_unique_conversation_ids(self):
        first = Conversation()
        second = Conversation()

        self.assertNotEqual(
            first.conversation_id,
            second.conversation_id
        )

    def test_temporary_conversation(self):
        conversation = Conversation(
            temporary=True
        )

        self.assertTrue(conversation.temporary)

    def test_preserve_code_formatting(self):
        code = "def greet():\n    return 'Hello'\n"

        message = ConversationMessage(
            role="user",
            content=code
        )

        self.assertEqual(message.content, code)


if __name__ == "__main__":
    unittest.main()
