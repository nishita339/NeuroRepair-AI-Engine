
import unittest
from uuid import uuid4

from ai_engine.conversation.store import (
    InMemoryConversationStore
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
)


class TestConversationStore(unittest.TestCase):

    def setUp(self):
        self.store = InMemoryConversationStore()

    def test_create_conversation(self):
        conversation = self.store.create()

        self.assertIsNotNone(
            conversation.conversation_id
        )
        self.assertEqual(self.store.count(), 1)

    def test_retrieve_conversation(self):
        conversation = self.store.create()

        retrieved = self.store.get(
            conversation.conversation_id
        )

        self.assertEqual(retrieved, conversation)

    def test_separate_conversations(self):
        first = self.store.create()
        second = self.store.create()

        self.assertNotEqual(
            first.conversation_id,
            second.conversation_id
        )

        self.store.delete(first.conversation_id)

        self.assertEqual(
            self.store.get(second.conversation_id),
            second
        )

    def test_missing_conversation(self):
        with self.assertRaises(ConversationNotFoundError):
            self.store.get(uuid4())

    def test_temporary_conversation(self):
        conversation = self.store.create(
            temporary=True
        )

        retrieved = self.store.get(
            conversation.conversation_id
        )

        self.assertTrue(retrieved.temporary)

    def test_storage_capacity(self):
        limited_store = InMemoryConversationStore(
            max_conversations=1
        )

        limited_store.create()

        with self.assertRaises(ConversationCapacityError):
            limited_store.create()


if __name__ == "__main__":
    unittest.main()
