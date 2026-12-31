
import unittest

from ai_engine.conversation.schemas import (
    ConversationMessage,
)

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
)


class TestMemoryLifecycle(unittest.TestCase):

    def setUp(self):

        self.now = 0.0

        self.store = InMemoryConversationStore(
            normal_ttl=60,
            temporary_ttl=15,
            clock=lambda: self.now,
        )

    def advance_time(self, seconds):

        self.now += seconds

    def append_turn(self, conversation_id):

        return self.store.append_turn(
            conversation_id=conversation_id,
            user_message=ConversationMessage(
                role="user",
                content="Hello"
            ),
            assistant_message=ConversationMessage(
                role="assistant",
                content="Hello Nishita!"
            ),
        )

    def test_normal_conversation_expiry(self):

        chat = self.store.create()

        self.advance_time(60)

        with self.assertRaises(ConversationNotFoundError):
            self.store.get(chat.conversation_id)

    def test_temporary_conversation_expiry(self):

        chat = self.store.create(temporary=True)

        self.advance_time(15)

        with self.assertRaises(ConversationNotFoundError):
            self.store.get(chat.conversation_id)

    def test_normal_conversation_renewal(self):

        chat = self.store.create()

        self.advance_time(30)

        self.append_turn(chat.conversation_id)

        self.advance_time(31)

        retrieved = self.store.get(
            chat.conversation_id
        )

        self.assertEqual(
            len(retrieved.messages),
            2
        )

        self.advance_time(29)

        with self.assertRaises(ConversationNotFoundError):
            self.store.get(chat.conversation_id)

    def test_temporary_deadline_not_extended(self):

        chat = self.store.create(
            temporary=True
        )

        self.advance_time(10)

        self.append_turn(chat.conversation_id)

        self.advance_time(5)

        with self.assertRaises(ConversationNotFoundError):
            self.store.get(chat.conversation_id)

    def test_cleanup_expired_conversations(self):

        self.store.create(temporary=True)
        self.store.create()

        self.advance_time(15)

        removed = self.store.cleanup_expired()

        self.assertEqual(removed, 1)
        self.assertEqual(self.store.count(), 1)

    def test_expired_conversation_capacity_reused(self):

        store = InMemoryConversationStore(
            max_conversations=1,
            normal_ttl=60,
            temporary_ttl=15,
            clock=lambda: self.now,
        )

        first = store.create(temporary=True)

        self.advance_time(15)

        second = store.create()

        self.assertNotEqual(
            first.conversation_id,
            second.conversation_id
        )

        self.assertEqual(store.count(), 1)

    def test_read_does_not_extend_deadline(self):

        chat = self.store.create()

        self.advance_time(30)

        self.store.get(chat.conversation_id)

        self.advance_time(30)

        with self.assertRaises(ConversationNotFoundError):
            self.store.get(chat.conversation_id)

    def test_expired_conversation_cannot_be_restored(self):

        chat = self.store.create(
            temporary=True
        )

        self.advance_time(15)

        with self.assertRaises(ConversationNotFoundError):
            self.append_turn(chat.conversation_id)

        self.assertEqual(self.store.count(), 0)


if __name__ == "__main__":
    unittest.main()
