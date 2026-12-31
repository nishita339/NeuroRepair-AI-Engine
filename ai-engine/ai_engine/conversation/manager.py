
from uuid import UUID

from ai_engine.conversation.schemas import (
    Conversation,
    ConversationMessage,
)

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)


class ConversationManager:
    """Manages conversation operations."""

    def __init__(self, store: InMemoryConversationStore):
        self._store = store

    def create_conversation(
        self,
        temporary: bool = False
    ) -> Conversation:
        """Create a new conversation."""

        return self._store.create(
            temporary=temporary
        )

    def get_conversation(
        self,
        conversation_id: UUID
    ) -> Conversation:
        """Retrieve a conversation."""

        return self._store.get(conversation_id)

    def get_history(
        self,
        conversation_id: UUID
    ) -> tuple[ConversationMessage, ...]:
        """Retrieve all messages in a conversation."""

        conversation = self._store.get(
            conversation_id
        )

        return conversation.messages

    def record_turn(
        self,
        conversation_id: UUID,
        user_content: str,
        assistant_content: str
    ) -> Conversation:
        """Validate and store a completed chat turn."""

        user_message = ConversationMessage(
            role="user",
            content=user_content
        )

        assistant_message = ConversationMessage(
            role="assistant",
            content=assistant_content
        )

        return self._store.append_turn(
            conversation_id=conversation_id,
            user_message=user_message,
            assistant_message=assistant_message
        )

    def delete_conversation(
        self,
        conversation_id: UUID
    ) -> None:
        """Remove a conversation from memory."""

        self._store.delete(conversation_id)
