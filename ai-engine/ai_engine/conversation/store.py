
from datetime import datetime, UTC
from threading import Lock
from time import monotonic
from typing import Callable
from uuid import UUID

from ai_engine.conversation.schemas import (
    Conversation,
    ConversationMessage,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
)


class InMemoryConversationStore:
    """Stores conversations in RAM with expiration policies."""

    def __init__(
        self,
        max_conversations: int = 100,
        normal_ttl: float = 3600,
        temporary_ttl: float = 900,
        clock: Callable[[], float] = monotonic,
    ):
        if max_conversations < 1:
            raise ValueError(
                "Maximum conversations must be positive."
            )

        if not (0 < normal_ttl < float("inf")):
            raise ValueError("Normal TTL must be positive.")

        if not (0 < temporary_ttl < float("inf")):
            raise ValueError("Temporary TTL must be positive.")

        self._conversations: dict[UUID, Conversation] = {}

        self._expires_at: dict[UUID, float] = {}

        self._max_conversations = max_conversations

        self._normal_ttl = normal_ttl
        self._temporary_ttl = temporary_ttl

        self._clock = clock
        self._lock = Lock()

    def _cleanup_expired_locked(self, now: float) -> int:
        """Remove expired conversations while holding the lock."""

        expired_ids = [
            conversation_id
            for conversation_id, deadline
            in self._expires_at.items()
            if now >= deadline
        ]

        for conversation_id in expired_ids:

            self._conversations.pop(
                conversation_id, None
            )

            self._expires_at.pop(
                conversation_id, None
            )

        return len(expired_ids)

    def cleanup_expired(self) -> int:
        """Remove expired conversations."""

        with self._lock:
            return self._cleanup_expired_locked(
                self._clock()
            )

    def create(self, temporary: bool = False) -> Conversation:
        """Create and store a new conversation."""

        with self._lock:

            now = self._clock()

            self._cleanup_expired_locked(now)

            if len(self._conversations) >= self._max_conversations:
                raise ConversationCapacityError(
                    "Conversation storage limit reached."
                )

            conversation = Conversation(
                temporary=temporary
            )

            conversation_id = conversation.conversation_id

            ttl = (
                self._temporary_ttl
                if temporary
                else self._normal_ttl
            )

            self._conversations[
                conversation_id
            ] = conversation

            self._expires_at[
                conversation_id
            ] = now + ttl

            return conversation

    def get(self, conversation_id: UUID) -> Conversation:
        """Retrieve a valid conversation."""

        with self._lock:

            self._cleanup_expired_locked(
                self._clock()
            )

            conversation = self._conversations.get(
                conversation_id
            )

            if conversation is None:
                raise ConversationNotFoundError(
                    "Conversation not found."
                )

            return conversation

    def delete(self, conversation_id: UUID) -> None:
        """Delete a conversation and its expiry metadata."""

        with self._lock:

            self._cleanup_expired_locked(
                self._clock()
            )

            if conversation_id not in self._conversations:
                raise ConversationNotFoundError(
                    "Conversation not found."
                )

            del self._conversations[conversation_id]

            self._expires_at.pop(
                conversation_id, None
            )

    def append_turn(
        self,
        conversation_id: UUID,
        user_message: ConversationMessage,
        assistant_message: ConversationMessage,
    ) -> Conversation:
        """Store a completed conversation turn."""

        if (
            user_message.role != "user"
            or assistant_message.role != "assistant"
        ):
            raise ValueError("Invalid conversation turn.")

        if (
            len(user_message.content) > 16000
            or len(assistant_message.content) > 16000
        ):
            raise ConversationCapacityError(
                "Message size limit exceeded."
            )

        with self._lock:

            now = self._clock()

            self._cleanup_expired_locked(now)

            conversation = self._conversations.get(
                conversation_id
            )

            if conversation is None:
                raise ConversationNotFoundError(
                    "Conversation not found."
                )

            if len(conversation.messages) + 2 > 40:
                raise ConversationCapacityError(
                    "Conversation message limit reached."
                )

            updated = conversation.model_copy(
                update={
                    "messages": conversation.messages + (
                        user_message,
                        assistant_message,
                    ),
                    "updated_at": datetime.now(UTC),
                }
            )

            self._conversations[
                conversation_id
            ] = updated

            if not conversation.temporary:

                self._expires_at[
                    conversation_id
                ] = now + self._normal_ttl

            return updated

    def count(self) -> int:
        """Return the number of valid stored conversations."""

        with self._lock:

            self._cleanup_expired_locked(
                self._clock()
            )

            return len(self._conversations)
