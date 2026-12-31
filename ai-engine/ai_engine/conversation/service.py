
from threading import Lock
from _thread import LockType
from uuid import UUID

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError
from ai_engine.conversation.concurrency import acquire_turn
from ai_engine.providers.base import BaseModelProvider

from ai_engine.conversation.manager import (
    ConversationManager,
)

from ai_engine.conversation.prompt_builder import (
    PromptBuilder,
)

from ai_engine.conversation.exceptions import (
    ConversationCapacityError,
)


class ConversationService:
    """Coordinates memory-aware AI conversations."""

    def __init__(
        self,
        manager: ConversationManager,
        prompt_builder: PromptBuilder,
        provider: BaseModelProvider,
        turn_lock: LockType | None = None,
    ):
        self._manager = manager
        self._prompt_builder = prompt_builder
        self._provider = provider
        self._lock = (
            turn_lock if turn_lock is not None else Lock()
        )

    def chat(
        self,
        conversation_id: UUID,
        user_message: str,
    ) -> ChatResult:
        """Generate an AI response and save a successful turn."""

        with acquire_turn(self._lock):

            history = self._manager.get_history(
                conversation_id
            )

            if len(history) + 2 > 40:
                raise ConversationCapacityError(
                    "Conversation message limit reached."
                )

            messages = self._prompt_builder.build(
                current_message=user_message,
                history=history,
            )

            result = self._provider.chat(messages)

            if not result.done:
                raise ProviderError(
                    "INCOMPLETE_RESPONSE",
                    "AI response is incomplete."
                )

            if not result.answer.strip():
                raise ProviderError(
                    "EMPTY_RESPONSE",
                    "AI returned an empty response."
                )

            self._manager.record_turn(
                conversation_id=conversation_id,
                user_content=user_message,
                assistant_content=result.answer,
            )

            return result
