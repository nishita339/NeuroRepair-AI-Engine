from collections.abc import Generator
from contextlib import closing
from threading import Lock
from _thread import LockType
from uuid import UUID

from ai_engine.exceptions import ProviderError
from ai_engine.conversation.concurrency import acquire_turn

from ai_engine.conversation.schemas import (
    ConversationMessage,
)

from ai_engine.conversation.manager import (
    ConversationManager,
)

from ai_engine.conversation.prompt_builder import (
    PromptBuilder,
)

from ai_engine.conversation.exceptions import (
    ConversationCapacityError,
)

from ai_engine.streaming.provider import (
    OllamaStreamingProvider,
)

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
    StreamEvent,
)


class StreamingConversationService:
    """Handles streaming AI conversations and memory."""

    def __init__(
        self,
        manager: ConversationManager,
        prompt_builder: PromptBuilder,
        provider: OllamaStreamingProvider,
        turn_lock: LockType | None = None,
    ):

        self.manager = manager
        self.prompt_builder = prompt_builder
        self.provider = provider

        self._lock = (
            turn_lock
            if turn_lock is not None
            else Lock()
        )

    def stream_chat(
        self,
        conversation_id: UUID,
        user_message: str,
    ) -> Generator[StreamEvent, None, None]:

        completed: StreamCompleted | None = None

        chunks: list[str] = []

        with acquire_turn(self._lock):

            history = self.manager.get_history(
                conversation_id
            )

            if len(history) + 2 > 40:

                raise ConversationCapacityError(
                    "Conversation message limit reached."
                )

            validated_message = ConversationMessage(
                role="user",
                content=user_message,
            )

            messages = self.prompt_builder.build(
                current_message=validated_message.content,
                history=history,
            )

            with closing(
                self.provider.stream_chat(messages)
            ) as stream:

                for event in stream:

                    if isinstance(event, StreamDelta):

                        chunks.append(
                            event.content
                        )

                        yield event

                    elif isinstance(
                        event,
                        StreamCompleted,
                    ):

                        completed = event
                        break

                    else:

                        raise ProviderError(
                            "INVALID_RESPONSE",
                            "Unknown streaming event.",
                        )

            if completed is None:

                raise ProviderError(
                    "INCOMPLETE_RESPONSE",
                    "Streaming ended before completion.",
                )

            assembled_answer = "".join(chunks)

            if (
                assembled_answer
                != completed.result.answer
            ):

                raise ProviderError(
                    "INVALID_RESPONSE",
                    "Streaming answer consistency check failed.",
                )

            if len(chunks) != completed.chunk_count:

                raise ProviderError(
                    "INVALID_RESPONSE",
                    "Streaming chunk count mismatch.",
                )

            self.manager.record_turn(
                conversation_id=conversation_id,
                user_content=validated_message.content,
                assistant_content=completed.result.answer,
            )

        yield completed