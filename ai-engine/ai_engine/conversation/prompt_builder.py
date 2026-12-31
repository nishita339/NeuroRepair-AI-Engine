
from ai_engine.schemas import ChatMessage

from ai_engine.conversation.schemas import (
    ConversationMessage,
)

from ai_engine.conversation.context_manager import (
    ContextManager,
)


class PromptBuilder:
    """Builds structured messages for the language model."""

    def __init__(
        self,
        context_manager: ContextManager,
        system_prompt: str,
    ):
        if not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        self._context_manager = context_manager
        self._system_prompt = system_prompt

    def build(
        self,
        current_message: str,
        history: tuple[ConversationMessage, ...] = (),
    ) -> list[ChatMessage]:
        """Build model-ready messages within the context budget."""

        selected_history = self._context_manager.select_history(
            system_prompt=self._system_prompt,
            current_message=current_message,
            history=history,
        )

        messages = [
            ChatMessage(
                role="system",
                content=self._system_prompt
            )
        ]

        for message in selected_history:
            messages.append(
                ChatMessage(
                    role=message.role,
                    content=message.content
                )
            )

        messages.append(
            ChatMessage(
                role="user",
                content=current_message
            )
        )

        return messages
