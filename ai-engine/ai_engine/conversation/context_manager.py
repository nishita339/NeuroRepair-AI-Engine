
from ai_engine.config import (
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    CONTEXT_SAFETY_MARGIN,
)

from ai_engine.conversation.schemas import ConversationMessage
from ai_engine.conversation.exceptions import ContextBudgetError


class ContextManager:
    """Selects conversation history within an estimated token budget."""

    def __init__(
        self,
        context_length: int = CONTEXT_LENGTH,
        reserved_output_tokens: int = MAX_OUTPUT_TOKENS,
        safety_margin: int = CONTEXT_SAFETY_MARGIN,
    ):

        if (
            context_length <= 0
            or reserved_output_tokens <= 0
            or safety_margin < 0
        ):
            raise ValueError(
                "Invalid context configuration."
            )

        self.context_length = context_length

        self.reserved_output_tokens = reserved_output_tokens

        self.safety_margin = safety_margin

        self.input_budget = (
            context_length
            - reserved_output_tokens
            - safety_margin
        )

        if self.input_budget <= 0:
            raise ValueError(
                "Input token budget must be positive."
            )

    @staticmethod
    def estimate_message_tokens(content: str) -> int:
        """Return a conservative, approximate message token count."""

        return len(content.encode("utf-8")) + 16

    def select_history(
        self,
        system_prompt: str,
        current_message: str,
        history: tuple[ConversationMessage, ...],
    ) -> tuple[ConversationMessage, ...]:
        """Select recent complete turns within the budget."""

        if not system_prompt.strip():
            raise ValueError(
                "System prompt cannot be empty."
            )

        if not current_message.strip():
            raise ValueError(
                "Current message cannot be empty."
            )

        if len(history) % 2 != 0:
            raise ValueError(
                "Conversation history contains an incomplete turn."
            )

        for index in range(0, len(history), 2):

            if (
                history[index].role != "user"
                or history[index + 1].role != "assistant"
            ):
                raise ValueError(
                    "Invalid conversation history order."
                )

        required_tokens = (
            self.estimate_message_tokens(system_prompt)
            + self.estimate_message_tokens(current_message)
            + 32
        )

        remaining_budget = (
            self.input_budget - required_tokens
        )

        if remaining_budget < 0:
            raise ContextBudgetError(
                "The current request exceeds the estimated context budget."
            )

        selected: list[ConversationMessage] = []

        for index in range(len(history) - 2, -1, -2):

            user_message = history[index]

            assistant_message = history[index + 1]

            turn_tokens = (
                self.estimate_message_tokens(
                    user_message.content
                )
                + self.estimate_message_tokens(
                    assistant_message.content
                )
            )

            if turn_tokens > remaining_budget:
                break

            selected[0:0] = [
                user_message,
                assistant_message,
            ]

            remaining_budget -= turn_tokens

        return tuple(selected)
