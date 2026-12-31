
from datetime import datetime, UTC
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class ConversationMessage(BaseModel):
    """Represents a single user or assistant message."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    role: Literal["user", "assistant"]

    content: str

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Message content cannot be empty."
            )

        return value


class Conversation(BaseModel):
    """Represents a complete chat conversation."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    conversation_id: UUID = Field(
        default_factory=uuid4
    )

    messages: tuple[ConversationMessage, ...] = Field(
        default_factory=tuple
    )

    temporary: bool = False

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )
