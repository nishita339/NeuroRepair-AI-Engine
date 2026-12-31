from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from ai_engine.schemas import ChatResult


class StreamDelta(BaseModel):
    """A single piece of generated AI text."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    type: Literal["delta"] = "delta"

    content: str = Field(
        min_length=1
    )


class StreamCompleted(BaseModel):
    """A successfully completed streaming response."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    type: Literal["completed"] = "completed"

    result: ChatResult

    time_to_first_chunk: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    chunk_count: int = Field(
        ge=1
    )

    @model_validator(mode="after")
    def validate_completion(self):

        if not self.result.done:
            raise ValueError(
                "Streaming response is incomplete."
            )

        if not self.result.answer.strip():
            raise ValueError(
                "Streaming response cannot be empty."
            )

        if self.result.done_reason == "length":
            raise ValueError(
                "Streaming response reached the output limit."
            )

        return self


StreamEvent = Annotated[
    StreamDelta | StreamCompleted,
    Field(discriminator="type"),
]