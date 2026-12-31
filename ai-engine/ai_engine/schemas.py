from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatResult(BaseModel):
    answer: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_time: float = Field(ge=0)
    load_time: float = Field(ge=0)
    generation_time: float = Field(ge=0)
    done: bool
    done_reason: str | None = None