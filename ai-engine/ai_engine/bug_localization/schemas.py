from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class BugReport(BaseModel):
    """Validated input for bug localization."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    title: str = Field(
        min_length=1,
        max_length=200,
        repr=False,
    )

    description: str = Field(
        min_length=1,
        max_length=6000,
        repr=False,
    )

    traceback: str | None = Field(
        default=None,
        max_length=16000,
        repr=False,
    )

    language: Literal["python"] = "python"

    @field_validator(
        "title",
        "description",
        "traceback"
    )
    @classmethod
    def validate_text(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        if not value.strip():
            raise ValueError(
                "Bug report fields cannot be blank."
            )

        if "\x00" in value:
            raise ValueError(
                "Null characters are not allowed."
            )

        return value


class StackFrame(BaseModel):
    """A reported stack frame, not a trusted source path."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    reported_path: str = Field(
        min_length=1,
        max_length=2048,
        repr=False,
    )

    line_number: int = Field(
        ge=1,
        le=10_000_000,
    )

    function_name: str | None = Field(
        default=None,
        max_length=256,
        repr=False,
    )

    @field_validator(
        "reported_path",
        "function_name"
    )
    @classmethod
    def validate_frame_text(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        if not value.strip():
            raise ValueError(
                "Stack frame fields cannot be blank."
            )

        if any(ord(char) < 32 for char in value):
            raise ValueError(
                "Control characters are not allowed."
            )

        return value
