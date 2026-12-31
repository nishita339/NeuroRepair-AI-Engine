import re

from dataclasses import dataclass, field

from pydantic import ValidationError

from ai_engine.bug_localization.schemas import StackFrame


FRAME_PATTERN = re.compile(
    r'^\s*File "(?P<path>[^"]+)", '
    r'line (?P<line>[0-9]{1,8})'
    r'(?:, in (?P<function>.+))?\s*$'
)

EXCEPTION_PATTERN = re.compile(
    r'^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)'
    r'(?::\s*(.*))?$'
)

TRACEBACK_HEADER = "Traceback (most recent call last):"


@dataclass(frozen=True, slots=True)
class TracebackEvidence:

    frames: tuple[StackFrame, ...] = field(repr=False)

    exception_type: str | None = None

    exception_message: str | None = field(
        default=None,
        repr=False
    )


class TracebackParser:

    MAX_CHARACTERS = 16000
    MAX_FRAMES = 128

    def parse(
        self,
        traceback_text: str | None,
    ) -> TracebackEvidence:

        if traceback_text is None:
            return TracebackEvidence(frames=())

        if len(traceback_text) > self.MAX_CHARACTERS:
            raise ValueError("Traceback exceeds size limit.")

        if "\x00" in traceback_text:
            raise ValueError("Invalid traceback content.")

        frames = []
        exception_type = None
        exception_message = None

        inside_traceback = False

        lines = traceback_text.splitlines()

        nonblank_lines = [
            line for line in lines
            if line.strip()
        ]

        for line in lines:

            if line.strip() == TRACEBACK_HEADER:

                inside_traceback = True
                continue

            frame_match = FRAME_PATTERN.fullmatch(line)

            if inside_traceback and frame_match:

                if len(frames) >= self.MAX_FRAMES:
                    raise ValueError(
                        "Traceback frame limit exceeded."
                    )

                try:

                    frame = StackFrame(
                        reported_path=frame_match.group("path"),
                        line_number=int(
                            frame_match.group("line")
                        ),
                        function_name=frame_match.group(
                            "function"
                        ),
                    )

                except ValidationError:

                    raise ValueError(
                        "Invalid stack frame."
                    ) from None

                frames.append(frame)
                continue

            if line != line.lstrip():
                continue

            match = EXCEPTION_PATTERN.fullmatch(line)

            if not match:
                continue

            name = match.group(1)
            short_name = name.rsplit(".", 1)[-1]

            recognized = (
                short_name.endswith(
                    ("Error", "Exception", "Interrupt", "Exit")
                )
                or short_name in {
                    "StopIteration",
                    "StopAsyncIteration",
                    "GeneratorExit",
                }
            )

            standalone_exception = (
                len(nonblank_lines) == 1
                and recognized
            )

            if (
                inside_traceback
                and (recognized or match.group(2) is not None)
            ) or standalone_exception:

                exception_type = name
                exception_message = match.group(2)

        return TracebackEvidence(
            frames=tuple(frames),
            exception_type=exception_type,
            exception_message=exception_message,
        )
