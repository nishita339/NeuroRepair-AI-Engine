import json

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ContextChunk:

    relative_path: str

    start_line: int
    end_line: int

    reason: str
    supporting: bool

    content: str = field(repr=False)

    def render(self) -> str:

        path = json.dumps(
            self.relative_path,
            ensure_ascii=True,
        )

        return (
            f"File: {path} | "
            f"Lines: {self.start_line}-{self.end_line} | "
            f"Reason: {self.reason}\n"
            f"{self.content}"
        )


@dataclass(frozen=True, slots=True)
class ContextSelection:

    chunks: tuple[ContextChunk, ...]

    budget_bytes: int
    rendered_bytes: int
    candidate_count: int

    @property
    def context(self) -> str:

        return "\n\n".join(
            chunk.render()
            for chunk in self.chunks
        )

    @property
    def selected_files(self) -> tuple[str, ...]:

        return tuple(
            chunk.relative_path
            for chunk in self.chunks
        )
