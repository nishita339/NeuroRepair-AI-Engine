from dataclasses import dataclass
from typing import Literal


SymbolKind = Literal[
    "class",
    "function",
    "method",
]


@dataclass(frozen=True, slots=True)
class SourceSymbol:

    symbol_id: str

    name: str
    qualified_name: str
    kind: SymbolKind

    relative_path: str

    parent: str | None

    start_line: int
    definition_line: int
    end_line: int
    column_offset: int

    arguments: tuple[str, ...]

    is_async: bool

    decorator_count: int


@dataclass(frozen=True, slots=True)
class SymbolIndex:

    relative_path: str
    source_sha256: str

    symbols: tuple[SourceSymbol, ...]

    @property
    def symbol_count(self) -> int:

        return len(self.symbols)

    @property
    def class_count(self) -> int:

        return sum(
            symbol.kind == "class"
            for symbol in self.symbols
        )

    @property
    def function_count(self) -> int:

        return sum(
            symbol.kind == "function"
            for symbol in self.symbols
        )

    @property
    def method_count(self) -> int:

        return sum(
            symbol.kind == "method"
            for symbol in self.symbols
        )
