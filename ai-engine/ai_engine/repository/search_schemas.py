from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FileSearchHit:

    relative_path: str
    score: float


@dataclass(frozen=True, slots=True)
class SymbolSearchHit:

    symbol_id: str
    name: str
    qualified_name: str
    relative_path: str

    start_line: int
    end_line: int

    score: float
