import ast

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ParsedPythonModule:
    """Parsed Python source and structural metadata."""

    relative_path: str
    source_sha256: str
    line_count: int
    node_count: int
    max_depth: int
    top_level_statement_count: int

    tree: ast.Module = field(
        repr=False,
        compare=False,
    )
