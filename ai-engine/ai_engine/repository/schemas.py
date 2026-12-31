from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RepositoryFile:
    """Metadata of an eligible repository file."""

    relative_path: str
    size_bytes: int
    language: str


@dataclass(frozen=True, slots=True)
class RepositoryInventory:
    """Repository metadata without source code contents."""

    files: tuple[RepositoryFile, ...]
    scanned_entries: int
    skipped_entries: int

    @property
    def file_count(self) -> int:

        return len(self.files)

    @property
    def total_size_bytes(self) -> int:

        return sum(
            file.size_bytes
            for file in self.files
        )


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """Validated source code and associated metadata."""

    relative_path: str
    language: str
    encoding: str
    size_bytes: int
    line_count: int
    sha256: str

    content: str = field(repr=False)
