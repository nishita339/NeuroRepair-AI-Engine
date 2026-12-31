class RepositoryError(Exception):
    """Base repository intelligence exception."""


class RepositoryScanError(RepositoryError):
    """Repository scanning could not be completed."""


class RepositoryLimitError(RepositoryError):
    """Repository exceeded configured limits."""


class RepositoryReadError(RepositoryError):
    """Source file could not be read safely."""


class SourceParseError(RepositoryError):
    """Source code could not be parsed."""

    def __init__(
        self,
        message: str,
        line: int | None = None,
        column: int | None = None,
    ):

        super().__init__(message)

        self.line = line
        self.column = column


class RepositoryIndexError(RepositoryError):
    """Repository indexing operation failed."""
