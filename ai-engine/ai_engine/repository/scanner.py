import os

from pathlib import Path

from ai_engine.repository.schemas import (
    RepositoryFile,
    RepositoryInventory,
)

from ai_engine.repository.exceptions import (
    RepositoryScanError,
    RepositoryLimitError,
)


class RepositoryScanner:
    """Bounded metadata scanner for local Python repositories."""

    EXCLUDED_DIRECTORIES = frozenset({
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        "site-packages",
        "vendor",
        "uploads",
        "user_data",
        "artifacts",
    })

    SENSITIVE_FILENAMES = frozenset({
        "credentials.py",
        "credential.py",
        "secrets.py",
        "secret.py",
        "tokens.py",
        "private_key.py",
        "api_keys.py",
        "passwords.py",
    })

    LANGUAGE_MAP = {
        ".py": "python",
    }

    def __init__(
        self,
        max_files: int = 1000,
        max_file_size_bytes: int = 256 * 1024,
        max_entries: int = 10000,
        max_depth: int = 32,
    ):

        limits = (
            max_files,
            max_file_size_bytes,
            max_entries,
            max_depth,
        )

        if any(
            type(value) is not int or value < 1
            for value in limits
        ):

            raise ValueError(
                "Repository limits must be positive integers."
            )

        self.max_files = max_files

        self.max_file_size_bytes = (
            max_file_size_bytes
        )

        self.max_entries = max_entries
        self.max_depth = max_depth

    def scan(
        self,
        repository_path: str | Path,
    ) -> RepositoryInventory:

        try:

            root = Path(
                repository_path
            ).expanduser()

            if root.is_symlink():

                raise RepositoryScanError(
                    "Symbolic-link roots are not supported."
                )

            root = root.resolve(
                strict=True
            )

            if not root.is_dir():

                raise RepositoryScanError(
                    "Repository path must be a directory."
                )

        except (OSError, RuntimeError, ValueError):

            raise RepositoryScanError(
                "Unable to access the repository directory."
            ) from None

        files = []

        scanned_entries = 0
        skipped_entries = 0

        pending_directories = [
            (root, 0)
        ]

        try:

            while pending_directories:

                directory, depth = (
                    pending_directories.pop()
                )

                if depth > self.max_depth:

                    raise RepositoryLimitError(
                        "Repository nesting limit exceeded."
                    )

                entries = []

                with os.scandir(directory) as iterator:

                    for entry in iterator:

                        scanned_entries += 1

                        if (
                            scanned_entries
                            > self.max_entries
                        ):

                            raise RepositoryLimitError(
                                "Repository entry limit exceeded."
                            )

                        entries.append(entry)

                entries.sort(
                    key=lambda entry: entry.name
                )

                for entry in entries:

                    name = entry.name.lower()

                    if (
                        name.startswith(".")
                        or entry.is_symlink()
                    ):

                        skipped_entries += 1
                        continue

                    if entry.is_dir(
                        follow_symlinks=False
                    ):

                        if name in self.EXCLUDED_DIRECTORIES:

                            skipped_entries += 1
                            continue

                        pending_directories.append(
                            (
                                Path(entry.path),
                                depth + 1,
                            )
                        )

                        continue

                    if not entry.is_file(
                        follow_symlinks=False
                    ):

                        skipped_entries += 1
                        continue

                    if name in self.SENSITIVE_FILENAMES:

                        skipped_entries += 1
                        continue

                    path = Path(entry.path)

                    language = self.LANGUAGE_MAP.get(
                        path.suffix.lower()
                    )

                    if language is None:

                        skipped_entries += 1
                        continue

                    size_bytes = entry.stat(
                        follow_symlinks=False
                    ).st_size

                    if (
                        size_bytes
                        > self.max_file_size_bytes
                    ):

                        skipped_entries += 1
                        continue

                    if len(files) >= self.max_files:

                        raise RepositoryLimitError(
                            "Repository file limit exceeded."
                        )

                    files.append(
                        RepositoryFile(
                            relative_path=(
                                path.relative_to(root)
                                .as_posix()
                            ),
                            size_bytes=size_bytes,
                            language=language,
                        )
                    )

        except OSError:

            raise RepositoryScanError(
                "Unable to complete repository scanning."
            ) from None

        files.sort(
            key=lambda file: file.relative_path
        )

        return RepositoryInventory(
            files=tuple(files),
            scanned_entries=scanned_entries,
            skipped_entries=skipped_entries,
        )
