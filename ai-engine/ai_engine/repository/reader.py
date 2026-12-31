import os
import io
import stat
import hashlib
import tokenize

from pathlib import Path
from contextlib import ExitStack

from ai_engine.repository.schemas import (
    RepositoryFile,
    SourceDocument,
)

from ai_engine.repository.scanner import (
    RepositoryScanner,
)

from ai_engine.repository.exceptions import (
    RepositoryReadError,
    RepositoryLimitError,
)


class SourceReader:
    """Bounded source reader for local Python repositories."""

    def __init__(
        self,
        max_file_size_bytes: int = 256 * 1024,
    ):

        if (
            type(max_file_size_bytes) is not int
            or max_file_size_bytes < 1
        ):

            raise ValueError(
                "Maximum file size must be positive."
            )

        self.max_file_size_bytes = (
            max_file_size_bytes
        )

    def _validate_path(
        self,
        file: RepositoryFile,
    ) -> list[str]:

        relative_path = file.relative_path

        if (
            not relative_path
            or relative_path.startswith("/")
            or "\\" in relative_path
            or ":" in relative_path
            or "\x00" in relative_path
        ):

            raise RepositoryReadError(
                "Invalid repository file path."
            )

        parts = relative_path.split("/")

        if len(parts) > 33:

            raise RepositoryReadError(
                "Repository path nesting limit exceeded."
            )

        for part in parts:

            if (
                part in {"", ".", ".."}
                or part.startswith(".")
            ):

                raise RepositoryReadError(
                    "Unsafe repository file path."
                )

        for directory in parts[:-1]:

            if (
                directory.lower()
                in RepositoryScanner.EXCLUDED_DIRECTORIES
            ):

                raise RepositoryReadError(
                    "Excluded repository directory."
                )

        filename = parts[-1].lower()

        if (
            filename
            in RepositoryScanner.SENSITIVE_FILENAMES
        ):

            raise RepositoryReadError(
                "Sensitive file is excluded."
            )

        if (
            not filename.endswith(".py")
            or file.language != "python"
        ):

            raise RepositoryReadError(
                "Unsupported source file type."
            )

        if (
            type(file.size_bytes) is not int
            or file.size_bytes < 0
        ):

            raise RepositoryReadError(
                "Invalid source file metadata."
            )

        if (
            file.size_bytes
            > self.max_file_size_bytes
        ):

            raise RepositoryLimitError(
                "Source file exceeds its size limit."
            )

        return parts

    def read_file(
        self,
        repository_path: str | Path,
        file: RepositoryFile,
    ) -> SourceDocument:

        parts = self._validate_path(file)

        try:

            root = Path(
                repository_path
            ).expanduser()

            if root.is_symlink():

                raise RepositoryReadError(
                    "Symbolic-link roots are not supported."
                )

            root = root.resolve(strict=True)

            if not root.is_dir():

                raise RepositoryReadError(
                    "Repository root must be a directory."
                )

            directory_flags = (
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_NOFOLLOW
                | os.O_CLOEXEC
            )

            file_flags = (
                os.O_RDONLY
                | os.O_NOFOLLOW
                | os.O_NONBLOCK
                | os.O_CLOEXEC
            )

            with ExitStack() as stack:

                root_fd = os.open(
                    root,
                    directory_flags,
                )

                stack.callback(
                    os.close,
                    root_fd,
                )

                directory_fd = root_fd

                for directory in parts[:-1]:

                    directory_fd = os.open(
                        directory,
                        directory_flags,
                        dir_fd=directory_fd,
                    )

                    stack.callback(
                        os.close,
                        directory_fd,
                    )

                file_fd = os.open(
                    parts[-1],
                    file_flags,
                    dir_fd=directory_fd,
                )

                stack.callback(
                    os.close,
                    file_fd,
                )

                before = os.fstat(file_fd)

                if not stat.S_ISREG(
                    before.st_mode
                ):

                    raise RepositoryReadError(
                        "Only regular files are supported."
                    )

                if before.st_nlink != 1:

                    raise RepositoryReadError(
                        "Hard-linked source files are excluded."
                    )

                if (
                    before.st_size
                    > self.max_file_size_bytes
                ):

                    raise RepositoryLimitError(
                        "Source file exceeds its size limit."
                    )

                if (
                    before.st_size
                    != file.size_bytes
                ):

                    raise RepositoryReadError(
                        "Source file changed after scanning."
                    )

                data = bytearray()

                while True:

                    remaining = (
                        self.max_file_size_bytes
                        + 1
                        - len(data)
                    )

                    if remaining <= 0:

                        raise RepositoryLimitError(
                            "Source file exceeds its size limit."
                        )

                    chunk = os.read(
                        file_fd,
                        min(65536, remaining),
                    )

                    if not chunk:
                        break

                    data.extend(chunk)

                    if (
                        len(data)
                        > self.max_file_size_bytes
                    ):

                        raise RepositoryLimitError(
                            "Source file exceeds its size limit."
                        )

                after = os.fstat(file_fd)

                before_state = (
                    before.st_dev,
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                    before.st_nlink,
                )

                after_state = (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                    after.st_nlink,
                )

                if (
                    before_state != after_state
                    or len(data) != after.st_size
                ):

                    raise RepositoryReadError(
                        "Source file changed during reading."
                    )

                raw = bytes(data)

        except (OSError, RuntimeError, ValueError):

            raise RepositoryReadError(
                "Unable to read the source file safely."
            ) from None

        if b"\x00" in raw:

            raise RepositoryReadError(
                "Binary source files are not supported."
            )

        try:

            encoding, _ = tokenize.detect_encoding(
                io.BytesIO(raw).readline
            )

            content = raw.decode(encoding)

        except (
            SyntaxError,
            UnicodeError,
            LookupError,
        ):

            raise RepositoryReadError(
                "Unsupported or invalid source encoding."
            ) from None

        return SourceDocument(
            relative_path=file.relative_path,
            language=file.language,
            encoding=encoding,
            size_bytes=len(raw),
            line_count=len(
                content.splitlines()
            ),
            sha256=hashlib.sha256(raw).hexdigest(),
            content=content,
        )
