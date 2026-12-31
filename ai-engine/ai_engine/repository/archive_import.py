"""Bounded ZIP source import without filesystem extraction."""

import io
import stat
import zipfile
import zlib

from ai_engine.repository.scanner import RepositoryScanner

from ai_engine.repository.project_registry import (
    RegistryError,
    RegistryLimitError,
    MAX_FILES,
    MAX_FILE_BYTES,
    MAX_PROJECT_BYTES,
    validate_relative_path,
)


MAX_ZIP_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 512
MAX_EXPANDED_BYTES = 8 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200


def archive_path(entry):

    name = entry.orig_filename

    if (
        not name
        or name != entry.filename
        or name.startswith("/")
        or "\\" in name
        or ":" in name
        or any(not character.isprintable() for character in name)
    ):
        raise RegistryError("Unsafe ZIP entry path.")

    if entry.is_dir():
        name = name[:-1]

    parts = name.split("/")

    if (
        len(name) > 240
        or len(parts) > 33
        or any(
            not part
            or part in {".", ".."}
            or len(part) > 128
            or part != part.strip()
            or part.endswith(".")
            for part in parts
        )
    ):
        raise RegistryError("Unsafe ZIP entry path.")

    return tuple(parts)


def read_python_archive(data: bytes):

    if not isinstance(data, bytes) or not data:
        raise RegistryError("ZIP archive is empty.")

    if len(data) > MAX_ZIP_BYTES:
        raise RegistryLimitError("ZIP exceeds 2 MiB upload limit.")

    selected = []
    seen = set()
    total_expanded = 0
    total_source = 0

    try:

        with zipfile.ZipFile(io.BytesIO(data)) as archive:

            entries = archive.infolist()

            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise RegistryLimitError(
                    "ZIP contains too many entries."
                )

            for entry in entries:

                parts = archive_path(entry)

                relative_path = "/".join(parts)

                key = relative_path.casefold()

                if key in seen:
                    raise RegistryError(
                        "Duplicate ZIP entry path."
                    )

                seen.add(key)

                file_type = stat.S_IFMT(
                    entry.external_attr >> 16
                )

                if file_type not in (
                    0,
                    stat.S_IFREG,
                    stat.S_IFDIR,
                ):
                    raise RegistryError(
                        "ZIP links and special files are prohibited."
                    )

                if (
                    file_type == stat.S_IFDIR
                    and not entry.is_dir()
                ):
                    raise RegistryError(
                        "Invalid ZIP directory entry."
                    )

                if entry.flag_bits & 1:
                    raise RegistryError(
                        "Encrypted ZIP entries are unsupported."
                    )

                if entry.compress_type not in (
                    zipfile.ZIP_STORED,
                    zipfile.ZIP_DEFLATED,
                ):
                    raise RegistryError(
                        "Unsupported ZIP compression method."
                    )

                total_expanded += entry.file_size

                if total_expanded > MAX_EXPANDED_BYTES:
                    raise RegistryLimitError(
                        "ZIP expanded-size limit exceeded."
                    )

                if (
                    entry.file_size > 0
                    and entry.file_size >
                    MAX_COMPRESSION_RATIO
                    * max(1, entry.compress_size)
                ):
                    raise RegistryLimitError(
                        "ZIP compression ratio exceeds limit."
                    )

                if entry.is_dir():
                    continue

                filename = parts[-1].lower()

                if (
                    any(part.startswith(".") for part in parts)
                    or any(
                        part.lower()
                        in RepositoryScanner.EXCLUDED_DIRECTORIES
                        for part in parts[:-1]
                    )
                    or filename
                    in RepositoryScanner.SENSITIVE_FILENAMES
                    or not filename.endswith(".py")
                ):
                    continue

                validate_relative_path(relative_path)

                if entry.file_size > MAX_FILE_BYTES:
                    raise RegistryLimitError(
                        "Python source exceeds file size limit."
                    )

                if len(selected) >= MAX_FILES:
                    raise RegistryLimitError(
                        "Too many Python source files."
                    )

                total_source += entry.file_size

                if total_source > MAX_PROJECT_BYTES:
                    raise RegistryLimitError(
                        "ZIP Python source exceeds project limit."
                    )

                with archive.open(entry, mode="r") as stream:

                    content = stream.read(MAX_FILE_BYTES + 1)

                if (
                    len(content) != entry.file_size
                    or len(content) > MAX_FILE_BYTES
                ):
                    raise RegistryError(
                        "ZIP entry content size mismatch."
                    )

                selected.append(
                    (relative_path, content)
                )

    except RegistryError:
        raise

    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        OSError,
        RuntimeError,
        ValueError,
        EOFError,
        zlib.error,
        NotImplementedError,
    ):
        raise RegistryError(
            "Invalid or unsupported ZIP archive."
        ) from None

    if not selected:
        raise RegistryError(
            "ZIP contains no eligible Python source files."
        )

    return selected


def register_zip_project(registry, name, data):

    files = read_python_archive(data)

    return registry.register(name, files)
