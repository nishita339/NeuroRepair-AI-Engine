"""Optional private local persistence for analysis-only projects."""

import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile

from pathlib import Path

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    ProjectInfo,
    RegistryError,
    MAX_PROJECTS,
    MAX_FILES,
    MAX_FILE_BYTES,
    MAX_PROJECT_BYTES,
    validate_relative_path,
)


MAX_RECORD_BYTES = 4 * 1024 * 1024
SCHEMA_VERSION = 1

PROJECT_FILENAME = re.compile(r"[0-9a-f]{32}\.json")


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise RegistryError("Duplicate storage property.")

        result[key] = value

    return result


def require_private_file(metadata):

    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_mode & 0o077
        or metadata.st_nlink != 1
    ):
        raise RegistryError("Unsafe project storage file.")


class PersistentProjectRegistry(ProjectRegistry):

    storage_mode = "persistent"

    def __init__(self, directory: Path):

        super().__init__()

        self._directory = Path(directory)
        self._lock_fd = None
        self._closed = False

        try:

            self._directory.mkdir(
                mode=0o700,
                exist_ok=True,
            )

            metadata = self._directory.lstat()

            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.getuid()
                or metadata.st_mode & 0o077
            ):
                raise RegistryError("Unsafe storage directory.")

            self._lock_fd = os.open(
                self._directory / ".registry.lock",
                os.O_CREAT
                | os.O_RDWR
                | os.O_NOFOLLOW
                | os.O_NONBLOCK,
                0o600,
            )

            require_private_file(os.fstat(self._lock_fd))

            fcntl.flock(
                self._lock_fd,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

            self._restore()

        except (OSError, ValueError, TypeError, RecursionError):

            self.close()

            raise RegistryError(
                "Persistent registry could not be opened safely."
            ) from None

    def _restore(self):

        records = []

        with os.scandir(self._directory) as entries:

            for entry in entries:

                if entry.name == ".registry.lock":
                    continue

                if not PROJECT_FILENAME.fullmatch(entry.name):
                    raise RegistryError(
                        "Unexpected project storage entry."
                    )

                records.append(Path(entry.path))

                if len(records) > MAX_PROJECTS:
                    raise RegistryError(
                        "Persistent project limit exceeded."
                    )

        for record in sorted(records):
            self._restore_record(record)

    def _restore_record(self, record: Path):

        descriptor = os.open(
            record,
            os.O_RDONLY
            | os.O_NOFOLLOW
            | os.O_NONBLOCK,
        )

        with os.fdopen(descriptor, "rb") as stream:

            metadata = os.fstat(stream.fileno())
            require_private_file(metadata)

            if metadata.st_size > MAX_RECORD_BYTES:
                raise RegistryError("Storage record too large.")

            raw = stream.read(MAX_RECORD_BYTES + 1)

        if len(raw) > MAX_RECORD_BYTES:
            raise RegistryError("Storage record too large.")

        document = json.loads(
            raw,
            object_pairs_hook=reject_duplicate_keys,
        )

        if (
            not isinstance(document, dict)
            or set(document) != {
                "version",
                "repository_id",
                "name",
                "files",
            }
            or type(document["version"]) is not int
            or document["version"] != SCHEMA_VERSION
            or document["repository_id"] != record.stem
            or not isinstance(document["name"], str)
            or not isinstance(document["files"], list)
            or not 1 <= len(document["files"]) <= MAX_FILES
        ):
            raise RegistryError("Invalid storage record.")

        files = []
        total_bytes = 0

        for item in document["files"]:

            if (
                not isinstance(item, dict)
                or set(item) != {
                    "path",
                    "content",
                    "sha256",
                }
                or not isinstance(item["content"], str)
                or not isinstance(item["sha256"], str)
            ):
                raise RegistryError("Invalid stored source.")

            validate_relative_path(item["path"])

            if len(item["content"]) > 4 * (
                (MAX_FILE_BYTES + 2) // 3
            ):
                raise RegistryError("Stored source too large.")

            content = base64.b64decode(
                item["content"],
                validate=True,
            )

            total_bytes += len(content)

            if (
                len(content) > MAX_FILE_BYTES
                or total_bytes > MAX_PROJECT_BYTES
                or hashlib.sha256(content).hexdigest()
                != item["sha256"]
            ):
                raise RegistryError(
                    "Stored source integrity check failed."
                )

            files.append((item["path"], content))

        self._register(
            document["name"],
            files,
            record.stem,
            allow_existing_snapshot=True,
        )

    def _save(
        self,
        info: ProjectInfo,
        files,
        *,
        replace_existing=False,
    ):

        document = {
            "version": SCHEMA_VERSION,
            "repository_id": info.repository_id,
            "name": info.name,
            "files": [
                {
                    "path": path,
                    "content": base64.b64encode(
                        content
                    ).decode("ascii"),
                    "sha256": hashlib.sha256(
                        content
                    ).hexdigest(),
                }
                for path, content in files
            ],
        }

        data = json.dumps(
            document,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")

        if len(data) > MAX_RECORD_BYTES:
            raise RegistryError("Storage record too large.")

        destination = (
            self._directory
            / f"{info.repository_id}.json"
        )

        temporary = None

        try:

            with tempfile.NamedTemporaryFile(
                dir=self._directory,
                prefix=".pending-",
                delete=False,
            ) as stream:

                temporary = Path(stream.name)

                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())

            if replace_existing:

                require_private_file(destination.lstat())

            elif destination.exists():

                raise RegistryError(
                    "Project storage already exists."
                )

            os.replace(temporary, destination)

        finally:

            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def register(self, name, files):

        with self._lock:

            if self._closed:
                raise RegistryError("Registry is closed.")

            files = list(files)

            info = super().register(name, files)

            try:

                self._save(info, files)

            except (OSError, RegistryError):

                project = self._projects.pop(
                    info.repository_id
                )

                shutil.rmtree(project.root)

                raise RegistryError(
                    "Project could not be persisted safely."
                ) from None

            return info

    def rename_project(
        self,
        repository_id: str,
        name: str,
    ) -> ProjectInfo:

        with self._lock:

            if self._closed:
                raise RegistryError("Registry is closed.")

            updated = self._renamed_project(
                repository_id,
                name,
            )

            files = []

            try:

                for item in updated.files:

                    parts = validate_relative_path(
                        item.relative_path
                    )

                    path = updated.root.joinpath(*parts)

                    with path.open("rb") as stream:

                        content = stream.read(
                            MAX_FILE_BYTES + 1
                        )

                    if (
                        len(content) != item.size_bytes
                        or hashlib.sha256(content).hexdigest()
                        != item.sha256
                    ):
                        raise RegistryError(
                            "Source integrity check failed."
                        )

                    files.append(
                        (item.relative_path, content)
                    )

                self._save(
                    updated.info,
                    files,
                    replace_existing=True,
                )

            except (OSError, RegistryError):

                raise RegistryError(
                    "Project could not be renamed safely."
                ) from None

            self._projects[repository_id] = updated

            return updated.info

    def delete_project(
        self,
        repository_id: str,
    ) -> ProjectInfo:

        with self._lock:

            if self._closed:
                raise RegistryError("Registry is closed.")

            self._get(repository_id)

            record = (
                self._directory / f"{repository_id}.json"
            )

            try:

                require_private_file(record.lstat())

                record.unlink()

            except (OSError, RegistryError):

                raise RegistryError(
                    "Persistent project record could not be removed."
                ) from None

            return super().delete_project(repository_id)

    def close(self):

        with self._lock:

            if self._closed:
                return

            self._closed = True

            try:

                super().close()

            finally:

                if self._lock_fd is not None:

                    os.close(self._lock_fd)
                    self._lock_fd = None
