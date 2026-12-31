import hashlib
import shutil
import tempfile
import threading
import uuid

from dataclasses import dataclass, replace
from pathlib import Path

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.schemas import RepositoryFile
from ai_engine.repository.exceptions import (
    RepositoryReadError,
    RepositoryLimitError,
)


MAX_PROJECTS = 4
MAX_FILES = 128
MAX_FILE_BYTES = 256 * 1024
MAX_PROJECT_BYTES = 2 * 1024 * 1024


class RegistryError(ValueError):
    pass


class RegistryLimitError(RegistryError):
    pass


class RegistryCapacityError(RegistryError):
    pass


class ProjectNotFoundError(RegistryError):
    pass


class DuplicateProjectError(RegistryError):

    def __init__(self, existing_projects):

        super().__init__(
            "An identical project is already registered."
        )

        self.existing_projects = tuple(existing_projects)


@dataclass(frozen=True)
class RegisteredFile:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ProjectInfo:
    repository_id: str
    name: str
    file_count: int
    source_bytes: int
    mode: str = "analysis-only"
    execution_enabled: bool = False


@dataclass(frozen=True)
class _Project:
    info: ProjectInfo
    root: Path
    files: tuple[RegisteredFile, ...]
    source_fingerprint: str


def calculate_project_fingerprint(
    files: tuple[RegisteredFile, ...],
) -> str:

    digest = hashlib.sha256()

    digest.update(b"NEUROREPAIR_PROJECT_V1\x00")

    digest.update(
        len(files).to_bytes(4, "big")
    )

    for item in sorted(
        files,
        key=lambda value: value.relative_path,
    ):

        path = item.relative_path.encode("utf-8")

        digest.update(
            len(path).to_bytes(4, "big")
        )

        digest.update(path)

        digest.update(
            item.size_bytes.to_bytes(8, "big")
        )

        digest.update(
            bytes.fromhex(item.sha256)
        )

    return digest.hexdigest()


def validate_relative_path(path: str) -> tuple[str, ...]:

    if (
        not isinstance(path, str)
        or not path
        or len(path) > 240
        or path.startswith("/")
        or "\\" in path
        or ":" in path
        or any(not character.isprintable() for character in path)
    ):
        raise RegistryError("Invalid source path.")

    parts = tuple(path.split("/"))

    if len(parts) > 33:
        raise RegistryError("Source nesting limit exceeded.")

    for part in parts:

        if (
            not part
            or part in {".", ".."}
            or part.startswith(".")
            or part != part.strip()
            or part.endswith(".")
            or len(part) > 128
        ):
            raise RegistryError("Unsafe source path.")

    if any(
        part.lower() in RepositoryScanner.EXCLUDED_DIRECTORIES
        for part in parts[:-1]
    ):
        raise RegistryError("Excluded source directory.")

    filename = parts[-1].lower()

    if filename in RepositoryScanner.SENSITIVE_FILENAMES:
        raise RegistryError("Sensitive source file excluded.")

    if not filename.endswith(".py"):
        raise RegistryError("Only Python source files are supported.")

    return parts


def validate_project_name(name: str) -> str:

    if (
        not isinstance(name, str)
        or not name.strip()
        or len(name.strip()) > 80
        or any(not character.isprintable() for character in name)
    ):
        raise RegistryError("Invalid project name.")

    return name.strip()


class ProjectRegistry:

    storage_mode = "temporary"

    def __init__(self):

        self._storage = tempfile.TemporaryDirectory(
            prefix="neurorepair-project-registry-"
        )

        self._root = Path(self._storage.name)
        self._projects = {}
        self._retired = set()
        self._lock = threading.RLock()

    def register(
        self,
        name: str,
        files: list[tuple[str, bytes]],
    ) -> ProjectInfo:

        return self._register(
            name,
            files,
            uuid.uuid4().hex,
        )

    def _register(
        self,
        name: str,
        files: list[tuple[str, bytes]],
        repository_id: str,
        *,
        allow_existing_snapshot: bool = False,
    ) -> ProjectInfo:

        name = validate_project_name(name)

        if not files:
            raise RegistryError("No Python source files provided.")

        if len(files) > MAX_FILES:
            raise RegistryLimitError("Project file limit exceeded.")

        source_bytes = 0
        prepared = []
        seen = set()

        for relative_path, raw in files:

            parts = validate_relative_path(relative_path)

            if relative_path.casefold() in seen:
                raise RegistryError("Duplicate source path.")

            seen.add(relative_path.casefold())

            if not isinstance(raw, bytes):
                raise RegistryError("Invalid source content.")

            if len(raw) > MAX_FILE_BYTES:
                raise RegistryLimitError("Source file exceeds size limit.")

            source_bytes += len(raw)

            if source_bytes > MAX_PROJECT_BYTES:
                raise RegistryLimitError("Project size limit exceeded.")

            prepared.append((relative_path, parts, raw))

        manifest = tuple(
            RegisteredFile(
                relative_path,
                len(raw),
                hashlib.sha256(raw).hexdigest(),
            )
            for relative_path, _, raw in prepared
        )

        fingerprint = calculate_project_fingerprint(
            manifest
        )

        with self._lock:

            if (
                repository_id in self._projects
                or repository_id in self._retired
            ):
                raise RegistryError("Duplicate repository identifier.")

            if not allow_existing_snapshot:

                matches = tuple(
                    item.info
                    for item in self._projects.values()
                    if item.info.name == name
                    and item.source_fingerprint == fingerprint
                )

                if matches:

                    raise DuplicateProjectError(matches)

            if len(self._projects) + len(self._retired) >= MAX_PROJECTS:

                raise RegistryCapacityError(
                    "Project registry is full."
                )

            root = self._root / repository_id
            root.mkdir(mode=0o700)

            registered_files = []

            try:

                for relative_path, parts, raw in prepared:

                    target = root.joinpath(*parts)

                    target.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    with target.open("xb") as output:
                        output.write(raw)

                    document = SourceReader().read_file(
                        root,
                        RepositoryFile(
                            relative_path=relative_path,
                            size_bytes=len(raw),
                            language="python",
                        ),
                    )

                    digest = hashlib.sha256(raw).hexdigest()

                    if document.sha256 != digest:
                        raise RegistryError("Source fingerprint mismatch.")

                    registered_files.append(
                        RegisteredFile(relative_path, len(raw), digest)
                    )

            except (
                OSError,
                RepositoryReadError,
                RepositoryLimitError,
                RegistryError,
            ):

                shutil.rmtree(root)

                raise RegistryError(
                    "Project snapshot could not be created safely."
                ) from None

            info = ProjectInfo(
                repository_id=repository_id,
                name=name.strip(),
                file_count=len(registered_files),
                source_bytes=source_bytes,
            )

            self._projects[repository_id] = _Project(
                info=info,
                root=root,
                files=tuple(registered_files),
                source_fingerprint=fingerprint,
            )

            return info

    def list_projects(self) -> tuple[ProjectInfo, ...]:

        with self._lock:
            return tuple(
                item.info for item in self._projects.values()
            )

    def _get(self, repository_id: str) -> _Project:

        item = self._projects.get(repository_id)

        if item is None:
            raise ProjectNotFoundError("Repository not found.")

        return item

    def list_files(self, repository_id: str):

        with self._lock:
            return self._get(repository_id).files

    def project_fingerprint(self, repository_id: str) -> str:

        with self._lock:

            return self._get(
                repository_id
            ).source_fingerprint

    def root_for_analysis(self, repository_id: str) -> Path:

        with self._lock:
            return self._get(repository_id).root

    def _renamed_project(
        self,
        repository_id: str,
        name: str,
    ) -> _Project:

        project = self._get(repository_id)

        return replace(
            project,
            info=replace(
                project.info,
                name=validate_project_name(name),
            ),
        )

    def rename_project(
        self,
        repository_id: str,
        name: str,
    ) -> ProjectInfo:

        with self._lock:

            updated = self._renamed_project(
                repository_id,
                name,
            )

            self._projects[repository_id] = updated

            return updated.info

    def delete_project(
        self,
        repository_id: str,
    ) -> ProjectInfo:

        with self._lock:

            project = self._get(repository_id)

            self._retired.add(repository_id)

            del self._projects[repository_id]

            # Existing analyses may still hold this immutable
            # snapshot root. Retain it until registry shutdown.
            # Retired slots remain bounded and are reclaimed
            # when the server restarts.

            return project.info

    def close(self):

        with self._lock:
            self._projects.clear()
            self._retired.clear()
            self._storage.cleanup()
