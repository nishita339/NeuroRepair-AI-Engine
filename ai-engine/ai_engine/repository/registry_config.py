"""Server-controlled, opt-in project persistence."""

import os
import stat

from pathlib import Path

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
)

from ai_engine.repository.persistent_registry import (
    PersistentProjectRegistry,
)


PERSISTENCE_SETTING = "NEUROREPAIR_PERSIST_PROJECTS"


def prepare_directory(
    directory: Path,
    private: bool = False,
):

    directory.mkdir(
        mode=0o700,
        exist_ok=True,
    )

    metadata = directory.lstat()

    prohibited_permissions = (
        0o077 if private else 0o022
    )

    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_mode & prohibited_permissions
    ):
        raise RegistryError(
            "Unsafe project storage parent directory."
        )

    return directory


def create_project_registry() -> ProjectRegistry:

    enabled = os.getenv(
        PERSISTENCE_SETTING,
        "0",
    )

    if enabled == "0":
        return ProjectRegistry()

    if enabled != "1":
        raise RegistryError(
            "Invalid project persistence configuration."
        )

    try:

        home = Path.home()

        metadata = home.lstat()

        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or metadata.st_mode & 0o022
        ):
            raise RegistryError("Unsafe home directory.")

        local = prepare_directory(
            home / ".local"
        )

        share = prepare_directory(
            local / "share"
        )

        application = prepare_directory(
            share / "neurorepair",
            private=True,
        )

        return PersistentProjectRegistry(
            application / "projects"
        )

    except OSError:

        raise RegistryError(
            "Persistent project storage unavailable."
        ) from None
