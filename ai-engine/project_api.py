import base64
import binascii
import hmac
import os
import re

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    RegistryError,
    RegistryCapacityError,
    DuplicateProjectError,
    RegistryLimitError,
    ProjectNotFoundError,
    MAX_FILES,
)


from ai_engine.repository.archive_import import (
    MAX_ZIP_BYTES,
    register_zip_project,
)


MAX_UPLOAD_BODY = 3 * 1024 * 1024


class UploadedSource(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    relative_path: str = Field(min_length=1, max_length=240)
    content_base64: str = Field(max_length=349528)


class ProjectUpload(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=80)
    files: list[UploadedSource] = Field(
        min_length=1,
        max_length=MAX_FILES,
    )


class ArchiveUpload(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=80)

    archive_base64: str = Field(
        min_length=1,
        max_length=4 * ((MAX_ZIP_BYTES + 2) // 3),
    )


class ProjectRename(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=80)


class ProjectDeletion(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    confirm_repository_id: str = Field(
        min_length=32,
        max_length=32,
    )


async def read_management_body(request: Request):

    content_type = request.headers.get(
        "content-type", ""
    ).split(";")[0].strip().lower()

    if content_type != "application/json":
        raise HTTPException(415, "JSON request required.")

    body = bytearray()

    async for chunk in request.stream():

        if len(body) + len(chunk) > 2048:
            raise HTTPException(413, "Request too large.")

        body.extend(chunk)

    return bytes(body)


def require_token(request: Request):

    expected = os.getenv("NEUROREPAIR_LAB_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Project registry is not configured.",
        )

    supplied = request.headers.get("X-NeuroRepair-Lab-Token", "")

    if not hmac.compare_digest(
        supplied.encode("utf-8"),
        expected.encode("utf-8"),
    ):

        raise HTTPException(
            status_code=401,
            detail="Project registry authorization required.",
        )


def build_project_router(registry: ProjectRegistry):

    router = APIRouter(
        prefix="/api/projects",
        tags=["Local Project Registry"],
    )

    @router.post("/register", status_code=201)
    async def register_project(
        request: Request,
        response: Response,
    ):

        require_token(request)

        content_type = request.headers.get(
            "content-type", ""
        ).split(";")[0].strip().lower()

        if content_type != "application/json":
            raise HTTPException(415, "JSON upload required.")

        body = bytearray()

        async for chunk in request.stream():

            if len(body) + len(chunk) > MAX_UPLOAD_BODY:
                raise HTTPException(413, "Project upload too large.")

            body.extend(chunk)

        try:

            upload = ProjectUpload.model_validate_json(bytes(body))

            files = [
                (
                    item.relative_path,
                    base64.b64decode(
                        item.content_base64,
                        validate=True,
                    ),
                )
                for item in upload.files
            ]

        except (ValidationError, ValueError, binascii.Error):

            raise HTTPException(
                422,
                "Invalid project upload.",
            ) from None

        try:

            info = await run_in_threadpool(
                registry.register,
                upload.name,
                files,
            )

        except DuplicateProjectError as error:

            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_PROJECT",
                    "message": str(error),
                    "existing_projects": [
                        asdict(project)
                        for project in error.existing_projects
                    ],
                },
                headers={"Cache-Control": "no-store"},
            ) from None

        except RegistryCapacityError as error:
            raise HTTPException(409, str(error)) from None

        except RegistryLimitError as error:
            raise HTTPException(413, str(error)) from None

        except RegistryError as error:
            raise HTTPException(422, str(error)) from None

        response.headers["Cache-Control"] = "no-store"

        return asdict(info)

    @router.post("/register-zip", status_code=201)
    async def register_archive(
        request: Request,
        response: Response,
    ):

        require_token(request)

        content_type = request.headers.get(
            "content-type", ""
        ).split(";")[0].strip().lower()

        if content_type != "application/json":
            raise HTTPException(415, "JSON upload required.")

        body = bytearray()

        async for chunk in request.stream():

            if len(body) + len(chunk) > MAX_UPLOAD_BODY:
                raise HTTPException(413, "ZIP upload too large.")

            body.extend(chunk)

        try:

            upload = ArchiveUpload.model_validate_json(bytes(body))

            data = base64.b64decode(
                upload.archive_base64,
                validate=True,
            )

        except (ValidationError, ValueError, binascii.Error):
            raise HTTPException(
                422, "Invalid ZIP upload."
            ) from None

        try:

            info = await run_in_threadpool(
                register_zip_project,
                registry,
                upload.name,
                data,
            )

        except DuplicateProjectError as error:

            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_PROJECT",
                    "message": str(error),
                    "existing_projects": [
                        asdict(project)
                        for project in error.existing_projects
                    ],
                },
                headers={"Cache-Control": "no-store"},
            ) from None

        except RegistryCapacityError as error:
            raise HTTPException(409, str(error)) from None

        except RegistryLimitError as error:
            raise HTTPException(413, str(error)) from None

        except RegistryError as error:
            raise HTTPException(422, str(error)) from None

        response.headers["Cache-Control"] = "no-store"

        return asdict(info)

    @router.get("")
    def list_projects(request: Request, response: Response):

        require_token(request)

        response.headers["Cache-Control"] = "no-store"

        return [
            asdict(project)
            for project in registry.list_projects()
        ]

    @router.get("/storage")
    def storage_status(
        request: Request,
        response: Response,
    ):

        require_token(request)

        response.headers["Cache-Control"] = "no-store"

        return {
            "storage_mode": registry.storage_mode,
            "execution_enabled": False,
        }

    @router.post("/{repository_id}/rename")
    async def rename_project(
        repository_id: str,
        request: Request,
        response: Response,
    ):

        require_token(request)

        if not re.fullmatch(r"[0-9a-f]{32}", repository_id):
            raise HTTPException(404, "Repository not found.")

        body = await read_management_body(request)

        try:

            data = ProjectRename.model_validate_json(body)

            info = await run_in_threadpool(
                registry.rename_project,
                repository_id,
                data.name,
            )

        except ProjectNotFoundError:

            raise HTTPException(
                404, "Repository not found."
            ) from None

        except (ValidationError, RegistryError):

            raise HTTPException(
                422, "Project could not be renamed."
            ) from None

        response.headers["Cache-Control"] = "no-store"

        return asdict(info)

    @router.post("/{repository_id}/delete")
    async def delete_project(
        repository_id: str,
        request: Request,
        response: Response,
    ):

        require_token(request)

        if not re.fullmatch(r"[0-9a-f]{32}", repository_id):
            raise HTTPException(404, "Repository not found.")

        body = await read_management_body(request)

        try:

            data = ProjectDeletion.model_validate_json(body)

            if data.confirm_repository_id != repository_id:
                raise HTTPException(
                    422, "Explicit project confirmation required."
                )

            await run_in_threadpool(
                registry.delete_project,
                repository_id,
            )

        except ProjectNotFoundError:

            raise HTTPException(
                404, "Repository not found."
            ) from None

        except (ValidationError, RegistryError):

            raise HTTPException(
                422, "Project could not be deleted."
            ) from None

        response.headers["Cache-Control"] = "no-store"

        return {
            "repository_id": repository_id,
            "deleted": True,
            "restart_required": True,
        }

    @router.get("/{repository_id}/files")
    def list_files(
        repository_id: str,
        request: Request,
        response: Response,
    ):

        require_token(request)

        try:
            files = registry.list_files(repository_id)

        except ProjectNotFoundError:
            raise HTTPException(404, "Repository not found.") from None

        response.headers["Cache-Control"] = "no-store"

        return [asdict(item) for item in files]

    return router
