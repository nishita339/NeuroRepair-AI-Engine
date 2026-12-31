import os

from pathlib import Path
from threading import Lock

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from conversation_api import require_lab_token

from ai_engine.exceptions import ProviderError

from ai_engine.repository.exceptions import (
    RepositoryError,
)

from ai_engine.bug_localization.schemas import (
    BugReport,
)

from ai_engine.repair.service import (
    RepairService,
)


REPAIR_LOCK = Lock()


class RepairRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    report: BugReport

    verify: bool = Field(
        strict=True,
    )


def repair_error(
    status_code: int,
    code: str,
    message: str,
):

    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "message": message,
        },
        headers={
            "Cache-Control": "no-store",
        },
    )


def build_repair_router(provider):

    router = APIRouter(
        prefix="/api/repository",
        tags=["Repair"],
        dependencies=[
            Depends(require_lab_token),
        ],
    )

    @router.post("/repair")
    def repair(request: RepairRequest):

        if os.getenv(
            "NEUROREPAIR_ENABLE_EXECUTION"
        ) != "1":

            raise repair_error(
                503,
                "EXECUTION_DISABLED",
                "Local repair execution is disabled.",
            )

        if not request.verify:

            raise repair_error(
                422,
                "VERIFICATION_REQUIRED",
                "Explicit execution verification is required.",
            )

        configured_root = os.getenv(
            "NEUROREPAIR_REPOSITORY_ROOT"
        )

        if not configured_root:

            raise repair_error(
                503,
                "REPOSITORY_NOT_CONFIGURED",
                "A trusted local repository must be configured.",
            )

        root = Path(configured_root)

        if not root.is_absolute():

            raise repair_error(
                503,
                "INVALID_REPOSITORY",
                "Repository configuration is invalid.",
            )

        try:

            root = root.resolve(strict=True)

            if not root.is_dir() or root == root.parent:
                raise ValueError("Invalid repository.")

        except (OSError, ValueError, RuntimeError):

            raise repair_error(
                503,
                "INVALID_REPOSITORY",
                "Repository configuration is invalid.",
            ) from None

        if not REPAIR_LOCK.acquire(blocking=False):

            raise repair_error(
                409,
                "REPAIR_BUSY",
                "Another repair is already running.",
            )

        try:

            service = RepairService(provider)

            result = service.repair(
                root,
                request.report,
            )

            return result.to_dict()

        except ProviderError as error:

            status_codes = {
                "REQUEST_TIMEOUT": 504,
                "SERVER_UNAVAILABLE": 503,
                "MODEL_OR_ENDPOINT_NOT_FOUND": 503,
            }

            raise repair_error(
                status_codes.get(error.code, 502),
                error.code,
                "Unable to generate an AI patch.",
            ) from None

        except RepositoryError:

            raise repair_error(
                422,
                "REPOSITORY_ANALYSIS_FAILED",
                "Unable to analyze the configured repository.",
            ) from None

        finally:

            REPAIR_LOCK.release()

    return router
