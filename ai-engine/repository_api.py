import os
import re

from fastapi import Response
from ai_engine.repository.project_registry import (
    ProjectRegistry,
    ProjectNotFoundError,
)

from pathlib import Path
from threading import Lock
from dataclasses import asdict

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from conversation_api import require_lab_token

from ai_engine.providers.base import BaseModelProvider
from ai_engine.exceptions import ProviderError

from ai_engine.conversation.exceptions import (
    ContextBudgetError,
)

from ai_engine.repository.service import (
    RepositoryAnalysisService,
)

from ai_engine.repository.exceptions import (
    RepositoryError,
    RepositoryLimitError,
    RepositoryIndexError,
)


class RepositoryAnalysisRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Question cannot be empty.")

        return value


def api_error(
    status_code: int,
    code: str,
    message: str,
) -> HTTPException:

    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "message": message
        },
        headers={
            "Cache-Control": "no-store"
        }
    )


def resolve_registered_root(
    registry: ProjectRegistry | None,
    repository_id: str,
) -> Path:

    if registry is None:
        raise api_error(
            503,
            "PROJECT_REGISTRY_UNAVAILABLE",
            "Project registry unavailable."
        )

    if not re.fullmatch(r"[0-9a-f]{32}", repository_id):
        raise api_error(
            404, "PROJECT_NOT_FOUND", "Repository not found."
        )

    try:
        return registry.root_for_analysis(repository_id)
    except ProjectNotFoundError:
        raise api_error(
            404,
            "PROJECT_NOT_FOUND",
            "Repository not found. Import the project again."
        ) from None


def build_repository_router(
    provider: BaseModelProvider,
    registry: ProjectRegistry | None = None,
) -> APIRouter:

    router = APIRouter(
        prefix="/api/repository",
        tags=["Repository Intelligence"],
        dependencies=[Depends(require_lab_token)],
    )

    service = RepositoryAnalysisService(provider)

    analysis_lock = Lock()

    @router.post("/analyze")
    def analyze_repository(
        request: RepositoryAnalysisRequest,
    ):

        configured_root = os.getenv(
            "NEUROREPAIR_REPOSITORY_ROOT"
        )

        if not configured_root:

            raise api_error(
                503,
                "REPOSITORY_NOT_CONFIGURED",
                "Repository analysis is not configured."
            )

        root = Path(configured_root)

        if not root.is_absolute() or not root.is_dir():

            raise api_error(
                503,
                "REPOSITORY_UNAVAILABLE",
                "Configured repository is unavailable."
            )

        return analyze_root(root, request)

    @router.post("/projects/{repository_id}/analyze")
    def analyze_registered_project(
        repository_id: str,
        request: RepositoryAnalysisRequest,
        response: Response,
    ):

        if registry is None:
            raise api_error(
                503,
                "PROJECT_REGISTRY_UNAVAILABLE",
                "Project registry unavailable."
            )

        if not re.fullmatch(r"[0-9a-f]{32}", repository_id):
            raise api_error(
                404, "PROJECT_NOT_FOUND", "Repository not found."
            )

        try:
            root = registry.root_for_analysis(repository_id)
        except ProjectNotFoundError:
            raise api_error(
                404,
                "PROJECT_NOT_FOUND",
                "Repository not found. Import the project again."
            ) from None

        response.headers["Cache-Control"] = "no-store"

        return analyze_root(root, request)

    def analyze_root(
        root: Path,
        request: RepositoryAnalysisRequest,
    ):

        if not analysis_lock.acquire(blocking=False):

            raise api_error(
                409,
                "REPOSITORY_BUSY",
                "Another repository analysis is running."
            )

        try:

            result = service.analyze(
                repository_path=str(root),
                question=request.question
            )

            metrics = None

            if result.model_result is not None:

                model = result.model_result

                metrics = {
                    "model": model.model,
                    "input_tokens": model.input_tokens,
                    "output_tokens": model.output_tokens,
                    "total_time": model.total_time,
                }

            return {
                "answer": result.answer,
                "evidence": [
                    asdict(reference)
                    for reference in result.evidence
                ],
                "cited_evidence_ids": list(
                    result.cited_evidence_ids
                ),
                "context_bytes": result.context_bytes,
                "numeric_claim_checks": [
                    asdict(check)
                    for check in getattr(
                        result,
                        "numeric_claim_checks",
                        (),
                    )
                ],
                "selected_context_budget": (
                    result.selected_context_budget
                ),
                "metrics": metrics,
            }

        except RepositoryLimitError:

            raise api_error(
                413,
                "REPOSITORY_LIMIT_EXCEEDED",
                "Repository exceeds analysis limits."
            ) from None

        except RepositoryIndexError:

            raise api_error(
                500,
                "REPOSITORY_INDEX_ERROR",
                "Unable to build repository index."
            ) from None

        except RepositoryError:

            raise api_error(
                422,
                "REPOSITORY_ANALYSIS_ERROR",
                "Unable to analyse the repository."
            ) from None

        except ContextBudgetError:

            raise api_error(
                422,
                "CONTEXT_BUDGET_EXCEEDED",
                "Question exceeds the context budget."
            ) from None

        except ProviderError as error:

            status_codes = {
                "REQUEST_TIMEOUT": 504,
                "SERVER_UNAVAILABLE": 503,
                "MODEL_OR_ENDPOINT_NOT_FOUND": 503,
            }

            raise api_error(
                status_codes.get(error.code, 502),
                error.code,
                "Unable to generate a repository answer."
            ) from None

        finally:

            analysis_lock.release()

    return router