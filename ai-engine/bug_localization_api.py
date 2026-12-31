import os

from pathlib import Path
from threading import Lock
from dataclasses import asdict

from fastapi import APIRouter, Depends

from conversation_api import require_lab_token
from repository_api import api_error, resolve_registered_root

from ai_engine.repository.project_registry import ProjectRegistry

from ai_engine.exceptions import ProviderError
from ai_engine.providers.base import BaseModelProvider

from ai_engine.repository.exceptions import (
    RepositoryError,
    RepositoryLimitError,
    RepositoryIndexError,
)

from ai_engine.conversation.exceptions import ContextBudgetError

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.service import (
    BugLocalizationService,
)


class BugLocalizationRequest(BugReport):

    explain: bool = False
    use_history: bool = True


def build_bug_localization_router(
    provider: BaseModelProvider,
    registry: ProjectRegistry | None = None,
) -> APIRouter:

    router = APIRouter(
        prefix="/api/repository",
        tags=["Bug Localization"],
        dependencies=[Depends(require_lab_token)],
    )

    service = BugLocalizationService(provider)

    lock = Lock()

    @router.post("/localize")
    def localize_bug(request: BugLocalizationRequest):

        configured_root = os.getenv(
            "NEUROREPAIR_REPOSITORY_ROOT"
        )

        if not configured_root:

            raise api_error(
                503,
                "REPOSITORY_NOT_CONFIGURED",
                "Repository is not configured."
            )

        root = Path(configured_root)

        if not root.is_absolute() or not root.is_dir():

            raise api_error(
                503,
                "REPOSITORY_UNAVAILABLE",
                "Repository is unavailable."
            )

        return localize_root(root, request)

    @router.post("/projects/{repository_id}/localize")
    def localize_registered_project(
        repository_id: str,
        request: BugLocalizationRequest,
    ):

        root = resolve_registered_root(
            registry,
            repository_id,
        )

        return localize_root(
            root,
            request.model_copy(
                update={"use_history": False}
            ),
        )

    def localize_root(
        root: Path,
        request: BugLocalizationRequest,
    ):

        if not lock.acquire(blocking=False):

            raise api_error(
                409,
                "LOCALIZATION_BUSY",
                "Another localization request is running."
            )

        try:

            report = BugReport(
                **request.model_dump(
                    exclude={"explain", "use_history"}
                )
            )

            analysis = service.analyze(
                str(root),
                report,
                explain=request.explain,
                use_history=request.use_history
            )

            explanation = None

            if analysis.explanation is not None:

                item = analysis.explanation

                explanation = {
                    "answer": item.answer,
                    "evidence": [
                        asdict(reference)
                        for reference in item.evidence
                    ],
                    "cited_evidence_ids": list(
                        item.cited_evidence_ids
                    ),
                    "context_bytes": item.context_bytes,
                    "numeric_claim_checks": [
                        asdict(check)
                        for check in getattr(
                            item,
                            "numeric_claim_checks",
                            (),
                        )
                    ],
                }

                if item.model_result is not None:

                    explanation["metrics"] = {
                        "input_tokens": (
                            item.model_result.input_tokens
                        ),
                        "output_tokens": (
                            item.model_result.output_tokens
                        ),
                        "total_time": (
                            item.model_result.total_time
                        ),
                    }

            return {
                **asdict(analysis.localization),
                "history": [
                    asdict(item)
                    for item in analysis.history
                ],
                "explanation": explanation,
                "diagnosis_verified": False,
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
                "Unable to analyse repository."
            ) from None

        except ContextBudgetError:

            raise api_error(
                422,
                "CONTEXT_BUDGET_EXCEEDED",
                "Request exceeds context budget."
            ) from None

        except ValueError:

            raise api_error(
                422,
                "INVALID_BUG_REPORT",
                "Unable to process the bug report."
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
                "Unable to generate bug explanation."
            ) from None

        finally:

            lock.release()

    return router
