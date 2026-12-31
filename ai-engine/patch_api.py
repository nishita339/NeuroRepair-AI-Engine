import os
import uuid

from pathlib import Path
from threading import Lock
from dataclasses import asdict

from fastapi import APIRouter, Depends
from pydantic import field_validator

from ai_engine.sandbox.behavioral import (
    NumericCase,
    UnsupportedBehavior,
)

from ai_engine.sandbox.adaptive_repair import (
    freeze_cases,
    run_adaptive_repair,
)

from ai_engine.patch_generation.refinement import (
    refine_project_patch,
)

from ai_engine.sandbox.symbolic_repair import (
    synthesize_project_patch,
)

from conversation_api import require_lab_token
from repository_api import api_error, resolve_registered_root

from ai_engine.repository.project_registry import (
    ProjectRegistry,
    MAX_PROJECTS,
)

from ai_engine.sandbox.project_behavior import (
    BehavioralRequest,
    verify_project_proposal,
)

from ai_engine.providers.base import BaseModelProvider
from ai_engine.exceptions import ProviderError

from ai_engine.repository.exceptions import (
    RepositoryError,
    RepositoryLimitError,
    RepositoryIndexError,
)

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)


class AdaptiveRepairRequest(BehavioralRequest):

    confirmed: bool

    @field_validator("confirmed", mode="before")
    @classmethod
    def require_confirmation(cls, value):

        if value is not True:
            raise ValueError(
                "Explicit review confirmation required."
            )

        return value


def build_patch_router(
    provider: BaseModelProvider,
    registry: ProjectRegistry | None = None,
) -> APIRouter:

    router = APIRouter(
        prefix="/api/repository",
        tags=["Patch Generation"],
        dependencies=[Depends(require_lab_token)],
    )

    service = PatchGenerationService(provider)
    lock = Lock()

    # Latest proposal per registered project.
    # Session-only storage, bounded by registry capacity.
    proposals = {}

    # One adaptive run per proposal during this server session.
    adaptive_used = set()

    @router.post("/propose-patch")
    def propose_patch(report: BugReport):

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

        return propose_root(root, report)

    @router.post("/projects/{repository_id}/propose-patch")
    def propose_registered_patch(
        repository_id: str,
        report: BugReport,
    ):

        root = resolve_registered_root(
            registry,
            repository_id,
        )

        return propose_root(root, report, repository_id)

    @router.post("/projects/{repository_id}/verify-behavior")
    def verify_registered_behavior(
        repository_id: str,
        request: BehavioralRequest,
    ):

        root = resolve_registered_root(
            registry,
            repository_id,
        )

        if not lock.acquire(blocking=False):
            raise api_error(
                409,
                "PATCH_BUSY",
                "Another patch request is running."
            )

        try:

            stored = proposals.get(repository_id)

            if (
                stored is None
                or stored[0] != request.proposal_id
            ):
                raise api_error(
                    404,
                    "PROPOSAL_NOT_FOUND",
                    "Generate a new project patch first."
                )

            proposal_id, proposal = stored

            result = verify_project_proposal(
                root,
                proposal,
                request.cases,
            )

            return {
                **asdict(result),
                "repository_id": repository_id,
                "proposal_id": proposal_id,
                "relative_path": proposal.relative_path,
                "source_sha256": proposal.source_sha256,
            }

        finally:
            lock.release()

    @router.post("/projects/{repository_id}/adaptive-repair")
    def adaptive_registered_repair(
        repository_id: str,
        request: AdaptiveRepairRequest,
    ):

        root = resolve_registered_root(
            registry,
            repository_id,
        )

        if not lock.acquire(blocking=False):

            raise api_error(
                409,
                "PATCH_BUSY",
                "Another patch request is running.",
            )

        try:

            stored = proposals.get(repository_id)

            if (
                stored is None
                or stored[0] != request.proposal_id
            ):

                raise api_error(
                    404,
                    "PROPOSAL_NOT_FOUND",
                    "Generate a new project patch first.",
                )

            proposal_id, proposal = stored

            fixed_cases = freeze_cases(
                tuple(
                    NumericCase(
                        tuple(case.args),
                        case.expected,
                    )
                    for case in request.cases
                )
            )

            # Retain only markers for currently stored proposals.
            adaptive_used.intersection_update(
                value[0] for value in proposals.values()
            )

            if proposal_id in adaptive_used:

                raise api_error(
                    409,
                    "ADAPTIVE_RUN_USED",
                    "Generate a fresh proposal for another adaptive run.",
                )

            # Consume the run before invoking any model.
            adaptive_used.add(proposal_id)

            def verify(candidate, cases):

                return verify_project_proposal(
                    root,
                    candidate,
                    cases,
                )

            def refine(candidate, feedback):

                return refine_project_patch(
                    provider,
                    root,
                    candidate,
                    feedback,
                )

            def symbolic(candidate, feedback):

                return synthesize_project_patch(
                    root,
                    candidate,
                    feedback,
                )

            result = run_adaptive_repair(
                proposal,
                fixed_cases,
                verify,
                refine,
                symbolic=symbolic,
            )

            # Reject results if the project was removed meanwhile.
            current_root = resolve_registered_root(
                registry,
                repository_id,
            )

            if current_root != root:

                raise api_error(
                    409,
                    "PROJECT_CHANGED",
                    "Project snapshot changed.",
                )

            attempts = []

            for attempt in result.attempts:

                candidate = attempt.proposal

                attempts.append({
                    "attempt": attempt.attempt,
                    "origin": attempt.origin,
                    "relative_path": candidate.relative_path,
                    "source_sha256": candidate.source_sha256,
                    "diff": candidate.diff,
                    "changed_lines": candidate.changed_lines,
                    "syntax_valid": candidate.syntax_valid,
                    "verification": asdict(attempt.verification),
                })

            return {
                "repository_id": repository_id,
                "proposal_id": proposal_id,
                "relative_path": proposal.relative_path,
                "source_sha256": proposal.source_sha256,
                "target_function": proposal.target_function,
                "status": result.status,
                "reason": result.reason,
                "refinement_requests": result.refinement_requests,
                "symbolic_requests": result.symbolic_requests,
                "behavior_checks_passed": result.behavior_checks_passed,
                "execution_verified": False,
                "applied": False,
                "cases": [
                    asdict(case) for case in fixed_cases
                ],
                "attempts": attempts,
            }

        except UnsupportedBehavior:

            raise api_error(
                422,
                "INVALID_ADAPTIVE_CASES",
                "Invalid cases or unsupported adaptive repair target.",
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
                "Adaptive refinement failed. Generate a fresh proposal.",
            ) from None

        finally:

            lock.release()

    def propose_root(
        root: Path,
        report: BugReport,
        repository_id: str | None = None,
    ):

        if not lock.acquire(blocking=False):

            raise api_error(
                409,
                "PATCH_BUSY",
                "Another patch request is running."
            )

        try:

            if repository_id is not None:
                proposals.pop(repository_id, None)

            proposal = service.propose(
                str(root),
                report
            )

            result = asdict(proposal)

            target_function = result.pop(
                "target_function", None
            )

            requirements = result.pop(
                "requirement_extraction", None
            )

            if (
                repository_id is not None
                and proposal.status == "proposed"
                and proposal.syntax_valid
            ):

                if len(proposals) >= MAX_PROJECTS:
                    del proposals[next(iter(proposals))]

                proposal_id = uuid.uuid4().hex

                proposals[repository_id] = (
                    proposal_id,
                    proposal,
                )

                result["proposal_id"] = proposal_id

                if requirements is not None:

                    result["requirement_review"] = {
                        **requirements,
                        "repository_id": repository_id,
                        "proposal_id": proposal_id,
                        "target_function": target_function,
                        "relative_path": proposal.relative_path,
                        "source_sha256": proposal.source_sha256,
                    }

            return result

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

        except (RepositoryError, ValueError):

            raise api_error(
                422,
                "PATCH_ANALYSIS_ERROR",
                "Unable to analyse the requested bug."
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
                "Unable to generate proposed patch."
            ) from None

        finally:

            lock.release()

    return router
