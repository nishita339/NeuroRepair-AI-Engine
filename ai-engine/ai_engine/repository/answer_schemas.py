from dataclasses import dataclass

from ai_engine.schemas import ChatResult

from ai_engine.repository.reasoning_audit import (
    NumericClaimAudit,
)


@dataclass(frozen=True, slots=True)
class EvidenceReference:

    evidence_id: str

    relative_path: str

    start_line: int
    end_line: int

    reason: str


@dataclass(frozen=True, slots=True)
class RepositoryAnswer:

    answer: str

    evidence: tuple[EvidenceReference, ...]

    cited_evidence_ids: tuple[str, ...]

    context_bytes: int
    selected_context_budget: int

    model_result: ChatResult | None

    numeric_claim_checks: tuple[NumericClaimAudit, ...] = ()
