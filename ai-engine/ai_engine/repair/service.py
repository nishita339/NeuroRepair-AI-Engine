from dataclasses import dataclass, asdict
from typing import Any

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.sandbox.verifier import (
    ExecutionVerifier,
    VerificationResult,
)


@dataclass(frozen=True)
class RepairResult:

    status: str
    reason: str
    proposal: Any
    verification: VerificationResult | None = None

    def to_dict(self):

        allowed_fields = (
            "status",
            "reason",
            "relative_path",
            "source_sha256",
            "symbol_id",
            "body_start_line",
            "body_end_line",
            "replacement",
            "diff",
            "changed_lines",
            "syntax_valid",
        )

        proposal = {
            name: getattr(self.proposal, name, None)
            for name in allowed_fields
        }

        return {
            "status": self.status,
            "reason": self.reason,
            "proposal": proposal,
            "execution_verified": (
                self.status == "verified"
                and self.verification is not None
                and self.verification.execution_verified
            ),
            "verification": (
                asdict(self.verification)
                if self.verification is not None
                else None
            ),
            "applied": False,
        }


class RepairService:

    def __init__(
        self,
        provider,
        proposer=None,
        verifier=None,
    ):

        self.proposer = (
            proposer
            if proposer is not None
            else PatchGenerationService(provider)
        )

        self.verifier = (
            verifier
            if verifier is not None
            else ExecutionVerifier()
        )

    def repair(self, root, report) -> RepairResult:

        proposal = self.proposer.propose(
            root,
            report,
        )

        if (
            proposal.status != "proposed"
            or not proposal.syntax_valid
        ):

            return RepairResult(
                status="not_proposed",
                reason=proposal.reason,
                proposal=proposal,
            )

        verification = self.verifier.verify(
            root,
            proposal,
        )

        status = verification.status

        if (
            status == "verified"
            and not verification.execution_verified
        ):
            status = "inconclusive"

        return RepairResult(
            status=status,
            reason=verification.reason,
            proposal=proposal,
            verification=verification,
        )
