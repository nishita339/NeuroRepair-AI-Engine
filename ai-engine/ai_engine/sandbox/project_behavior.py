"""Behavioral analysis of a validated, server-held patch."""

import hashlib

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.exceptions import RepositoryError

from ai_engine.patch_generation.validator import validate_patch
from ai_engine.patch_generation.target_selection import is_test_source

from ai_engine.sandbox.behavioral import (
    BehavioralResult,
    NumericCase,
    number,
    verify_numeric_behavior,
)


class BehavioralCaseRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    args: list[int | float] = Field(
        min_length=1,
        max_length=8,
    )

    expected: int | float

    @field_validator("args", mode="before")
    @classmethod
    def check_arguments(cls, values):

        if type(values) is not list:
            raise ValueError("Arguments must be a list.")

        for value in values:
            number(value)

        return values

    @field_validator("expected", mode="before")
    @classmethod
    def check_expected(cls, value):

        return number(value)


class BehavioralRequest(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    proposal_id: str = Field(
        pattern=r"^[0-9a-f]{32}$"
    )

    cases: list[BehavioralCaseRequest] = Field(
        min_length=2,
        max_length=32,
    )


def verify_project_proposal(root, proposal, cases):

    try:

        if (
            proposal.status != "proposed"
            or not proposal.syntax_valid
            or not proposal.relative_path
            or not proposal.source_sha256
            or not proposal.replacement
            or is_test_source(proposal.relative_path)
        ):

            return BehavioralResult(
                "inconclusive",
                "No eligible validated proposal."
            )

        inventory = RepositoryScanner(
            max_files=128
        ).scan(str(root))

        target_file = next(
            (
                file for file in inventory.files
                if file.relative_path == proposal.relative_path
            ),
            None,
        )

        if target_file is None:

            return BehavioralResult(
                "inconclusive",
                "Proposal target is unavailable."
            )

        document = SourceReader().read_file(
            str(root),
            target_file,
        )

        fingerprint = hashlib.sha256(
            document.content.encode("utf-8")
        ).hexdigest()

        if (
            document.sha256 != proposal.source_sha256
            or fingerprint != proposal.source_sha256
        ):

            return BehavioralResult(
                "inconclusive",
                "Original source fingerprint changed."
            )

        symbols = SymbolExtractor().extract(
            PythonASTParser().parse(document)
        )

        symbol = next(
            (
                item for item in symbols.symbols
                if item.symbol_id == proposal.symbol_id
            ),
            None,
        )

        if (
            symbol is None
            or symbol.qualified_name != symbol.name
        ):

            return BehavioralResult(
                "inconclusive",
                "Only top-level target functions are supported."
            )

        validated = validate_patch(
            source=document.content,
            relative_path=document.relative_path,
            name=symbol.name,
            definition_line=symbol.definition_line,
            column_offset=symbol.column_offset,
            replacement=proposal.replacement,
        )

        if (
            validated.diff != proposal.diff
            or validated.body_start_line
                != proposal.body_start_line
            or validated.body_end_line
                != proposal.body_end_line
            or validated.changed_lines != proposal.changed_lines
        ):

            return BehavioralResult(
                "inconclusive",
                "Stored patch validation mismatch."
            )

        lines = document.content.splitlines(
            keepends=True
        )

        patched = (
            "".join(
                lines[:validated.body_start_line - 1]
            )
            + validated.replacement
            + "".join(
                lines[validated.body_end_line:]
            )
        )

        numeric_cases = [
            NumericCase(tuple(case.args), case.expected)
            for case in cases
        ]

        return verify_numeric_behavior(
            document.content,
            patched,
            symbol.name,
            numeric_cases,
        )

    except (
        RepositoryError,
        ValueError,
        TypeError,
        OSError,
        UnicodeError,
        SyntaxError,
        RecursionError,
    ):

        return BehavioralResult(
            "inconclusive",
            "Unable to validate stored proposal."
        )
