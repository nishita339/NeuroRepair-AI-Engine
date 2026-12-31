"""Conservative symbolic synthesis for numeric output bounds.

Produces at most one statically validated candidate.
Expected outputs originate from reviewed numeric cases.

No arbitrary execution, model inference or patch application.
"""

import ast
import hashlib
import textwrap

from dataclasses import replace

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.exceptions import RepositoryError

from ai_engine.patch_generation.validator import (
    validate_patch,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.repair_feedback import (
    RepairFeedback,
    build_repair_feedback,
)

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.adaptive_repair import (
    validate_candidate,
    candidate_identity,
    freeze_cases,
)


def select_upper_bound(parameters, feedback):

    eligible = []

    for index, parameter in enumerate(parameters):

        lower_failure = False
        upper_failure = False
        compatible = True

        for row in feedback.cases:

            if (
                len(row.args) != len(parameters)
                or row.candidate_actual is None
            ):
                compatible = False
                break

            upper = row.args[index]
            expected = row.expected
            actual = row.candidate_actual

            if not 0 <= expected <= upper:
                compatible = False
                break

            if row.candidate_passed:
                continue

            if actual < 0 and expected == 0:

                lower_failure = True

            elif actual > upper and expected == upper:

                upper_failure = True

            else:

                compatible = False
                break

        if (
            compatible
            and lower_failure
            and upper_failure
        ):

            eligible.append(parameter)

    if len(eligible) != 1:
        return None

    return eligible[0]


def synthesize_project_patch(
    repository_path,
    proposal,
    feedback,
):

    try:

        validate_candidate(proposal)

        if type(feedback) is not RepairFeedback:
            return None

        cases = freeze_cases(
            tuple(
                NumericCase(row.args, row.expected)
                for row in feedback.cases
            )
        )

        # Reproduce server-held behavioral evidence.

        verification = verify_project_proposal(
            repository_path,
            proposal,
            cases,
        )

        actual_feedback = build_repair_feedback(
            cases,
            verification,
        )

        if (
            actual_feedback is None
            or actual_feedback != feedback
        ):
            return None

        inventory = RepositoryScanner(
            max_files=128,
        ).scan(str(repository_path))

        target_file = next(
            (
                file for file in inventory.files
                if file.relative_path == proposal.relative_path
            ),
            None,
        )

        if target_file is None:
            return None

        document = SourceReader().read_file(
            str(repository_path),
            target_file,
        )

        source = document.content

        fingerprint = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()

        if (
            fingerprint != proposal.source_sha256
            or document.sha256 != proposal.source_sha256
        ):
            return None

        symbols = SymbolExtractor().extract(
            PythonASTParser().parse(document)
        )

        target = next(
            (
                symbol for symbol in symbols.symbols
                if symbol.symbol_id == proposal.symbol_id
            ),
            None,
        )

        if (
            target is None
            or target.name != proposal.target_function
            or target.qualified_name != target.name
        ):
            return None

        original_tree = ast.parse(source)

        functions = [
            node
            for node in original_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == target.name
            and node.lineno == target.definition_line
            and node.col_offset == target.column_offset
        ]

        if len(functions) != 1:
            return None

        arguments = functions[0].args

        if (
            arguments.vararg is not None
            or arguments.kwarg is not None
            or arguments.kwonlyargs
        ):
            return None

        parameters = [
            arg.arg
            for arg in (
                arguments.posonlyargs
                + arguments.args
            )
        ]

        candidate_tree = ast.parse(
            textwrap.dedent(proposal.replacement)
        )

        # Support one numeric return expression only.

        if (
            len(candidate_tree.body) != 1
            or not isinstance(
                candidate_tree.body[0],
                ast.Return,
            )
            or candidate_tree.body[0].value is None
        ):
            return None

        upper = select_upper_bound(
            parameters,
            actual_feedback,
        )

        if upper is None:
            return None

        expression = ast.unparse(
            candidate_tree.body[0].value
        )

        body = (
            f"    if ({expression}) < 0:\n"
            f"        return 0\n"
            f"    if ({expression}) > {upper}:\n"
            f"        return {upper}\n"
            f"    return {expression}\n"
        )

        validated = validate_patch(
            source=source,
            relative_path=document.relative_path,
            name=target.name,
            definition_line=target.definition_line,
            column_offset=target.column_offset,
            replacement=body,
        )

        candidate = replace(
            proposal,
            reason=(
                "Symbolic output-bound candidate passed "
                "static validation."
            ),
            normalization_applied=False,
            normalization_input_sha256=None,
            replacement=validated.replacement,
            diff=validated.diff,
            changed_lines=validated.changed_lines,
            body_start_line=validated.body_start_line,
            body_end_line=validated.body_end_line,
            syntax_valid=True,
            execution_verified=False,
        )

        validate_candidate(candidate)

        if (
            candidate_identity(candidate)
            != candidate_identity(proposal)
            or candidate.diff == proposal.diff
        ):
            return None

        return candidate

    except (
        RepositoryError,
        ValueError,
        TypeError,
        OSError,
        SyntaxError,
        UnicodeError,
        RecursionError,
    ):

        return None
