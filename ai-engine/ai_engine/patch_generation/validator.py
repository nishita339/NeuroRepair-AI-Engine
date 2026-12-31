import ast
import json
import difflib

from dataclasses import dataclass, field


MAX_CHANGED_LINES = 12
MAX_REPLACEMENT_BYTES = 2048


class PatchValidationError(ValueError):
    pass


class PatchResponseFormatError(PatchValidationError):
    pass


@dataclass(frozen=True, slots=True)
class ValidatedPatch:

    diff: str = field(repr=False)

    replacement: str = field(repr=False)

    body_start_line: int

    body_end_line: int

    changed_lines: int


def decode_model_response(answer: str) -> str | None:

    def unique_keys(pairs):

        result = {}

        for key, value in pairs:

            if key in result:
                raise PatchValidationError(
                    "Duplicate JSON property."
                )

            result[key] = value

        return result

    answer = answer.strip()

    # Allow one complete JSON code fence, not arbitrary prose.
    if answer.startswith("```json\n") and answer.endswith("\n```"):

        answer = answer[len("```json\n"):-len("\n```")]

    if len(answer.encode("utf-8")) > 8192:
        raise PatchValidationError("Model response too large.")

    try:

        data = json.loads(
            answer,
            object_pairs_hook=unique_keys
        )

    except ValueError:

        raise PatchResponseFormatError(
            "Invalid model JSON."
        ) from None

    if (
        isinstance(data, dict)
        and set(data) == {"abstain"}
        and data["abstain"] is True
    ):
        return None

    if not isinstance(data, dict) or set(data) != {"replacement"}:

        raise PatchResponseFormatError(
            "Unexpected model response properties."
        )

    replacement = data["replacement"]

    if not isinstance(replacement, str):

        raise PatchResponseFormatError(
            "Replacement must be a string."
        )

    return replacement


def find_function(
    tree: ast.Module,
    name: str,
    definition_line: int,
    column_offset: int,
):

    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and node.name == name
        and node.lineno == definition_line
        and node.col_offset == column_offset
    ]

    if len(matches) != 1:
        raise PatchValidationError(
            "Unable to identify exact target function."
        )

    return matches[0]


def parse_source(source: str):

    try:

        return ast.parse(source)

    except (SyntaxError, ValueError, RecursionError):

        raise PatchValidationError(
            "Unable to parse Python source."
        ) from None


def get_body_range(
    source: str,
    name: str,
    definition_line: int,
    column_offset: int,
) -> tuple[int, int]:

    tree = parse_source(source)

    target = find_function(
        tree,
        name,
        definition_line,
        column_offset
    )

    first_statement = target.body[0]

    start = min(
        [
            first_statement.lineno,
            *[
                item.lineno
                for item in getattr(
                    first_statement,
                    "decorator_list",
                    []
                )
            ]
        ]
    )

    end = target.end_lineno

    if start <= definition_line or end is None:

        raise PatchValidationError(
            "Single-line function patches are unsupported."
        )

    # Reject bodies beginning on a multiline signature's
    # closing line, because replacement could alter the header.
    if source.splitlines()[start - 1].lstrip().startswith(
        (")", "]", "}")
    ):
        raise PatchValidationError(
            "Unsupported function body layout."
        )

    return start, end


def validate_patch(
    source: str,
    relative_path: str,
    name: str,
    definition_line: int,
    column_offset: int,
    replacement: str,
) -> ValidatedPatch:

    if (
        not relative_path.endswith(".py")
        or relative_path.startswith("/")
        or "\\" in relative_path
        or ".." in relative_path.split("/")
        or any(ord(char) < 32 for char in relative_path)
    ):

        raise PatchValidationError(
            "Invalid source path."
        )

    if "\r" in source or not source.endswith("\n"):

        raise PatchValidationError(
            "Only newline-terminated LF source is supported."
        )

    if (
        not replacement.strip()
        or "\x00" in replacement
        or "\r" in replacement
    ):

        raise PatchValidationError(
            "Invalid patch replacement."
        )

    if not replacement.endswith("\n"):
        replacement += "\n"

    if len(replacement.encode("utf-8")) > MAX_REPLACEMENT_BYTES:
        raise PatchValidationError(
            "Replacement exceeds size limit."
        )

    start, end = get_body_range(
        source,
        name,
        definition_line,
        column_offset
    )

    original_lines = source.splitlines(keepends=True)

    old_body = original_lines[start - 1:end]

    new_body = replacement.splitlines(keepends=True)

    matcher = difflib.SequenceMatcher(
        a=old_body,
        b=new_body,
        autojunk=False
    )

    changed = sum(
        (i2 - i1) + (j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )

    if changed == 0:
        raise PatchValidationError("No change proposed.")

    if changed > MAX_CHANGED_LINES:

        raise PatchValidationError(
            "Patch exceeds changed-line limit."
        )

    updated = "".join(
        original_lines[:start - 1]
        + new_body
        + original_lines[end:]
    )

    old_tree = parse_source(source)
    new_tree = parse_source(updated)

    old_target = find_function(
        old_tree,
        name,
        definition_line,
        column_offset
    )

    new_target = find_function(
        new_tree,
        name,
        definition_line,
        column_offset
    )

    # Remove the target body from both ASTs.
    # Everything outside that body must remain identical.
    old_target.body = [ast.Pass()]
    new_target.body = [ast.Pass()]

    if (
        ast.dump(old_tree, include_attributes=False)
        != ast.dump(new_tree, include_attributes=False)
    ):

        raise PatchValidationError(
            "Patch modifies code outside target body."
        )

    try:

        # Compilation does not execute Python code.
        compile(updated, "<proposed-patch>", "exec")

    except (SyntaxError, ValueError, RecursionError):

        raise PatchValidationError(
            "Proposed source failed compilation."
        ) from None

    diff = "".join(
        difflib.unified_diff(
            original_lines,
            updated.splitlines(keepends=True),
            fromfile=f"a/{relative_path}",
            tofile=f"b/{relative_path}",
            lineterm="\n"
        )
    )

    return ValidatedPatch(
        diff=diff,
        replacement=replacement,
        body_start_line=start,
        body_end_line=end,
        changed_lines=changed
    )
