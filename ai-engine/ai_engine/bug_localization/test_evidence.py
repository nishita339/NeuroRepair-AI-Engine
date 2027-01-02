"""Bounded test-guided lexical evidence extraction."""

import ast
import re
import sys

from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
    SourceParseError,
)


MAX_REFERENCE_FILES = 4
MAX_DISCOVERY_FILES = 1024
MAX_AST_NODES = 100_000
MAX_BASE_TERMS = 12
MAX_NEW_TERMS = 8

STOP_WORDS = frozenset({
    "test", "tests", "testing", "py", "python",
    "self", "cls", "assert", "assertion",
    "true", "false", "none", "return",
    "import", "from", "setup", "teardown",
    "pytest", "unittest", "mock", "patch",
    "fixture", "fixtures", "print", "len",
    "str", "int", "list", "dict", "set",
    "bool", "type", "object", "range",
    "format", "open", "close", "get", "setattr",
    "path", "file", "data", "result",
    "value", "error", "exception",
})


@dataclass(frozen=True, slots=True)
class EvidenceTerm:

    term: str
    score: int
    source_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TestEvidence:

    status: str

    base_terms: tuple[str, ...]

    expanded_terms: tuple[str, ...]

    additional_evidence: tuple[EvidenceTerm, ...]

    analyzed_paths: tuple[str, ...]

    skipped_paths: tuple[tuple[str, str], ...]

    ast_nodes: int


def tokenize(value):

    return [
        item for item in re.findall(
            r"[a-z0-9]+",
            value.casefold(),
        )
        if 2 <= len(item) <= 32
        and not item.isdigit()
    ]


def valid_test_path(value):

    if not value or "\\" in value:
        return False

    if not re.fullmatch(
        r"[A-Za-z0-9_./-]+", value
    ):
        return False

    if any(
        part in {"", ".", ".."}
        for part in value.split("/")
    ):
        return False

    path = PurePosixPath(value)

    name = path.name.casefold()

    if path.is_absolute():
        return False

    if path.suffix != ".py":
        return False

    if {
        part.casefold() for part in path.parts
    } & {"fixtures", "fixture", "data"}:
        return False

    return (
        name.startswith("test_")
        or name.startswith("tests_")
        or name.endswith("_test.py")
        or name in {"test.py", "tests.py"}
    )


def collect_signals(tree):

    imports = set()
    calls = set()

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            for item in node.names:

                root = item.name.split(".")[0]

                if root not in sys.stdlib_module_names:

                    imports.update(
                        tokenize(item.name)
                    )

        elif isinstance(node, ast.ImportFrom):

            module = node.module or ""

            root = module.split(".")[0]

            if (
                node.level == 0
                and root in sys.stdlib_module_names
            ):
                continue

            imports.update(tokenize(module))

            for item in node.names:

                imports.update(tokenize(item.name))

        elif isinstance(node, ast.Call):

            name = ""

            if isinstance(node.func, ast.Name):
                name = node.func.id

            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr

            if name.casefold().startswith(
                ("assert", "test_")
            ):
                continue

            calls.update(tokenize(name))

    return (
        imports - STOP_WORDS,
        calls - STOP_WORDS,
    )


def extract_test_evidence(
    repository_path,
    test_reference,
    base_terms,
):

    base = tuple(dict.fromkeys(
        tokenize(" ".join(base_terms)[:1000])
    ))[:MAX_BASE_TERMS]

    if not isinstance(test_reference, str):
        raise ValueError("Invalid test reference.")

    if len(test_reference) > 4096:
        raise RepositoryLimitError(
            "Test reference budget exceeded."
        )

    references = tuple(dict.fromkeys(
        item.strip()
        for item in test_reference.split(";")
        if item.strip()
    ))

    if len(references) > MAX_REFERENCE_FILES:
        raise RepositoryLimitError(
            "Test file budget exceeded."
        )

    inventory = RepositoryScanner(
        max_files=MAX_DISCOVERY_FILES
    ).scan(repository_path)

    available = {
        item.relative_path: item
        for item in inventory.files
    }

    reader = SourceReader()
    parser = PythonASTParser()

    scores = defaultdict(int)
    origins = defaultdict(set)

    analyzed = []
    skipped = []

    nodes = 0

    for reference in references:

        if not valid_test_path(reference):

            skipped.append((
                reference,
                "unsupported_reference",
            ))

            continue

        if reference not in available:

            skipped.append((
                reference,
                "unavailable_or_excluded",
            ))

            continue

        document = reader.read_file(
            repository_path,
            available[reference],
        )

        try:

            parsed = parser.parse(document)

        except SourceParseError:

            skipped.append((
                reference,
                "invalid_syntax",
            ))

            continue

        nodes += parsed.node_count

        if nodes > MAX_AST_NODES:
            raise RepositoryLimitError(
                "Test evidence AST budget exceeded."
            )

        analyzed.append(reference)

        imports, calls = collect_signals(
            parsed.tree
        )

        for values, weight in (
            (imports, 3),
            (calls, 2),
        ):

            for term in values:

                if term in base:
                    continue

                scores[term] += weight

                origins[term].add(reference)

    ranked = sorted(
        scores,
        key=lambda term: (
            -scores[term], term
        ),
    )[:MAX_NEW_TERMS]

    evidence = tuple(
        EvidenceTerm(
            term=term,
            score=scores[term],
            source_paths=tuple(sorted(
                origins[term]
            )),
        )
        for term in ranked
    )

    return TestEvidence(
        status="expanded" if ranked else (
            "no_additional_evidence"
        ),
        base_terms=base,
        expanded_terms=base + tuple(ranked),
        additional_evidence=evidence,
        analyzed_paths=tuple(analyzed),
        skipped_paths=tuple(skipped),
        ast_nodes=nodes,
    )
