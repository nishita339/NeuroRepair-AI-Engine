"""Verified bounded source context for local reranking."""

import re

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor

from ai_engine.repository.exceptions import (
    RepositoryReadError,
    RepositoryLimitError,
)

from ai_engine.bug_localization.llm_reranking import (
    MAX_CANDIDATES,
    MAX_SNIPPET_CHARS,
)


MAX_DISCOVERY_FILES = 1024
MAX_AST_NODES = 400_000


def tokenize(value):

    return set(re.findall(
        r"[a-z0-9]+",
        value.casefold(),
    ))


def select_snippet(lines, start, end, terms):

    indexes = range(start - 1, end)

    anchor = max(
        indexes,
        key=lambda index: (
            len(tokenize(lines[index]) & terms),
            -index,
        ),
    )

    selected = []

    remaining = MAX_SNIPPET_CHARS

    for index in range(
        anchor,
        min(end, anchor + 8),
    ):

        if remaining <= 0:
            break

        line = lines[index][:remaining]

        selected.append(line)

        remaining -= len(line) + 1

    return {
        "source": "\n".join(selected),
        "snippet_start_line": anchor + 1,
        "snippet_end_line": anchor + len(selected),
    }


def build_candidate_context(
    repository_path,
    candidates,
    query_terms,
    *,
    kind="file",
):

    if kind not in {"file", "function"}:
        raise ValueError("Invalid candidate kind.")

    selected = candidates[:MAX_CANDIDATES]

    if not selected:
        return ()

    terms = tokenize(
        " ".join(query_terms)[:1000]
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
    extractor = SymbolExtractor()

    documents = {}
    symbol_indexes = {}

    nodes = 0

    contexts = []

    for candidate in selected:

        path = candidate["relative_path"]

        if path not in available:

            raise RepositoryReadError(
                "Candidate source unavailable."
            )

        if path not in documents:

            documents[path] = reader.read_file(
                repository_path,
                available[path],
            )

        document = documents[path]

        lines = document.content.splitlines()

        if not lines:

            raise RepositoryReadError(
                "Candidate source is empty."
            )

        start = 1
        end = len(lines)

        if kind == "function":

            if path not in symbol_indexes:

                parsed = parser.parse(document)

                nodes += parsed.node_count

                if nodes > MAX_AST_NODES:

                    raise RepositoryLimitError(
                        "Context AST budget exceeded."
                    )

                symbol_indexes[path] = (
                    extractor.extract(parsed)
                )

            matches = [
                symbol
                for symbol in symbol_indexes[path].symbols
                if symbol.kind in {
                    "function", "method"
                }
                and symbol.symbol_id
                == candidate["symbol_id"]
                and symbol.qualified_name
                == candidate["qualified_name"]
                and symbol.start_line
                == candidate["start_line"]
                and symbol.end_line
                == candidate["end_line"]
            ]

            if len(matches) != 1:

                raise RepositoryReadError(
                    "Candidate symbol identity mismatch."
                )

            start = matches[0].start_line
            end = matches[0].end_line

        if not 1 <= start <= end <= len(lines):

            raise RepositoryReadError(
                "Invalid source span."
            )

        snippet = select_snippet(
            lines,
            start,
            end,
            terms,
        )

        contexts.append({
            **candidate,
            **snippet,
            "source_sha256": document.sha256,
        })

    return tuple(contexts)
