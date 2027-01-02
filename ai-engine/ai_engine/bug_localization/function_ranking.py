"""Bounded hierarchical function localization."""

import math
import re

from collections import Counter
from dataclasses import dataclass

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
    SourceParseError,
)

from ai_engine.bug_localization.ranker import (
    FunctionCandidate,
)


MAX_FILES = 10
MAX_RESULTS = 10
MAX_DISCOVERY_FILES = 1024
MAX_AST_NODES = 400_000
MAX_FUNCTIONS = 4096
MAX_SPAN_CHARS = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FunctionRanking:
    functions: tuple[FunctionCandidate, ...]
    files_analyzed: int
    functions_examined: int
    skipped_files: tuple[str, ...]
    ast_nodes: int


def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.casefold(),
    )


def rank_functions(
    repository_path,
    ranked_paths,
    query_terms,
):

    paths = tuple(ranked_paths[:MAX_FILES])

    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate ranked paths.")

    terms = set(
        tokenize(" ".join(query_terms)[:1000])
    )

    if not paths or not terms:

        return FunctionRanking(
            functions=(),
            files_analyzed=0,
            functions_examined=0,
            skipped_files=(),
            ast_nodes=0,
        )

    inventory = RepositoryScanner(
        max_files=MAX_DISCOVERY_FILES
    ).scan(repository_path)

    available = {
        file.relative_path: file
        for file in inventory.files
    }

    reader = SourceReader()
    parser = PythonASTParser()
    extractor = SymbolExtractor()

    results = []

    skipped = []

    nodes = 0
    examined = 0
    analyzed = 0
    span_chars = 0

    for file_rank, path in enumerate(
        paths, start=1
    ):

        if path not in available:

            skipped.append(path)
            continue

        document = reader.read_file(
            repository_path,
            available[path],
        )

        try:

            parsed = parser.parse(document)

        except SourceParseError:

            skipped.append(path)
            continue

        nodes += parsed.node_count

        if nodes > MAX_AST_NODES:
            raise RepositoryLimitError(
                "Function ranking AST budget exceeded."
            )

        analyzed += 1

        symbols = extractor.extract(parsed)

        lines = document.content.splitlines()

        for symbol in symbols.symbols:

            if symbol.kind not in {
                "function", "method"
            }:
                continue

            examined += 1

            if examined > MAX_FUNCTIONS:
                raise RepositoryLimitError(
                    "Function candidate budget exceeded."
                )

            span = lines[
                symbol.start_line - 1:
                symbol.end_line
            ]

            span_chars += sum(
                len(line) + 1 for line in span
            )

            if span_chars > MAX_SPAN_CHARS:
                raise RepositoryLimitError(
                    "Function source budget exceeded."
                )

            body = "\n".join(span)

            name_terms = set(
                tokenize(symbol.qualified_name)
            )

            name_overlap = len(
                name_terms & terms
            )

            counts = Counter(tokenize(body))

            body_score = sum(
                min(3, math.log1p(counts[term]))
                for term in sorted(terms)
            )

            # Do not rank functions with no direct
            # lexical evidence using file prior alone.

            if not name_overlap and not body_score:
                continue

            reasons = ["hybrid_file_prior"]

            if name_overlap:
                reasons.append(
                    "function_name_match"
                )

            if body_score:
                reasons.append(
                    "function_source_match"
                )

            score = (
                4 * name_overlap
                + body_score
                + 1 / file_rank
            )

            results.append(
                FunctionCandidate(
                    symbol_id=symbol.symbol_id,
                    relative_path=path,
                    qualified_name=symbol.qualified_name,
                    start_line=symbol.start_line,
                    end_line=symbol.end_line,
                    score=round(score, 6),
                    reasons=tuple(reasons),
                )
            )

    results.sort(
        key=lambda item: (
            -item.score,
            item.relative_path,
            item.start_line,
            item.symbol_id,
        )
    )

    return FunctionRanking(
        functions=tuple(results[:MAX_RESULTS]),
        files_analyzed=analyzed,
        functions_examined=examined,
        skipped_files=tuple(skipped),
        ast_nodes=nodes,
    )
