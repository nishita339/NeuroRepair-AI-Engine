from collections import defaultdict
from dataclasses import dataclass

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.evidence import (
    BugEvidenceExtractor,
)

from ai_engine.repository.indexer import RepositoryIndex

from ai_engine.repository.symbol_schemas import SymbolIndex

from ai_engine.repository.dependency_schemas import (
    DependencyGraph,
)


@dataclass(frozen=True, slots=True)
class FileCandidate:

    relative_path: str
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FunctionCandidate:

    symbol_id: str
    relative_path: str
    qualified_name: str
    start_line: int
    end_line: int
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LocalizationResult:

    exception_type: str | None
    matched_frames: int
    files: tuple[FileCandidate, ...]
    functions: tuple[FunctionCandidate, ...]


class BugLocalizer:
    """Read-only heuristic bug localization."""

    SEARCH_LIMIT = 25
    MAX_RESULTS = 10
    MAX_GRAPH_SEEDS = 3

    @staticmethod
    def match_reported_path(
        reported_path: str,
        repository_paths: set[str],
    ) -> str | None:

        normalized = reported_path.replace("\\", "/")

        # Do not resolve or access traceback paths.
        if normalized.startswith("<"):
            return None

        parts = normalized.split("/")

        if ".." in parts:
            return None

        while normalized.startswith("./"):
            normalized = normalized[2:]

        if normalized in repository_paths:
            return normalized

        matches = [
            path
            for path in repository_paths
            if normalized.endswith("/" + path)
        ]

        if not matches:
            return None

        longest = max(
            len(path.split("/"))
            for path in matches
        )

        best = [
            path for path in matches
            if len(path.split("/")) == longest
        ]

        if len(best) != 1:
            return None

        return best[0]

    def localize(
        self,
        index: RepositoryIndex,
        report: BugReport,
        symbol_indexes: list[SymbolIndex],
        graph: DependencyGraph,
    ) -> LocalizationResult:

        evidence = BugEvidenceExtractor().extract(report)

        repository_paths = {
            item.relative_path
            for item in symbol_indexes
        }

        symbols = {
            symbol.symbol_id: symbol
            for item in symbol_indexes
            for symbol in item.symbols
            if symbol.kind in {"function", "method"}
        }

        symbols_by_path = defaultdict(list)

        for symbol in symbols.values():
            symbols_by_path[symbol.relative_path].append(
                symbol
            )

        file_scores = defaultdict(float)
        file_reasons = defaultdict(set)

        function_scores = defaultdict(float)
        function_reasons = defaultdict(set)

        # Signal 1: BM25 file retrieval.
        file_hits = index.search_files(
            evidence.query,
            limit=self.SEARCH_LIMIT
        )

        for rank, hit in enumerate(file_hits, start=1):

            file_scores[hit.relative_path] += 2.0 / rank

            file_reasons[hit.relative_path].add(
                "lexical_file_match"
            )

        # Signal 2: BM25 symbol retrieval.
        symbol_hits = index.search_symbols(
            evidence.query,
            limit=self.SEARCH_LIMIT
        )

        best_symbol_rank = {}

        for rank, hit in enumerate(symbol_hits, start=1):

            best_symbol_rank.setdefault(
                hit.relative_path,
                rank
            )

            if hit.symbol_id in symbols:

                function_scores[hit.symbol_id] += 3.0 / rank

                function_reasons[hit.symbol_id].add(
                    "lexical_symbol_match"
                )

        for path, rank in best_symbol_rank.items():

            file_scores[path] += 3.0 / rank

            file_reasons[path].add(
                "lexical_symbol_match"
            )

        # Signal 3: Direct stack trace evidence.
        stack_file_scores = {}
        stack_function_scores = {}

        matched_frames = 0
        frames = evidence.traceback.frames

        for position, frame in enumerate(frames):

            path = self.match_reported_path(
                frame.reported_path,
                repository_paths
            )

            if path is None:
                continue

            matched_frames += 1

            weight = 8.0 + (
                4.0 * (position + 1) / len(frames)
            )

            stack_file_scores[path] = max(
                stack_file_scores.get(path, 0.0),
                weight
            )

            file_reasons[path].add("stack_trace_match")

            containing = [
                symbol
                for symbol in symbols_by_path[path]
                if (
                    symbol.start_line
                    <= frame.line_number
                    <= symbol.end_line
                )
            ]

            if containing:

                # Prefer the most specific enclosing function.
                containing.sort(
                    key=lambda symbol: (
                        symbol.name != frame.function_name,
                        symbol.end_line - symbol.start_line,
                        symbol.start_line,
                        symbol.symbol_id,
                    )
                )

                selected = containing[0]

                key = selected.symbol_id

                stack_function_scores[key] = max(
                    stack_function_scores.get(key, 0.0),
                    weight
                )

                function_reasons[key].add(
                    "stack_trace_line_match"
                )

            elif frame.function_name:

                matching_names = [
                    symbol
                    for symbol in symbols_by_path[path]
                    if symbol.name == frame.function_name
                ]

                if len(matching_names) == 1:

                    selected = matching_names[0]

                    key = selected.symbol_id

                    stack_function_scores[key] = max(
                        stack_function_scores.get(key, 0.0),
                        4.0
                    )

                    function_reasons[key].add(
                        "stack_trace_name_match"
                    )

        # Use maximum stack weight to avoid repeated recursive
        # frames artificially inflating the score.
        for path, score in stack_file_scores.items():
            file_scores[path] += score

        for key, score in stack_function_scores.items():
            function_scores[key] += score

        # Signal 4: Bounded dependency expansion.
        seeds = sorted(
            file_scores,
            key=lambda path: (
                -file_scores[path],
                path
            )
        )[:self.MAX_GRAPH_SEEDS]

        graph_scores = defaultdict(float)

        for seed in seeds:

            for edge in graph.edges:

                if edge.source_path == seed:
                    target = edge.target_path
                    reason = "dependency_match"

                elif edge.target_path == seed:
                    target = edge.source_path
                    reason = "dependent_match"

                else:
                    continue

                if target == seed:
                    continue

                boost = min(
                    1.5,
                    file_scores[seed] * 0.25
                )

                graph_scores[target] = max(
                    graph_scores[target],
                    boost
                )

                file_reasons[target].add(reason)

        for path, score in graph_scores.items():
            file_scores[path] += score

        # Construct file-level candidates.
        ranked_files = sorted(
            file_scores,
            key=lambda path: (
                -file_scores[path],
                path
            )
        )[:self.MAX_RESULTS]

        file_results = tuple(
            FileCandidate(
                relative_path=path,
                score=round(file_scores[path], 6),
                reasons=tuple(sorted(file_reasons[path])),
            )
            for path in ranked_files
        )

        # Construct function-level candidates.
        # Only actual extracted symbols can be returned.
        ranked_functions = sorted(
            function_scores,
            key=lambda key: (
                -function_scores[key],
                symbols[key].relative_path,
                symbols[key].start_line,
                key,
            )
        )[:self.MAX_RESULTS]

        function_results = tuple(
            FunctionCandidate(
                symbol_id=key,
                relative_path=symbols[key].relative_path,
                qualified_name=symbols[key].qualified_name,
                start_line=symbols[key].start_line,
                end_line=symbols[key].end_line,
                score=round(function_scores[key], 6),
                reasons=tuple(
                    sorted(function_reasons[key])
                ),
            )
            for key in ranked_functions
        )

        return LocalizationResult(
            exception_type=evidence.traceback.exception_type,
            matched_frames=matched_frames,
            files=file_results,
            functions=function_results,
        )
