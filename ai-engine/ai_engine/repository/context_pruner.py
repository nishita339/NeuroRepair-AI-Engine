import re

from pathlib import PurePosixPath

from ai_engine.repository.indexer import (
    RepositoryIndex,
)

from ai_engine.repository.context_schemas import (
    ContextChunk,
    ContextSelection,
)

from ai_engine.repository.search import (
    normalize_query,
    STOP_WORDS,
    MAX_QUERY_TERMS,
    MAX_QUERY_CHARACTERS,
)


def bounded_lexical_query(query):

    """Compact long retrieval queries without increasing limits."""

    if (
        not isinstance(query, str)
        or len(query) > MAX_QUERY_CHARACTERS
    ):
        # Preserve the original validation behavior.
        normalize_query(query)
        return query

    def terms(text):

        return list(dict.fromkeys(
            token
            for token in re.findall(
                r"[^\W_]+",
                text.casefold(),
                flags=re.UNICODE,
            )
            if token not in STOP_WORDS
        ))

    original_terms = terms(query)

    if len(original_terms) <= MAX_QUERY_TERMS:
        return query

    # Prioritize explicit filenames and called function names.
    paths = re.findall(
        r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py\b",
        query,
    )

    calls = re.findall(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        query,
    )

    prioritized = terms(
        " ".join(paths + calls)
    )

    ordered = list(dict.fromkeys(
        prioritized + original_terms
    ))

    selected = ordered[:MAX_QUERY_TERMS]

    compact = " ".join(selected)

    # Enforce the existing character and term bounds.
    normalize_query(compact)

    return compact


class AdaptiveContextPruner:
    """Bounded lexical and dependency-aware context selection."""

    def __init__(
        self,
        budget_bytes: int = 2400,
        max_chunks: int = 6,
        max_graph_hops: int = 2,
        max_graph_files: int = 12,
    ):

        limits = (
            budget_bytes,
            max_chunks,
            max_graph_hops,
            max_graph_files,
        )

        if any(
            type(value) is not int or value < 1
            for value in limits
        ):

            raise ValueError(
                "Context limits must be positive integers."
            )

        if budget_bytes > 65536:

            raise ValueError(
                "Context budget exceeds prototype limit."
            )

        if (
            max_chunks > 100
            or max_graph_hops > 4
            or max_graph_files > 100
        ):

            raise ValueError(
                "Context selection limits are too large."
            )

        self.budget_bytes = budget_bytes
        self.max_chunks = max_chunks
        self.max_graph_hops = max_graph_hops
        self.max_graph_files = max_graph_files

    @staticmethod
    def _supporting_file(path: str) -> bool:

        relative = PurePosixPath(path)

        name = relative.name.lower()

        parts = {
            part.lower()
            for part in relative.parts[:-1]
        }

        return (
            "tests" in parts
            or "test" in parts
            or "scripts" in parts
            or name.startswith("test_")
            or name.endswith("_test.py")
        )

    @staticmethod
    def _terms(text: str) -> set[str]:

        return {
            token
            for token in re.findall(
                r"[^\W_]+",
                text.casefold(),
                flags=re.UNICODE,
            )
            if token not in STOP_WORDS
        }

    def _rank_candidates(
        self,
        index,
        query,
    ):

        scores = {}

        reasons = {}

        best_symbols = {}

        file_hits = index.search_files(
            query,
            limit=30,
        )

        symbol_hits = index.search_symbols(
            query,
            limit=30,
        )

        for rank, hit in enumerate(
            file_hits,
            start=1,
        ):

            scores[hit.relative_path] = (
                1 / (60 + rank)
            )

            reasons[hit.relative_path] = (
                "lexical"
            )

        for rank, hit in enumerate(
            symbol_hits,
            start=1,
        ):

            path = hit.relative_path

            if path in best_symbols:

                continue

            best_symbols[path] = hit

            scores[path] = (
                scores.get(path, 0)
                + 1 / (60 + rank)
            )

            reasons[path] = "symbol"

        ranked = sorted(
            scores,
            key=lambda path: (
                -scores[path],
                path,
            ),
        )

        return ranked, reasons, best_symbols

    def _expand_graph(
        self,
        index,
        seeds,
        ranked,
    ):

        visited = set(seeds)

        frontier = list(seeds)

        graph_files = {}

        ranked_set = set(ranked)

        for _ in range(
            self.max_graph_hops
        ):

            next_frontier = []

            for source in frontier:

                neighbors = [
                    (path, "dependency")
                    for path in index.dependencies_of(
                        source
                    )
                ]

                neighbors.extend(
                    (
                        path,
                        "dependent",
                    )
                    for path in index.dependents_of(
                        source
                    )
                )

                neighbors.sort(
                    key=lambda item: (
                        item[1] != "dependency",
                        item[0],
                    )
                )

                for path, reason in neighbors:

                    if path in visited:

                        continue

                    visited.add(path)

                    if len(visited) > (
                        len(seeds)
                        + self.max_graph_files
                    ):

                        return graph_files

                    next_frontier.append(path)

                    if path not in ranked_set:

                        graph_files[path] = reason

            if not next_frontier:

                break

            frontier = next_frontier

        return graph_files

    def _make_chunk(
        self,
        index,
        path,
        reason,
        symbol,
        query_terms,
        byte_limit,
    ):

        if byte_limit <= 0:

            return None

        document = index.get_document(
            path
        )

        if (
            document is None
            or not document.content
        ):

            return None

        lines = (
            document.content
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .split("\n")
        )

        lower = 1
        upper = len(lines)

        if symbol is not None:

            lower = max(
                1,
                symbol.start_line,
            )

            upper = min(
                upper,
                symbol.end_line,
            )

        if lower > upper:

            return None

        anchor = lower
        best_score = -1

        for position in range(
            lower,
            upper + 1,
        ):

            score = len(
                self._terms(
                    lines[position - 1]
                )
                & query_terms
            )

            if score > best_score:

                best_score = score

                anchor = position

        window_lines = (
            12
            if self.budget_bytes <= 2000
            else 30
        )

        start = max(
            lower,
            anchor - window_lines // 2,
        )

        end = min(
            upper,
            start + window_lines - 1,
        )

        while start <= end:

            chunk = ContextChunk(
                relative_path=path,
                start_line=start,
                end_line=end,
                reason=reason,
                supporting=self._supporting_file(
                    path
                ),
                content="\n".join(
                    lines[start - 1:end]
                ),
            )

            size = len(
                chunk.render().encode(
                    "utf-8"
                )
            )

            if (
                size <= byte_limit
                and chunk.content.strip()
            ):

                return chunk

            if start == end:

                break

            if (
                anchor - start
                >= end - anchor
                and start < anchor
            ):

                start += 1

            elif end > anchor:

                end -= 1

            else:

                break

        return None


    def _complete_file_scope(self, index, query):

        # Only explicit broad review requests qualify.
        if not re.search(
            r"\b(?:all|every|each)\b",
            query,
            re.IGNORECASE,
        ):
            return None

        if not re.search(
            r"\b(?:functions?|methods?|classes?|symbols?)\b",
            query,
            re.IGNORECASE,
        ):
            return None

        paths = set(re.findall(
            r"(?<![\w./\\:-])"
            r"(?:[A-Za-z0-9_.-]+/)*"
            r"[A-Za-z0-9_.-]+\.py\b"
            r"(?![/\\])",
            query,
        ))

        if len(paths) != 1:
            return None

        relative_path = next(iter(paths))

        relative = PurePosixPath(relative_path)

        if (
            relative.is_absolute()
            or ".." in relative.parts
        ):
            return None

        # Read only indexed material.
        # Never open a user-specified filesystem path.
        document = index.get_document(relative_path)

        if document is None or not document.content:
            return None

        content = (
            document.content
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        lines = content.split("\n")

        if lines[-1] == "":
            lines.pop()

        if not lines or not content.strip():
            return None

        chunk = ContextChunk(
            relative_path=relative_path,
            start_line=1,
            end_line=len(lines),
            reason="file_scope",
            supporting=self._supporting_file(
                relative_path
            ),
            content="\n".join(lines),
        )

        size = len(
            chunk.render().encode("utf-8")
        )

        # Preserve global and per-chunk hard limits.
        if size > min(self.budget_bytes, 1600):
            return None

        return ContextSelection(
            chunks=(chunk,),
            budget_bytes=self.budget_bytes,
            rendered_bytes=size,
            candidate_count=1,
        )


    def select(
        self,
        index: RepositoryIndex,
        query: str,
        *,
        preferred_symbol=None,
    ) -> ContextSelection:

        lexical_query = bounded_lexical_query(query)

        normalized = normalize_query(lexical_query)

        if not normalized:

            return ContextSelection(
                chunks=(),
                budget_bytes=self.budget_bytes,
                rendered_bytes=0,
                candidate_count=0,
            )

        if preferred_symbol is None:

            complete = self._complete_file_scope(
                index, query
            )

            if complete is not None:
                return complete

        query_terms = self._terms(query)

        ranked, reasons, symbols = (
            self._rank_candidates(
                index,
                lexical_query,
            )
        )

        if preferred_symbol is not None:

            path = preferred_symbol.relative_path

            if index.get_document(path) is not None:

                symbols[path] = preferred_symbol
                reasons[path] = "symbol"

                ranked = [
                    path,
                    *[
                        candidate
                        for candidate in ranked
                        if candidate != path
                    ],
                ]

        primary_hits = [
            path
            for path in ranked
            if not self._supporting_file(path)
        ]

        seeds = (
            primary_hits[:3]
            if primary_hits
            else ranked[:3]
        )

        graph_files = self._expand_graph(
            index,
            seeds,
            ranked,
        )

        reasons.update(graph_files)

        graph_primary = [
            path
            for path in graph_files
            if not self._supporting_file(path)
        ]

        primary = (
            primary_hits[:2]
            + graph_primary[:1]
            + primary_hits[2:]
            + graph_primary[1:]
        )

        supporting = [
            path
            for path in ranked + list(graph_files)
            if self._supporting_file(path)
        ]

        selected = []
        used_paths = set()

        used_bytes = 0

        candidate_count = (
            len(primary)
            + len(supporting)
        )

        per_chunk_limit = max(
            1,
            min(
                1600,
                self.budget_bytes // 3,
            ),
        )

        def take(paths, group_budget, slots):

            nonlocal used_bytes

            group_used = 0
            added = 0

            for path in paths:

                if (
                    len(selected) >= self.max_chunks
                    or added >= slots
                ):

                    break

                if path in used_paths:

                    continue

                separator = (
                    2 if selected else 0
                )

                available = min(
                    per_chunk_limit,
                    group_budget - group_used - separator,
                    self.budget_bytes - used_bytes - separator,
                )

                chunk = self._make_chunk(
                    index,
                    path,
                    reasons[path],
                    symbols.get(path),
                    query_terms,
                    available,
                )

                if chunk is None:

                    continue

                cost = (
                    len(
                        chunk.render().encode("utf-8")
                    )
                    + separator
                )

                selected.append(chunk)

                used_paths.add(path)

                used_bytes += cost
                group_used += cost

                added += 1

        test_focused = bool(
            query_terms
            & {
                "test",
                "tests",
                "pytest",
                "unittest",
                "assertion",
            }
        )

        support_ratio = (
            45 if test_focused else 25
        )

        if (
            primary
            and supporting
            and self.max_chunks > 1
        ):

            support_budget = (
                self.budget_bytes
                * support_ratio
                // 100
            )

            take(
                primary,
                self.budget_bytes - support_budget,
                self.max_chunks - 1,
            )

            take(
                supporting,
                support_budget
                if selected
                else self.budget_bytes,
                self.max_chunks,
            )

            take(
                primary,
                self.budget_bytes - used_bytes,
                self.max_chunks,
            )

        else:

            take(
                primary + supporting,
                self.budget_bytes,
                self.max_chunks,
            )

        return ContextSelection(
            chunks=tuple(selected),
            budget_bytes=self.budget_bytes,
            rendered_bytes=used_bytes,
            candidate_count=candidate_count,
        )
