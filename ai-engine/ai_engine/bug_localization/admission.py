"""Bounded, oracle-independent source admission."""

import re

from dataclasses import dataclass
from pathlib import PurePosixPath


SECONDARY_DIRECTORIES = frozenset({
    "test", "tests", "testing",
    "fixtures", "fixture",
    "docs", "documentation",
    "examples", "example",
    "benchmarks", "benchmark",
})


@dataclass(frozen=True, slots=True)
class AdmissionCoverage:
    eligible_files: int
    admitted_files: int
    indexed_files: int
    parse_skipped: tuple[str, ...]
    budget_excluded: tuple[str, ...]
    source_bytes: int
    ast_nodes: int


def tokens(value):

    return set(re.findall(
        r"[a-z0-9]+",
        value.casefold(),
    ))


def secondary_path(value):

    path = PurePosixPath(value)

    parts = {
        part.casefold()
        for part in path.parts[:-1]
    }

    name = path.name.casefold()

    return (
        bool(parts & SECONDARY_DIRECTORIES)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def select_source_files(
    files,
    report,
    *,
    max_files,
    max_bytes,
):

    query = (
        report.title + " " + report.description
    )[:4000]

    terms = tokens(query) - {
        "py", "the", "a", "an",
        "in", "to", "of", "and",
    }

    def priority(file):

        path = file.relative_path

        overlap = len(
            tokens(path) & terms
        )

        return (
            secondary_path(path),
            -overlap,
            path.casefold(),
            path,
        )

    selected = []
    excluded = []

    size = 0

    for file in sorted(files, key=priority):

        if (
            len(selected) >= max_files
            or size + file.size_bytes > max_bytes
        ):

            excluded.append(file.relative_path)
            continue

        selected.append(file)
        size += file.size_bytes

    return tuple(selected), tuple(excluded)
