import os
import re
import subprocess

from pathlib import Path
from dataclasses import dataclass, replace

from ai_engine.bug_localization.ranker import LocalizationResult


@dataclass(frozen=True, slots=True)
class HistoryEvidence:

    relative_path: str
    recent_commit_count: int


class GitHistoryAnalyzer:

    MAX_COMMITS = 20
    MAX_FILES = 10
    TIMEOUT = 3.0

    def _git(self, root: Path, arguments: list[str]):

        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        }

        environment["GIT_OPTIONAL_LOCKS"] = "0"
        environment["GIT_TERMINAL_PROMPT"] = "0"
        environment["GIT_NO_LAZY_FETCH"] = "1"

        try:

            process = subprocess.run(
                [
                    "git",
                    "--no-pager",
                    "--literal-pathspecs",
                    "--no-replace-objects",
                    "-c", "protocol.allow=never",
                    "-C", str(root),
                    *arguments
                ],
                capture_output=True,
                text=True,
                timeout=self.TIMEOUT,
                check=True,
                env=environment
            )

            return process.stdout

        except (
            OSError,
            UnicodeError,
            subprocess.SubprocessError,
        ):

            return None

    def collect(
        self,
        repository_path: str,
        files: list[str],
    ) -> tuple[HistoryEvidence, ...]:

        root = Path(repository_path).resolve()

        top = self._git(
            root,
            ["rev-parse", "--show-toplevel"]
        )

        if top is None:
            return ()

        if Path(top.strip()).resolve() != root:
            return ()

        results = []

        for path in files[:self.MAX_FILES]:

            relative = Path(path)

            if relative.is_absolute():
                continue

            if ".." in relative.parts:
                continue

            output = self._git(
                root,
                [
                    "log",
                    "--no-ext-diff",
                    "--format=%H",
                    "-n", str(self.MAX_COMMITS),
                    "HEAD",
                    "--",
                    path
                ]
            )

            if output is None:
                continue

            commits = {
                line.strip()
                for line in output.splitlines()
                if re.fullmatch(
                    r"[0-9a-f]{40}|[0-9a-f]{64}",
                    line.strip()
                )
            }

            results.append(
                HistoryEvidence(
                    relative_path=path,
                    recent_commit_count=len(commits)
                )
            )

        return tuple(results)


def fuse_history(
    result: LocalizationResult,
    history: tuple[HistoryEvidence, ...],
) -> LocalizationResult:

    boosts = {
        item.relative_path: min(
            1.0,
            item.recent_commit_count / 20.0
        )
        for item in history
        if item.recent_commit_count > 0
    }

    files = []

    for candidate in result.files:

        boost = boosts.get(candidate.relative_path, 0.0)

        if boost:

            candidate = replace(
                candidate,
                score=round(candidate.score + boost, 6),
                reasons=tuple(
                    sorted(
                        set(candidate.reasons)
                        | {"git_history_match"}
                    )
                )
            )

        files.append(candidate)

    functions = []

    for candidate in result.functions:

        boost = boosts.get(candidate.relative_path, 0.0)

        if boost:

            candidate = replace(
                candidate,
                score=round(candidate.score + boost, 6),
                reasons=tuple(
                    sorted(
                        set(candidate.reasons)
                        | {"git_history_match"}
                    )
                )
            )

        functions.append(candidate)

    files.sort(
        key=lambda item: (
            -item.score,
            item.relative_path
        )
    )

    functions.sort(
        key=lambda item: (
            -item.score,
            item.relative_path,
            item.start_line,
            item.symbol_id
        )
    )

    return replace(
        result,
        files=tuple(files),
        functions=tuple(functions)
    )
