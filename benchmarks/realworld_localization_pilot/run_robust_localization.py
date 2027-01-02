"""Paired robustness experiment using the original runner."""

import json
import runpy
import sys

from dataclasses import asdict

from ai_engine.bug_localization.service import (
    BugLocalizationService,
)

original_analyze = BugLocalizationService.analyze


def robust_analyze(
    self,
    repository_path,
    report,
    *,
    explain=False,
    use_history=True,
):

    if explain or use_history:
        raise RuntimeError(
            "Only static localization is permitted."
        )

    result = original_analyze(
        self,
        repository_path,
        report,
        explain=False,
        use_history=False,
        robust=True,
    )

    if result.coverage is None:
        raise RuntimeError(
            "Admission coverage missing."
        )

    print(
        "COVERAGE:",
        json.dumps({
            "repository": str(repository_path),
            **asdict(result.coverage),
        }),
        file=sys.stderr,
        flush=True,
    )

    return result


BugLocalizationService.analyze = robust_analyze

try:
    runpy.run_path(
        "/benchmark/runner.py",
        run_name="__main__",
    )
finally:
    BugLocalizationService.analyze = original_analyze
