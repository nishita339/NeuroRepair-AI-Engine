"""Resume an interrupted frozen benchmark.

Preserves the original run and its completed results.
Repository search limit failures are explicitly recorded.
"""

import json

from pathlib import Path
from unittest.mock import patch

import run_benchmark as runner

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


ROOT = Path(__file__).resolve().parent

ORIGINAL_RUN = "v2-full-01"

RESUMED_RUN = "v2-full-01-completed"

original_path = (
    ROOT / "runs" / ORIGINAL_RUN / "generation.json"
)

original_bytes = original_path.read_bytes()

report = json.loads(original_bytes)

assert report["run_id"] == ORIGINAL_RUN

assert report["status"] == "running"

assert not report["smoke"]

manifest = json.loads(
    (ROOT / "manifest.json").read_text()
)

input_bytes = (
    ROOT / "inputs.json"
).read_bytes()

assert runner.digest(input_bytes) == (
    manifest["inputs_sha256"]
)

assert report["inputs_sha256"] == (
    manifest["inputs_sha256"]
)

assert report["dataset"] == manifest["dataset"]

assert runner.source_fingerprints() == (
    report["source_fingerprints"]
), "Generation implementation has changed."

tasks = json.loads(input_bytes)

completed = report["results"]

assert len(tasks) == 30

assert 0 < len(completed) < len(tasks)

assert [
    row["id"] for row in completed
] == [
    task["id"]
    for task in tasks[:len(completed)]
]

assert all(
    row["source_integrity"]
    for row in completed
)

destination = ROOT / "runs" / RESUMED_RUN

destination.mkdir(
    parents=True,
    exist_ok=False,
)

output = destination / "generation.json"

report["run_id"] = RESUMED_RUN

report["resume_metadata"] = {
    "original_run": ORIGINAL_RUN,
    "original_generation_sha256": runner.digest(
        original_bytes
    ),
    "preserved_tasks": len(completed),
    "resume_script_sha256": runner.digest(
        Path(__file__).read_bytes()
    ),
}

report["status"] = "running"

runner.atomic_write(output, report)

print("ORIGINAL RUN:", ORIGINAL_RUN)

print("RESUMED RUN:", RESUMED_RUN)

print("PRESERVED TASKS:", len(completed))

print("REMAINING TASKS:", len(tasks) - len(completed))


def infrastructure_failure(task, error):

    strategies = {}

    for name in runner.STRATEGIES:

        strategies[name] = {
            "status": "infrastructure_error",
            "reason": str(error),
            "proposal": None,
            "verification": None,
            "passing_candidate": None,
            "attempts": [],
            "symbolic_requests": 0,
            "wall_seconds": 0,
            "metrics": {
                "logical_model_requests": 0,
                "actual_model_requests": 0,
                "replayed_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "logical_model_seconds": 0,
                "provider_errors": 0,
            },
        }

    return {
        "id": task["id"],
        "category": task["category"],
        "kind": task["kind"],
        "source_integrity": True,
        "actual_model_requests": 0,
        "infrastructure_error": str(error),
        "strategies": strategies,
    }


original_chat = runner.MeasuringProvider.chat


for index in range(len(completed), len(tasks)):

    task = tasks[index]

    print(
        f"\n===== TASK {index + 1}/{len(tasks)}:",
        task["id"],
        "=====",
    )

    requested_model_calls = [0]

    def observed_chat(self, messages, **kwargs):

        requested_model_calls[0] += 1

        return original_chat(
            self,
            messages,
            **kwargs,
        )

    try:

        with patch.object(
            runner.MeasuringProvider,
            "chat",
            observed_chat,
        ):

            result = runner.run_task(
                task,
                index,
            )

    except RepositoryLimitError as error:

        if (
            str(error)
            != "Search query term limit exceeded."
        ):

            raise

        # Only record zero-cost infrastructure failure
        # when we confirm no model call was attempted.

        assert requested_model_calls[0] == 0, (
            "Model calls occurred before infrastructure "
            "failure; manual accounting required."
        )

        print("INFRASTRUCTURE FAILURE:", str(error))

        print("MODEL REQUESTS: 0")

        result = infrastructure_failure(
            task,
            error,
        )

    report["results"].append(result)

    runner.atomic_write(output, report)

    print("RESULT SAVED:", output)

assert len(report["results"]) == 30

assert original_path.read_bytes() == original_bytes

assert runner.source_fingerprints() == (
    report["source_fingerprints"]
)

assert runner.digest(
    (ROOT / "inputs.json").read_bytes()
) == manifest["inputs_sha256"]

# Ensure the resume implementation is also recorded.

report["source_fingerprints"][
    str(Path(__file__).resolve().relative_to(
        runner.REPOSITORY
    ))
] = runner.digest(Path(__file__).read_bytes())

report["status"] = "complete"

runner.atomic_write(output, report)

print("\n===== RESUMED GENERATION COMPLETE =====")

print("TOTAL TASKS:", len(report["results"]))

print(
    "INFRASTRUCTURE FAILURE TASKS:",
    [
        row["id"]
        for row in report["results"]
        if row.get("infrastructure_error")
    ],
)

print("ORIGINAL PARTIAL RUN PRESERVED")

print("HELD-OUT ORACLES NOT LOADED")

print("RESULT:", output)
