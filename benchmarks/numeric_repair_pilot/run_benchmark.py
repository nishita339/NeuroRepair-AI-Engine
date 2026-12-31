"""Generate benchmark repair candidates without reading held-out oracles."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPOSITORY = ROOT.parents[1]

sys.path.insert(0, str(REPOSITORY / "ai-engine"))

os.environ["NEUROREPAIR_ENABLE_CLOUD"] = "0"

from ai_engine.config import MODEL_NAME

from ai_engine.exceptions import ProviderError

from ai_engine.providers.ollama import OllamaProvider

from ai_engine.repository.project_registry import (
    ProjectRegistry,
)

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.patch_generation.refinement import (
    refine_project_patch,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.adaptive_repair import (
    freeze_cases,
    run_adaptive_repair,
)

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.symbolic_repair import (
    synthesize_project_patch,
)


class MeasuringProvider(OllamaProvider):

    def __init__(self):

        super().__init__()

        self.metrics = []

    def chat(
        self,
        messages,
        *,
        response_schema=None,
    ):

        started = time.monotonic()

        try:

            result = super().chat(
                messages,
                response_schema=response_schema,
            )

        except ProviderError as error:

            self.metrics.append({
                "status": "provider_error",
                "error_code": error.code,
                "wall_seconds": time.monotonic() - started,
                "input_tokens": None,
                "output_tokens": None,
            })

            raise

        self.metrics.append({
            "status": "completed",
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "wall_seconds": time.monotonic() - started,
            "model_seconds": result.total_time,
            "structured_output": response_schema is not None,
        })

        return result


def summarize_metrics(provider):

    records = provider.metrics

    complete = all(
        row["status"] == "completed"
        for row in records
    )

    return {
        "model_requests": len(records),
        "input_tokens": (
            sum(row["input_tokens"] for row in records)
            if complete else None
        ),
        "output_tokens": (
            sum(row["output_tokens"] for row in records)
            if complete else None
        ),
        "requests": records,
    }


def load_inputs():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    raw = (ROOT / "inputs.json").read_bytes()

    actual_sha = hashlib.sha256(raw).hexdigest()

    if actual_sha != manifest["inputs_sha256"]:

        raise ValueError(
            "Benchmark input fingerprint changed."
        )

    return json.loads(raw), manifest


def make_cases(item):

    return freeze_cases(
        tuple(
            NumericCase(
                tuple(row["args"]),
                row["expected"],
            )
            for row in item["visible_cases"]
        )
    )


def make_report(item):

    requirements = []

    for case in item["visible_cases"]:

        arguments = ", ".join(
            str(value)
            for value in case["args"]
        )

        requirements.append(
            f'{item["function"]}({arguments}) '
            f'should return {case["expected"]}.'
        )

    return BugReport(
        title=f'Check {item["function"]} in {item["file"]}',
        description=(
            item["report"]
            + "\nPreserve the function signature.\n"
            + "\n".join(requirements)
        ),
    )


def run_strategy(
    root,
    initial,
    cases,
    strategy,
):

    provider = MeasuringProvider()

    started = time.monotonic()

    def verify(candidate, fixed_cases):

        assert fixed_cases == cases

        return verify_project_proposal(
            root,
            candidate,
            fixed_cases,
        )

    def neural(candidate, feedback):

        return refine_project_patch(
            provider,
            root,
            candidate,
            feedback,
        )

    def symbolic(candidate, feedback):

        return synthesize_project_patch(
            root,
            candidate,
            feedback,
        )

    try:

        result = run_adaptive_repair(
            initial,
            cases,
            verify,
            neural,
            symbolic=(
                symbolic
                if strategy == "hybrid"
                else None
            ),
        )

    except ProviderError as error:

        return {
            "strategy": strategy,
            "status": "provider_error",
            "reason": error.code,
            "passing_candidate": None,
            "wall_seconds": time.monotonic() - started,
            "metrics": summarize_metrics(provider),
        }

    passing_candidate = None

    if (
        result.behavior_checks_passed
        and result.attempts
    ):

        passing_candidate = asdict(
            result.attempts[-1].proposal
        )

    return {
        "strategy": strategy,
        "status": result.status,
        "reason": result.reason,
        "refinement_requests": result.refinement_requests,
        "symbolic_requests": result.symbolic_requests,
        "attempts": [
            {
                "attempt": attempt.attempt,
                "origin": attempt.origin,
                "proposal": asdict(attempt.proposal),
                "verification": asdict(attempt.verification),
            }
            for attempt in result.attempts
        ],
        "passing_candidate": passing_candidate,
        "wall_seconds": time.monotonic() - started,
        "metrics": summarize_metrics(provider),
    }


def run_task(item, strategy_order):

    registry = ProjectRegistry()

    try:

        name = "Benchmark-" + item["id"]

        original = item["source"].encode("utf-8")

        project = registry.register(
            name,
            [(item["file"], original)],
        )

        root = registry.root_for_analysis(
            project.repository_id
        )

        original_file = root / item["file"]

        cases = make_cases(item)

        initial_provider = MeasuringProvider()

        started = time.monotonic()

        try:

            initial = PatchGenerationService(
                initial_provider
            ).propose(
                str(root),
                make_report(item),
            )

        except ProviderError as error:

            return {
                "id": item["id"],
                "status": "provider_error",
                "reason": error.code,
                "initial_seconds": time.monotonic() - started,
                "initial_metrics": summarize_metrics(
                    initial_provider
                ),
                "strategies": [],
                "source_integrity": (
                    original_file.read_bytes() == original
                ),
            }

        initial_seconds = time.monotonic() - started

        record = {
            "id": item["id"],
            "initial_proposal": asdict(initial),
            "initial_seconds": initial_seconds,
            "initial_metrics": summarize_metrics(
                initial_provider
            ),
            "strategies": [],
        }

        if initial.status != "proposed":

            record["status"] = initial.status

            record["source_integrity"] = (
                original_file.read_bytes() == original
            )

            return record

        if (
            initial.target_function != item["function"]
            or initial.relative_path != item["file"]
        ):

            record["status"] = "target_mismatch"

            record["source_integrity"] = (
                original_file.read_bytes() == original
            )

            return record

        initial_result = verify_project_proposal(
            root,
            initial,
            cases,
        )

        record["initial_verification"] = asdict(
            initial_result
        )

        record["strategies"].append({
            "strategy": "initial",
            "status": initial_result.status,
            "passing_candidate": (
                asdict(initial)
                if initial_result.behavior_checks_passed
                else None
            ),
        })

        for strategy in strategy_order:

            print("RUNNING:", strategy, flush=True)

            result = run_strategy(
                root,
                initial,
                cases,
                strategy,
            )

            print(
                strategy,
                "STATUS:", result["status"],
                "MODEL CALLS:",
                result["metrics"]["model_requests"],
                flush=True,
            )

            record["strategies"].append(result)

            assert original_file.read_bytes() == original

        record["status"] = "completed"

        record["source_integrity"] = (
            original_file.read_bytes() == original
        )

        return record

    finally:

        registry.close()


def save_results(path, result):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--ids",
        nargs="+",
    )

    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}",
        args.run_id,
    ):

        raise ValueError("Invalid run identifier.")

    inputs, manifest = load_inputs()

    if args.ids:

        selected_ids = set(args.ids)

        if (
            len(selected_ids) != len(args.ids)
            or not selected_ids <= {
                item["id"] for item in inputs
            }
        ):

            raise ValueError(
                "Invalid or duplicate benchmark task IDs."
            )

        inputs = [
            item
            for item in inputs
            if item["id"] in selected_ids
        ]

    output = ROOT / "runs" / args.run_id

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    results_path = output / "generation.json"

    results = {
        "run_id": args.run_id,
        "dataset": manifest["dataset"],
        "inputs_sha256": manifest["inputs_sha256"],
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY,
            text=True,
        ).strip(),
        "model": MODEL_NAME,
        "status": "running",
        "selected_tasks": [
            item["id"] for item in inputs
        ],
        "results": [],
    }

    save_results(results_path, results)

    for index, item in enumerate(inputs):

        print(
            f'\n===== TASK {index + 1}/{len(inputs)}: '
            f'{item["id"]} =====',
            flush=True,
        )

        # Alternate order to reduce systematic
        # model warm-up and ordering effects.

        order = (
            ("neural_only", "hybrid")
            if index % 2 == 0
            else ("hybrid", "neural_only")
        )

        record = run_task(item, order)

        assert record["source_integrity"]

        results["results"].append(record)

        save_results(results_path, results)

        print("TASK STATUS:", record["status"])
        print("RESULT SAVED:", results_path)

    results["status"] = "complete"

    save_results(results_path, results)

    print("\n===== BENCHMARK GENERATION COMPLETE =====")
    print("TASKS:", len(results["results"]))
    print("MODEL:", MODEL_NAME)
    print("RESULT FILE:", results_path)

    print("HELD-OUT ORACLES NOT LOADED")
    print("NO AUTOMATIC PATCH APPLICATION")


if __name__ == "__main__":
    main()
