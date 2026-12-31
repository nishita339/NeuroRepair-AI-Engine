"""Paired neuro-symbolic repair benchmark.

Generation never loads held-out cases or reference patches.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]

sys.path.insert(
    0,
    str(REPOSITORY / "ai-engine"),
)

os.environ["NEUROREPAIR_ENABLE_CLOUD"] = "0"

from ai_engine.config import MODEL_NAME

from ai_engine.exceptions import ProviderError

from ai_engine.providers.ollama import OllamaProvider

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.patch_generation.refinement import (
    refine_project_patch,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.adaptive_repair import (
    run_adaptive_repair,
)

from ai_engine.sandbox.symbolic_repair import (
    synthesize_project_patch,
)


STRATEGIES = (
    "general",
    "scope_aware",
    "normalized",
    "adaptive_neural",
    "full_neuro_symbolic",
)


def digest(data):

    return hashlib.sha256(data).hexdigest()


def source_fingerprints():

    files = sorted(
        (REPOSITORY / "ai-engine" / "ai_engine")
        .rglob("*.py")
    )

    files.extend([
        REPOSITORY / "ai-engine" / "patch_api.py",
        Path(__file__).resolve(),
    ])

    return {
        str(path.relative_to(REPOSITORY)):
            digest(path.read_bytes())
        for path in files
    }


class MeasuringProvider(OllamaProvider):

    def __init__(self, replay=(), strict_replay=False):

        super().__init__()

        self.replay = list(replay)
        self.strict_replay = strict_replay
        self.position = 0
        self.records = []

    def chat(self, messages, **kwargs):

        if self.position < len(self.replay):

            record = self.replay[self.position]

            assert messages == record["messages"], (
                "Paired model messages differ."
            )

            assert kwargs == record["kwargs"], (
                "Paired model options differ."
            )

            self.position += 1

            self.records.append({
                **record,
                "replayed": True,
            })

            if record["error"] is not None:

                raise record["error"]

            print("MODEL RESPONSE: replayed")

            return record["response"]

        if self.strict_replay:

            raise AssertionError(
                "Unexpected extra model request."
            )

        started = time.perf_counter()

        response = None
        error = None

        try:

            response = super().chat(
                messages,
                **kwargs,
            )

            return response

        except ProviderError as exc:

            error = exc
            raise

        finally:

            self.records.append({
                "messages": deepcopy(messages),
                "kwargs": deepcopy(kwargs),
                "response": response,
                "error": error,
                "seconds": (
                    time.perf_counter() - started
                ),
                "replayed": False,
            })

    def metrics(self):

        return {
            "logical_model_requests": len(self.records),
            "actual_model_requests": sum(
                not row["replayed"]
                for row in self.records
            ),
            "replayed_requests": sum(
                row["replayed"]
                for row in self.records
            ),
            "input_tokens": sum(
                row["response"].input_tokens
                for row in self.records
                if row["response"] is not None
            ),
            "output_tokens": sum(
                row["response"].output_tokens
                for row in self.records
                if row["response"] is not None
            ),
            "logical_model_seconds": sum(
                row["seconds"]
                for row in self.records
            ),
            "provider_errors": sum(
                row["error"] is not None
                for row in self.records
            ),
        }


def atomic_write(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def make_report(task):

    examples = []

    for row in task["visible_cases"]:

        arguments = ", ".join(
            str(value)
            for value in row["args"]
        )

        examples.append(
            f"{task['target_function']}({arguments}) "
            f"should return {row['expected']}"
        )

    description = (
        task["requirement"]
        + "\nPreserve the function signature.\n"
        + "\n".join(examples)
    )

    assert len(description) <= 700

    return BugReport(
        title=(
            f"Investigate {task['target_function']} "
            "in target.py"
        ),
        description=description,
    )


def initial_stage(
    directory,
    report,
    cases,
    provider,
    scoped,
    normalize,
):

    started = time.perf_counter()

    proposal = None
    verification = None

    try:

        proposal = PatchGenerationService(
            provider,
            numeric_scope=scoped,
            normalize_numeric_calls=normalize,
        ).propose(
            directory,
            report,
        )

        status = proposal.status
        reason = proposal.reason

        if proposal.status == "proposed":

            verification = verify_project_proposal(
                directory,
                proposal,
                cases,
            )

            status = verification.status
            reason = verification.reason

            assert not verification.execution_verified

    except ProviderError:

        status = "provider_error"
        reason = "Local model request failed."

    passed = (
        verification is not None
        and verification.behavior_checks_passed
    )

    result = {
        "status": status,
        "reason": reason,
        "proposal": (
            asdict(proposal)
            if proposal is not None else None
        ),
        "verification": (
            asdict(verification)
            if verification is not None else None
        ),
        "passing_candidate": (
            asdict(proposal)
            if passed else None
        ),
        "symbolic_requests": 0,
        "wall_seconds": (
            time.perf_counter() - started
        ),
        "metrics": provider.metrics(),
    }

    return result, proposal


def adaptive_stage(
    directory,
    initial_result,
    proposal,
    cases,
    provider,
    hybrid,
):

    started = time.perf_counter()

    symbolic_calls = [0]

    if proposal is None or proposal.status != "proposed":

        return {
            **initial_result,
            "attempts": [],
            "incremental_metrics": provider.metrics(),
            "incremental_seconds": 0,
        }

    def verify(candidate, fixed_cases):

        return verify_project_proposal(
            directory,
            candidate,
            fixed_cases,
        )

    def refine(candidate, feedback):

        return refine_project_patch(
            provider,
            directory,
            candidate,
            feedback,
            normalize_numeric_calls=hybrid,
        )

    def symbolic(candidate, feedback):

        symbolic_calls[0] += 1

        return synthesize_project_patch(
            directory,
            candidate,
            feedback,
        )

    try:

        result = run_adaptive_repair(
            proposal,
            cases,
            verify,
            refine,
            symbolic=symbolic if hybrid else None,
        )

    except ProviderError:

        return {
            **initial_result,
            "status": "provider_error",
            "reason": "Local refinement request failed.",
            "passing_candidate": None,
            "attempts": [],
            "symbolic_requests": symbolic_calls[0],
            "incremental_metrics": provider.metrics(),
            "incremental_seconds": (
                time.perf_counter() - started
            ),
        }

    assert len(result.attempts) <= 3

    assert not result.execution_verified
    assert not result.applied

    if hybrid:

        assert len(provider.records) <= 1

        assert symbolic_calls[0] <= 1

    else:

        assert len(provider.records) <= 2

        assert symbolic_calls[0] == 0

    accepted = None

    if result.status == "behavior_passed":

        accepted = asdict(
            result.attempts[-1].proposal
        )

    return {
        **initial_result,
        "status": result.status,
        "reason": result.reason,
        "attempts": [
            asdict(attempt)
            for attempt in result.attempts
        ],
        "passing_candidate": accepted,
        "symbolic_requests": symbolic_calls[0],
        "incremental_metrics": provider.metrics(),
        "incremental_seconds": (
            time.perf_counter() - started
        ),
    }


def run_task(task, index):

    cases = tuple(
        NumericCase(
            tuple(row["args"]),
            row["expected"],
        )
        for row in task["visible_cases"]
    )

    report = make_report(task)

    with tempfile.TemporaryDirectory(
        prefix="neurorepair-v2-"
    ) as directory:

        path = Path(directory) / "target.py"

        path.write_text(
            task["source"],
            encoding="utf-8",
        )

        original_hash = digest(
            path.read_bytes()
        )

        general_provider = MeasuringProvider()

        scoped_provider = MeasuringProvider()

        results = {}

        def general():

            result, _ = initial_stage(
                directory, report, cases,
                general_provider,
                False, False,
            )

            results["general"] = result

        def scoped():

            result, _ = initial_stage(
                directory, report, cases,
                scoped_provider,
                True, False,
            )

            results["scope_aware"] = result

        # Alternate initial model execution order.

        if index % 2:

            scoped()
            general()

        else:

            general()
            scoped()

        replay = MeasuringProvider(
            replay=scoped_provider.records,
            strict_replay=True,
        )

        normalized, proposal = initial_stage(
            directory, report, cases,
            replay,
            True, True,
        )

        assert replay.position == len(
            scoped_provider.records
        )

        results["normalized"] = normalized

        neural_provider = MeasuringProvider()

        results["adaptive_neural"] = adaptive_stage(
            directory,
            normalized,
            proposal,
            cases,
            neural_provider,
            hybrid=False,
        )

        hybrid_provider = MeasuringProvider(
            replay=neural_provider.records[:1],
            strict_replay=True,
        )

        results["full_neuro_symbolic"] = adaptive_stage(
            directory,
            normalized,
            proposal,
            cases,
            hybrid_provider,
            hybrid=True,
        )

        assert digest(
            path.read_bytes()
        ) == original_hash

        actual_requests = sum(
            provider.metrics()["actual_model_requests"]
            for provider in (
                general_provider,
                scoped_provider,
                replay,
                neural_provider,
                hybrid_provider,
            )
        )

        for name in STRATEGIES:

            result = results[name]

            print(
                name,
                "STATUS:", result["status"],
                "NORMALIZED:",
                bool(
                    (result.get("passing_candidate") or {})
                    .get("normalization_applied")
                ),
            )

        return {
            "id": task["id"],
            "category": task["category"],
            "kind": task["kind"],
            "source_integrity": True,
            "actual_model_requests": actual_requests,
            "strategies": results,
        }


def smoke_task():

    # Previously used development example.
    # Not included in the frozen V2 dataset.

    return {
        "id": "DEV-SMOKE",
        "category": "development",
        "kind": "repair",
        "target_function": "distance_gap",
        "relative_path": "target.py",
        "source": (
            "def distance_gap(x, y):\n"
            "    return x - y\n"
        ),
        "requirement": (
            "Return the nonnegative distance "
            "between the two numeric inputs."
        ),
        "visible_cases": [
            {"args": [8, 3], "expected": 5},
            {"args": [3, 8], "expected": 5},
            {"args": [4, 4], "expected": 0},
            {"args": [-7, -2], "expected": 5},
        ],
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}",
        args.run_id,
    )

    manifest = json.loads(
        (ROOT / "manifest.json").read_text()
    )

    input_bytes = (
        ROOT / "inputs.json"
    ).read_bytes()

    assert digest(input_bytes) == (
        manifest["inputs_sha256"]
    )

    if args.smoke:

        tasks = [smoke_task()]
        dataset = "development-smoke"

    else:

        tasks = json.loads(input_bytes)
        dataset = manifest["dataset"]

        assert len(tasks) == 30

    destination = ROOT / "runs" / args.run_id

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    output = destination / "generation.json"

    fingerprints = source_fingerprints()

    report = {
        "run_id": args.run_id,
        "dataset": dataset,
        "model": MODEL_NAME,
        "inputs_sha256": manifest["inputs_sha256"],
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY,
            text=True,
        ).strip(),
        "source_fingerprints": fingerprints,
        "smoke": args.smoke,
        "status": "running",
        "results": [],
    }

    atomic_write(output, report)

    for index, task in enumerate(tasks):

        print(
            f"\n===== TASK {index + 1}/{len(tasks)}:",
            task["id"],
            "=====",
        )

        report["results"].append(
            run_task(task, index)
        )

        atomic_write(output, report)

        print("RESULT SAVED:", output)

    assert source_fingerprints() == fingerprints

    assert digest(
        (ROOT / "inputs.json").read_bytes()
    ) == manifest["inputs_sha256"]

    report["status"] = "complete"

    atomic_write(output, report)

    print("\n===== GENERATION COMPLETE =====")
    print("DATASET:", dataset)
    print("TASKS:", len(tasks))
    print("STRATEGIES:", len(STRATEGIES))

    print(
        "ACTUAL MODEL REQUESTS:",
        sum(
            row["actual_model_requests"]
            for row in report["results"]
        ),
    )

    print("OUTPUT:", output)
    print("HELD-OUT ORACLES NOT LOADED")
    print("NO PATCH APPLICATION")


if __name__ == "__main__":
    main()
