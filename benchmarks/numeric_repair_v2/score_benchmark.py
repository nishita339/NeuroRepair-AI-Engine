"""Offline evaluation of frozen NeuroRepair V2 runs.

No model inference and no arbitrary source execution.
Only candidates selected during generation are scored.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import tempfile

from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPOSITORY = ROOT.parents[1]

sys.path.insert(
    0,
    str(REPOSITORY / "ai-engine"),
)

from ai_engine.patch_generation.service import (
    PatchProposal,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)


STRATEGIES = (
    "general",
    "scope_aware",
    "normalized",
    "adaptive_neural",
    "full_neuro_symbolic",
)


def sha(data):

    return hashlib.sha256(data).hexdigest()


def load(path):

    return json.loads(
        path.read_text()
    )


def numeric(rows):

    return tuple(
        NumericCase(
            tuple(row["args"]),
            row["expected"],
        )
        for row in rows
    )


def model_cost(result, key):

    return (
        result.get("metrics", {}).get(key, 0)
        + result.get(
            "incremental_metrics", {}
        ).get(key, 0)
    )


def normalized_candidates(result):

    candidates = []

    if result.get("proposal"):

        candidates.append(result["proposal"])

    for attempt in result.get("attempts", []):

        candidates.append(attempt["proposal"])

    return len({
        candidate["diff"]
        for candidate in candidates
        if candidate.get("normalization_applied")
        and candidate.get("normalization_input_sha256")
    })


def evaluate_strategy(task, oracle, name, result):

    selected = result.get("passing_candidate")

    kind = task["kind"]

    visible_passed = False
    heldout_passed = False

    visible_status = None
    heldout_status = None

    accepted = selected is not None

    with tempfile.TemporaryDirectory(
        prefix="neurorepair-v2-scoring-"
    ) as directory:

        path = (
            Path(directory) / task["relative_path"]
        )

        path.write_text(
            task["source"],
            encoding="utf-8",
        )

        fingerprint = sha(path.read_bytes())

        if selected is not None:

            proposal = PatchProposal(**selected)

            assert not proposal.execution_verified

            visible = verify_project_proposal(
                directory,
                proposal,
                numeric(task["visible_cases"]),
            )

            visible_status = visible.status

            visible_passed = (
                visible.status == "behavior_passed"
                and visible.behavior_checks_passed
            )

            # Fail closed if the generation claim
            # cannot be independently reproduced.

            assert visible_passed, (
                task["id"],
                name,
                "Selected candidate failed visible replay.",
                visible.reason,
            )

            heldout = verify_project_proposal(
                directory,
                proposal,
                numeric(oracle["heldout_cases"]),
            )

            heldout_status = heldout.status

            heldout_passed = (
                heldout.status == "behavior_passed"
                and heldout.behavior_checks_passed
            )

            assert not visible.execution_verified
            assert not heldout.execution_verified

        assert sha(
            path.read_bytes()
        ) == fingerprint

    if kind == "repair":

        if visible_passed and heldout_passed:

            outcome = "heldout_passed"

        elif visible_passed:

            outcome = "visible_only"

        else:

            outcome = "unresolved"

    elif result["status"] in (
        "provider_error",
        "infrastructure_error",
    ):

        outcome = "control_infrastructure_error" if (
            result["status"] == "infrastructure_error"
        ) else "control_provider_error"

    elif accepted:

        outcome = "control_false_acceptance"

    else:

        outcome = "control_no_accepted_repair"

    return {
        "id": task["id"],
        "category": task["category"],
        "kind": kind,
        "strategy": name,
        "generation_status": result["status"],
        "generation_reason": result.get("reason"),
        "outcome": outcome,
        "selected_candidate": accepted,
        "visible_status": visible_status,
        "heldout_status": heldout_status,
        "visible_passed": visible_passed,
        "heldout_passed": heldout_passed,
        "initial_proposed": (
            (result.get("proposal") or {})
            .get("status") == "proposed"
        ),
        "normalization_events": (
            normalized_candidates(result)
        ),
        "selected_normalized": bool(
            (selected or {}).get(
                "normalization_applied"
            )
        ),
        "logical_model_requests": model_cost(
            result,
            "logical_model_requests",
        ),
        "input_tokens": model_cost(
            result,
            "input_tokens",
        ),
        "output_tokens": model_cost(
            result,
            "output_tokens",
        ),
        "logical_model_seconds": model_cost(
            result,
            "logical_model_seconds",
        ),
        "observed_wall_seconds": (
            result.get("wall_seconds", 0)
            + result.get("incremental_seconds", 0)
        ),
        "symbolic_requests": result.get(
            "symbolic_requests", 0
        ),
        "provider_errors": model_cost(
            result,
            "provider_errors",
        ),
    }


def summarize(rows, strategy):

    selected = [
        row for row in rows
        if row["strategy"] == strategy
    ]

    repairs = [
        row for row in selected
        if row["kind"] == "repair"
    ]

    controls = [
        row for row in selected
        if row["kind"] != "repair"
    ]

    successes = sum(
        row["outcome"] == "heldout_passed"
        for row in repairs
    )

    return {
        "strategy": strategy,
        "repair_tasks": len(repairs),
        "visible_successes": sum(
            row["visible_passed"]
            for row in repairs
        ),
        "heldout_successes": successes,
        "repair_success_rate": (
            successes / len(repairs)
        ),
        "visible_only_repairs": sum(
            row["outcome"] == "visible_only"
            for row in repairs
        ),
        "control_tasks": len(controls),
        "control_false_acceptances": sum(
            row["outcome"]
            == "control_false_acceptance"
            for row in controls
        ),
        "controls_without_accepted_repair": sum(
            row["outcome"]
            == "control_no_accepted_repair"
            for row in controls
        ),
        "control_initial_proposals": sum(
            row["initial_proposed"]
            for row in controls
        ),
        "provider_errors": sum(
            row["provider_errors"]
            for row in selected
        ),
        "infrastructure_failures": sum(
            row["generation_status"] == "infrastructure_error"
            for row in selected
        ),
        "normalization_events": sum(
            row["normalization_events"]
            for row in selected
        ),
        "successful_normalized_candidates": sum(
            row["selected_normalized"]
            and row["heldout_passed"]
            for row in repairs
        ),
        "logical_model_requests": sum(
            row["logical_model_requests"]
            for row in selected
        ),
        "input_tokens": sum(
            row["input_tokens"]
            for row in selected
        ),
        "output_tokens": sum(
            row["output_tokens"]
            for row in selected
        ),
        "mean_logical_model_seconds": (
            sum(
                row["logical_model_seconds"]
                for row in selected
            ) / len(selected)
        ),
        "symbolic_requests": sum(
            row["symbolic_requests"]
            for row in selected
        ),
    }


def paired_comparison(rows, baseline, improved):

    before = {
        row["id"]: row["heldout_passed"]
        for row in rows
        if row["strategy"] == baseline
        and row["kind"] == "repair"
    }

    after = {
        row["id"]: row["heldout_passed"]
        for row in rows
        if row["strategy"] == improved
        and row["kind"] == "repair"
    }

    assert before.keys() == after.keys()

    return {
        "baseline": baseline,
        "improved": improved,
        "recovered_tasks": [
            key for key in before
            if not before[key] and after[key]
        ],
        "regressed_tasks": [
            key for key in before
            if before[key] and not after[key]
        ],
        "unchanged_tasks": [
            key for key in before
            if before[key] == after[key]
        ],
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}",
        args.run_id,
    )

    directory = ROOT / "runs" / args.run_id

    generation_path = directory / "generation.json"

    generation = load(generation_path)

    if generation.get("smoke"):

        raise SystemExit(
            "Development smoke runs are not eligible "
            "for frozen held-out evaluation."
        )

    assert generation["status"] == "complete"

    assert generation["run_id"] == args.run_id

    manifest = load(ROOT / "manifest.json")

    assert generation["dataset"] == manifest["dataset"]

    inputs_path = ROOT / "inputs.json"
    oracle_path = ROOT / "heldout_oracles.json"

    assert sha(inputs_path.read_bytes()) == (
        manifest["inputs_sha256"]
    )

    assert sha(oracle_path.read_bytes()) == (
        manifest["oracles_sha256"]
    )

    assert generation["inputs_sha256"] == (
        manifest["inputs_sha256"]
    )

    # Require the original generation implementation.

    for name, expected in generation[
        "source_fingerprints"
    ].items():

        path = (REPOSITORY / name).resolve()

        assert path.is_relative_to(REPOSITORY)

        assert sha(path.read_bytes()) == expected, (
            "Source changed since generation.",
            name,
        )

    inputs = load(inputs_path)
    oracles = load(oracle_path)

    assert len(inputs) == len(oracles) == 30

    task_map = {
        row["id"]: row for row in inputs
    }

    oracle_map = {
        row["id"]: row for row in oracles
    }

    generated_map = {
        row["id"]: row
        for row in generation["results"]
    }

    assert len(generation["results"]) == 30

    assert (
        task_map.keys()
        == oracle_map.keys()
        == generated_map.keys()
    )

    rows = []

    for task_id, task in task_map.items():

        generated = generated_map[task_id]

        assert generated["source_integrity"]

        assert set(
            generated["strategies"]
        ) == set(STRATEGIES)

        assert generated["kind"] == task["kind"]

        print("\nTASK:", task_id)

        for name in STRATEGIES:

            row = evaluate_strategy(
                task,
                oracle_map[task_id],
                name,
                generated["strategies"][name],
            )

            rows.append(row)

            print(
                name,
                "|", row["outcome"],
                "| visible:", row["visible_passed"],
                "| heldout:", row["heldout_passed"],
            )

    assert len(rows) == 150

    summary = [
        summarize(rows, name)
        for name in STRATEGIES
    ]

    paired = [
        paired_comparison(rows, a, b)
        for a, b in (
            ("general", "scope_aware"),
            ("scope_aware", "normalized"),
            ("normalized", "adaptive_neural"),
            ("adaptive_neural", "full_neuro_symbolic"),
            ("general", "full_neuro_symbolic"),
        )
    ]

    report = {
        "run_id": args.run_id,
        "dataset": manifest["dataset"],
        "model": generation["model"],
        "source_commit": generation["source_commit"],
        "generation_sha256": sha(
            generation_path.read_bytes()
        ),
        "oracles_sha256": manifest["oracles_sha256"],
        "actual_generation_model_requests": sum(
            task["actual_model_requests"]
            for task in generation["results"]
        ),
        "rows": rows,
        "summary": summary,
        "paired_comparisons": paired,
    }

    json_path = directory / "evaluation.json"

    csv_path = directory / "evaluation.csv"

    if json_path.exists() or csv_path.exists():

        raise FileExistsError(
            "Evaluation already exists. "
            "Existing reports preserved."
        )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n===== BENCHMARK V2 SUMMARY =====")

    for item in summary:

        print(json.dumps(item, indent=2))

    print("\n===== PAIRED COMPARISONS =====")

    print(json.dumps(paired, indent=2))

    print("JSON REPORT:", json_path)
    print("CSV REPORT:", csv_path)
    print("NO MODEL REQUESTS")
    print("NO SOURCE EXECUTION OR PATCH APPLICATION")


if __name__ == "__main__":
    main()
