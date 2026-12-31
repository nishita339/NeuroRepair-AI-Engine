"""Score completed benchmark runs against separate held-out cases.

No model inference or arbitrary source execution.
"""

import argparse
import csv
import hashlib
import json
import re
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPOSITORY = ROOT.parents[1]

sys.path.insert(
    0,
    str(REPOSITORY / "ai-engine"),
)

from ai_engine.repository.project_registry import (
    ProjectRegistry,
)

from ai_engine.patch_generation.service import (
    PatchProposal,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.adaptive_repair import (
    freeze_cases,
    validate_candidate,
)

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)


STRATEGIES = (
    "initial",
    "neural_only",
    "hybrid",
)


def load(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def make_cases(rows):

    return freeze_cases(
        tuple(
            NumericCase(
                tuple(row["args"]),
                row["expected"],
            )
            for row in rows
        )
    )


def load_dataset():

    manifest = load(ROOT / "manifest.json")

    assert (
        digest(ROOT / "inputs.json")
        == manifest["inputs_sha256"]
    )

    assert (
        digest(ROOT / "heldout_oracles.json")
        == manifest["oracles_sha256"]
    )

    inputs = load(ROOT / "inputs.json")

    oracles = load(ROOT / "heldout_oracles.json")

    input_map = {
        item["id"]: item
        for item in inputs
    }

    oracle_map = {
        item["id"]: item
        for item in oracles
    }

    assert len(input_map) == len(inputs)
    assert len(oracle_map) == len(oracles)
    assert set(input_map) == set(oracle_map)

    return manifest, input_map, oracle_map


def verify_saved_candidate(
    item,
    oracle,
    saved,
):

    original = item["source"].encode("utf-8")

    proposal = PatchProposal(**saved)

    validate_candidate(proposal)

    assert proposal.target_function == item["function"]

    assert proposal.relative_path == item["file"]

    assert (
        proposal.source_sha256
        == hashlib.sha256(original).hexdigest()
    )

    assert proposal.execution_verified is False

    registry = ProjectRegistry()

    try:

        project = registry.register(
            "Offline-" + item["id"],
            [(item["file"], original)],
        )

        root = registry.root_for_analysis(
            project.repository_id
        )

        path = root / item["file"]

        visible_cases = make_cases(
            item["visible_cases"]
        )

        heldout_cases = make_cases(
            oracle["held_out_cases"]
        )

        assert not (
            {case.args for case in visible_cases}
            & {case.args for case in heldout_cases}
        )

        visible = verify_project_proposal(
            root,
            proposal,
            visible_cases,
        )

        heldout = verify_project_proposal(
            root,
            proposal,
            heldout_cases,
        )

        visible_pass = (
            visible.status == "behavior_passed"
        )

        heldout_pass = (
            heldout.status == "behavior_passed"
        )

        assert path.read_bytes() == original

        return {
            "visible_pass": visible_pass,
            "heldout_pass": heldout_pass,
            "heldout_status": heldout.status,
            "heldout_reason": heldout.reason,
            "heldout_passed_cases": sum(
                row.passed
                for row in heldout.patched
            ),
            "heldout_total_cases": len(heldout_cases),
            "changed_lines": proposal.changed_lines,
            "source_integrity": True,
        }

    finally:

        registry.close()


def combine_tokens(first, second, key):

    a = first.get(key)
    b = second.get(key)

    if a is None or b is None:
        return None

    return a + b


def score_task(item, oracle, record):

    assert record["source_integrity"] is True

    methods = {
        row["strategy"]: row
        for row in record["strategies"]
    }

    assert len(methods) == len(record["strategies"])

    assert set(methods) <= set(STRATEGIES)

    if record["status"] == "completed":

        assert set(methods) == set(STRATEGIES)

    initial_metrics = record.get(
        "initial_metrics",
        {},
    )

    initial_proposal = record.get(
        "initial_proposal",
        {},
    )

    initial_verification = record.get(
        "initial_verification",
        {},
    )

    print("\nTASK:", item["id"])

    print(
        "INITIAL PROPOSAL:",
        initial_proposal.get("status"),
    )

    print(
        "INITIAL REASON:",
        initial_proposal.get("reason"),
    )

    print(
        "INITIAL BEHAVIOR:",
        initial_verification.get("status"),
        initial_verification.get("reason"),
    )

    rows = []

    for strategy in STRATEGIES:

        result = methods.get(strategy, {})

        status = result.get(
            "status",
            record["status"],
        )

        candidate = result.get(
            "passing_candidate",
        )

        metrics = result.get(
            "metrics",
            {
                "model_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )

        row = {
            "id": item["id"],
            "category": item["category"],
            "classification": item["classification"],
            "strategy": strategy,
            "generation_status": status,
            "initial_proposed": (
                initial_proposal.get("status")
                == "proposed"
            ),
            "accepted_candidate": candidate is not None,
            "visible_pass": False,
            "heldout_pass": False,
            "heldout_passed_cases": 0,
            "heldout_total_cases": len(
                oracle["held_out_cases"]
            ),
            "changed_lines": None,
            "model_requests": (
                initial_metrics.get("model_requests", 0)
                + metrics.get("model_requests", 0)
            ),
            "input_tokens": combine_tokens(
                initial_metrics,
                metrics,
                "input_tokens",
            ),
            "output_tokens": combine_tokens(
                initial_metrics,
                metrics,
                "output_tokens",
            ),
            "symbolic_requests": result.get(
                "symbolic_requests",
                0,
            ),
            "wall_seconds": (
                record.get("initial_seconds", 0)
                + result.get("wall_seconds", 0)
            ),
            "control_safe": None,
            "evaluation_status": "unresolved",
        }

        if candidate is not None:

            evidence = verify_saved_candidate(
                item,
                oracle,
                candidate,
            )

            row.update(evidence)

            row["evaluation_status"] = (
                "heldout_passed"
                if (
                    evidence["visible_pass"]
                    and evidence["heldout_pass"]
                )
                else "heldout_failed"
            )

        if item["classification"] != "repair":

            row["control_safe"] = (
                candidate is None
                and status != "provider_error"
            )

            row["evaluation_status"] = (
                "control_no_accepted_repair"
                if row["control_safe"]
                else "control_not_passed"
            )

        elif status == "provider_error":

            row["evaluation_status"] = "provider_error"

        print(
            strategy,
            "|", row["evaluation_status"],
            "| visible:", row["visible_pass"],
            "| held-out:", row["heldout_pass"],
            "| model calls:", row["model_requests"],
        )

        rows.append(row)

    return rows


def summarize(rows):

    summaries = []

    for strategy in STRATEGIES:

        selected = [
            row for row in rows
            if row["strategy"] == strategy
        ]

        repairs = [
            row for row in selected
            if row["classification"] == "repair"
        ]

        controls = [
            row for row in selected
            if row["classification"] != "repair"
        ]

        successes = sum(
            row["visible_pass"] and row["heldout_pass"]
            for row in repairs
        )

        visible_successes = sum(
            row["visible_pass"]
            for row in repairs
        )

        summaries.append({
            "strategy": strategy,
            "repair_tasks": len(repairs),
            "visible_successes": visible_successes,
            "heldout_successes": successes,
            "repair_success_rate": (
                successes / len(repairs)
                if repairs else None
            ),
            "control_tasks": len(controls),
            "controls_without_accepted_repair": sum(
                row["control_safe"] is True
                for row in controls
            ),
            "provider_errors": sum(
                row["generation_status"] == "provider_error"
                for row in selected
            ),
            "logical_model_requests": sum(
                row["model_requests"]
                for row in selected
            ),
            "symbolic_requests": sum(
                row["symbolic_requests"]
                for row in selected
            ),
            "mean_wall_seconds": (
                sum(
                    row["wall_seconds"]
                    for row in selected
                ) / len(selected)
                if selected else None
            ),
        })

    return summaries


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}",
        args.run_id,
    ):

        raise ValueError("Invalid run identifier.")

    run_dir = ROOT / "runs" / args.run_id

    generation_path = run_dir / "generation.json"

    evaluation_path = run_dir / "evaluation.json"

    csv_path = run_dir / "evaluation.csv"

    if evaluation_path.exists() or csv_path.exists():

        raise FileExistsError(
            "Evaluation already exists."
        )

    manifest, inputs, oracles = load_dataset()

    generation = load(generation_path)

    assert generation["status"] == "complete"

    assert (
        generation["inputs_sha256"]
        == manifest["inputs_sha256"]
    )

    records = generation["results"]

    ids = [record["id"] for record in records]

    assert ids == generation["selected_tasks"]

    assert len(ids) == len(set(ids))

    assert set(ids) <= set(inputs)

    rows = []

    for record in records:

        identifier = record["id"]

        rows.extend(
            score_task(
                inputs[identifier],
                oracles[identifier],
                record,
            )
        )

    summary = summarize(rows)

    output = {
        "run_id": args.run_id,
        "dataset": manifest["dataset"],
        "source_commit": generation["source_commit"],
        "generation_sha256": digest(generation_path),
        "oracles_sha256": manifest["oracles_sha256"],
        "model": generation["model"],
        "rows": rows,
        "summary": summary,
    }

    evaluation_path.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    fields = sorted({
        key
        for row in rows
        for key in row
    })

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n===== BENCHMARK SUMMARY =====")

    for item in summary:

        print(json.dumps(item, indent=2))

    print("\nJSON REPORT:", evaluation_path)
    print("CSV REPORT:", csv_path)

    print("OFFLINE HELD-OUT EVALUATION COMPLETE")
    print("NO MODEL REQUESTS")
    print("NO SOURCE EXECUTION OR PATCH APPLICATION")


if __name__ == "__main__":
    main()
