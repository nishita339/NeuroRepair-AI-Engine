"""Offline scoring of frozen real-world localization results."""

import argparse
import csv
import hashlib
import json
import re
import statistics

from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument("--pilot-root", required=True)
parser.add_argument("--run-id", required=True)
parser.add_argument("--generation-sha256", required=True)

args = parser.parse_args()

assert re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id)

root = Path(args.pilot_root).resolve()
run = root / "runs" / args.run_id

raw = (run / "generation.json").read_bytes()

digest = hashlib.sha256(raw).hexdigest()

assert digest == args.generation_sha256

generation = json.loads(raw)

assert generation["task_count"] == 20
assert 0 <= generation["model_requests"] <= 40

assert generation["model_requests"] == sum(
    item[strategy]["reranking"]["actual_model_calls"]
    for item in generation["results"]
    for strategy in (
        "llm_file_reranking",
        "llm_function_reranking",
    )
)

results = generation["results"]

assert len(results) == 20

assert len({
    row["task_id"] for row in results
}) == 20

rows = []
oracle_hashes = {}

def first_rank(items, targets):

    for index, item in enumerate(items, 1):

        if item in targets:
            return index

    return None


for result in results:

    task_id = result["task_id"]

    assert re.fullmatch(r"[A-Za-z0-9_-]+", task_id)

    oracle_raw = (
        root / "oracle/localization" / (task_id + ".json")
    ).read_bytes()

    oracle_hashes[task_id] = hashlib.sha256(
        oracle_raw
    ).hexdigest()

    oracle = json.loads(oracle_raw)

    assert oracle["task_id"] == task_id

    targets = set(oracle["production_file_targets"])

    function_targets = {
        (
            item["path"],
            function["start_line"],
            function["end_line"]
        )
        for item in oracle["modified_python_files"]
        if not item["is_test"]
        for function in item["functions"]
    }

    for strategy in (
        "lexical",
        "original_neurorepair",
        "robust_neurorepair",
        "hybrid_rrf",
        "hierarchical_robust",
        "hierarchical_hybrid",
        "test_guided_lexical",
        "test_guided_robust",
        "test_guided_hybrid",
        "llm_file_reranking",
        "llm_function_reranking",
    ):

        candidate = result[strategy]

        paths = [
            item["relative_path"]
            for item in candidate["files"]
        ]

        assert len(paths) == len(set(paths))

        file_rank = first_rank(paths, targets)

        function_rank = None

        if strategy in (
                    "original_neurorepair",
                    "robust_neurorepair",
                    "hierarchical_robust",
                    "hierarchical_hybrid",
                    "test_guided_robust",
                    "test_guided_hybrid",
                    "llm_function_reranking",
                ):

            symbols = [
                (
                    item["relative_path"],
                    item["start_line"],
                    item["end_line"]
                )
                for item in candidate["functions"]
            ]

            function_rank = first_rank(
                symbols,
                function_targets
            )

        rows.append({
            "task_id": task_id,
            "strategy": strategy,
            "status": candidate["status"],
            "query_expanded": (
                result["test_evidence"]["status"]
                == "expanded"
            ),
            "function_status": candidate.get(
                "function_status"
            ),
            "file_scorable": bool(targets),
            "file_rank": file_rank,
            "function_scorable": (
                strategy in (
                    "original_neurorepair",
                    "robust_neurorepair",
                    "hierarchical_robust",
                    "hierarchical_hybrid",
                    "test_guided_robust",
                    "test_guided_hybrid",
                    "llm_function_reranking",
                )
                and bool(function_targets)
            ),
            "function_rank": function_rank,
            "candidate_files": len(paths),
            "seconds": candidate["seconds"],
            "error_type": candidate.get("error_type"),
            "reason": candidate.get("reason"),
        })


def metrics(items, field):

    count = len(items)

    if not count:
        return None

    ranks = [item[field] for item in items]

    return {
        "denominator": count,
        "top1": sum(r == 1 for r in ranks) / count,
        "top3": sum(
            r is not None and r <= 3
            for r in ranks
        ) / count,
        "top5": sum(
            r is not None and r <= 5
            for r in ranks
        ) / count,
        "mrr": sum(
            1 / r if r is not None else 0
            for r in ranks
        ) / count,
        "mrr_at_10": sum(
            1 / r if r is not None and r <= 10 else 0
            for r in ranks
        ) / count,
    }


summary = []

for strategy in (
        "lexical",
        "original_neurorepair",
        "robust_neurorepair",
        "hybrid_rrf",
        "hierarchical_robust",
        "hierarchical_hybrid",
        "test_guided_lexical",
        "test_guided_robust",
        "test_guided_hybrid",
        "llm_file_reranking",
        "llm_function_reranking",
    ):

    selected = [
        row for row in rows
        if row["strategy"] == strategy
    ]

    eligible = [
        row for row in selected
        if row["file_scorable"]
    ]

    completed = [
        row for row in selected
        if row["status"] == "completed"
    ]

    failures = [
        row for row in selected
        if row["status"] == "error"
    ]

    result = {
        "strategy": strategy,
        "tasks": len(selected),
        "completed": len(completed),
        "failed": len(failures),
        "file_metrics_all_eligible": metrics(
            eligible, "file_rank"
        ),
        "file_metrics_completed_only": metrics(
            [
                row for row in eligible
                if row["status"] == "completed"
            ],
            "file_rank"
        ),
        "function_metrics": metrics(
            [
                row for row in selected
                if row["function_scorable"]
            ],
            "function_rank"
        ),
        "mean_seconds": statistics.mean(
            row["seconds"] for row in selected
        ),
        "error_counts": dict(Counter(
            row["error_type"] for row in failures
        )),
    }

    summary.append(result)

    print("\n===== STRATEGY:", strategy, "=====")

    print(json.dumps(result, indent=2))

    for row in failures:
        print(
            row["task_id"],
            row["error_type"],
            row["reason"],
        )


evaluation = {
    "generation_sha256": digest,
    "oracle_sha256": oracle_hashes,
    "summary": summary,
    "rows": rows,
}

json_path = run / "evaluation.json"
csv_path = run / "evaluation.csv"

assert not json_path.exists()
assert not csv_path.exists()

json_path.write_text(
    json.dumps(evaluation, indent=2) + "\n"
)

with csv_path.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n========================================")
print("OFFLINE LOCALIZATION SCORING COMPLETE")
print("STRATEGY EVALUATIONS:", len(rows))
print("JSON:", json_path)
print("CSV:", csv_path)
print("MODEL REQUESTS: 0")
print("GENERATION RESULT PRESERVED")
print("========================================")

