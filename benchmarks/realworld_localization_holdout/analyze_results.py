"""Reproduce localization metrics and paired statistical comparisons."""

import argparse
import csv
import json
import math

from pathlib import Path

ROOT = Path(__file__).resolve().parent

SEED = 20270102
RESAMPLES = 100_000


def rank(value):

    return int(value) if value else None


def reciprocal(value):

    return 1 / value if value and value <= 10 else 0.0


def load(dataset):

    path = ROOT / "results" / f"{dataset}_per_task.csv"

    with path.open(newline="") as file:

        return list(csv.DictReader(file))


def calculate(rows, level):

    values = [
        rank(row[f"{level}_rank"])
        for row in rows
        if row[f"{level}_scorable"] == "True"
    ]

    if not values:
        return None

    return {
        "denominator": len(values),
        **{
            f"top{k}": sum(
                r is not None and r <= k
                for r in values
            ) / len(values)
            for k in (1, 3, 5)
        },
        "mrr_at_10": sum(
            reciprocal(r) for r in values
        ) / len(values),
    }


def mcnemar(before, after):

    gains = sum(
        a != 1 and b == 1
        for a, b in zip(before, after)
    )

    losses = sum(
        a == 1 and b != 1
        for a, b in zip(before, after)
    )

    n = gains + losses

    p = (
        min(
            1.0,
            2 * sum(
                math.comb(n, k)
                for k in range(min(gains, losses) + 1)
            ) / (2 ** n),
        )
        if n else 1.0
    )

    return {
        "gains": gains,
        "losses": losses,
        "p_value_unadjusted": p,
    }


def paired(rows, before, after, level, bootstrap):

    indexed = {
        (row["task_id"], row["strategy"]): row
        for row in rows
    }

    tasks = sorted({
        row["task_id"]
        for row in rows
    })

    tasks = [
        task for task in tasks
        if indexed[task, before][f"{level}_scorable"] == "True"
        and indexed[task, after][f"{level}_scorable"] == "True"
    ]

    old = [
        rank(indexed[task, before][f"{level}_rank"])
        for task in tasks
    ]

    new = [
        rank(indexed[task, after][f"{level}_rank"])
        for task in tasks
    ]

    differences = [
        reciprocal(b) - reciprocal(a)
        for a, b in zip(old, new)
    ]

    result = {
        "before": before,
        "after": after,
        "level": level,
        "paired_tasks": len(tasks),
        "mrr_difference": sum(differences) / len(tasks),
        "rank_wins": sum(x > 0 for x in differences),
        "rank_ties": sum(x == 0 for x in differences),
        "rank_losses": sum(x < 0 for x in differences),
        "mcnemar": mcnemar(old, new),
    }

    if bootstrap:

        import numpy as np

        rng = np.random.default_rng(SEED)

        values = np.asarray(differences)

        samples = values[
            rng.integers(
                0,
                len(values),
                (RESAMPLES, len(values)),
            )
        ].mean(axis=1)

        result["confidence_interval_95"] = (
            np.quantile(samples, [0.025, 0.975]).tolist()
        )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Requires NumPy.",
    )

    args = parser.parse_args()

    comparisons = [
        ("original_neurorepair", "robust_neurorepair", "file"),
        ("original_neurorepair", "test_guided_hybrid", "file"),
        ("lexical", "test_guided_hybrid", "file"),
        ("test_guided_lexical", "test_guided_hybrid", "file"),
        ("robust_neurorepair", "test_guided_hybrid", "file"),
        ("robust_neurorepair", "test_guided_hybrid", "function"),
        ("test_guided_hybrid", "llm_file_reranking", "file"),
        ("test_guided_hybrid", "llm_function_reranking", "function"),
    ]

    for dataset, expected in [
        ("development", 20),
        ("holdout", 30),
    ]:

        rows = load(dataset)

        summary = json.loads(
            (
                ROOT / "results"
                / f"{dataset}_summary.json"
            ).read_text()
        )

        assert len(rows) == expected * 11

        assert len({
            (row["task_id"], row["strategy"])
            for row in rows
        }) == len(rows)

        print("\nDATASET:", dataset)

        for strategy in summary["summary"]:

            selected = [
                row for row in rows
                if row["strategy"] == strategy["strategy"]
            ]

            assert len(selected) == expected

            for level, field in [
                ("file", "file_metrics_all_eligible"),
                ("function", "function_metrics"),
            ]:

                actual = calculate(selected, level)
                recorded = strategy[field]

                if actual is None:
                    assert recorded is None
                    continue

                for key, value in actual.items():

                    assert math.isclose(
                        value,
                        recorded[key],
                        abs_tol=1e-10,
                    ), (strategy["strategy"], key)

            print("METRICS VERIFIED:", strategy["strategy"])

        for comparison in comparisons:

            result = paired(
                rows,
                *comparison,
                args.bootstrap,
            )

            print(json.dumps(result))

    print("\nALL 550 EVALUATION ROWS VERIFIED")


if __name__ == "__main__":
    main()
