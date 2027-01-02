"""Oracle-independent fusion of frozen localization rankings."""

import hashlib
import json
import time

from dataclasses import asdict
from pathlib import Path

from ai_engine.bug_localization.ranking_fusion import (
    RRF_K,
    MAX_RANKED_FILES,
    fuse_file_rankings,
)


def load(path, expected):

    raw = Path(path).read_bytes()

    assert hashlib.sha256(raw).hexdigest() == expected

    data = json.loads(raw)

    assert data["task_count"] == 20
    assert data["model_requests"] == 0
    assert data["history_enabled"] is False
    assert len(data["results"]) == 20

    return data


original_sha = (
    "696bba1b0aab803eb23ca1d9f17265e7c"
    "4d414f4bbf451f0a6aee96088216ab7"
)

robust_sha = (
    "970295589b6e0702d6dfab015eee54876"
    "c2ec8f37be0ff6efda9208b1c1fc5b6"
)

original = load(
    "/benchmark/original.json",
    original_sha,
)

robust = load(
    "/benchmark/robust.json",
    robust_sha,
)

assert original["dataset"] == robust["dataset"]

assert original["input_sha256"] == robust["input_sha256"]

previous = {
    row["task_id"]: row
    for row in original["results"]
}

assert len(previous) == 20

assert set(previous) == {
    row["task_id"]
    for row in robust["results"]
}

results = []

for row in robust["results"]:

    task_id = row["task_id"]

    old = previous[task_id]

    assert old["query_terms"] == row["query_terms"]

    assert old["python_files"] == row["python_files"]

    lexical = row["lexical"]

    symbolic = row["neurorepair"]

    assert lexical["status"] == "completed"

    assert symbolic["status"] == "completed"

    assert old["lexical"]["files"] == lexical["files"]

    lexical_paths = [
        item["relative_path"]
        for item in lexical["files"]
    ]

    symbolic_paths = [
        item["relative_path"]
        for item in symbolic["files"]
    ]

    started = time.perf_counter()

    fused = fuse_file_rankings(
        lexical_paths,
        symbolic_paths,
    )

    elapsed = time.perf_counter() - started

    candidates = [asdict(item) for item in fused]

    assert len(candidates) <= MAX_RANKED_FILES

    assert all(
        item["relative_path"] in (
            set(lexical_paths) | set(symbolic_paths)
        )
        for item in candidates
    )

    hybrid = {
        "status": "completed",
        "files": candidates,
        "functions": [],
        "fusion_seconds": elapsed,
        "seconds": (
            lexical["seconds"]
            + symbolic["seconds"]
            + elapsed
        ),
    }

    results.append({
        "task_id": task_id,
        "query_terms": row["query_terms"],
        "python_files": row["python_files"],
        "lexical": lexical,
        "original_neurorepair": old["neurorepair"],
        "robust_neurorepair": symbolic,
        "hybrid_rrf": hybrid,
    })


print(json.dumps({
    "dataset": robust["dataset"],
    "input_sha256": robust["input_sha256"],
    "task_count": len(results),
    "model_requests": 0,
    "history_enabled": False,
    "source_generations": {
        "original_sha256": original_sha,
        "robust_sha256": robust_sha,
    },
    "fusion_config": {
        "k": RRF_K,
        "max_files": MAX_RANKED_FILES,
        "lexical_weight": 1,
        "symbolic_weight": 1,
    },
    "timing_note": (
        "Hybrid seconds are the sum of frozen component "
        "runtimes and measured fusion overhead."
    ),
    "results": results,
}, indent=2))
