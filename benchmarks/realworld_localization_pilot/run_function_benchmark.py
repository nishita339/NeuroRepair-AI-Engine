"""Oracle-independent hierarchical localization benchmark."""

import hashlib
import json
import os
import time

from dataclasses import asdict
from pathlib import Path

from ai_engine.bug_localization.function_ranking import (
    rank_functions,
)

from ai_engine.repository.exceptions import RepositoryError


ROOT = Path("/benchmark/inputs")

raw = Path("/benchmark/fusion.json").read_bytes()

digest = hashlib.sha256(raw).hexdigest()

assert digest == os.environ["FUSION_SHA256"]

generation = json.loads(raw)

manifest_raw = (ROOT / "manifest.json").read_bytes()

assert hashlib.sha256(manifest_raw).hexdigest() == (
    "76f8e485a8a1c5d319dca8f30f654dd2f"
    "6581afa0935e7f8c3bb00bf631d2c33"
)

assert generation["input_sha256"] == (
    hashlib.sha256(manifest_raw).hexdigest()
)

assert generation["task_count"] == 20

assert generation["model_requests"] == 0

manifest = {
    item["task_id"]: item
    for item in json.loads(manifest_raw)
}

assert len(manifest) == 20

assert set(manifest) == {
    row["task_id"]
    for row in generation["results"]
}

for row in generation["results"]:

    task_id = row["task_id"]

    snapshot = ROOT / "snapshots" / task_id

    source = snapshot / "source"

    receipt = json.loads(
        (snapshot / "receipt.json").read_text()
    )

    assert receipt["commit"] == (
        manifest[task_id]["buggy_commit_id"]
    )

    for record in receipt["files"]:

        path = source / record["path"]

        assert path.resolve().is_relative_to(
            source.resolve()
        )

        assert not path.is_symlink()

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == record["sha256"]

    for parent, strategy in (
        (
            "robust_neurorepair",
            "hierarchical_robust",
        ),
        (
            "hybrid_rrf",
            "hierarchical_hybrid",
        ),
    ):

        candidate = row[parent]

        paths = [
            item["relative_path"]
            for item in candidate["files"]
        ]

        started = time.perf_counter()

        try:

            ranking = rank_functions(
                source,
                paths,
                row["query_terms"],
            )

            coverage = asdict(ranking)

            functions = coverage.pop("functions")

            function_status = "completed"

            error = None

        except RepositoryError as exception:

            functions = []

            coverage = None

            function_status = "error"

            error = type(exception).__name__

        elapsed = time.perf_counter() - started

        row[strategy] = {
            "status": candidate["status"],
            "function_status": function_status,
            "function_error": error,
            "files": candidate["files"],
            "functions": functions,
            "coverage": coverage,
            "function_seconds": elapsed,
            "seconds": candidate["seconds"] + elapsed,
        }

generation["parent_generation_sha256"] = digest

generation["model_requests"] = 0

generation["timing_note"] = (
    "Combined timings are frozen parent runtimes "
    "plus measured function ranking overhead."
)

print(json.dumps(generation, indent=2))
