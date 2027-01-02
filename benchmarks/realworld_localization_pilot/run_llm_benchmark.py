"""Local LLM reranking with frozen static candidates."""

import hashlib
import json
import os
import sys
import time

from dataclasses import asdict
from pathlib import Path

from ai_engine.bug_localization.rerank_context import (
    build_candidate_context,
)

from ai_engine.bug_localization.llm_reranking import (
    rerank_candidates,
    prepare_prompt,
)

from ai_engine.bug_localization.local_reranking import (
    LocalRerankingProvider,
    MAX_INPUT_BYTES,
)

from ai_engine.repository.exceptions import RepositoryError

ROOT = Path("/benchmark/inputs")

raw = Path("/benchmark/evidence.json").read_bytes()

digest = hashlib.sha256(raw).hexdigest()

assert digest == os.environ["PARENT_SHA256"]

generation = json.loads(raw)

assert generation["task_count"] == 20
assert generation["model_requests"] == 0

manifest_raw = (
    ROOT / "manifest.json"
).read_bytes()

assert hashlib.sha256(manifest_raw).hexdigest() == (
    "76f8e485a8a1c5d319dca8f30f654dd2f"
    "6581afa0935e7f8c3bb00bf631d2c33"
)

assert generation["input_sha256"] == (
    hashlib.sha256(manifest_raw).hexdigest()
)

tasks = {
    item["task_id"]: item
    for item in json.loads(manifest_raw)
}

assert len(tasks) == 20

assert set(tasks) == {
    item["task_id"]
    for item in generation["results"]
}

def compact_context(query, contexts):

    for limit in (600, 450, 300, 200, 100):

        compact = [
            {
                **item,
                "source": item["source"][:limit],
            }
            for item in contexts
        ]

        try:

            system, payload = prepare_prompt(
                query,
                compact,
            )

        except ValueError:

            continue

        if len(
            (system + payload).encode("utf-8")
        ) <= MAX_INPUT_BYTES:

            return compact, limit

    raise ValueError(
        "Unable to fit context budget."
    )

def rerank(
    source,
    items,
    query,
    terms,
    fingerprints,
    kind,
):

    started = time.perf_counter()

    adapter = LocalRerankingProvider()

    order = tuple(range(len(items)))

    metadata = {
        "status": "skipped",
        "reason": "Insufficient candidates.",
        "actual_model_calls": 0,
        "metrics": {},
    }

    if len(items) >= 2:

        try:

            contexts = build_candidate_context(
                source,
                items,
                terms,
                kind=kind,
            )

            for item in contexts:

                assert item["source_sha256"] == (
                    fingerprints[
                        item["relative_path"]
                    ]
                )

            compact, limit = compact_context(
                query,
                contexts,
            )

            result = rerank_candidates(
                query,
                compact,
                adapter,
            )

            order = result.order + tuple(
                range(len(compact), len(items))
            )

            metadata = {
                **asdict(result),
                "snippet_limit": limit,
                "actual_model_calls": (
                    adapter.actual_model_calls
                ),
                "metrics": adapter.metrics,
                "context_provenance": [
                    {
                        "relative_path":
                            item["relative_path"],
                        "source_sha256":
                            item["source_sha256"],
                        "snippet_start_line":
                            item["snippet_start_line"],
                        "snippet_end_line":
                            item["snippet_end_line"],
                        "snippet_chars":
                            len(item["source"]),
                    }
                    for item in compact
                ],
            }

        except (RepositoryError, ValueError) as error:

            metadata = {
                "status": "fallback",
                "reason": type(error).__name__,
                "actual_model_calls": (
                    adapter.actual_model_calls
                ),
                "metrics": adapter.metrics,
            }

    assert sorted(order) == list(
        range(len(items))
    )

    assert adapter.actual_model_calls <= 1

    metadata["seconds"] = (
        time.perf_counter() - started
    )

    return [
        items[index]
        for index in order
    ], metadata

total_calls = 0

for row in generation["results"]:

    task_id = row["task_id"]

    task = tasks[task_id]

    snapshot = ROOT / "snapshots" / task_id

    source = snapshot / "source"

    receipt = json.loads(
        (snapshot / "receipt.json").read_text()
    )

    assert receipt["commit"] == (
        task["buggy_commit_id"]
    )

    fingerprints = {}

    for item in receipt["files"]:

        path = source / item["path"]

        assert not path.is_symlink()

        assert path.resolve().is_relative_to(
            source.resolve()
        )

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == item["sha256"]

        fingerprints[item["path"]] = digest

    parent = row["test_guided_hybrid"]

    terms = row["test_evidence"]["expanded_terms"]

    query = (
        "Test reference: "
        + task["test_reference"]
        + ". Evidence terms: "
        + " ".join(terms)
    )

    files, file_meta = rerank(
        source,
        parent["files"],
        query,
        terms,
        fingerprints,
        "file",
    )

    functions, function_meta = rerank(
        source,
        parent["functions"],
        query,
        terms,
        fingerprints,
        "function",
    )

    row["llm_file_reranking"] = {
        **parent,
        "files": files,
        "reranking": file_meta,
        "seconds": (
            parent["seconds"]
            + file_meta["seconds"]
        ),
    }

    row["llm_function_reranking"] = {
        **parent,
        "functions": functions,
        "reranking": function_meta,
        "seconds": (
            parent["seconds"]
            + function_meta["seconds"]
        ),
    }

    total_calls += (
        file_meta["actual_model_calls"]
        + function_meta["actual_model_calls"]
    )

    assert total_calls <= 40

    print(
        task_id,
        "| File:", file_meta["status"],
        "| Function:", function_meta["status"],
        "| Total calls:", total_calls,
        file=sys.stderr,
        flush=True,
    )

generation["llm_parent_sha256"] = os.environ[
    "PARENT_SHA256"
]

generation["model_requests"] = total_calls

generation["timing_note"] = (
    "Frozen static timings plus measured live "
    "reranking stage runtimes."
)

print(json.dumps(generation, indent=2))
