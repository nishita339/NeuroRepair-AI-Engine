"""Oracle-independent real-world localization pilot."""

import hashlib
import os
import json
import math
import re
import sys
import time

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ai_engine.bug_localization.service import BugLocalizationService
from ai_engine.bug_localization.schemas import BugReport


ROOT = Path("/benchmark/inputs")


class NoModelProvider:

    def chat(self, *args, **kwargs):
        raise RuntimeError("Model calls prohibited in static experiment")


def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


def is_test(name):

    path = Path(name)

    return (
        bool(
            {p.lower() for p in path.parts}
            & {"test", "tests", "testing"}
        )
        or path.name.lower().startswith("test_")
        or path.name.lower().endswith("_test.py")
        or path.name.lower() in {"conftest.py", "test.py"}
    )


def query_terms(reference):

    stop = {
        "test", "tests", "py", "python",
        "pytest", "unittest", "run", "testing",
    }

    terms = dict.fromkeys(
        token for token in tokenize(reference)
        if token not in stop
        and 2 <= len(token) <= 32
        and not token.isdigit()
    )

    return list(terms)[:12]


def lexical_rank(documents, terms):

    counts = {
        path: Counter(tokenize(text))
        for path, text in documents.items()
    }

    idf = {
        term: math.log(
            1 + len(counts) /
            (1 + sum(term in words for words in counts.values()))
        )
        for term in terms
    }

    rows = []

    for path, words in counts.items():

        path_words = set(tokenize(path))

        score = sum(
            idf[term] * (
                math.log1p(words[term])
                + 2 * int(term in path_words)
            )
            for term in terms
        )

        if score > 0:

            rows.append({
                "relative_path": path,
                "score": score,
            })

    return sorted(
        rows,
        key=lambda row: (
            -row["score"],
            row["relative_path"],
        )
    )


def evaluate(action):

    started = time.perf_counter()

    try:
        result = action()
        return {
            "status": "completed",
            "seconds": time.perf_counter() - started,
            **result,
        }

    except Exception as error:

        return {
            "status": "error",
            "seconds": time.perf_counter() - started,
            "error_type": type(error).__name__,
            "reason": str(error)[:500],
            "files": [],
            "functions": [],
        }


from ai_engine.bug_localization.test_evidence import (
    extract_test_evidence,
)

from ai_engine.bug_localization.ranking_fusion import (
    fuse_file_rankings,
)

from ai_engine.bug_localization.function_ranking import (
    rank_functions,
)

from ai_engine.repository.exceptions import RepositoryError


manifest_raw = (ROOT / "manifest.json").read_bytes()

assert hashlib.sha256(manifest_raw).hexdigest() == (
    "441347a89ace97dcd48e232aa2c93f3f7e658f81fcabe29efe7fef7e01fc8a81"
)

parent_raw = Path(
    "/benchmark/function.json"
).read_bytes()

parent_digest = hashlib.sha256(
    parent_raw
).hexdigest()

assert parent_digest == os.environ["PARENT_SHA256"]

generation = json.loads(parent_raw)

assert generation["task_count"] == 30

assert generation["input_sha256"] == (
    hashlib.sha256(manifest_raw).hexdigest()
)

tasks = {
    item["task_id"]: item
    for item in json.loads(manifest_raw)
}

assert len(tasks) == 30

service = BugLocalizationService(
    NoModelProvider()
)


def hierarchical(
    parent,
    source,
    terms,
    evidence_seconds,
):

    started = time.perf_counter()

    try:

        ranking = rank_functions(
            source,
            [
                item["relative_path"]
                for item in parent["files"]
            ],
            terms,
        )

        coverage = asdict(ranking)

        functions = coverage.pop("functions")

        status = "completed"

        error = None

    except RepositoryError as exception:

        functions = []
        coverage = None
        status = "error"
        error = type(exception).__name__

    elapsed = time.perf_counter() - started

    return {
        **parent,
        "functions": functions,
        "function_status": status,
        "function_error": error,
        "coverage": coverage,
        "function_seconds": elapsed,
        "seconds": (
            parent["seconds"]
            + elapsed
            + evidence_seconds
        ),
    }


for row in generation["results"]:

    task_id = row["task_id"]

    task = tasks[task_id]

    snapshot = ROOT / "snapshots" / task_id

    source = snapshot / "source"

    receipt = json.loads(
        (snapshot / "receipt.json").read_text()
    )

    assert receipt["commit"] == task["buggy_commit_id"]

    documents = {}

    for record in receipt["files"]:

        path = source / record["path"]

        assert not path.is_symlink()

        assert path.resolve().is_relative_to(
            source.resolve()
        )

        data = path.read_bytes()

        assert hashlib.sha256(
            data
        ).hexdigest() == record["sha256"]

        if not is_test(record["path"]):

            documents[record["path"]] = data.decode(
                "utf-8", errors="replace"
            )

    started = time.perf_counter()

    try:

        evidence = extract_test_evidence(
            source,
            task["test_reference"],
            row["query_terms"],
        )

        evidence_data = asdict(evidence)

        terms = list(evidence.expanded_terms)

    except RepositoryError as error:

        terms = list(row["query_terms"])

        evidence_data = {
            "status": "error",
            "error_type": type(error).__name__,
            "expanded_terms": terms,
        }

    evidence_seconds = (
        time.perf_counter() - started
    )

    evidence_data["seconds"] = evidence_seconds

    row["test_evidence"] = evidence_data

    query = " ".join(terms)

    report = BugReport(
        title=query[:150],
        description=query,
    )

    lexical = evaluate(
        lambda: {
            "files": lexical_rank(
                documents,
                terms,
            ),
            "functions": [],
        }
    )

    def robust_action():

        analysis = service.analyze(
            str(source),
            report,
            explain=False,
            use_history=False,
            robust=True,
        )

        result = asdict(
            analysis.localization
        )

        return {
            "files": [
                item for item in result["files"]
                if not is_test(
                    item["relative_path"]
                )
            ],
            "functions": [
                item for item in result["functions"]
                if not is_test(
                    item["relative_path"]
                )
            ],
        }

    robust = evaluate(robust_action)

    def fusion_action():

        candidates = fuse_file_rankings(
            [
                item["relative_path"]
                for item in lexical["files"]
            ],
            [
                item["relative_path"]
                for item in robust["files"]
            ],
        )

        return {
            "files": [
                asdict(item)
                for item in candidates
            ],
            "functions": [],
        }

    hybrid = evaluate(fusion_action)

    hybrid["component_statuses"] = {
        "lexical": lexical["status"],
        "symbolic": robust["status"],
    }

    hybrid["degraded"] = (
        "error" in hybrid["component_statuses"].values()
    )

    if all(
        value == "error"
        for value in hybrid["component_statuses"].values()
    ):
        hybrid["status"] = "error"

    hybrid["fusion_seconds"] = hybrid["seconds"]

    hybrid["seconds"] += (
        lexical["seconds"]
        + robust["seconds"]
    )

    row["test_guided_lexical"] = {
        **lexical,
        "seconds": (
            lexical["seconds"]
            + evidence_seconds
        ),
    }

    row["test_guided_robust"] = hierarchical(
        robust,
        source,
        terms,
        evidence_seconds,
    )

    row["test_guided_hybrid"] = hierarchical(
        hybrid,
        source,
        terms,
        evidence_seconds,
    )

    print(
        task_id,
        "| Evidence:", evidence_data["status"],
        "| Base:", row["query_terms"],
        "| Expanded:", terms,
        "| Hybrid functions:",
        len(
            row["test_guided_hybrid"]["functions"]
        ),
        file=sys.stderr,
    )

generation["evidence_parent_sha256"] = (
    parent_digest
)

generation["model_requests"] = 0

generation["timing_note"] = (
    "Existing strategies retain frozen timings. "
    "New strategies use measured component timings "
    "summed for each strategy."
)

print(json.dumps(generation, indent=2))
