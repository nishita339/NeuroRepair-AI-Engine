"""Oracle-independent real-world localization pilot."""

import hashlib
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


raw = (ROOT / "manifest.json").read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "76f8e485a8a1c5d319dca8f30f654dd2f"
    "6581afa0935e7f8c3bb00bf631d2c33"
)

tasks = json.loads(raw)

assert len(tasks) == 20

results = []

service = BugLocalizationService(NoModelProvider())

for number, task in enumerate(tasks, 1):

    task_id = task["task_id"]

    print(
        f"Task {number}/20: {task_id}",
        file=sys.stderr,
    )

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

        data = path.read_bytes()

        assert hashlib.sha256(data).hexdigest() == record["sha256"]

        if not is_test(record["path"]):

            documents[record["path"]] = data.decode(
                "utf-8", errors="replace"
            )

    terms = query_terms(task["test_reference"])

    if not terms:
        terms = ["failure"]

    query = " ".join(terms)

    report = BugReport(
        title=query,
        description=query,
    )

    baseline = evaluate(
        lambda: {
            "files": lexical_rank(documents, terms),
            "functions": [],
        }
    )

    def neurorepair():

        analysis = service.analyze(
            str(source),
            report,
            explain=False,
            use_history=False,
        )

        result = asdict(analysis.localization)

        return {
            "files": [
                item for item in result["files"]
                if not is_test(item["relative_path"])
            ],
            "functions": [
                item for item in result["functions"]
                if not is_test(item["relative_path"])
            ],
        }

    engine = evaluate(neurorepair)

    results.append({
        "task_id": task_id,
        "query_terms": terms,
        "python_files": len(receipt["files"]),
        "lexical": baseline,
        "neurorepair": engine,
    })

    print(
        "Lexical:", baseline["status"],
        "| NeuroRepair:", engine["status"],
        file=sys.stderr,
    )

print(json.dumps({
    "dataset": "BugsInPy",
    "input_sha256": hashlib.sha256(raw).hexdigest(),
    "task_count": len(results),
    "model_requests": 0,
    "history_enabled": False,
    "results": results,
}, indent=2))

