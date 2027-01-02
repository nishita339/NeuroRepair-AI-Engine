"""Isolated developer-patch localization oracle."""

import ast
import difflib
import hashlib
import io
import json
import re
import shutil
import subprocess
import tokenize

from pathlib import Path

BASE = Path.home() / "neurorepair-datasets"

DEV = BASE / "neurorepair-pilot-01"
HOLDOUT = BASE / "neurorepair-holdout-01"


def git(repo, *args):

    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        timeout=600,
    )


def sha(data):

    return hashlib.sha256(data).hexdigest()


def is_test(name):

    path = Path(name)

    return (
        bool(
            {part.lower() for part in path.parts}
            & {"test", "tests", "testing"}
        )
        or path.name.lower().startswith("test_")
        or path.name.lower().endswith("_test.py")
        or path.name.lower() in {
            "conftest.py",
            "test.py",
        }
    )


def decode_source(raw):

    encoding, _ = tokenize.detect_encoding(
        io.BytesIO(raw).readline
    )

    return raw.decode(encoding)


def map_functions(before, after):

    try:

        old = decode_source(before)
        new = decode_source(after)

        tree = ast.parse(old)

    except (SyntaxError, UnicodeError, LookupError):

        return [], "parse_error"

    old_lines = old.splitlines()
    new_lines = new.splitlines()

    matcher = difflib.SequenceMatcher(
        None,
        old_lines,
        new_lines,
        autojunk=False,
    )

    changed = set()
    insertions = set()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():

        if tag in {"replace", "delete"}:

            changed.update(
                range(i1 + 1, i2 + 1)
            )

        elif tag == "insert":

            insertions.add(i1)

    functions = []

    for node in ast.walk(tree):

        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue

        start = node.lineno
        end = node.end_lineno

        if any(
            start <= line <= end
            for line in changed
        ) or any(
            start <= boundary < end
            for boundary in insertions
        ):

            functions.append({
                "name": node.name,
                "start_line": start,
                "end_line": end,
            })

    functions.sort(
        key=lambda x: (
            x["start_line"],
            x["end_line"],
            x["name"],
        )
    )

    return functions, "mapped"


def ensure_commit(repo, url, commit):

    assert re.fullmatch(
        r"[0-9a-f]{40}",
        commit,
    )

    check = subprocess.run(
        [
            "git", "-C", str(repo),
            "cat-file", "-e",
            commit + "^{commit}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if check.returncode:

        git(
            repo,
            "fetch",
            "--depth=1",
            "--no-tags",
            url,
            commit,
        )

    actual = git(
        repo, "rev-parse",
        commit + "^{commit}",
    ).decode().strip()

    assert actual == commit


def oracle(root, task):

    task_id = task["task_id"]
    project = task["project"]

    assert re.fullmatch(
        r"[A-Za-z0-9_-]+",
        project,
    )

    url = task["repository_url"]

    assert url.startswith(
        "https://github.com/"
    )

    buggy = task["buggy_commit_id"]
    fixed = task["fixed_commit_id"]

    cache = root / "oracle/git-cache"
    cache.mkdir(parents=True, exist_ok=True)

    repo = cache / project

    if not repo.exists():

        snapshot_cache = (
            root / "snapshot-git-cache" / project
        )

        if snapshot_cache.exists():

            shutil.copytree(
                snapshot_cache,
                repo,
            )

        else:

            subprocess.run(
                ["git", "init", "--bare", str(repo)],
                check=True,
            )

    ensure_commit(repo, url, buggy)
    ensure_commit(repo, url, fixed)

    raw = git(
        repo,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-status",
        "-z",
        buggy,
        fixed,
        "--",
    )

    entries = raw.split(b"\0")

    if entries[-1] == b"":
        entries.pop()

    assert len(entries) % 2 == 0

    modified = []
    added = []
    deleted = []
    targets = []

    for index in range(0, len(entries), 2):

        status = entries[index].decode("ascii")
        path = entries[index + 1].decode("utf-8")

        if not path.endswith(".py"):
            continue

        if status == "A":
            added.append(path)
            continue

        if status == "D":
            deleted.append(path)
            continue

        if status != "M":
            continue

        before = git(
            repo, "cat-file", "blob",
            f"{buggy}:{path}",
        )

        after = git(
            repo, "cat-file", "blob",
            f"{fixed}:{path}",
        )

        functions, mapping_status = map_functions(
            before,
            after,
        )

        test_file = is_test(path)

        modified.append({
            "path": path,
            "is_test": test_file,
            "functions": functions,
            "function_mapping_status": mapping_status,
        })

        if not test_file:

            targets.append(path)

    return {
        "task_id": task_id,
        "buggy_commit": buggy,
        "fixed_commit": fixed,
        "added_python_files": sorted(added),
        "deleted_python_files": sorted(deleted),
        "modified_python_files": modified,
        "production_file_targets": sorted(set(targets)),
        "file_localization_scorable": bool(targets),
    }


def comparable(record):

    files = set(
        record["production_file_targets"]
    )

    functions = {
        (
            item["path"],
            function["start_line"],
            function["end_line"],
        )
        for item in record["modified_python_files"]
        if not item["is_test"]
        for function in item["functions"]
    }

    return files, functions


# Validate the reconstructed algorithm against
# the existing development oracle before holdout.

inputs = {
    item["task_id"]: item
    for item in json.loads(
        (DEV / "inputs/manifest.json").read_text()
    )
}

dev_tasks = json.loads(
    (DEV / "oracle/commit_manifest.json").read_text()
)

assert len(dev_tasks) == 20

mismatches = []

print("===== DEVELOPMENT ORACLE PARITY =====")

for item in dev_tasks:

    task = dict(inputs[item["task_id"]])
    task.update(item)

    task_id = task["task_id"]

    existing = json.loads(
        (
            DEV / "oracle/localization"
            / f"{task_id}.json"
        ).read_text()
    )

    generated = oracle(DEV, task)

    old_files, old_functions = comparable(existing)

    new_files, new_functions = comparable(generated)

    same_files = old_files == new_files

    same_functions = old_functions == new_functions

    print(
        task_id,
        "| Files:", same_files,
        "| Functions:", same_functions,
    )

    if not same_files or not same_functions:

        mismatches.append(task_id)

print("MISMATCHES:", mismatches)

if mismatches:

    raise SystemExit(
        "Development oracle parity failed. "
        "Holdout labels were not generated."
    )

print("DEVELOPMENT ORACLE PARITY: PASSED")

# Only proceed if the previous scoring labels
# were reproduced on all development tasks.

raw = (
    HOLDOUT
    / "oracle/commit_manifest.json"
).read_bytes()

assert sha(raw) == (
    "f41b3ba8776cdd7f1638870c2b4ce1e085"
    "e0623feeec53bbb99a081ae6599881"
)

tasks = json.loads(raw)

assert len(tasks) == 30

output = HOLDOUT / "oracle/localization"

output.mkdir(exist_ok=True)

completed = 0
failures = []
file_eligible = 0
function_eligible = 0

print("\n===== HOLDOUT ORACLE PREPARATION =====")

for task in tasks:

    task_id = task["task_id"]

    try:

        result = oracle(HOLDOUT, task)

        files, functions = comparable(result)

        path = output / f"{task_id}.json"

        payload = (
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            ) + "\n"
        ).encode()

        if path.exists():

            assert path.read_bytes() == payload

        else:

            temp = path.with_suffix(".tmp")
            temp.write_bytes(payload)
            temp.replace(path)

        completed += 1
        file_eligible += bool(files)
        function_eligible += bool(functions)

        print(task_id, "| COMPLETED")

    except Exception as error:

        failures.append(task_id)

        print(
            task_id,
            "| ERROR:",
            type(error).__name__,
        )

print("\n===== HOLDOUT ORACLE SUMMARY =====")

print("COMPLETED:", completed)
print("FAILED:", len(failures))
print("FILE-ELIGIBLE:", file_eligible)
print("FUNCTION-ELIGIBLE:", function_eligible)
print("FAILED TASKS:", failures)

assert completed == 30

print("ORACLES STORED SEPARATELY")
print("NO SOURCE EXECUTION")
print("NO MODEL REQUESTS")
