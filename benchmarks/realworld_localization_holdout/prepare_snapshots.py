"""Prepare immutable Python snapshots from buggy Git commits."""

import json
import hashlib
import subprocess
import tempfile
import shutil

from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

ROOT = Path.home() / (
    "neurorepair-datasets/neurorepair-holdout-01"
)

raw = (ROOT / "inputs/manifest.json").read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "441347a89ace97dcd48e232aa2c93f3f7"
    "e658f81fcabe29efe7fef7e01fc8a81"
)

tasks = json.loads(raw)

assert len(tasks) == 30

cache = ROOT / "snapshot-git-cache"

snapshots = ROOT / "inputs/snapshots"

cache.mkdir(exist_ok=True)

snapshots.mkdir(exist_ok=True)

MAX_FILES = 25000
MAX_BYTES = 256 * 1024 * 1024

def git(repo, *args):

    return subprocess.check_output(
        [
            "git",
            "-c", "core.hooksPath=/dev/null",
            "-C", str(repo),
            *args,
        ],
        timeout=1800,
    )

def prepare_repository(task):

    project = task["project"]

    url = task["repository_url"]

    parsed = urlparse(url)

    assert parsed.scheme == "https"

    assert parsed.hostname == "github.com"

    repo = cache / project

    commit = task["buggy_commit_id"]

    if not repo.exists():

        subprocess.run(
            ["git", "init", "--bare", str(repo)],
            check=True,
        )

    exists = subprocess.run(
        [
            "git", "-C", str(repo),
            "cat-file", "-e",
            commit + "^{commit}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if exists.returncode != 0:

        print(
            "FETCHING BUGGY COMMIT:",
            commit,
            flush=True,
        )

        subprocess.run(
            [
                "git",
                "-c", "core.hooksPath=/dev/null",
                "-C", str(repo),
                "fetch",
                "--depth=1",
                "--no-tags",
                url,
                commit,
            ],
            check=True,
            timeout=1800,
        )

    resolved = git(
        repo,
        "rev-parse",
        commit + "^{commit}",
    ).decode().strip()

    assert resolved == commit

    return repo

def inventory(repo, commit):

    raw = git(
        repo,
        "ls-tree",
        "-r",
        "-l",
        "-z",
        commit,
    )

    records = []

    for entry in raw.split(b"\0"):

        if not entry:
            continue

        header, name = entry.split(b"\t", 1)

        mode, kind, object_id, size = (
            header.split()
        )

        if (
            kind != b"blob"
            or mode not in {
                b"100644", b"100755"
            }
        ):
            continue

        path = name.decode("utf-8")

        if not path.endswith(".py"):
            continue

        relative = PurePosixPath(path)

        if (
            relative.is_absolute()
            or "\\" in path
            or any(
                part in {"", ".", ".."}
                for part in path.split("/")
            )
        ):

            raise RuntimeError(
                "Unsafe repository path."
            )

        records.append({
            "path": path,
            "blob": object_id.decode(),
            "size": int(size),
        })

    records.sort(
        key=lambda item: item["path"]
    )

    total_size = sum(
        row["size"]
        for row in records
    )

    if not records:

        raise RuntimeError(
            "No Python source files."
        )

    if len(records) > MAX_FILES:

        raise RuntimeError(
            "Snapshot file budget exceeded."
        )

    if total_size > MAX_BYTES:

        raise RuntimeError(
            "Snapshot byte budget exceeded."
        )

    return records, total_size

def verify_existing(destination, task):

    receipt = json.loads(
        (destination / "receipt.json").read_text()
    )

    assert receipt["commit"] == (
        task["buggy_commit_id"]
    )

    for record in receipt["files"]:

        path = (
            destination
            / "source"
            / record["path"]
        )

        assert not path.is_symlink()

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == record["sha256"]

    return receipt

def create_snapshot(task):

    destination = (
        snapshots / task["task_id"]
    )

    if destination.exists():

        receipt = verify_existing(
            destination,
            task,
        )

        return receipt, "reused"

    repo = prepare_repository(task)

    commit = task["buggy_commit_id"]

    records, total_size = inventory(
        repo, commit
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix=".snapshot-",
            dir=snapshots,
        )
    )

    try:

        source = staging / "source"

        source.mkdir()

        files = []

        process = subprocess.Popen(
            [
                "git",
                "-C", str(repo),
                "cat-file",
                "--batch",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

        try:

            for record in records:

                process.stdin.write(
                    (
                        record["blob"] + "\n"
                    ).encode()
                )

                process.stdin.flush()

                header = (
                    process.stdout.readline()
                    .decode()
                    .strip()
                    .split()
                )

                assert len(header) == 3

                assert header[0] == record["blob"]

                assert header[1] == "blob"

                size = int(header[2])

                assert size == record["size"]

                data = process.stdout.read(size)

                assert len(data) == size

                assert process.stdout.read(1) == b"\n"

                path = source / record["path"]

                path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                path.write_bytes(data)

                files.append({
                    "path": record["path"],
                    "size": size,
                    "sha256": hashlib.sha256(
                        data
                    ).hexdigest(),
                })

            process.stdin.close()

            assert process.wait(timeout=30) == 0

        finally:

            if process.poll() is None:

                process.kill()
                process.wait()

        receipt = {
            "task_id": task["task_id"],
            "project": task["project"],
            "commit": commit,
            "file_count": len(files),
            "source_bytes": total_size,
            "files": files,
        }

        (staging / "receipt.json").write_text(
            json.dumps(
                receipt,
                indent=2,
            ) + "\n"
        )

        staging.rename(destination)

        return receipt, "created"

    finally:

        if staging.exists():

            shutil.rmtree(staging)

results = []

for number, task in enumerate(tasks, 1):

    print(
        f"\n===== TASK {number}/30: "
        f"{task['task_id']} =====",
        flush=True,
    )

    try:

        receipt, action = create_snapshot(task)

        row = {
            "task_id": task["task_id"],
            "status": "completed",
            "action": action,
            "files": receipt["file_count"],
            "source_bytes": receipt["source_bytes"],
        }

    except Exception as error:

        row = {
            "task_id": task["task_id"],
            "status": "error",
            "error_type": type(error).__name__,
            "reason": str(error)[:300],
        }

    results.append(row)

    print(
        json.dumps(row),
        flush=True,
    )

output = ROOT / (
    "snapshot-preparation-"
    + datetime.now().strftime("%Y%m%d-%H%M%S")
    + ".json"
)

output.write_text(
    json.dumps(results, indent=2) + "\n"
)

print("\n===== SNAPSHOT PREPARATION SUMMARY =====")

print(
    "STATUS:",
    dict(Counter(
        row["status"] for row in results
    )),
)

print(
    "TOTAL SOURCE FILES:",
    sum(
        row.get("files", 0)
        for row in results
    ),
)

print(
    "TOTAL SOURCE MB:",
    round(
        sum(
            row.get("source_bytes", 0)
            for row in results
        ) / (1024 * 1024),
        2,
    ),
)

print("REPORT:", output)

print("FIXED SOURCE NOT FETCHED")

print("NO THIRD-PARTY SOURCE EXECUTION")

print("NO LLM REQUESTS")
