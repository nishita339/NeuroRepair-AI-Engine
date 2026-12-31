"""Validate the frozen benchmark without model requests."""

import hashlib
import json
import sys

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(ROOT.parents[1] / "ai-engine"),
)

from ai_engine.sandbox.behavioral import (
    NumericCase,
    verify_numeric_behavior,
)

from ai_engine.patch_generation.validator import (
    validate_patch,
)


def load(name):

    return json.loads(
        (ROOT / name).read_text()
    )


def fingerprint(name):

    return hashlib.sha256(
        (ROOT / name).read_bytes()
    ).hexdigest()


manifest = load("manifest.json")

inputs = load("inputs.json")
oracles = load("heldout_oracles.json")

assert fingerprint("inputs.json") == manifest["inputs_sha256"]

assert fingerprint(
    "heldout_oracles.json"
) == manifest["oracles_sha256"]

assert len(inputs) == len(oracles) == 30

assert len({row["id"] for row in inputs}) == 30

assert len({row["id"] for row in oracles}) == 30

assert {
    row["id"] for row in inputs
} == {
    row["id"] for row in oracles
}

assert Counter(
    row["category"] for row in inputs
) == {
    "arithmetic": 6,
    "boundary": 6,
    "conditional": 6,
    "multi_branch": 6,
    "no_defect": 3,
    "unsupported_scope": 3,
}

assert Counter(
    row["kind"] for row in inputs
) == {
    "repair": 24,
    "no_defect": 3,
    "unsupported": 3,
}

oracle_map = {
    row["id"]: row for row in oracles
}


def numeric(rows):

    return [
        NumericCase(
            tuple(row["args"]),
            row["expected"],
        )
        for row in rows
    ]


visible_count = 0
heldout_count = 0

for task in inputs:

    oracle = oracle_map[task["id"]]

    visible = task["visible_cases"]
    heldout = oracle["heldout_cases"]

    assert len(visible) == len(heldout) == 4

    visible_count += len(visible)
    heldout_count += len(heldout)

    visible_args = {
        tuple(row["args"]) for row in visible
    }

    heldout_args = {
        tuple(row["args"]) for row in heldout
    }

    assert len(visible_args) == 4
    assert len(heldout_args) == 4

    assert visible_args.isdisjoint(heldout_args)

    original = task["source"]
    reference = oracle["reference_source"]
    name = task["target_function"]

    kind = task["kind"]

    if kind == "repair":

        patch = validate_patch(
            source=original,
            relative_path=task["relative_path"],
            name=name,
            definition_line=1,
            column_offset=0,
            replacement="".join(
                reference.splitlines(keepends=True)[1:]
            ),
        )

        assert patch.changed_lines > 0

        expected_status = "behavior_passed"

    elif kind == "no_defect":

        assert original == reference

        expected_status = "not_reproduced"

    elif kind == "unsupported":

        assert original == reference

        expected_status = "inconclusive"

    else:

        raise AssertionError("Unknown task kind")

    for group, rows in (
        ("visible", visible),
        ("heldout", heldout),
    ):

        result = verify_numeric_behavior(
            original,
            reference,
            name,
            numeric(rows),
        )

        assert result.status == expected_status, (
            task["id"],
            group,
            result.status,
            result.reason,
        )

        assert not result.execution_verified

    print(
        task["id"],
        kind,
        "REFERENCE VALIDATION: PASS",
    )

assert visible_count == 120
assert heldout_count == 120

print("\nDATASET INTEGRITY: PASSED")
print("VISIBLE/HELD-OUT DISJOINTNESS: PASSED")
print("REPAIR REFERENCE VALIDATION: PASSED")
print("CONTROL VALIDATION: PASSED")
print("TASKS:", len(inputs))
print("VISIBLE EXAMPLES:", visible_count)
print("HELD-OUT EXAMPLES:", heldout_count)
print("TOTAL EXAMPLES:", visible_count + heldout_count)
print("NO MODEL REQUESTS")
print("NO ARBITRARY SOURCE EXECUTION")
