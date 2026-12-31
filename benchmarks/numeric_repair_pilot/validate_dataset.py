"""Validate frozen benchmark fixtures without executing source."""

import ast
import hashlib
import json
import sys

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPOSITORY = ROOT.parents[1]

sys.path.insert(
    0,
    str(REPOSITORY / "ai-engine"),
)

from ai_engine.sandbox.behavioral import (
    NumericCase,
    verify_numeric_behavior,
)

from ai_engine.sandbox.adaptive_repair import (
    freeze_cases,
)

from ai_engine.patch_generation.validator import (
    validate_patch,
)


def load(name):

    return json.loads(
        (ROOT / name).read_text(
            encoding="utf-8"
        )
    )


def digest(name):

    return hashlib.sha256(
        (ROOT / name).read_bytes()
    ).hexdigest()


def numeric_cases(rows):

    return freeze_cases(
        tuple(
            NumericCase(
                tuple(row["args"]),
                row["expected"],
            )
            for row in rows
        )
    )


def main():

    inputs = load("inputs.json")

    oracles = load("heldout_oracles.json")

    manifest = load("manifest.json")

    assert (
        digest("inputs.json")
        == manifest["inputs_sha256"]
    )

    assert (
        digest("heldout_oracles.json")
        == manifest["oracles_sha256"]
    )

    oracle_map = {
        row["id"]: row
        for row in oracles
    }

    assert len(inputs) == len(oracles) == 12

    assert len(oracle_map) == len(oracles)

    input_ids = [item["id"] for item in inputs]

    assert len(set(input_ids)) == len(input_ids)

    assert set(input_ids) == set(oracle_map)

    classifications = Counter()

    for item in inputs:

        identifier = item["id"]

        oracle = oracle_map[identifier]

        classification = item["classification"]

        classifications[classification] += 1

        visible = numeric_cases(
            item["visible_cases"]
        )

        held_out = numeric_cases(
            oracle["held_out_cases"]
        )

        assert len(visible) == len(held_out) == 3

        assert not (
            {case.args for case in visible}
            & {case.args for case in held_out}
        )

        assert all(
            len(case.args) == len(visible[0].args)
            for case in held_out
        )

        source = item["source"]

        reference = oracle["reference_source"]

        function = item["function"]

        ast.parse(source)

        if classification == "unsupported":

            assert reference is None

            result = verify_numeric_behavior(
                source,
                source,
                function,
                visible,
            )

            assert result.status == "inconclusive"

            print(identifier, "UNSUPPORTED CONTROL: PASS")

            continue

        ast.parse(reference)

        if classification == "repair":

            body = "".join(
                reference.splitlines(
                    keepends=True
                )[1:]
            )

            validate_patch(
                source=source,
                relative_path=item["file"],
                name=function,
                definition_line=1,
                column_offset=0,
                replacement=body,
            )

            expected_status = "behavior_passed"

        else:

            assert classification == "no_defect"
            assert reference == source

            expected_status = "not_reproduced"

        for split in (visible, held_out):

            result = verify_numeric_behavior(
                source,
                reference,
                function,
                split,
            )

            assert result.status == expected_status, (
                identifier,
                result.status,
                result.reason,
            )

        print(identifier, "REFERENCE VALIDATION: PASS")

    assert classifications == {
        "repair": 9,
        "no_defect": 2,
        "unsupported": 1,
    }

    assert manifest["task_count"] == len(inputs)

    assert manifest["visible_case_count"] == sum(
        len(item["visible_cases"])
        for item in inputs
    )

    assert manifest["heldout_case_count"] == sum(
        len(item["held_out_cases"])
        for item in oracles
    )

    print("\nDATASET INTEGRITY: PASSED")
    print("VISIBLE/HELD-OUT INPUT ISOLATION: PASSED")
    print("REFERENCE PATCH VALIDATION: PASSED")
    print("CONTROL CASE VALIDATION: PASSED")
    print("TOTAL BENCHMARK TASKS: 12")
    print("TOTAL NUMERIC EXAMPLES: 72")
    print("NO LLM REQUESTS")
    print("NO ARBITRARY SOURCE EXECUTION")


if __name__ == "__main__":
    main()
