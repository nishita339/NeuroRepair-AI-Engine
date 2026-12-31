import json
import unittest

from ai_engine.sandbox.runner import (
    MARKER,
    MAX_OUTPUT_BYTES,
    parse_test_result,
)

from ai_engine.sandbox.verifier import ExecutionVerifier


class ExecutionEvidenceTests(unittest.TestCase):

    def payload(self, **changes):

        result = {
            "tests_run": 2,
            "test_id_hash": "a" * 64,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "expected_failures": 0,
            "unexpected_successes": 0,
        }

        result.update(changes)

        return result

    def output(self, **changes):

        return (
            MARKER
            + json.dumps(self.payload(**changes))
            + "\n"
        ).encode()

    def test_valid_success(self):

        result = parse_test_result(
            self.output(), 0
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.tests_run, 2)

    def test_valid_failure(self):

        result = parse_test_result(
            self.output(failures=1), 1
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.failures, 1)

    def test_duplicate_result_marker_rejected(self):

        output = self.output() + self.output()

        self.assertEqual(
            parse_test_result(output, 0).status,
            "error",
        )

    def test_duplicate_json_property_rejected(self):

        output = self.output().decode().replace(
            '"tests_run": 2',
            '"tests_run": 1, "tests_run": 2',
        ).encode()

        self.assertEqual(
            parse_test_result(output, 0).status,
            "error",
        )

    def test_output_overflow_rejected(self):

        output = (
            b"x" * MAX_OUTPUT_BYTES
            + b"\n"
            + self.output()
        )

        self.assertEqual(
            parse_test_result(output, 0).status,
            "error",
        )

    def test_impossible_test_counts_rejected(self):

        output = self.output(
            failures=2,
            errors=2,
        )

        self.assertEqual(
            parse_test_result(output, 1).status,
            "error",
        )

    def test_exit_status_mismatch_rejected(self):

        self.assertEqual(
            parse_test_result(self.output(failures=1), 0).status,
            "error",
        )

    def test_invalid_digest_rejected(self):

        self.assertEqual(
            parse_test_result(
                self.output(test_id_hash="invalid"),
                0,
            ).status,
            "error",
        )

    def test_boolean_test_count_rejected(self):

        self.assertEqual(
            parse_test_result(
                self.output(tests_run=True),
                0,
            ).status,
            "error",
        )

    def test_non_object_result_rejected(self):

        output = (MARKER + "null\n").encode()

        self.assertEqual(
            parse_test_result(output, 0).status,
            "error",
        )

    def test_missing_result_rejected(self):

        self.assertEqual(
            parse_test_result(b"No summary", 0).status,
            "error",
        )

    def test_test_directory_protected(self):

        for path in (
            "tests/test_example.py",
            "testing/example.py",
            "test/example.py",
            "TESTS/example.py",
            "conftest.py",
            "example_test.py",
        ):
            self.assertTrue(
                ExecutionVerifier._is_test(path),
                path,
            )

        self.assertFalse(
            ExecutionVerifier._is_test("src/pricing.py")
        )


if __name__ == "__main__":
    unittest.main()
