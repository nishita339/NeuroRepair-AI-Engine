import unittest

from dataclasses import replace

from ai_engine.sandbox.behavioral import (
    NumericCase,
    CaseResult,
    BehavioralResult,
    UnsupportedBehavior,
    verify_numeric_behavior,
)

from ai_engine.sandbox.repair_feedback import (
    build_repair_feedback,
    can_retry,
)


ORIGINAL = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)

INCORRECT_PATCH = (
    "def discount(price, percent):\n"
    "    return price * (1 - percent / 200)\n"
)

CORRECT_PATCH = (
    "def discount(price, percent):\n"
    "    return price * (1 - percent / 100)\n"
)

CASES = (
    NumericCase((200, 20), 160),
    NumericCase((500, 10), 450),
    NumericCase((800, 0), 800),
)


class RepairFeedbackTests(unittest.TestCase):

    def setUp(self):

        self.result = verify_numeric_behavior(
            ORIGINAL,
            INCORRECT_PATCH,
            "discount",
            CASES,
        )

    def test_failed_candidate_feedback(self):

        feedback = build_repair_feedback(
            CASES, self.result
        )

        self.assertEqual(feedback.failed_count, 2)
        self.assertEqual(feedback.passed_count, 1)
        self.assertEqual(
            feedback.cases[0].candidate_actual, 180
        )

    def test_original_requirements_preserved(self):

        feedback = build_repair_feedback(
            CASES, self.result
        )

        self.assertEqual(
            tuple(row.expected for row in feedback.cases),
            (160, 450, 800),
        )

        self.assertEqual(
            tuple(row.args for row in feedback.cases),
            tuple(case.args for case in CASES),
        )

    def test_passing_regression_case_preserved(self):

        feedback = build_repair_feedback(
            CASES, self.result
        )

        self.assertTrue(
            feedback.cases[2].candidate_passed
        )

        self.assertEqual(
            feedback.cases[2].expected, 800
        )

    def test_baseline_values_preserved(self):

        feedback = build_repair_feedback(
            CASES, self.result
        )

        self.assertEqual(
            tuple(row.baseline_actual for row in feedback.cases),
            (180, 490, 800),
        )

    def test_successful_candidate_needs_no_retry(self):

        result = verify_numeric_behavior(
            ORIGINAL,
            CORRECT_PATCH,
            "discount",
            CASES,
        )

        self.assertEqual(
            result.status, "behavior_passed"
        )

        self.assertIsNone(
            build_repair_feedback(CASES, result)
        )

    def test_inconclusive_result_needs_no_retry(self):

        result = BehavioralResult(
            "inconclusive",
            "Unsupported source.",
        )

        self.assertIsNone(
            build_repair_feedback(CASES, result)
        )

    def test_nonreproduced_defect_needs_no_retry(self):

        result = verify_numeric_behavior(
            CORRECT_PATCH,
            INCORRECT_PATCH,
            "discount",
            CASES,
        )

        self.assertEqual(
            result.status, "not_reproduced"
        )

        self.assertIsNone(
            build_repair_feedback(CASES, result)
        )

    def test_incomplete_results_rejected(self):

        result = replace(
            self.result,
            patched=self.result.patched[:1],
        )

        with self.assertRaises(UnsupportedBehavior):
            build_repair_feedback(CASES, result)

    def test_false_pass_claim_rejected(self):

        result = replace(
            self.result,
            patched=(
                CaseResult(True, 180, "matched"),
                *self.result.patched[1:],
            ),
        )

        with self.assertRaises(UnsupportedBehavior):
            build_repair_feedback(CASES, result)

    def test_execution_claim_rejected(self):

        result = replace(
            self.result,
            execution_verified=True,
        )

        with self.assertRaises(UnsupportedBehavior):
            build_repair_feedback(CASES, result)

    def test_zero_division_feedback(self):

        original = "def divide(a,b):\n    return a/b\n"

        cases = (
            NumericCase((10, 0), 0),
            NumericCase((10, 2), 5),
        )

        result = verify_numeric_behavior(
            original, original, "divide", cases
        )

        feedback = build_repair_feedback(
            cases, result
        )

        self.assertIsNone(
            feedback.cases[0].candidate_actual
        )

        self.assertEqual(
            feedback.cases[0].candidate_reason,
            "zero_division",
        )

    def test_duplicate_cases_rejected(self):

        cases = (CASES[0], CASES[0])

        result = BehavioralResult(
            "failed",
            "Candidate failed.",
            baseline=(self.result.baseline[0],) * 2,
            patched=(self.result.patched[0],) * 2,
        )

        with self.assertRaises(UnsupportedBehavior):
            build_repair_feedback(cases, result)

    def test_retry_budget(self):

        self.assertTrue(can_retry(1))
        self.assertTrue(can_retry(2))
        self.assertFalse(can_retry(3))

    def test_invalid_attempt_counts_rejected(self):

        for count in (0, -1, 4, True, 1.5, "2"):

            with self.subTest(count=count):

                with self.assertRaises(UnsupportedBehavior):
                    can_retry(count)


if __name__ == "__main__":
    unittest.main()
