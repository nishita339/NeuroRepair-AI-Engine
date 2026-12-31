import unittest

from ai_engine.sandbox.behavioral import (
    NumericCase,
    verify_numeric_behavior,
)


ORIGINAL = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)

PATCHED = (
    "def discount(price, percent):\n"
    "    return price * (100 - percent) / 100\n"
)

CASES = [
    NumericCase((200, 20), 160),
    NumericCase((500, 10), 450),
    NumericCase((250, 100), 0),
    NumericCase((800, 0), 800),
]


class BehavioralVerificationTests(unittest.TestCase):

    def verify(self, original=ORIGINAL, patched=PATCHED, cases=CASES):

        return verify_numeric_behavior(
            original, patched, "discount", cases
        )

    def test_discount_behavior(self):

        result = self.verify()

        self.assertEqual(result.status, "behavior_passed")
        self.assertTrue(result.behavior_checks_passed)
        self.assertFalse(result.execution_verified)

        self.assertEqual(
            sum(item.passed for item in result.baseline), 1
        )

        self.assertTrue(
            all(item.passed for item in result.patched)
        )

    def test_unchanged_bug_fails(self):

        self.assertEqual(
            self.verify(patched=ORIGINAL).status,
            "failed",
        )

    def test_baseline_already_passes(self):

        self.assertEqual(
            self.verify(original=PATCHED).status,
            "not_reproduced",
        )

    def test_division_guard(self):

        original = "def divide(a, b):\n    return a / b\n"

        patched = (
            "def divide(a, b):\n"
            "    if b == 0:\n"
            "        return 0\n"
            "    return a / b\n"
        )

        result = verify_numeric_behavior(
            original,
            patched,
            "divide",
            [
                NumericCase((10, 0), 0),
                NumericCase((10, 2), 5),
            ],
        )

        self.assertTrue(result.behavior_checks_passed)

    def test_conditional_expression(self):

        result = verify_numeric_behavior(
            "def divide(a, b):\n    return a / b\n",
            "def divide(a, b):\n"
            "    return 0 if b == 0 else a / b\n",
            "divide",
            [
                NumericCase((10, 0), 0),
                NumericCase((8, 2), 4),
            ],
        )

        self.assertTrue(result.behavior_checks_passed)

    def test_function_calls_rejected(self):

        result = self.verify(
            patched="def discount(price, percent):\n"
                    "    return abs(price - percent)\n"
        )

        self.assertEqual(result.status, "inconclusive")

    def test_imports_rejected(self):

        result = self.verify(
            patched="import math\n" + PATCHED
        )

        self.assertEqual(result.status, "inconclusive")

    def test_attribute_access_rejected(self):

        result = self.verify(
            patched="def discount(price, percent):\n"
                    "    return price.real\n"
        )

        self.assertEqual(result.status, "inconclusive")

    def test_unrelated_function_change_rejected(self):

        result = self.verify(
            original=ORIGINAL + "\ndef other(x):\n    return x\n",
            patched=PATCHED + "\ndef other(x):\n    return x + 1\n",
        )

        self.assertEqual(result.status, "inconclusive")

    def test_signature_change_rejected(self):

        result = self.verify(
            patched="def discount(price):\n    return price\n"
        )

        self.assertEqual(result.status, "inconclusive")

    def test_duplicate_cases_rejected(self):

        result = self.verify(cases=[CASES[0], CASES[0]])

        self.assertEqual(result.status, "inconclusive")

    def test_boolean_argument_rejected(self):

        result = self.verify(
            cases=[
                NumericCase((True, 20), 0),
                CASES[1],
            ],
        )

        self.assertEqual(result.status, "inconclusive")

    def test_nonfinite_argument_rejected(self):

        result = self.verify(
            cases=[
                NumericCase((float("nan"), 10), 0),
                CASES[1],
            ],
        )

        self.assertEqual(result.status, "inconclusive")

    def test_numeric_budget_preserved(self):

        result = self.verify(
            cases=[
                NumericCase((10 ** 20, 20), 0),
                CASES[1],
            ],
        )

        self.assertEqual(result.status, "inconclusive")

    def test_exponentiation_rejected(self):

        result = self.verify(
            patched="def discount(price, percent):\n"
                    "    return price ** percent\n"
        )

        self.assertEqual(result.status, "inconclusive")


if __name__ == "__main__":
    unittest.main()
