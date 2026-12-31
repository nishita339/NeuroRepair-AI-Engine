import unittest

from ai_engine.repository.numeric_claims import (
    verify_numeric_claim,
    verify_numeric_claims,
    MAX_CLAIMS,
)


DISCOUNT = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)

DIVISION = (
    "def divide(a, b):\n"
    "    return a / b\n"
)


class NumericClaimTests(unittest.TestCase):

    def test_correct_arithmetic_claim(self):

        result = verify_numeric_claim(
            "200 - 20 = 180"
        )

        self.assertEqual(result.status, "supported")
        self.assertEqual(result.actual, 180)

    def test_wrong_arithmetic_claim(self):

        result = verify_numeric_claim(
            "200 - 20 = 160"
        )

        self.assertEqual(result.status, "contradicted")
        self.assertEqual(result.actual, 180)

    def test_correct_function_claim(self):

        result = verify_numeric_claim(
            "discount(200,20) = 180",
            DISCOUNT,
        )

        self.assertEqual(result.status, "supported")

    def test_wrong_function_claim(self):

        result = verify_numeric_claim(
            "discount(200,20) = 160",
            DISCOUNT,
        )

        self.assertEqual(result.status, "contradicted")
        self.assertEqual(result.expected, 160)
        self.assertEqual(result.actual, 180)

    def test_business_rule_not_inferred(self):

        result = verify_numeric_claim(
            "The discount function is correct.",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_missing_source_is_inconclusive(self):

        result = verify_numeric_claim(
            "discount(200,20) = 180"
        )

        self.assertEqual(result.status, "inconclusive")
        self.assertEqual(result.reason, "missing_source")

    def test_wrong_argument_count(self):

        result = verify_numeric_claim(
            "discount(200) = 180",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_unknown_function_rejected(self):

        result = verify_numeric_claim(
            "unknown(10,20) = 30",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_zero_division_contradicts_numeric_return(self):

        result = verify_numeric_claim(
            "divide(10,0) = 0",
            DIVISION,
        )

        self.assertEqual(result.status, "contradicted")
        self.assertEqual(result.reason, "zero_division")
        self.assertIsNone(result.actual)

    def test_arbitrary_calls_rejected(self):

        result = verify_numeric_claim(
            "__import__('os') = 1",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_attribute_access_rejected(self):

        result = verify_numeric_claim(
            "object.method(1) = 2",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_module_import_rejected(self):

        source = "import os\n" + DISCOUNT

        result = verify_numeric_claim(
            "discount(200,20) = 180",
            source,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_boolean_arguments_rejected(self):

        result = verify_numeric_claim(
            "discount(True,20) = 180",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_exponentiation_rejected(self):

        result = verify_numeric_claim(
            "10 ** 10000 = 1"
        )

        self.assertEqual(result.status, "inconclusive")

    def test_oversized_numeric_argument_rejected(self):

        result = verify_numeric_claim(
            "discount(999999999999999,20) = 180",
            DISCOUNT,
        )

        self.assertEqual(result.status, "inconclusive")

    def test_floating_point_tolerance(self):

        result = verify_numeric_claim(
            "0.1 + 0.2 = 0.3"
        )

        self.assertEqual(result.status, "supported")

    def test_oversized_claim_batch_rejected(self):

        with self.assertRaises(ValueError):

            verify_numeric_claims(
                ["1 + 1 = 2"] * (MAX_CLAIMS + 1)
            )

    def test_mixed_claim_batch(self):

        results = verify_numeric_claims([
            "1 + 1 = 2",
            "1 + 1 = 3",
            "The function is correct.",
        ])

        self.assertEqual(
            [result.status for result in results],
            [
                "supported",
                "contradicted",
                "inconclusive",
            ],
        )


if __name__ == "__main__":
    unittest.main()
