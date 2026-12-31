import unittest

from ai_engine.sandbox.requirement_cases import (
    extract_requirement_cases,
)


class RequirementExtractionTests(unittest.TestCase):

    def extract(self, description, name="discount"):

        return extract_requirement_cases(
            description,
            name,
        )

    def test_explicit_numeric_examples(self):

        result = self.extract(
            "Fix percentage discount.\n"
            "discount(200,20) should return 160\n"
            "discount(500,10) should return 450"
        )

        self.assertEqual(result.status, "review_required")
        self.assertEqual(len(result.cases), 2)
        self.assertEqual(result.cases[0].args, (200, 20))
        self.assertEqual(result.cases[0].expected, 160)

    def test_explicit_expected_format(self):

        result = self.extract(
            "Expected: discount(250,100) = 0"
        )

        self.assertEqual(result.cases[0].expected, 0)

    def test_human_review_required(self):

        result = self.extract(
            "discount(200,20) should return 160"
        )

        self.assertTrue(result.requires_human_review)

    def test_source_line_preserved(self):

        result = self.extract(
            "Fix the bug.\n\n"
            "- discount(200,20) should return 160"
        )

        self.assertEqual(result.cases[0].source_line, 3)

    def test_no_inferred_business_requirements(self):

        result = self.extract(
            "Fix the percentage discount calculation."
        )

        self.assertEqual(result.cases, ())
        self.assertEqual(
            result.status,
            "no_explicit_requirements",
        )

    def test_observed_source_behavior_not_requirement(self):

        result = self.extract(
            "Numeric claim: discount(200,20) = 180\n"
            "discount(500,10) returns 490"
        )

        self.assertEqual(result.cases, ())

    def test_different_function_rejected(self):

        result = self.extract(
            "calculate(2,3) should return 5"
        )

        self.assertEqual(result.cases, ())
        self.assertEqual(
            result.issues[0].reason,
            "different_target_function",
        )

    def test_target_name_case_sensitive(self):

        result = self.extract(
            "Discount(200,20) should return 160"
        )

        self.assertEqual(result.cases, ())

    def test_duplicate_requirements_deduplicated(self):

        result = self.extract(
            "discount(200,20) should return 160\n"
            "Expected: discount(200,20) = 160"
        )

        self.assertEqual(len(result.cases), 1)

    def test_conflicting_outputs_rejected(self):

        result = self.extract(
            "discount(200,20) should return 160\n"
            "discount(200,20) should return 180"
        )

        self.assertEqual(
            result.status,
            "conflicting_requirements",
        )

        self.assertEqual(result.cases, ())

    def test_negative_decimal_values(self):

        result = self.extract(
            "discount(-10.5,2.5) should return -10.2375"
        )

        self.assertEqual(
            result.cases[0].args,
            (-10.5, 2.5),
        )

        self.assertEqual(
            result.cases[0].expected,
            -10.2375,
        )

    def test_boolean_argument_rejected(self):

        result = self.extract(
            "discount(True,20) should return 0"
        )

        self.assertEqual(result.cases, ())

    def test_boolean_expected_rejected(self):

        result = self.extract(
            "discount(200,20) should return True"
        )

        self.assertEqual(result.cases, ())

    def test_arbitrary_argument_expression_rejected(self):

        result = self.extract(
            "discount(100+100,20) should return 160"
        )

        self.assertEqual(result.cases, ())

    def test_keyword_arguments_rejected(self):

        result = self.extract(
            "discount(price=200,percent=20) should return 160"
        )

        self.assertEqual(result.cases, ())

    def test_attribute_call_rejected(self):

        result = self.extract(
            "pricing.discount(200,20) should return 160"
        )

        self.assertEqual(result.cases, ())

    def test_nonfinite_expected_rejected(self):

        result = self.extract(
            "discount(200,20) should return 1e999"
        )

        self.assertEqual(result.cases, ())

    def test_numeric_magnitude_limit(self):

        result = self.extract(
            "discount(1000000000000000,20) should return 0"
        )

        self.assertEqual(result.cases, ())

    def test_fenced_example_ignored(self):

        result = self.extract(
            "```python\n"
            "discount(200,20) should return 160\n"
            "```"
        )

        self.assertEqual(result.cases, ())

    def test_quoted_example_ignored(self):

        result = self.extract(
            "> discount(200,20) should return 160"
        )

        self.assertEqual(result.cases, ())

    def test_maximum_case_budget(self):

        report = "\n".join(
            f"discount({i},20) should return {i}"
            for i in range(33)
        )

        result = self.extract(report)

        self.assertEqual(
            result.status,
            "case_limit_exceeded",
        )

        self.assertEqual(result.cases, ())

    def test_oversized_report_rejected(self):

        with self.assertRaises(ValueError):

            self.extract("x" * 6001)


if __name__ == "__main__":
    unittest.main()
