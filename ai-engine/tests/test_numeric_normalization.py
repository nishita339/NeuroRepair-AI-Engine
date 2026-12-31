import tempfile
import hashlib
import unittest

from pathlib import Path

from ai_engine.sandbox.numeric_normalization import (
    normalize_numeric_body,
)

from ai_engine.sandbox.behavioral import (
    NumericCase,
    verify_numeric_behavior,
)

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.bug_localization.schemas import BugReport

from test_numeric_scope import RecordingProvider


class NumericNormalizationTests(unittest.TestCase):

    def normalize(self, expression):

        return normalize_numeric_body(
            "def calculate(a, b):\n"
            f"    return {expression}\n",
            "calculate",
        )

    def verify(self, expression, cases):

        body = self.normalize(expression)

        self.assertIsNotNone(body)

        result = verify_numeric_behavior(
            "def calculate(a, b):\n"
            "    return a - b\n",
            "def calculate(a, b):\n" + body,
            "calculate",
            cases,
        )

        self.assertEqual(
            result.status,
            "behavior_passed",
        )

        self.assertFalse(
            result.execution_verified
        )

    def test_minimum(self):

        self.verify(
            "min(a, b)",
            [
                NumericCase((3, 8), 3),
                NumericCase((8, 3), 3),
            ],
        )

    def test_maximum(self):

        self.verify(
            "max(a, b)",
            [
                NumericCase((3, 8), 8),
                NumericCase((8, 3), 8),
            ],
        )

    def test_absolute_difference(self):

        self.verify(
            "abs(a - b)",
            [
                NumericCase((3, 8), 5),
                NumericCase((8, 3), 5),
                NumericCase((5, 5), 0),
            ],
        )

    def test_nested_bounds(self):

        self.verify(
            "max(0, min(a, b))",
            [
                NumericCase((-3, 8), 0),
                NumericCase((15, 8), 8),
                NumericCase((4, 8), 4),
            ],
        )

    def test_unsupported_call(self):

        self.assertIsNone(
            self.normalize("custom(a)")
        )

    def test_attribute_call(self):

        self.assertIsNone(
            self.normalize("a.method(b)")
        )

    def test_keyword_arguments(self):

        self.assertIsNone(
            self.normalize("max(a, b, key=None)")
        )

    def test_multiple_arguments_rejected(self):

        self.assertIsNone(
            self.normalize("min(a, b, 0)")
        )

    def test_shadowed_parameter(self):

        self.assertIsNone(
            normalize_numeric_body(
                "def calculate(max, x):\n"
                "    return max(x, 0)\n",
                "calculate",
            )
        )

    def test_shadowed_global(self):

        self.assertIsNone(
            normalize_numeric_body(
                "def max(a, b):\n"
                "    return a + b\n"
                "def calculate(a, b):\n"
                "    return max(a, b)\n",
                "calculate",
            )
        )

    def test_global_assignment_rejected(self):

        self.assertIsNone(
            normalize_numeric_body(
                "limit = 10\n"
                "def calculate(a, b):\n"
                "    return max(a, b)\n",
                "calculate",
            )
        )

    def test_already_supported_expression(self):

        self.assertIsNone(
            self.normalize("a + b")
        )

    def test_rewrite_budget(self):

        expression = "a"

        for _ in range(7):

            expression = f"max({expression}, b)"

        self.assertIsNone(
            self.normalize(expression)
        )

    def test_unsupported_expression_still_rejected(self):

        self.assertIsNone(
            self.normalize("max(a.real, b)")
        )

    def test_normalization_requires_numeric_scope(self):

        with self.assertRaises(ValueError):

            PatchGenerationService(
                RecordingProvider("    return a\n"),
                normalize_numeric_calls=True,
            )

    def test_service_normalization_one_model_request(self):

        provider = RecordingProvider(
            "    return max(0, min(a, b))\n"
        )

        with tempfile.TemporaryDirectory() as folder:

            path = Path(folder) / "target.py"

            original = (
                "def calculate(a, b):\n"
                "    return a\n"
            )

            path.write_text(original)

            result = PatchGenerationService(
                provider,
                numeric_scope=True,
                normalize_numeric_calls=True,
            ).propose(
                folder,
                BugReport(
                    title="Fix calculate in target.py",
                    description=(
                        "Restrict calculate between zero "
                        "and b. Preserve the signature."
                    ),
                ),
            )

            self.assertEqual(
                result.status,
                "proposed",
            )

            self.assertNotIn(
                "max(",
                result.replacement,
            )

            self.assertNotIn(
                "min(",
                result.replacement,
            )

            self.assertFalse(
                result.execution_verified
            )

            self.assertTrue(
                result.normalization_applied
            )

            expected_body = (
                "    return max(0, min(a, b))"
                + chr(10)
            )

            self.assertEqual(
                result.normalization_input_sha256,
                hashlib.sha256(
                    expected_body.encode("utf-8")
                ).hexdigest(),
            )

            self.assertEqual(
                path.read_text(),
                original,
            )

        self.assertEqual(
            len(provider.calls),
            1,
        )


if __name__ == "__main__":
    unittest.main()
