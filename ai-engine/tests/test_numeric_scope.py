import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace

from ai_engine.sandbox.numeric_scope import (
    compatibility_reason,
    scoped_prompt,
)

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)

from ai_engine.bug_localization.schemas import BugReport


class RecordingProvider:

    def __init__(self, replacement):

        self.replacement = replacement
        self.calls = []

    def chat(self, messages):

        self.calls.append(messages)

        return SimpleNamespace(
            done=True,
            done_reason="stop",
            answer=json.dumps({
                "replacement": self.replacement,
            }),
        )


class NumericScopeTests(unittest.TestCase):

    def check(self, body):

        return compatibility_reason(
            "def compute(x, y):\n" + body,
            "compute",
        )

    def test_supported_arithmetic(self):

        self.assertIsNone(
            self.check("    return x * y + 2\n")
        )

    def test_explicit_condition(self):

        self.assertIsNone(
            self.check(
                "    if y == 0:\n"
                "        return 0\n"
                "    return x / y\n"
            )
        )

    def test_conditional_expression(self):

        self.assertIsNone(
            self.check(
                "    return x if x >= y else y\n"
            )
        )

    def test_max_call_rejected(self):

        self.assertIsNotNone(
            self.check("    return max(x, y)\n")
        )

    def test_min_call_rejected(self):

        self.assertIsNotNone(
            self.check("    return min(x, y)\n")
        )

    def test_abs_call_rejected(self):

        self.assertIsNotNone(
            self.check("    return abs(x)\n")
        )

    def test_numeric_truthiness_rejected(self):

        self.assertIsNotNone(
            self.check("    return x if y else 0\n")
        )

    def test_arbitrary_call_rejected(self):

        self.assertIsNotNone(
            self.check("    return custom(x)\n")
        )

    def test_attribute_rejected(self):

        self.assertIsNotNone(
            self.check("    return x.real\n")
        )

    def test_assignment_rejected(self):

        self.assertIsNotNone(
            self.check(
                "    z = x + y\n"
                "    return z\n"
            )
        )

    def test_import_rejected(self):

        self.assertIsNotNone(
            self.check(
                "    import math\n"
                "    return x\n"
            )
        )

    def test_missing_target(self):

        self.assertIsNotNone(
            compatibility_reason(
                "def other(x):\n    return x\n",
                "compute",
            )
        )

    def test_prompt_preserves_existing_instruction(self):

        prompt = scoped_prompt("Preserve the target.")

        self.assertTrue(
            prompt.startswith("Preserve the target.")
        )

        self.assertIn("explicit comparison", prompt)
        self.assertIn("min, max or abs", prompt)

    def propose(
        self,
        replacement,
        numeric_scope=False,
        original="    return x + y\n",
    ):

        provider = RecordingProvider(replacement)

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "sample.py"

            source = (
                "def compute(x, y):\n"
                + original
            )

            path.write_text(source)

            service = PatchGenerationService(
                provider,
                numeric_scope=numeric_scope,
            )

            result = service.propose(
                directory,
                BugReport(
                    title="Fix compute in sample.py",
                    description=(
                        "Repair compute in sample.py. "
                        "Preserve its signature."
                    ),
                ),
            )

            self.assertEqual(path.read_text(), source)

        return result, provider

    def test_general_generation_unchanged(self):

        result, provider = self.propose(
            "    return max(x, y)\n"
        )

        self.assertEqual(result.status, "proposed")
        self.assertEqual(len(provider.calls), 1)

    def test_numeric_scope_rejects_unsupported_candidate(self):

        result, provider = self.propose(
            "    return max(x, y)\n",
            numeric_scope=True,
        )

        self.assertEqual(result.status, "rejected")
        self.assertIn(
            "Candidate numeric scope unsupported",
            result.reason,
        )
        self.assertEqual(len(provider.calls), 1)

    def test_numeric_scope_accepts_compatible_candidate(self):

        result, provider = self.propose(
            "    return x if x >= y else y\n",
            numeric_scope=True,
        )

        self.assertEqual(result.status, "proposed")
        self.assertTrue(result.syntax_valid)
        self.assertFalse(result.execution_verified)
        self.assertEqual(len(provider.calls), 1)

    def test_unsupported_baseline_skips_model(self):

        result, provider = self.propose(
            "    return x\n",
            numeric_scope=True,
            original="    return abs(x - y)\n",
        )

        self.assertEqual(result.status, "abstained")
        self.assertEqual(len(provider.calls), 0)


if __name__ == "__main__":
    unittest.main()
