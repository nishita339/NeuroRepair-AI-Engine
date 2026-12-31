import tempfile

from pathlib import Path

from ai_engine.providers.ollama import OllamaProvider
from ai_engine.bug_localization.schemas import BugReport
from ai_engine.patch_generation.service import PatchGenerationService
from ai_engine.sandbox.verifier import ExecutionVerifier


def main():

    with tempfile.TemporaryDirectory(
        prefix="neurorepair-demo-",
    ) as temp:

        root = Path(temp)

        source = (
            "def divide(a, b):\n"
            "    return a / b\n"
        )

        calculator = root / "calculator.py"

        calculator.write_text(
            source,
            encoding="utf-8",
        )

        tests = root / "tests"
        tests.mkdir()

        (tests / "test_calculator.py").write_text(
            "import unittest\n"
            "from calculator import divide\n\n"
            "class TestCalculator(unittest.TestCase):\n"
            "    def test_zero(self):\n"
            "        self.assertEqual(divide(10, 0), 0)\n\n"
            "    def test_normal(self):\n"
            "        self.assertEqual(divide(10, 2), 5)\n\n"
            "    def test_negative(self):\n"
            "        self.assertEqual(divide(-10, 2), -5)\n",
            encoding="utf-8",
        )

        report = BugReport(
            title="Division by zero",
            description=(
                "Fix the divide function in calculator.py. "
                "Return zero when the denominator is zero. "
                "Preserve normal division behaviour."
            ),
            traceback=(
                "Traceback (most recent call last):\n"
                '  File "calculator.py", line 2, in divide\n'
                "    return a / b\n"
                "ZeroDivisionError: division by zero\n"
            ),
        )

        print(
            "\nGenerating real AI patch...",
            flush=True,
        )

        service = PatchGenerationService(
            OllamaProvider(),
        )

        proposal = service.propose(
            root,
            report,
        )

        print("Patch status:", proposal.status)
        print("Patch reason:", proposal.reason)

        if proposal.status != "proposed":
            raise SystemExit(
                "Model did not generate a valid patch."
            )

        print("\nGenerated diff:\n")
        print(proposal.diff)

        print(
            "\nRunning baseline and patched Docker tests...",
            flush=True,
        )

        verifier = ExecutionVerifier()

        result = verifier.verify(
            root,
            proposal,
        )

        print("\nVerification status:", result.status)
        print("Reason:", result.reason)

        print("\nBaseline:", result.baseline)
        print("\nPatched:", result.patched)

        assert calculator.read_text() == source, (
            "Original source unexpectedly changed."
        )

        print("\nOriginal source unchanged.")

        if not result.execution_verified:
            raise SystemExit(
                "Execution verification did not pass."
            )

        print(
            "\nREAL EXECUTION-VERIFIED REPAIR: PASSED"
        )


if __name__ == "__main__":
    main()
