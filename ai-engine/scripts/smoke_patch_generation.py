import tempfile

from pathlib import Path

from ai_engine.providers.ollama import OllamaProvider

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)


def main():

    with tempfile.TemporaryDirectory() as directory:

        source = (
            "def divide(a, b):\n"
            "    return a / b\n"
        )

        path = Path(directory) / "calculator.py"

        path.write_text(source, encoding="utf-8")

        report = BugReport(
            title="Division by zero",
            description=(
                "Fix divide so that when denominator b is zero "
                "the function returns 0. Otherwise retain normal "
                "division behavior."
            ),
            traceback=(
                'Traceback (most recent call last):\n'
                '  File "calculator.py", line 2, in divide\n'
                'ZeroDivisionError: division by zero\n'
            )
        )

        service = PatchGenerationService(
            OllamaProvider()
        )

        print("Generating proposed AI patch...", flush=True)

        result = service.propose(
            directory,
            report
        )

        print("Status:", result.status)
        print("Reason:", result.reason)

        if result.status == "proposed":

            print("\nProposed unified diff:\n")
            print(result.diff)

            print("Changed lines:", result.changed_lines)
            print("Source hash:", result.source_sha256)

            assert result.syntax_valid
            assert not result.execution_verified

            print("REAL AI PATCH PROPOSAL: PASSED")

        else:

            assert result.status in {"abstained", "rejected"}

            print("No acceptable patch generated.")

        assert path.read_text(
            encoding="utf-8"
        ) == source

        print("Original source unchanged.")

        print("PATCH SMOKE TEST COMPLETED")


if __name__ == "__main__":
    main()
