import hashlib
import tempfile
import subprocess

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.exceptions import RepositoryError

from ai_engine.patch_generation.validator import validate_patch
from ai_engine.patch_generation.target_selection import is_test_source

from ai_engine.sandbox.runner import (
    DockerTestRunner,
    TestExecution,
)


@dataclass(frozen=True)
class VerificationResult:
    status: str
    reason: str
    execution_verified: bool = False
    baseline: TestExecution | None = None
    patched: TestExecution | None = None


class ExecutionVerifier:

    def __init__(self, runner=None):

        self.runner = (
            runner if runner is not None
            else DockerTestRunner()
        )

    @staticmethod
    def _write_snapshot(
        destination: Path,
        files: dict[str, bytes],
    ):

        destination.mkdir()
        destination.chmod(0o755)

        for relative_path, content in files.items():

            relative = PurePosixPath(relative_path)

            if (
                relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError("Invalid snapshot path.")

            path = destination.joinpath(*relative.parts)

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            path.write_bytes(content)
            path.chmod(0o644)

    @staticmethod
    def _is_test(relative_path: str) -> bool:

        path = PurePosixPath(relative_path)

        return (
            is_test_source(relative_path)
            or "tests" in path.parts
            or path.name.startswith("test")
            or path.name.endswith("_test.py")
            or path.name == "conftest.py"
        )

    @staticmethod
    def _ambiguous(result: TestExecution) -> bool:

        return (
            result.tests_run == 0
            or result.skipped > 0
            or result.expected_failures > 0
            or result.unexpected_successes > 0
        )

    def verify(
        self,
        root,
        proposal,
    ) -> VerificationResult:

        if (
            proposal.status != "proposed"
            or not proposal.syntax_valid
            or not proposal.relative_path
            or not proposal.source_sha256
            or not proposal.replacement
        ):
            return VerificationResult(
                "rejected",
                "No valid patch proposal.",
            )

        if self._is_test(proposal.relative_path):
            return VerificationResult(
                "rejected",
                "Modification of test files is prohibited.",
            )

        try:
            inventory = RepositoryScanner(
                max_files=256,
            ).scan(str(root))

            if inventory.total_size_bytes > 8 * 1024 * 1024:
                return VerificationResult(
                    "rejected",
                    "Repository exceeds execution budget.",
                )

            reader = SourceReader()
            snapshot = {}
            target = None
            total_bytes = 0

            for file in inventory.files:

                document = reader.read_file(
                    str(root),
                    file,
                )

                raw = document.content.encode(
                    document.encoding,
                )

                if hashlib.sha256(raw).hexdigest() != document.sha256:
                    return VerificationResult(
                        "rejected",
                        "Source snapshot integrity check failed.",
                    )

                total_bytes += len(raw)

                if total_bytes > 8 * 1024 * 1024:
                    return VerificationResult(
                        "rejected",
                        "Snapshot exceeds execution budget.",
                    )

                snapshot[document.relative_path] = raw

                if document.relative_path == proposal.relative_path:
                    target = document

            if target is None:
                return VerificationResult(
                    "rejected",
                    "Target source is unavailable.",
                )

            if target.sha256 != proposal.source_sha256:
                return VerificationResult(
                    "rejected",
                    "Source changed after patch generation.",
                )

            if not any(
                PurePosixPath(path).parts[0] == "tests"
                and PurePosixPath(path).name.startswith("test")
                and path.endswith(".py")
                for path in snapshot
            ):
                return VerificationResult(
                    "inconclusive",
                    "No supported unittest files found.",
                )

            parsed = PythonASTParser().parse(target)

            symbols = SymbolExtractor().extract(
                parsed,
            ).symbols

            symbol = next(
                (
                    item for item in symbols
                    if item.symbol_id == proposal.symbol_id
                ),
                None,
            )

            if symbol is None:
                return VerificationResult(
                    "rejected",
                    "Patch target symbol has changed.",
                )

            validated = validate_patch(
                target.content,
                target.relative_path,
                symbol.name,
                symbol.definition_line,
                symbol.column_offset,
                proposal.replacement,
            )

            if (
                validated.diff != proposal.diff
                or validated.body_start_line
                != proposal.body_start_line
                or validated.body_end_line
                != proposal.body_end_line
            ):
                return VerificationResult(
                    "rejected",
                    "Patch validation mismatch.",
                )

            lines = target.content.splitlines(
                keepends=True,
            )

            replacement = validated.replacement

            if not replacement.endswith("\n"):
                replacement += "\n"

            patched_source = (
                "".join(
                    lines[:validated.body_start_line - 1]
                )
                + replacement
                + "".join(
                    lines[validated.body_end_line:]
                )
            )

            compile(
                patched_source,
                target.relative_path,
                "exec",
            )

            patched_snapshot = dict(snapshot)

            patched_snapshot[target.relative_path] = (
                patched_source.encode(target.encoding)
            )

            image_id = self.runner.resolve_image()

            with tempfile.TemporaryDirectory(
                prefix="neurorepair-verify-",
            ) as temp:

                base = Path(temp) / "baseline"
                patched = Path(temp) / "patched"

                self._write_snapshot(base, snapshot)

                self._write_snapshot(
                    patched,
                    patched_snapshot,
                )

                baseline = self.runner.run(
                    base,
                    image_id,
                )

                if baseline.status != "completed":

                    return VerificationResult(
                        "error",
                        "Baseline execution did not complete.",
                        baseline=baseline,
                    )

                if self._ambiguous(baseline):

                    return VerificationResult(
                        "inconclusive",
                        "Baseline test evidence is insufficient.",
                        baseline=baseline,
                    )

                if baseline.failures + baseline.errors == 0:

                    return VerificationResult(
                        "not_reproduced",
                        "Existing tests did not reproduce a failure.",
                        baseline=baseline,
                    )

                result = self.runner.run(
                    patched,
                    image_id,
                )

                if result.status != "completed":

                    return VerificationResult(
                        "error",
                        "Patched execution did not complete.",
                        baseline=baseline,
                        patched=result,
                    )

                if (
                    self._ambiguous(result)
                    or result.tests_run != baseline.tests_run
                    or result.test_id_hash != baseline.test_id_hash
                ):

                    return VerificationResult(
                        "inconclusive",
                        "Test suite consistency check failed.",
                        baseline=baseline,
                        patched=result,
                    )

                if result.failures or result.errors:

                    return VerificationResult(
                        "failed",
                        "Patched code still fails tests.",
                        baseline=baseline,
                        patched=result,
                    )

                return VerificationResult(
                    status="verified",
                    reason=(
                        "Baseline failed and the same test "
                        "suite passed after patching."
                    ),
                    execution_verified=True,
                    baseline=baseline,
                    patched=result,
                )

        except (
            RepositoryError,
            ValueError,
            RuntimeError,
            OSError,
            UnicodeError,
            SyntaxError,
            subprocess.SubprocessError,
        ):

            return VerificationResult(
                "error",
                "Unable to verify patch.",
            )
