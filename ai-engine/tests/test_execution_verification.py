import hashlib
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor

from ai_engine.patch_generation.validator import validate_patch

from ai_engine.sandbox.runner import (
    DockerTestRunner,
    TestExecution,
)

from ai_engine.sandbox.verifier import ExecutionVerifier


class TestExecutionVerification(unittest.TestCase):

    def setUp(self):

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)

        self.original = (
            "def divide(a, b):\n"
            "    return a / b\n"
        )

        self.path = self.root / "calculator.py"

        self.path.write_text(
            self.original,
            encoding="utf-8",
        )

        tests = self.root / "tests"
        tests.mkdir()

        (tests / "test_calculator.py").write_text(
            "import unittest\n"
            "from calculator import divide\n"
            "class TestCalculator(unittest.TestCase):\n"
            "    def test_zero(self):\n"
            "        self.assertEqual(divide(10, 0), 0)\n",
            encoding="utf-8",
        )

        inventory = RepositoryScanner().scan(
            str(self.root),
        )

        file = next(
            item for item in inventory.files
            if item.relative_path == "calculator.py"
        )

        document = SourceReader().read_file(
            str(self.root),
            file,
        )

        parsed = PythonASTParser().parse(document)

        symbol = SymbolExtractor().extract(
            parsed,
        ).symbols[0]

        replacement = (
            "    return 0 if b == 0 else a / b\n"
        )

        validated = validate_patch(
            self.original,
            "calculator.py",
            symbol.name,
            symbol.definition_line,
            symbol.column_offset,
            replacement,
        )

        self.proposal = SimpleNamespace(
            status="proposed",
            syntax_valid=True,
            relative_path="calculator.py",
            source_sha256=document.sha256,
            symbol_id=symbol.symbol_id,
            replacement=validated.replacement,
            diff=validated.diff,
            body_start_line=validated.body_start_line,
            body_end_line=validated.body_end_line,
        )

        self.runner = Mock(spec=DockerTestRunner)

        self.runner.resolve_image.return_value = (
            "sha256:" + "a" * 64
        )

        self.verifier = ExecutionVerifier(
            self.runner,
        )

    def execution(
        self,
        failures=0,
        errors=0,
        tests=1,
        skipped=0,
        status="completed",
        digest="a" * 64,
    ):

        return TestExecution(
            status=status,
            tests_run=tests,
            test_id_hash=digest,
            failures=failures,
            errors=errors,
            skipped=skipped,
        )

    def test_successful_verification(self):

        self.runner.run.side_effect = [
            self.execution(errors=1),
            self.execution(),
        ]

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertTrue(result.execution_verified)
        self.assertEqual(result.status, "verified")

        self.assertEqual(
            self.path.read_text(),
            self.original,
        )

    def test_baseline_already_passes(self):

        self.runner.run.return_value = self.execution()

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(
            result.status,
            "not_reproduced",
        )

        self.assertFalse(result.execution_verified)
        self.runner.run.assert_called_once()

    def test_patch_still_fails(self):

        self.runner.run.side_effect = [
            self.execution(errors=1),
            self.execution(failures=1),
        ]

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "failed")
        self.assertFalse(result.execution_verified)

    def test_source_changed(self):

        self.path.write_text(
            self.original + "\n# changed\n",
        )

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "rejected")
        self.runner.run.assert_not_called()

    def test_test_modification_rejected(self):

        self.proposal.relative_path = (
            "tests/test_calculator.py"
        )

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "rejected")
        self.runner.run.assert_not_called()

    def test_different_tests_rejected(self):

        self.runner.run.side_effect = [
            self.execution(errors=1),
            self.execution(digest="b" * 64),
        ]

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "inconclusive")
        self.assertFalse(result.execution_verified)

    def test_timeout_not_verified(self):

        self.runner.run.return_value = self.execution(
            status="timeout",
        )

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "error")
        self.assertFalse(result.execution_verified)

    def test_skipped_tests_not_verified(self):

        self.runner.run.side_effect = [
            self.execution(errors=1),
            self.execution(skipped=1),
        ]

        result = self.verifier.verify(
            self.root,
            self.proposal,
        )

        self.assertEqual(result.status, "inconclusive")
        self.assertFalse(result.execution_verified)


if __name__ == "__main__":
    unittest.main()
