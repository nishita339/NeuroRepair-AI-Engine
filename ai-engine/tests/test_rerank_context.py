import hashlib
import tempfile
import unittest

from dataclasses import asdict
from pathlib import Path

from ai_engine.bug_localization.rerank_context import (
    build_candidate_context,
)

from ai_engine.bug_localization.function_ranking import (
    rank_functions,
)

from ai_engine.repository.exceptions import (
    RepositoryReadError,
)


class RerankContextTests(unittest.TestCase):

    def setUp(self):

        self.tmp = tempfile.TemporaryDirectory()

        self.addCleanup(self.tmp.cleanup)

        self.root = Path(self.tmp.name)

        self.source = (
            "def calculate_discount(price, percent):\n"
            "    return price - percent\n"
        )

        self.path = self.root / "pricing.py"

        self.path.write_text(self.source)

    def test_file_context(self):

        result = build_candidate_context(
            self.root,
            [{"relative_path": "pricing.py"}],
            ["discount"],
        )

        self.assertEqual(len(result), 1)

        self.assertIn(
            "calculate_discount",
            result[0]["source"],
        )

    def test_source_fingerprint(self):

        result = build_candidate_context(
            self.root,
            [{"relative_path": "pricing.py"}],
            ["discount"],
        )

        self.assertEqual(
            result[0]["source_sha256"],
            hashlib.sha256(
                self.path.read_bytes()
            ).hexdigest(),
        )

    def function_candidates(self):

        result = rank_functions(
            self.root,
            ["pricing.py"],
            ["discount"],
        )

        return [
            asdict(item)
            for item in result.functions
        ]

    def test_verified_function_context(self):

        result = build_candidate_context(
            self.root,
            self.function_candidates(),
            ["discount"],
            kind="function",
        )

        self.assertTrue(result)

        self.assertEqual(
            result[0]["qualified_name"],
            "calculate_discount",
        )

    def test_tampered_symbol_rejected(self):

        candidates = self.function_candidates()

        candidates[0]["symbol_id"] = "incorrect"

        with self.assertRaises(RepositoryReadError):

            build_candidate_context(
                self.root,
                candidates,
                ["discount"],
                kind="function",
            )

    def test_invalid_span_rejected(self):

        candidates = self.function_candidates()

        candidates[0]["end_line"] = 999

        with self.assertRaises(RepositoryReadError):

            build_candidate_context(
                self.root,
                candidates,
                ["discount"],
                kind="function",
            )

    def test_missing_path_rejected(self):

        with self.assertRaises(RepositoryReadError):

            build_candidate_context(
                self.root,
                [{"relative_path": "missing.py"}],
                ["discount"],
            )

    def test_path_traversal_rejected(self):

        with self.assertRaises(RepositoryReadError):

            build_candidate_context(
                self.root,
                [{"relative_path": "../outside.py"}],
                ["discount"],
            )

    def test_context_limit(self):

        self.path.write_text(
            "value = " + repr("x" * 2000)
        )

        result = build_candidate_context(
            self.root,
            [{"relative_path": "pricing.py"}],
            ["value"],
        )

        self.assertLessEqual(
            len(result[0]["source"]),
            600,
        )

    def test_source_not_modified(self):

        build_candidate_context(
            self.root,
            [{"relative_path": "pricing.py"}],
            ["discount"],
        )

        self.assertEqual(
            self.path.read_text(),
            self.source,
        )
