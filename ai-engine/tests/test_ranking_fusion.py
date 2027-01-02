"""Regression tests for deterministic ranking fusion."""

import unittest

from ai_engine.bug_localization.ranking_fusion import (
    fuse_file_rankings,
)


class RankingFusionTests(unittest.TestCase):

    def test_shared_candidate_promoted(self):

        result = fuse_file_rankings(
            ["a.py", "b.py"],
            ["b.py", "c.py"],
        )

        self.assertEqual(
            result[0].relative_path,
            "b.py",
        )

    def test_exact_reciprocal_score(self):

        result = fuse_file_rankings(
            ["a.py"],
            ["a.py"],
        )

        self.assertAlmostEqual(
            result[0].score,
            2 / 11,
        )

    def test_rank_provenance(self):

        result = fuse_file_rankings(
            ["a.py", "b.py"],
            ["b.py"],
        )

        self.assertEqual(result[0].lexical_rank, 2)
        self.assertEqual(result[0].symbolic_rank, 1)

    def test_lexical_only(self):

        result = fuse_file_rankings(
            ["a.py", "b.py"],
            [],
        )

        self.assertEqual(
            [item.relative_path for item in result],
            ["a.py", "b.py"],
        )

        self.assertIsNone(result[0].symbolic_rank)

    def test_symbolic_only(self):

        result = fuse_file_rankings(
            [],
            ["a.py", "b.py"],
        )

        self.assertEqual(
            [item.relative_path for item in result],
            ["a.py", "b.py"],
        )

    def test_empty_rankings(self):

        self.assertEqual(
            fuse_file_rankings([], []),
            (),
        )

    def test_duplicate_path_rejected(self):

        with self.assertRaises(ValueError):

            fuse_file_rankings(
                ["a.py", "a.py"],
                [],
            )

    def test_output_budget(self):

        result = fuse_file_rankings(
            [f"lexical_{i}.py" for i in range(20)],
            [f"symbolic_{i}.py" for i in range(20)],
        )

        self.assertEqual(len(result), 10)

    def test_deterministic_tie_break(self):

        first = fuse_file_rankings(
            ["a.py"],
            ["b.py"],
        )

        second = fuse_file_rankings(
            ["a.py"],
            ["b.py"],
        )

        self.assertEqual(first, second)

        self.assertEqual(
            first[0].relative_path,
            "a.py",
        )

    def test_inputs_not_modified(self):

        lexical = ["a.py", "b.py"]
        symbolic = ["b.py", "c.py"]

        fuse_file_rankings(lexical, symbolic)

        self.assertEqual(lexical, ["a.py", "b.py"])
        self.assertEqual(symbolic, ["b.py", "c.py"])

    def test_invalid_candidate_rejected(self):

        with self.assertRaises(ValueError):
            fuse_file_rankings([""], [])


if __name__ == "__main__":
    unittest.main()
