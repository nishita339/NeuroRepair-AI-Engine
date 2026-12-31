import unittest

from types import SimpleNamespace

from unittest.mock import Mock, patch

from ai_engine.patch_generation.target_selection import (
    is_test_source,
    select_repair_candidate,
)

from ai_engine.patch_generation.service import (
    PatchGenerationService,
)


class TestPatchTargetSelection(unittest.TestCase):

    def test_test_file_patterns_excluded(self):

        paths = [
            "tests/test_calculator.py",
            "test_calculator.py",
            "calculator_test.py",
            "calculator_tests.py",
            "tests/helpers.py",
            "conftest.py",
            "src/tests/calculator.py",
            "src/testing/calculator.py",
        ]

        for path in paths:

            with self.subTest(path=path):

                self.assertTrue(
                    is_test_source(path)
                )

        self.assertFalse(
            is_test_source("src/calculator.py")
        )

    def test_highest_ranked_test_candidate_skipped(self):

        test_candidate = SimpleNamespace(
            relative_path="tests/test_calculator.py",
            qualified_name="TestCalculator.test_zero",
            score=25,
        )

        source_candidate = SimpleNamespace(
            relative_path="calculator.py",
            qualified_name="divide",
            score=15,
        )

        result = select_repair_candidate(
            [
                test_candidate,
                source_candidate,
            ]
        )

        self.assertIs(
            result,
            source_candidate,
        )

    def test_source_ranking_preserved(self):

        first = SimpleNamespace(
            relative_path="calculator.py",
            score=15,
        )

        second = SimpleNamespace(
            relative_path="health.py",
            score=2,
        )

        self.assertIs(
            select_repair_candidate(
                [first, second]
            ),
            first,
        )

    @patch(
        "ai_engine.patch_generation.service.BugLocalizationService"
    )
    def test_only_test_candidates_skip_model(
        self,
        mock_localization,
    ):

        provider = Mock()

        mock_localization.return_value.analyze.return_value = (
            SimpleNamespace(
                localization=SimpleNamespace(
                    functions=[
                        SimpleNamespace(
                            relative_path="tests/test_calculator.py",
                            qualified_name="test_zero",
                            score=99,
                        )
                    ]
                )
            )
        )

        service = PatchGenerationService(
            provider
        )

        result = service.propose(
            "/unused",
            SimpleNamespace(
                title="Division failure",
                description="Fix division by zero.",
            ),
        )

        self.assertEqual(
            result.status,
            "abstained",
        )

        provider.chat.assert_not_called()


if __name__ == "__main__":

    unittest.main()
