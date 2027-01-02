import unittest

from ai_engine.bug_localization.llm_reranking import (
    rerank_candidates,
    prepare_prompt,
    MAX_PROMPT_CHARS,
)


class LLMRerankingTests(unittest.TestCase):

    def setUp(self):

        self.candidates = [
            {
                "relative_path": f"module_{i}.py",
                "qualified_name": f"function_{i}",
                "source": "return x + 1",
            }
            for i in range(7)
        ]

        self.original = tuple(range(7))

    def run_response(self, response):

        return rerank_candidates(
            "Incorrect numeric result",
            self.candidates,
            lambda system, payload: response,
        )

    def test_valid_ranking(self):

        result = self.run_response(
            '{"ranking":["C2","C1","C3","C4","C5"]}'
        )

        self.assertEqual(result.status, "reranked")

        self.assertEqual(
            result.order,
            (1, 0, 2, 3, 4, 5, 6),
        )

        self.assertEqual(
            result.model_requests, 1
        )

    def test_unknown_candidate_rejected(self):

        result = self.run_response(
            '{"ranking":["C9","C1","C2","C3","C4"]}'
        )

        self.assertEqual(
            result.order, self.original
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_duplicate_candidate_rejected(self):

        result = self.run_response(
            '{"ranking":["C1","C1","C3","C4","C5"]}'
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_missing_candidate_rejected(self):

        result = self.run_response(
            '{"ranking":["C1","C2"]}'
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_invalid_json_rejected(self):

        result = self.run_response(
            "The bug is probably somewhere else."
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_extra_key_rejected(self):

        result = self.run_response(
            '{"ranking":["C1","C2","C3","C4","C5"],'
            '"new_path":"unknown.py"}'
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_duplicate_json_key_rejected(self):

        result = self.run_response(
            '{"ranking":[],"ranking":["C1","C2","C3","C4","C5"]}'
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_provider_failure_fallback(self):

        def failing_request(system, payload):

            raise RuntimeError(
                "Provider unavailable"
            )

        result = rerank_candidates(
            "Bug",
            self.candidates,
            failing_request,
        )

        self.assertEqual(
            result.order, self.original
        )

        self.assertEqual(
            result.model_requests, 1
        )

    def test_empty_candidates_skip_model(self):

        def prohibited(*args):

            raise AssertionError(
                "Model should not be called."
            )

        result = rerank_candidates(
            "Bug", [], prohibited
        )

        self.assertEqual(
            result.model_requests, 0
        )

    def test_prompt_budget(self):

        system, payload = prepare_prompt(
            "Bug",
            self.candidates,
        )

        self.assertLessEqual(
            len(system) + len(payload),
            MAX_PROMPT_CHARS,
        )

    def test_request_budget(self):

        calls = []

        def request(system, payload):

            calls.append(payload)

            return "invalid response"

        rerank_candidates(
            "Bug",
            self.candidates,
            request,
        )

        self.assertEqual(len(calls), 1)

    def test_large_response_rejected(self):

        result = self.run_response(
            "x" * 513
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_unranked_tail_preserved(self):

        result = self.run_response(
            '{"ranking":["C5","C4","C3","C2","C1"]}'
        )

        self.assertEqual(
            result.order,
            (4, 3, 2, 1, 0, 5, 6),
        )
