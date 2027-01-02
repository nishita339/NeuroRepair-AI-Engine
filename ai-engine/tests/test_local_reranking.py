import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_engine.config import MODEL_NAME

from ai_engine.bug_localization.local_reranking import (
    LocalRerankingProvider,
)

from ai_engine.bug_localization.llm_reranking import (
    rerank_candidates,
)


class LocalRerankingTests(unittest.TestCase):

    def setUp(self):

        self.provider = Mock()

        self.provider.chat.return_value = (
            SimpleNamespace(
                model=MODEL_NAME,
                input_tokens=100,
                output_tokens=20,
                done=True,
                done_reason="stop",
                answer='{"ranking":["C2","C1"]}',
            )
        )

        self.candidates = [
            {
                "relative_path": "a.py",
                "source": "return a + b",
            },
            {
                "relative_path": "b.py",
                "source": "return a - b",
            },
        ]

    def test_structured_model_request(self):

        adapter = LocalRerankingProvider(
            self.provider
        )

        result = rerank_candidates(
            "Incorrect addition",
            self.candidates,
            adapter,
        )

        self.assertEqual(
            result.order, (1, 0)
        )

        self.provider.chat.assert_called_once()

        schema = (
            self.provider.chat.call_args.kwargs
            ["response_schema"]
        )

        self.assertEqual(
            schema["properties"]["ranking"]
            ["items"]["enum"],
            ["C1", "C2"],
        )

    def test_token_metrics_recorded(self):

        adapter = LocalRerankingProvider(
            self.provider
        )

        rerank_candidates(
            "Incorrect addition",
            self.candidates,
            adapter,
        )

        self.assertEqual(
            adapter.metrics["input_tokens"],
            100,
        )

    def test_second_request_rejected(self):

        adapter = LocalRerankingProvider(
            self.provider
        )

        payload = json.dumps({
            "candidates": [
                {"id": "C1"},
                {"id": "C2"},
            ],
        })

        adapter("Rank candidates", payload)

        with self.assertRaises(RuntimeError):

            adapter("Rank candidates", payload)

        self.provider.chat.assert_called_once()

    def test_remote_endpoint_rejected(self):

        with patch(
            "ai_engine.bug_localization.local_reranking.OLLAMA_BASE_URL",
            "https://example.com",
        ):

            with self.assertRaises(ValueError):

                LocalRerankingProvider(
                    self.provider
                )

    def test_input_byte_limit(self):

        adapter = LocalRerankingProvider(
            self.provider
        )

        with self.assertRaises(ValueError):

            adapter("x" * 3000, "{}")

        self.provider.chat.assert_not_called()

    def test_incomplete_response_fallback(self):

        self.provider.chat.return_value.done = False

        adapter = LocalRerankingProvider(
            self.provider
        )

        result = rerank_candidates(
            "Incorrect addition",
            self.candidates,
            adapter,
        )

        self.assertEqual(
            result.status, "fallback"
        )

        self.assertEqual(
            result.order, (0, 1)
        )

    def test_input_token_limit(self):

        self.provider.chat.return_value.input_tokens = (
            4096
        )

        adapter = LocalRerankingProvider(
            self.provider
        )

        result = rerank_candidates(
            "Incorrect addition",
            self.candidates,
            adapter,
        )

        self.assertEqual(
            result.status, "fallback"
        )

    def test_wrong_model_rejected(self):

        self.provider.chat.return_value.model = (
            "unexpected-model"
        )

        adapter = LocalRerankingProvider(
            self.provider
        )

        result = rerank_candidates(
            "Incorrect addition",
            self.candidates,
            adapter,
        )

        self.assertEqual(
            result.status, "fallback"
        )
