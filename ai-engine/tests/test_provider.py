
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from ai_engine.config import (
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
)

from ai_engine.schemas import ChatMessage
from ai_engine.providers.ollama import OllamaProvider
from ai_engine.exceptions import ProviderError


class TestOllamaProvider(unittest.TestCase):

    def setUp(self):

        self.provider = OllamaProvider()

        self.messages = [
            ChatMessage(
                role="user",
                content="What is Python?"
            )
        ]

    def make_response(self, status, data):

        request = httpx.Request(
            "POST",
            "http://127.0.0.1:11434/api/chat"
        )

        return httpx.Response(
            status_code=status,
            json=data,
            request=request
        )

    def valid_data(self):

        return {
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "message": {
                "role": "assistant",
                "content": "Python is a programming language."
            },
            "prompt_eval_count": 20,
            "eval_count": 10,
            "total_duration": 2000000000,
            "load_duration": 100000000,
            "eval_duration": 1000000000,
            "done": True,
            "done_reason": "stop"
        }

    # Test 1: Successful response

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_successful_response(self, mock_post):

        mock_post.return_value = self.make_response(
            200,
            self.valid_data()
        )

        result = self.provider.chat(self.messages)

        self.assertEqual(
            result.answer,
            "Python is a programming language."
        )

        self.assertEqual(result.input_tokens, 20)
        self.assertEqual(result.output_tokens, 10)
        self.assertEqual(result.total_time, 2.0)
        self.assertTrue(result.done)

    # Test 2: Timeout

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_timeout(self, mock_post):

        mock_post.side_effect = httpx.ReadTimeout(
            "Simulated timeout"
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "REQUEST_TIMEOUT"
        )

    # Test 3: Server unavailable

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_server_unavailable(self, mock_post):

        mock_post.side_effect = httpx.ConnectError(
            "Simulated connection failure"
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "SERVER_UNAVAILABLE"
        )

    # Test 4: Model not found

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_model_not_found(self, mock_post):

        mock_post.return_value = self.make_response(
            404,
            {"error": "Model not found"}
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "MODEL_OR_ENDPOINT_NOT_FOUND"
        )

    # Test 5: Invalid response

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_invalid_response(self, mock_post):

        mock_post.return_value = self.make_response(
            200,
            {"unexpected_field": True}
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "INVALID_RESPONSE"
        )

    # Test 6: Empty response

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_empty_response(self, mock_post):

        data = self.valid_data()

        data["message"]["content"] = ""

        mock_post.return_value = self.make_response(
            200,
            data
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "EMPTY_RESPONSE"
        )

    # Test 7: Incomplete response

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_incomplete_response(self, mock_post):

        data = self.valid_data()

        data["done"] = False

        mock_post.return_value = self.make_response(
            200,
            data
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "INCOMPLETE_RESPONSE"
        )

    # Test 8: Invalid message role

    def test_invalid_message_role(self):

        with self.assertRaises(ValidationError):

            ChatMessage(
                role="invalid_role",
                content="Test message"
            )

    # Test 9: Generation options

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_generation_options(self, mock_post):

        mock_post.return_value = self.make_response(
            200,
            self.valid_data()
        )

        self.provider.chat(self.messages)

        payload = mock_post.call_args.kwargs["json"]

        options = payload["options"]

        self.assertEqual(
            options["num_predict"],
            MAX_OUTPUT_TOKENS
        )

        self.assertEqual(
            options["num_ctx"],
            CONTEXT_LENGTH
        )

        self.assertEqual(
            options["temperature"],
            TEMPERATURE
        )

    # Test 10: Truncated response

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_output_limit_reached(self, mock_post):

        data = self.valid_data()

        data["done_reason"] = "length"

        data["eval_count"] = MAX_OUTPUT_TOKENS

        mock_post.return_value = self.make_response(
            200,
            data
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "OUTPUT_LIMIT_REACHED"
        )

    # Test 11: Output exceeds configured limit

    @patch("ai_engine.providers.ollama.httpx.post")
    def test_output_exceeds_limit(self, mock_post):

        data = self.valid_data()

        data["eval_count"] = MAX_OUTPUT_TOKENS + 1

        mock_post.return_value = self.make_response(
            200,
            data
        )

        with self.assertRaises(ProviderError) as error:
            self.provider.chat(self.messages)

        self.assertEqual(
            error.exception.code,
            "INVALID_RESPONSE"
        )


if __name__ == "__main__":
    unittest.main()
