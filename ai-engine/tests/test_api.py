import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api_server import app
from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError


class TestNeuroRepairAPI(unittest.TestCase):

    def setUp(self):

        self.client = TestClient(app)

        self.addCleanup(self.client.close)


    # Test 1: Home endpoint

    def test_home(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["mode"],
            "local-development"
        )


    # Test 2: Health endpoint

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["status"],
            "ok"
        )


    # Test 3: Successful chat response

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_successful_chat(self, mock_chat):

        mock_chat.return_value = ChatResult(
            answer="Python is a programming language.",
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=20,
            output_tokens=10,
            total_time=2.0,
            load_time=0.1,
            generation_time=1.0,
            done=True,
            done_reason="stop"
        )

        response = self.client.post(
            "/api/chat",
            json={
                "message": "What is Python?"
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["answer"],
            "Python is a programming language."
        )

        mock_chat.assert_called_once()


    # Test 4: Empty message

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_empty_message(self, mock_chat):

        response = self.client.post(
            "/api/chat",
            json={
                "message": "   "
            }
        )

        self.assertEqual(response.status_code, 422)

        mock_chat.assert_not_called()


    # Test 5: Missing message

    def test_missing_message(self):

        response = self.client.post(
            "/api/chat",
            json={}
        )

        self.assertEqual(response.status_code, 422)


    # Test 6: Privacy-safe validation

    def test_private_input_not_returned(self):

        dummy_private_data = "DEMO_PRIVATE_VALUE"

        response = self.client.post(
            "/api/chat",
            json={
                "message": {
                    "value": dummy_private_data
                }
            }
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            dummy_private_data,
            response.text
        )

        self.assertEqual(
            response.json()["detail"]["code"],
            "INVALID_REQUEST"
        )


    # Test 7: Server unavailable

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_server_unavailable(self, mock_chat):

        mock_chat.side_effect = ProviderError(
            "SERVER_UNAVAILABLE",
            "Unable to communicate with Ollama."
        )

        response = self.client.post(
            "/api/chat",
            json={
                "message": "Hello"
            }
        )

        self.assertEqual(response.status_code, 503)

        self.assertEqual(
            response.json()["detail"]["code"],
            "SERVER_UNAVAILABLE"
        )


    # Test 8: Request timeout

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_timeout(self, mock_chat):

        mock_chat.side_effect = ProviderError(
            "REQUEST_TIMEOUT",
            "AI model took too long to respond."
        )

        response = self.client.post(
            "/api/chat",
            json={
                "message": "Hello"
            }
        )

        self.assertEqual(response.status_code, 504)

        self.assertEqual(
            response.json()["detail"]["code"],
            "REQUEST_TIMEOUT"
        )


    # Test 9: Invalid upstream response

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_invalid_upstream_response(self, mock_chat):

        mock_chat.side_effect = ProviderError(
            "INVALID_RESPONSE",
            "Ollama returned an invalid response."
        )

        response = self.client.post(
            "/api/chat",
            json={
                "message": "Hello"
            }
        )

        self.assertEqual(response.status_code, 502)

        self.assertEqual(
            response.json()["detail"]["code"],
            "INVALID_RESPONSE"
        )


if __name__ == "__main__":

    unittest.main()