
import os
import unittest

from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from api_server import app
from ai_engine.schemas import ChatResult


class TestConversationAPI(unittest.TestCase):

    def setUp(self):

        environment = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN":
                    "test-only-development-token"
            }
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token":
                "test-only-development-token"
        }

    # Helper function

    def create_chat(self):

        response = self.client.post(
            "/api/conversations",
            headers=self.headers,
            json={"temporary": True}
        )

        self.assertEqual(response.status_code, 201)

        return response.json()["conversation_id"]

    # Test 1: Missing access token

    def test_missing_access_token(self):

        response = self.client.post(
            "/api/conversations",
            json={}
        )

        self.assertEqual(response.status_code, 401)

    # Test 2: Invalid access token

    def test_invalid_access_token(self):

        response = self.client.post(
            "/api/conversations",
            headers={
                "X-NeuroRepair-Lab-Token": "wrong-token"
            },
            json={}
        )

        self.assertEqual(response.status_code, 401)

    # Test 3: Unconfigured access token

    def test_unconfigured_access_token(self):

        with patch.dict(
            os.environ,
            {"NEUROREPAIR_LAB_TOKEN": ""}
        ):
            response = self.client.post(
                "/api/conversations",
                json={}
            )

        self.assertEqual(response.status_code, 503)

    # Test 4: Create conversation

    def test_create_conversation(self):

        conversation_id = self.create_chat()

        response = self.client.get(
            f"/api/conversations/{conversation_id}",
            headers=self.headers
        )

        self.assertEqual(response.status_code, 200)

        self.assertTrue(
            response.json()["temporary"]
        )

        self.assertEqual(
            response.json()["messages"],
            []
        )

    # Test 5: Chat and conversation history

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_chat_and_history(self, mock_chat):

        mock_chat.return_value = ChatResult(
            answer="Hello Nishita!",
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=20,
            output_tokens=10,
            total_time=2.0,
            load_time=0.1,
            generation_time=1.0,
            done=True,
            done_reason="stop",
        )

        conversation_id = self.create_chat()

        response = self.client.post(
            f"/api/conversations/{conversation_id}/chat",
            headers=self.headers,
            json={"message": "Hello"}
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["answer"],
            "Hello Nishita!"
        )

        history = self.client.get(
            f"/api/conversations/{conversation_id}",
            headers=self.headers
        )

        self.assertEqual(history.status_code, 200)

        self.assertEqual(
            len(history.json()["messages"]),
            2
        )

        mock_chat.assert_called_once()

    # Test 6: Missing conversation

    def test_missing_conversation(self):

        response = self.client.get(
            f"/api/conversations/{uuid4()}",
            headers=self.headers
        )

        self.assertEqual(response.status_code, 404)

        self.assertEqual(
            response.json()["detail"]["code"],
            "CONVERSATION_NOT_FOUND"
        )

    # Test 7: Delete conversation

    def test_delete_conversation(self):

        conversation_id = self.create_chat()

        response = self.client.delete(
            f"/api/conversations/{conversation_id}",
            headers=self.headers
        )

        self.assertEqual(response.status_code, 204)

        response = self.client.get(
            f"/api/conversations/{conversation_id}",
            headers=self.headers
        )

        self.assertEqual(response.status_code, 404)

    # Test 8: Privacy-safe request validation

    def test_private_validation_input_not_returned(self):

        conversation_id = self.create_chat()

        response = self.client.post(
            f"/api/conversations/{conversation_id}/chat",
            headers=self.headers,
            json={
                "message": {
                    "value": "DEMO_PRIVATE_DATA"
                }
            }
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            "DEMO_PRIVATE_DATA",
            response.text
        )

        self.assertEqual(
            response.json()["detail"]["code"],
            "INVALID_REQUEST"
        )


if __name__ == "__main__":
    unittest.main()
