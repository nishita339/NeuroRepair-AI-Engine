import os
import unittest
import tempfile

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api_server import app

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError


class TestRepositoryAPI(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        (self.root / "health.py").write_text(
            'def health():\n'
            '    return {"status": "ok"}\n',
            encoding="utf-8"
        )

        environment = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN":
                    "test-development-token",

                "NEUROREPAIR_REPOSITORY_ROOT":
                    str(self.root)
            }
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token":
                "test-development-token"
        }

        self.url = "/api/repository/analyze"

    def ask(self, question="What does health return?"):

        return self.client.post(
            self.url,
            headers=self.headers,
            json={"question": question}
        )

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_successful_analysis(self, mock_chat):

        mock_chat.return_value = ChatResult(
            answer='Health returns status ok. [E1]',
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=150,
            output_tokens=10,
            total_time=1.0,
            load_time=0.1,
            generation_time=0.5,
            done=True,
            done_reason="stop",
        )

        response = self.ask()

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertIn("[E1]", data["answer"])

        self.assertEqual(
            data["cited_evidence_ids"],
            ["E1"]
        )

        self.assertEqual(
            data["evidence"][0]["relative_path"],
            "health.py"
        )

        self.assertGreater(data["context_bytes"], 0)

        self.assertNotIn(
            "content",
            data["evidence"][0]
        )

        self.assertNotIn(str(self.root), response.text)

        self.assertEqual(
            response.headers.get("cache-control"),
            "no-store"
        )

        mock_chat.assert_called_once()

    def test_missing_token(self):

        response = self.client.post(
            self.url,
            json={"question": "Explain health"}
        )

        self.assertEqual(response.status_code, 401)

    def test_invalid_token(self):

        response = self.client.post(
            self.url,
            headers={
                "X-NeuroRepair-Lab-Token": "wrong"
            },
            json={"question": "Explain health"}
        )

        self.assertEqual(response.status_code, 401)

    def test_repository_not_configured(self):

        with patch.dict(
            os.environ,
            {"NEUROREPAIR_REPOSITORY_ROOT": ""}
        ):

            response = self.ask()

        self.assertEqual(response.status_code, 503)

    def test_unavailable_repository(self):

        with patch.dict(
            os.environ,
            {
                "NEUROREPAIR_REPOSITORY_ROOT":
                    str(self.root / "missing")
            }
        ):

            response = self.ask()

        self.assertEqual(response.status_code, 503)

    def test_user_supplied_path_rejected(self):

        response = self.client.post(
            self.url,
            headers=self.headers,
            json={
                "question": "Explain health",
                "repository_path": "/etc"
            }
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_question(self):

        response = self.ask("   ")

        self.assertEqual(response.status_code, 422)

    def test_private_validation_input_not_returned(self):

        response = self.client.post(
            self.url,
            headers=self.headers,
            json={
                "question": {
                    "private": "DEMO_PRIVATE_DATA"
                }
            }
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            "DEMO_PRIVATE_DATA",
            response.text
        )

    def test_invalid_source(self):

        (self.root / "broken.py").write_text(
            "def broken(:\n",
            encoding="utf-8"
        )

        response = self.ask()

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(str(self.root), response.text)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_provider_failure(self, mock_chat):

        mock_chat.side_effect = ProviderError(
            "REQUEST_TIMEOUT",
            "DEMO_PRIVATE_UPSTREAM_ERROR"
        )

        response = self.ask()

        self.assertEqual(response.status_code, 504)

        self.assertNotIn(
            "DEMO_PRIVATE_UPSTREAM_ERROR",
            response.text
        )

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_no_evidence(self, mock_chat):

        response = self.ask("zzzzunknownsymbol999")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["answer"],
            "Insufficient evidence in retrieved context."
        )

        mock_chat.assert_not_called()


if __name__ == "__main__":

    unittest.main()