import os
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api_server import app
from ai_engine.schemas import ChatResult

from ai_engine.patch_generation.validator import (
    PatchValidationError,
    decode_model_response,
    validate_patch,
)


SOURCE = (
    "def divide(a, b):\n"
    "    return a / b\n"
)

REPLACEMENT = (
    "    if b == 0:\n"
    "        return 0\n"
    "    return a / b\n"
)


class TestPatchValidator(unittest.TestCase):

    def validate(self, replacement):

        return validate_patch(
            SOURCE,
            "calculator.py",
            "divide",
            1,
            0,
            replacement
        )

    def test_valid_patch(self):

        result = self.validate(REPLACEMENT)

        self.assertIn("--- a/calculator.py", result.diff)
        self.assertIn("+++ b/calculator.py", result.diff)
        self.assertEqual(result.changed_lines, 2)

    def test_no_change_rejected(self):

        with self.assertRaises(PatchValidationError):
            self.validate("    return a / b\n")

    def test_invalid_syntax(self):

        with self.assertRaises(PatchValidationError):
            self.validate("    return (\n")

    def test_outside_function_rejected(self):

        with self.assertRaises(PatchValidationError):

            self.validate(
                "    return 0\n"
                "global_value = 100\n"
            )

    def test_changed_line_limit(self):

        with self.assertRaises(PatchValidationError):

            self.validate(
                "    value = 1\n" * 20
            )

    def test_duplicate_json_properties(self):

        with self.assertRaises(PatchValidationError):

            decode_model_response(
                '{"replacement":"a","replacement":"b"}'
            )

    def test_invalid_model_json(self):

        with self.assertRaises(PatchValidationError):

            decode_model_response("not JSON")

    def test_model_abstention(self):

        self.assertIsNone(
            decode_model_response('{"abstain":true}')
        )


class TestPatchAPI(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        self.source_path = self.root / "calculator.py"

        self.source_path.write_text(
            SOURCE,
            encoding="utf-8"
        )

        env = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN": "test-only-token",
                "NEUROREPAIR_REPOSITORY_ROOT": str(self.root),
            }
        )

        env.start()

        self.addCleanup(env.stop)

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

        self.url = "/api/repository/propose-patch"

        self.headers = {
            "X-NeuroRepair-Lab-Token": "test-only-token"
        }

        self.report = {
            "title": "Division by zero",
            "description": (
                "Update divide so it returns 0 "
                "when the denominator is zero."
            ),
            "traceback": (
                'Traceback (most recent call last):\n'
                '  File "calculator.py", line 2, in divide\n'
                'ZeroDivisionError: division by zero\n'
            )
        }

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_successful_proposal_without_source_modification(
        self,
        mock_chat,
    ):

        mock_chat.return_value = ChatResult(
            answer=json.dumps(
                {"replacement": REPLACEMENT}
            ),
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=100,
            output_tokens=20,
            total_time=1.0,
            load_time=0.1,
            generation_time=0.5,
            done=True,
            done_reason="stop"
        )

        response = self.client.post(
            self.url,
            headers=self.headers,
            json=self.report
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["status"], "proposed")

        self.assertTrue(data["syntax_valid"])

        self.assertFalse(data["execution_verified"])

        self.assertEqual(
            self.source_path.read_text(encoding="utf-8"),
            SOURCE
        )

        self.assertEqual(
            len(data["source_sha256"]),
            64
        )


    def model_result(self, answer, done=True, reason="stop"):

        return ChatResult(
            answer=answer,
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=100,
            output_tokens=20,
            total_time=1.0,
            load_time=0.1,
            generation_time=0.5,
            done=done,
            done_reason=reason,
        )

    def propose_with(self, model, answers):

        model.side_effect = [
            self.model_result(answer)
            for answer in answers
        ]

        response = self.client.post(
            self.url,
            headers=self.headers,
            json=self.report,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.source_path.read_text(), SOURCE)

        return response.json()

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_format_error_corrected(self, model):

        invalid = '{"unexpected":"UNTRUSTED_MODEL_OUTPUT"}'

        result = self.propose_with(
            model,
            [invalid, json.dumps({"replacement": REPLACEMENT})],
        )

        self.assertEqual(result["status"], "proposed")
        self.assertEqual(model.call_count, 2)
        self.assertFalse(result["execution_verified"])

        first = model.call_args_list[0].args[0]
        second = model.call_args_list[1].args[0]

        self.assertEqual(first[-1].content, second[-1].content)

        self.assertNotIn(
            "UNTRUSTED_MODEL_OUTPUT",
            str(second),
        )

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_retry_limit(self, model):

        result = self.propose_with(
            model,
            ["not JSON", '{"unknown":true}'],
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(model.call_count, 2)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_valid_response_no_retry(self, model):

        result = self.propose_with(
            model,
            [json.dumps({"replacement": REPLACEMENT})],
        )

        self.assertEqual(result["status"], "proposed")
        self.assertEqual(model.call_count, 1)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_abstention_no_retry(self, model):

        result = self.propose_with(
            model,
            ['{"abstain":true}'],
        )

        self.assertEqual(result["status"], "abstained")
        self.assertEqual(model.call_count, 1)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_correction_can_abstain(self, model):

        result = self.propose_with(
            model,
            ["not JSON", '{"abstain":true}'],
        )

        self.assertEqual(result["status"], "abstained")
        self.assertEqual(model.call_count, 2)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_unsafe_patch_no_retry(self, model):

        result = self.propose_with(
            model,
            [json.dumps({
                "replacement": "    return 0\noutside = 1\n"
            })],
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(model.call_count, 1)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_unsafe_corrected_output_rejected(self, model):

        result = self.propose_with(
            model,
            [
                "not JSON",
                json.dumps({"replacement": "    return (\n"}),
            ],
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(model.call_count, 2)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_oversized_response_no_retry(self, model):

        result = self.propose_with(
            model,
            ["x" * 8193],
        )

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(model.call_count, 1)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_incomplete_response_no_retry(self, model):

        model.return_value = self.model_result(
            "partial", done=False, reason="length"
        )

        response = self.client.post(
            self.url,
            headers=self.headers,
            json=self.report,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "rejected")
        self.assertEqual(model.call_count, 1)
        self.assertEqual(self.source_path.read_text(), SOURCE)

    def test_missing_token(self):

        response = self.client.post(
            self.url,
            json=self.report
        )

        self.assertEqual(response.status_code, 401)

    def test_arbitrary_path_rejected(self):

        response = self.client.post(
            self.url,
            headers=self.headers,
            json={
                **self.report,
                "repository_path": "/etc"
            }
        )

        self.assertEqual(response.status_code, 422)

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_no_candidate_skips_model(self, mock_chat):

        response = self.client.post(
            self.url,
            headers=self.headers,
            json={
                "title": "zzzxqv999",
                "description": "zzzxqv777"
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["status"],
            "abstained"
        )

        mock_chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
