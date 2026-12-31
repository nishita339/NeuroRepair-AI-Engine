import os
import tempfile
import unittest
import subprocess

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api_server import app

from ai_engine.schemas import ChatResult

from ai_engine.bug_localization.git_history import (
    GitHistoryAnalyzer,
    HistoryEvidence,
    fuse_history,
)

from ai_engine.bug_localization.ranker import (
    FileCandidate,
    LocalizationResult,
)


class TestGitHistory(unittest.TestCase):

    def test_non_git_repository(self):

        with tempfile.TemporaryDirectory() as directory:

            result = GitHistoryAnalyzer().collect(
                directory,
                ["main.py"]
            )

            self.assertEqual(result, ())

    def test_real_git_commit_count(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            subprocess.run(
                ["git", "init", "-q", directory],
                check=True,
                capture_output=True
            )

            (root / "main.py").write_text(
                "value = 1\n",
                encoding="utf-8"
            )

            subprocess.run(
                ["git", "-C", directory, "add", "main.py"],
                check=True,
                capture_output=True
            )

            subprocess.run(
                [
                    "git", "-C", directory,
                    "-c", "user.name=Test",
                    "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false",
                    "-c", "core.hooksPath=/dev/null",
                    "commit", "-qm", "Initial"
                ],
                check=True,
                capture_output=True
            )

            result = GitHistoryAnalyzer().collect(
                directory,
                ["main.py"]
            )

            self.assertEqual(len(result), 1)

            self.assertEqual(
                result[0].recent_commit_count,
                1
            )

    def test_history_fusion(self):

        original = LocalizationResult(
            exception_type=None,
            matched_frames=0,
            files=(
                FileCandidate(
                    relative_path="main.py",
                    score=2.0,
                    reasons=("lexical_file_match",)
                ),
            ),
            functions=()
        )

        result = fuse_history(
            original,
            (
                HistoryEvidence(
                    relative_path="main.py",
                    recent_commit_count=10
                ),
            )
        )

        self.assertEqual(result.files[0].score, 2.5)

        self.assertIn(
            "git_history_match",
            result.files[0].reasons
        )


class TestBugLocalizationAPI(unittest.TestCase):

    def setUp(self):

        directory = tempfile.TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.root = Path(directory.name)

        (self.root / "calculator.py").write_text(
            "def divide(a, b):\n"
            "    return a / b\n",
            encoding="utf-8"
        )

        environment = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN": "test-only-token",
                "NEUROREPAIR_REPOSITORY_ROOT": str(self.root),
            }
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token": "test-only-token"
        }

        self.url = "/api/repository/localize"

        self.report = {
            "title": "Division error",
            "description": "Crash in divide function",
            "traceback": (
                'Traceback (most recent call last):\n'
                '  File "calculator.py", line 2, in divide\n'
                'ZeroDivisionError: division by zero\n'
            ),
            "use_history": False,
        }

    def submit(self, **changes):

        report = self.report.copy()
        report.update(changes)

        return self.client.post(
            self.url,
            headers=self.headers,
            json=report
        )

    def test_successful_localization(self):

        response = self.submit()

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["files"][0]["relative_path"],
            "calculator.py"
        )

        self.assertEqual(
            data["functions"][0]["qualified_name"],
            "divide"
        )

        self.assertFalse(data["diagnosis_verified"])
        self.assertIsNone(data["explanation"])

    def test_missing_token(self):

        response = self.client.post(
            self.url,
            json=self.report
        )

        self.assertEqual(response.status_code, 401)

    def test_path_injection(self):

        response = self.submit(
            repository_path="/etc"
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_traceback(self):

        response = self.submit(
            traceback=(
                'Traceback (most recent call last):\n'
                '  File "calculator.py", line 0, in divide\n'
            )
        )

        self.assertEqual(response.status_code, 422)

    def test_unconfigured_repository(self):

        with patch.dict(
            os.environ,
            {"NEUROREPAIR_REPOSITORY_ROOT": ""}
        ):

            response = self.submit()

        self.assertEqual(response.status_code, 503)

    def test_private_validation(self):

        response = self.submit(
            description={"secret": "DEMO_PRIVATE_VALUE"}
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            "DEMO_PRIVATE_VALUE",
            response.text
        )

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_no_model_for_baseline(self, mock_chat):

        response = self.submit(explain=False)

        self.assertEqual(response.status_code, 200)

        mock_chat.assert_not_called()

    @patch("ai_engine.providers.ollama.OllamaProvider.chat")
    def test_llm_explanation(self, mock_chat):

        mock_chat.return_value = ChatResult(
            answer="Division can fail when b is zero. [E1]",
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=100,
            output_tokens=10,
            total_time=1.0,
            load_time=0.1,
            generation_time=0.5,
            done=True,
            done_reason="stop"
        )

        response = self.submit(explain=True)

        self.assertEqual(response.status_code, 200)

        explanation = response.json()["explanation"]

        self.assertIn("[E1]", explanation["answer"])

        mock_chat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
