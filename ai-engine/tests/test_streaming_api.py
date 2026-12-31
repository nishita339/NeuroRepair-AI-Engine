import os
import json
import unittest

from threading import Event
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from api_server import app

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
)


class TestStreamingAPI(unittest.TestCase):

    def setUp(self):

        environment = patch.dict(
            os.environ,
            {
                "NEUROREPAIR_LAB_TOKEN":
                    "test-only-streaming-token"
            }
        )

        environment.start()
        self.addCleanup(environment.stop)

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.headers = {
            "X-NeuroRepair-Lab-Token":
                "test-only-streaming-token"
        }

    def create_conversation(self):

        response = self.client.post(
            "/api/conversations",
            headers=self.headers,
            json={"temporary": True},
        )

        self.assertEqual(
            response.status_code,
            201,
        )

        conversation_id = (
            response.json()["conversation_id"]
        )

        self.addCleanup(
            self.client.delete,
            f"/api/conversations/{conversation_id}",
            headers=self.headers,
        )

        return conversation_id

    def result(self, answer):

        return ChatResult(
            answer=answer,
            model="qwen2.5:7b-instruct-q4_K_M",
            input_tokens=20,
            output_tokens=5,
            total_time=2.0,
            load_time=0.1,
            generation_time=1.0,
            done=True,
            done_reason="stop",
        )

    def successful_stream(self, messages):

        yield StreamDelta(content="Hello")

        yield StreamDelta(content=" Nishita!")

        yield StreamCompleted(
            result=self.result("Hello Nishita!"),
            time_to_first_chunk=0.4,
            chunk_count=2,
        )

    def stream_request(
        self,
        conversation_id,
        message="Hello",
    ):

        return self.client.post(
            f"/api/conversations/{conversation_id}/chat/stream",
            headers=self.headers,
            json={"message": message},
        )

    def history(self, conversation_id):

        response = self.client.get(
            f"/api/conversations/{conversation_id}",
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 200)

        return response.json()["messages"]

    def parse_events(self, response):

        events = []

        for block in response.text.split("\n\n"):

            if not block.strip():

                continue

            event_type = None
            data = None

            for line in block.splitlines():

                if line.startswith("event: "):

                    event_type = line[7:]

                elif line.startswith("data: "):

                    data = json.loads(line[6:])

            self.assertIsNotNone(event_type)
            self.assertIsNotNone(data)

            events.append(
                (event_type, data)
            )

        return events

    @patch(
        "ai_engine.streaming.provider."
        "OllamaStreamingProvider.stream_chat"
    )
    def test_successful_stream_and_history(
        self,
        mock_stream,
    ):

        mock_stream.side_effect = (
            self.successful_stream
        )

        conversation_id = (
            self.create_conversation()
        )

        response = self.stream_request(
            conversation_id
        )

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/event-stream",
            response.headers["content-type"],
        )

        self.assertEqual(
            response.headers["cache-control"],
            "no-store",
        )

        events = self.parse_events(response)

        self.assertEqual(
            [event[0] for event in events],
            ["delta", "delta", "completed"],
        )

        self.assertEqual(
            events[-1][1]["result"]["answer"],
            "Hello Nishita!",
        )

        history = self.history(conversation_id)

        self.assertEqual(len(history), 2)

        self.assertEqual(
            history[-1]["content"],
            "Hello Nishita!",
        )

    def test_stream_requires_token(self):

        conversation_id = (
            self.create_conversation()
        )

        response = self.client.post(
            f"/api/conversations/{conversation_id}/chat/stream",
            json={"message": "Hello"},
        )

        self.assertEqual(response.status_code, 401)

    def test_missing_conversation(self):

        response = self.stream_request(
            uuid4()
        )

        self.assertEqual(response.status_code, 404)

        self.assertEqual(
            response.json()["detail"]["code"],
            "CONVERSATION_NOT_FOUND",
        )

    def test_invalid_request_privacy(self):

        conversation_id = (
            self.create_conversation()
        )

        response = self.client.post(
            f"/api/conversations/{conversation_id}/chat/stream",
            headers=self.headers,
            json={
                "message": {
                    "value": "PRIVATE_TEST_DATA"
                }
            },
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            "PRIVATE_TEST_DATA",
            response.text,
        )

    @patch(
        "ai_engine.streaming.provider."
        "OllamaStreamingProvider.stream_chat"
    )
    def test_provider_error_does_not_save(
        self,
        mock_stream,
    ):

        def failure(messages):

            yield StreamDelta(
                content="Partial answer"
            )

            raise ProviderError(
                "REQUEST_TIMEOUT",
                "PRIVATE_UPSTREAM_ERROR",
            )

        mock_stream.side_effect = failure

        conversation_id = (
            self.create_conversation()
        )

        response = self.stream_request(
            conversation_id
        )

        self.assertEqual(response.status_code, 200)

        events = self.parse_events(response)

        self.assertEqual(
            [event[0] for event in events],
            ["delta", "error"],
        )

        self.assertEqual(
            events[-1][1]["code"],
            "REQUEST_TIMEOUT",
        )

        self.assertNotIn(
            "PRIVATE_UPSTREAM_ERROR",
            response.text,
        )

        self.assertEqual(
            self.history(conversation_id),
            [],
        )

    @patch(
        "ai_engine.providers.ollama."
        "OllamaProvider.chat"
    )
    @patch(
        "ai_engine.streaming.provider."
        "OllamaStreamingProvider.stream_chat"
    )
    def test_shared_normal_and_streaming_history(
        self,
        mock_stream,
        mock_chat,
    ):

        mock_chat.return_value = self.result(
            "Your project is Golden Eagle."
        )

        mock_stream.side_effect = (
            self.successful_stream
        )

        conversation_id = (
            self.create_conversation()
        )

        first = self.client.post(
            f"/api/conversations/{conversation_id}/chat",
            headers=self.headers,
            json={
                "message":
                    "My project is Golden Eagle."
            },
        )

        self.assertEqual(first.status_code, 200)

        second = self.stream_request(
            conversation_id,
            "What is my project?",
        )

        self.assertEqual(second.status_code, 200)

        messages = (
            mock_stream.call_args.args[0]
        )

        contents = [
            message.content
            for message in messages
        ]

        self.assertIn(
            "My project is Golden Eagle.",
            contents,
        )

        self.assertEqual(
            len(self.history(conversation_id)),
            4,
        )

    @patch(
        "ai_engine.streaming.provider."
        "OllamaStreamingProvider.stream_chat"
    )
    def test_context_budget_exceeded(
        self,
        mock_stream,
    ):

        conversation_id = (
            self.create_conversation()
        )

        response = self.stream_request(
            conversation_id,
            "a" * 3000,
        )

        events = self.parse_events(response)

        self.assertEqual(events[-1][0], "error")

        self.assertEqual(
            events[-1][1]["code"],
            "CONTEXT_BUDGET_EXCEEDED",
        )

        mock_stream.assert_not_called()

        self.assertEqual(
            self.history(conversation_id),
            [],
        )

    @patch(
        "ai_engine.providers.ollama."
        "OllamaProvider.chat"
    )
    @patch(
        "ai_engine.streaming.provider."
        "OllamaStreamingProvider.stream_chat"
    )
    def test_shared_concurrency_lock(
        self,
        mock_stream,
        mock_chat,
    ):

        entered = Event()
        release = Event()

        def slow_chat(messages):

            entered.set()

            if not release.wait(timeout=10):

                raise RuntimeError(
                    "Test synchronization timed out."
                )

            return self.result("Normal answer.")

        mock_chat.side_effect = slow_chat

        conversation_id = (
            self.create_conversation()
        )

        def run_normal_chat():

            with TestClient(app) as client:

                return client.post(
                    f"/api/conversations/{conversation_id}/chat",
                    headers=self.headers,
                    json={"message": "Hello"},
                )

        with ThreadPoolExecutor(
            max_workers=1
        ) as executor:

            future = executor.submit(
                run_normal_chat
            )

            try:

                self.assertTrue(
                    entered.wait(timeout=5)
                )

                response = self.stream_request(
                    conversation_id
                )

                events = self.parse_events(response)

                self.assertEqual(events[-1][0], "error")

                self.assertEqual(
                    events[-1][1]["code"],
                    "CONVERSATION_BUSY",
                )

                mock_stream.assert_not_called()

            finally:

                release.set()

            normal_response = future.result(
                timeout=10
            )

            self.assertEqual(
                normal_response.status_code,
                200,
            )

        self.assertEqual(
            len(self.history(conversation_id)),
            2,
        )


if __name__ == "__main__":
    unittest.main()