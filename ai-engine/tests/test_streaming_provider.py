import json
import unittest

import httpx

from ai_engine.config import (
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
)

from ai_engine.schemas import ChatMessage
from ai_engine.exceptions import ProviderError

from ai_engine.streaming.provider import (
    OllamaStreamingProvider,
)

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
)


class TestStreamingProvider(unittest.TestCase):

    def setUp(self):

        self.messages = [
            ChatMessage(
                role="user",
                content="What is Python?",
            )
        ]

    def delta(self, content):

        return {
            "message": {
                "role": "assistant",
                "content": content,
            },
            "done": False,
        }

    def final_event(self, **changes):

        data = {
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "message": {
                "role": "assistant",
                "content": "",
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 20,
            "eval_count": 5,
            "total_duration": 2000000000,
            "load_duration": 100000000,
            "eval_duration": 1000000000,
        }

        data.update(changes)

        return data

    def make_provider(
        self,
        events,
        status_code=200,
    ):

        body = "\n".join(
            event
            if isinstance(event, str)
            else json.dumps(event)
            for event in events
        ) + "\n"

        def handler(request):

            return httpx.Response(
                status_code,
                headers={
                    "Content-Type":
                        "application/x-ndjson"
                },
                content=body.encode("utf-8"),
            )

        return OllamaStreamingProvider(
            transport=httpx.MockTransport(handler)
        )

    def assert_provider_error(
        self,
        provider,
        expected_code,
    ):

        with self.assertRaises(ProviderError) as error:

            list(
                provider.stream_chat(self.messages)
            )

        self.assertEqual(
            error.exception.code,
            expected_code,
        )

    def test_successful_stream(self):

        provider = self.make_provider([
            self.delta("Python"),
            self.delta(" is"),
            self.delta(" powerful."),
            self.final_event(),
        ])

        events = list(
            provider.stream_chat(self.messages)
        )

        self.assertEqual(len(events), 4)

        self.assertIsInstance(
            events[0],
            StreamDelta,
        )

        self.assertIsInstance(
            events[-1],
            StreamCompleted,
        )

        self.assertEqual(
            events[-1].result.answer,
            "Python is powerful.",
        )

        self.assertEqual(
            events[-1].chunk_count,
            3,
        )

        self.assertEqual(
            events[-1].result.output_tokens,
            5,
        )

        self.assertEqual(
            events[-1].result.total_time,
            2.0,
        )

        self.assertGreaterEqual(
            events[-1].time_to_first_chunk,
            0,
        )

    def test_preserve_code_formatting(self):

        provider = self.make_provider([
            self.delta("def hello():\n"),
            self.delta("    print('Hello')"),
            self.final_event(),
        ])

        events = list(
            provider.stream_chat(self.messages)
        )

        self.assertEqual(
            events[-1].result.answer,
            "def hello():\n    print('Hello')",
        )

    def test_generation_options(self):

        def handler(request):

            payload = json.loads(
                request.content
            )

            self.assertTrue(payload["stream"])

            self.assertEqual(
                payload["options"]["num_ctx"],
                CONTEXT_LENGTH,
            )

            self.assertEqual(
                payload["options"]["num_predict"],
                MAX_OUTPUT_TOKENS,
            )

            self.assertEqual(
                payload["options"]["temperature"],
                TEMPERATURE,
            )

            body = "\n".join([
                json.dumps(self.delta("Hello")),
                json.dumps(self.final_event()),
            ])

            return httpx.Response(
                200,
                content=body.encode("utf-8"),
            )

        provider = OllamaStreamingProvider(
            transport=httpx.MockTransport(handler)
        )

        events = list(
            provider.stream_chat(self.messages)
        )

        self.assertIsInstance(
            events[-1],
            StreamCompleted,
        )

    def test_incomplete_stream(self):

        provider = self.make_provider([
            self.delta("Partial answer")
        ])

        self.assert_provider_error(
            provider,
            "INCOMPLETE_RESPONSE",
        )

    def test_empty_response(self):

        provider = self.make_provider([
            self.final_event()
        ])

        self.assert_provider_error(
            provider,
            "EMPTY_RESPONSE",
        )

    def test_invalid_json(self):

        provider = self.make_provider([
            "This is not JSON"
        ])

        self.assert_provider_error(
            provider,
            "INVALID_RESPONSE",
        )

    def test_invalid_content_type(self):

        provider = self.make_provider([
            self.delta(123)
        ])

        self.assert_provider_error(
            provider,
            "INVALID_RESPONSE",
        )

    def test_invalid_completion_flag(self):

        provider = self.make_provider([
            self.final_event(done="true")
        ])

        self.assert_provider_error(
            provider,
            "INVALID_RESPONSE",
        )

    def test_output_limit_reached(self):

        provider = self.make_provider([
            self.delta("Partial answer"),
            self.final_event(
                done_reason="length",
                eval_count=MAX_OUTPUT_TOKENS,
            ),
        ])

        self.assert_provider_error(
            provider,
            "OUTPUT_LIMIT_REACHED",
        )

    def test_output_exceeds_limit(self):

        provider = self.make_provider([
            self.delta("Invalid answer"),
            self.final_event(
                eval_count=MAX_OUTPUT_TOKENS + 1
            ),
        ])

        self.assert_provider_error(
            provider,
            "INVALID_RESPONSE",
        )

    def test_upstream_error_event(self):

        provider = self.make_provider([
            {
                "error": "Internal upstream failure"
            }
        ])

        self.assert_provider_error(
            provider,
            "API_ERROR",
        )

    def test_model_not_found(self):

        provider = self.make_provider(
            [{"error": "Model not found"}],
            status_code=404,
        )

        self.assert_provider_error(
            provider,
            "MODEL_OR_ENDPOINT_NOT_FOUND",
        )

    def test_timeout(self):

        def handler(request):

            raise httpx.ReadTimeout(
                "Simulated timeout"
            )

        provider = OllamaStreamingProvider(
            transport=httpx.MockTransport(handler)
        )

        self.assert_provider_error(
            provider,
            "REQUEST_TIMEOUT",
        )

    def test_server_unavailable(self):

        def handler(request):

            raise httpx.ConnectError(
                "Simulated connection failure"
            )

        provider = OllamaStreamingProvider(
            transport=httpx.MockTransport(handler)
        )

        self.assert_provider_error(
            provider,
            "SERVER_UNAVAILABLE",
        )

    def test_invalid_metadata(self):

        provider = self.make_provider([
            self.delta("Hello"),
            self.final_event(eval_count=-1),
        ])

        self.assert_provider_error(
            provider,
            "INVALID_RESPONSE",
        )

    def test_stream_resource_cleanup(self):

        closed = []

        event_data = (
            json.dumps(self.delta("Hello"))
            + "\n"
        ).encode("utf-8")

        class TrackingStream(httpx.SyncByteStream):

            def __iter__(self):

                yield event_data

            def close(self):

                closed.append(True)

        def handler(request):

            return httpx.Response(
                200,
                stream=TrackingStream(),
            )

        provider = OllamaStreamingProvider(
            transport=httpx.MockTransport(handler)
        )

        stream = provider.stream_chat(
            self.messages
        )

        try:

            first_event = next(stream)

            self.assertIsInstance(
                first_event,
                StreamDelta,
            )

        finally:

            stream.close()

        self.assertTrue(closed)


if __name__ == "__main__":
    unittest.main()