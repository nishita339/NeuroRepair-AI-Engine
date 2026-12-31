import unittest

from pydantic import (
    TypeAdapter,
    ValidationError,
)

from ai_engine.schemas import ChatResult

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
    StreamEvent,
)


class TestStreamingSchemas(unittest.TestCase):

    def make_result(self, **changes):

        data = {
            "answer": "Python is powerful.",
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "input_tokens": 20,
            "output_tokens": 5,
            "total_time": 2.0,
            "load_time": 0.1,
            "generation_time": 1.0,
            "done": True,
            "done_reason": "stop",
        }

        data.update(changes)

        return ChatResult(**data)

    def test_valid_delta(self):

        event = StreamDelta(
            content="Python"
        )

        self.assertEqual(event.type, "delta")
        self.assertEqual(event.content, "Python")

    def test_empty_delta_rejected(self):

        with self.assertRaises(ValidationError):

            StreamDelta(content="")

    def test_preserve_whitespace(self):

        event = StreamDelta(
            content=" is"
        )

        self.assertEqual(event.content, " is")

    def test_preserve_code_formatting(self):

        event = StreamDelta(
            content="\n    print('Hello')"
        )

        self.assertEqual(
            event.content,
            "\n    print('Hello')"
        )

    def test_successful_completion(self):

        event = StreamCompleted(
            result=self.make_result(),
            time_to_first_chunk=0.4,
            chunk_count=5
        )

        self.assertEqual(
            event.type,
            "completed"
        )

        self.assertTrue(event.result.done)
        self.assertEqual(event.chunk_count, 5)

    def test_incomplete_response_rejected(self):

        with self.assertRaises(ValidationError):

            StreamCompleted(
                result=self.make_result(done=False),
                time_to_first_chunk=0.4,
                chunk_count=5
            )

    def test_empty_answer_rejected(self):

        with self.assertRaises(ValidationError):

            StreamCompleted(
                result=self.make_result(answer=""),
                time_to_first_chunk=0.4,
                chunk_count=5
            )

    def test_output_limit_rejected(self):

        with self.assertRaises(ValidationError):

            StreamCompleted(
                result=self.make_result(
                    done_reason="length"
                ),
                time_to_first_chunk=0.4,
                chunk_count=5
            )

    def test_negative_latency_rejected(self):

        with self.assertRaises(ValidationError):

            StreamCompleted(
                result=self.make_result(),
                time_to_first_chunk=-0.4,
                chunk_count=5
            )

    def test_zero_chunks_rejected(self):

        with self.assertRaises(ValidationError):

            StreamCompleted(
                result=self.make_result(),
                time_to_first_chunk=0.4,
                chunk_count=0
            )

    def test_event_discrimination(self):

        adapter = TypeAdapter(StreamEvent)

        event = adapter.validate_python({
            "type": "delta",
            "content": "Hello"
        })

        self.assertIsInstance(
            event,
            StreamDelta
        )

    def test_invalid_event_type(self):

        adapter = TypeAdapter(StreamEvent)

        with self.assertRaises(ValidationError):

            adapter.validate_python({
                "type": "unknown",
                "content": "Hello"
            })


if __name__ == "__main__":
    unittest.main()