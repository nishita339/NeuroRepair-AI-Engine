import unittest

from unittest.mock import Mock

from system_prompt import SYSTEM_PROMPT

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)

from ai_engine.conversation.manager import (
    ConversationManager,
)

from ai_engine.conversation.context_manager import (
    ContextManager,
)

from ai_engine.conversation.prompt_builder import (
    PromptBuilder,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
)

from ai_engine.streaming.provider import (
    OllamaStreamingProvider,
)

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
)

from ai_engine.streaming.service import (
    StreamingConversationService,
)


class TestStreamingConversationService(unittest.TestCase):

    def setUp(self):

        self.store = InMemoryConversationStore()

        self.manager = ConversationManager(
            self.store
        )

        self.builder = PromptBuilder(
            ContextManager(),
            SYSTEM_PROMPT,
        )

        self.provider = Mock(
            spec=OllamaStreamingProvider
        )

        self.service = StreamingConversationService(
            manager=self.manager,
            prompt_builder=self.builder,
            provider=self.provider,
        )

        self.conversation = (
            self.manager.create_conversation()
        )

        self.conversation_id = (
            self.conversation.conversation_id
        )

    def completion(
        self,
        answer="Hello Nishita!",
        chunk_count=2,
    ):

        result = ChatResult(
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

        return StreamCompleted(
            result=result,
            time_to_first_chunk=0.4,
            chunk_count=chunk_count,
        )

    def mock_successful_stream(self):

        def generate():

            yield StreamDelta(
                content="Hello"
            )

            yield StreamDelta(
                content=" Nishita!"
            )

            yield self.completion()

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

    def test_successful_stream(self):

        self.mock_successful_stream()

        events = list(
            self.service.stream_chat(
                self.conversation_id,
                "Hello",
            )
        )

        self.assertEqual(len(events), 3)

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
            "Hello Nishita!",
        )

    def test_completed_turn_saved(self):

        self.mock_successful_stream()

        list(
            self.service.stream_chat(
                self.conversation_id,
                "Hello",
            )
        )

        history = self.manager.get_history(
            self.conversation_id
        )

        self.assertEqual(len(history), 2)

        self.assertEqual(
            history[0].content,
            "Hello",
        )

        self.assertEqual(
            history[1].content,
            "Hello Nishita!",
        )

        self.assertEqual(
            history[0].role,
            "user",
        )

        self.assertEqual(
            history[1].role,
            "assistant",
        )

    def test_partial_response_not_saved(self):

        self.mock_successful_stream()

        stream = self.service.stream_chat(
            self.conversation_id,
            "Hello",
        )

        try:

            next(stream)

            history = self.manager.get_history(
                self.conversation_id
            )

            self.assertEqual(len(history), 0)

        finally:

            stream.close()

        history = self.manager.get_history(
            self.conversation_id
        )

        self.assertEqual(len(history), 0)

    def test_provider_failure_not_saved(self):

        def generate():

            yield StreamDelta(
                content="Partial answer"
            )

            raise ProviderError(
                "REQUEST_TIMEOUT",
                "Simulated timeout.",
            )

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

        with self.assertRaises(ProviderError):

            list(
                self.service.stream_chat(
                    self.conversation_id,
                    "Hello",
                )
            )

        history = self.manager.get_history(
            self.conversation_id
        )

        self.assertEqual(len(history), 0)

    def test_incomplete_stream_not_saved(self):

        def generate():

            yield StreamDelta(
                content="Partial answer"
            )

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

        with self.assertRaises(ProviderError) as error:

            list(
                self.service.stream_chat(
                    self.conversation_id,
                    "Hello",
                )
            )

        self.assertEqual(
            error.exception.code,
            "INCOMPLETE_RESPONSE",
        )

        self.assertEqual(
            len(
                self.manager.get_history(
                    self.conversation_id
                )
            ),
            0,
        )

    def test_answer_mismatch_not_saved(self):

        def generate():

            yield StreamDelta(
                content="Hello"
            )

            yield self.completion(
                answer="Different answer",
                chunk_count=1,
            )

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

        with self.assertRaises(ProviderError) as error:

            list(
                self.service.stream_chat(
                    self.conversation_id,
                    "Hello",
                )
            )

        self.assertEqual(
            error.exception.code,
            "INVALID_RESPONSE",
        )

        self.assertEqual(
            len(
                self.manager.get_history(
                    self.conversation_id
                )
            ),
            0,
        )

    def test_chunk_count_mismatch_not_saved(self):

        def generate():

            yield StreamDelta(
                content="Hello"
            )

            yield self.completion(
                answer="Hello",
                chunk_count=5,
            )

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

        with self.assertRaises(ProviderError):

            list(
                self.service.stream_chat(
                    self.conversation_id,
                    "Hello",
                )
            )

        self.assertEqual(
            len(
                self.manager.get_history(
                    self.conversation_id
                )
            ),
            0,
        )

    def test_multiturn_context(self):

        self.manager.record_turn(
            conversation_id=self.conversation_id,
            user_content="My name is Nishita.",
            assistant_content="Hello Nishita!",
        )

        self.mock_successful_stream()

        list(
            self.service.stream_chat(
                self.conversation_id,
                "What is my name?",
            )
        )

        messages = (
            self.provider.stream_chat.call_args.args[0]
        )

        contents = [
            message.content
            for message in messages
        ]

        self.assertIn(
            "My name is Nishita.",
            contents,
        )

        self.assertEqual(
            contents[-1],
            "What is my name?",
        )

        self.assertEqual(
            len(
                self.manager.get_history(
                    self.conversation_id
                )
            ),
            4,
        )

    def test_missing_conversation(self):

        from uuid import uuid4

        with self.assertRaises(
            ConversationNotFoundError
        ):

            list(
                self.service.stream_chat(
                    uuid4(),
                    "Hello",
                )
            )

        self.provider.stream_chat.assert_not_called()

    def test_conversation_isolation(self):

        other = self.manager.create_conversation()

        self.mock_successful_stream()

        list(
            self.service.stream_chat(
                self.conversation_id,
                "Hello",
            )
        )

        other_history = self.manager.get_history(
            other.conversation_id
        )

        self.assertEqual(
            len(other_history),
            0,
        )

    def test_message_limit(self):

        for _ in range(20):

            self.manager.record_turn(
                conversation_id=self.conversation_id,
                user_content="Hello",
                assistant_content="Hi",
            )

        with self.assertRaises(
            ConversationCapacityError
        ):

            list(
                self.service.stream_chat(
                    self.conversation_id,
                    "Another message",
                )
            )

        self.provider.stream_chat.assert_not_called()

    def test_cancellation_releases_resources(self):

        closed = []

        def generate():

            try:

                yield StreamDelta(
                    content="Hello"
                )

            finally:

                closed.append(True)

        self.provider.stream_chat.side_effect = (
            lambda messages: generate()
        )

        stream = self.service.stream_chat(
            self.conversation_id,
            "Hello",
        )

        try:

            next(stream)

        finally:

            stream.close()

        self.assertTrue(closed)

        self.assertTrue(
            self.service._lock.acquire(
                blocking=False
            )
        )

        self.service._lock.release()


if __name__ == "__main__":
    unittest.main()