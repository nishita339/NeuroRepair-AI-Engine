import json

import anyio

from fastapi.responses import StreamingResponse

from ai_engine.exceptions import ProviderError

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
    ContextBudgetError,
)

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
)


def encode_sse(
    event_type: str,
    payload: dict,
) -> str:
    """Encode a structured Server-Sent Event."""

    data = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return (
        f"event: {event_type}\n"
        f"data: {data}\n\n"
    )


def encode_error(
    code: str,
    message: str,
) -> str:

    return encode_sse(
        "error",
        {
            "type": "error",
            "code": code,
            "message": message,
        },
    )


def next_event(stream):

    return next(stream, None)


async def stream_sse(stream):
    """Convert synchronous AI events into asynchronous SSE."""

    try:

        while True:

            event = await anyio.to_thread.run_sync(
                next_event,
                stream,
            )

            if event is None:

                yield encode_error(
                    "INCOMPLETE_RESPONSE",
                    "The AI stream ended unexpectedly.",
                )

                return

            if isinstance(event, StreamDelta):

                yield encode_sse(
                    "delta",
                    event.model_dump(mode="json"),
                )

            elif isinstance(event, StreamCompleted):

                yield encode_sse(
                    "completed",
                    event.model_dump(mode="json"),
                )

                return

            else:

                yield encode_error(
                    "INVALID_RESPONSE",
                    "Unknown streaming event.",
                )

                return

    except ConversationNotFoundError:

        yield encode_error(
            "CONVERSATION_NOT_FOUND",
            "Conversation not found.",
        )

    except ConversationCapacityError:

        yield encode_error(
            "CONVERSATION_LIMIT",
            "Conversation capacity reached.",
        )

    except ContextBudgetError:

        yield encode_error(
            "CONTEXT_BUDGET_EXCEEDED",
            "The request exceeds the context budget.",
        )

    except ProviderError as error:

        safe_messages = {
            "CONVERSATION_BUSY":
                "Another AI conversation is being processed.",
            "REQUEST_TIMEOUT":
                "AI generation timed out.",
            "SERVER_UNAVAILABLE":
                "The AI server is unavailable.",
            "MODEL_OR_ENDPOINT_NOT_FOUND":
                "The configured AI model is unavailable.",
            "OUTPUT_LIMIT_REACHED":
                "The AI response reached its output limit.",
            "INCOMPLETE_RESPONSE":
                "The AI response was incomplete.",
            "EMPTY_RESPONSE":
                "The AI returned an empty response.",
            "INVALID_RESPONSE":
                "The AI returned an invalid response.",
            "API_ERROR":
                "The AI server returned an unsuccessful response.",
        }

        code = (
            error.code
            if error.code in safe_messages
            else "API_ERROR"
        )

        yield encode_error(
            code,
            safe_messages[code],
        )

    except Exception:

        yield encode_error(
            "INTERNAL_ERROR",
            "Unable to complete the AI response.",
        )

    finally:

        with anyio.CancelScope(shield=True):

            await anyio.to_thread.run_sync(
                stream.close
            )


class ClosingStreamingResponse(StreamingResponse):
    """Explicitly close the async iterator when streaming ends."""

    media_type = "text/event-stream"

    async def stream_response(self, send):

        try:

            await super().stream_response(send)

        finally:

            with anyio.CancelScope(shield=True):

                await self.body_iterator.aclose()