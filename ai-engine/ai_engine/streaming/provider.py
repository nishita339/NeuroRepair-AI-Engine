import json
import time

from collections.abc import Generator

import httpx

from ai_engine.config import (
    OLLAMA_BASE_URL,
    MODEL_NAME,
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    REQUEST_TIMEOUT,
    TEMPERATURE,
)

from ai_engine.schemas import (
    ChatMessage,
    ChatResult,
)

from ai_engine.exceptions import ProviderError

from ai_engine.streaming.schemas import (
    StreamDelta,
    StreamCompleted,
    StreamEvent,
)


class OllamaStreamingProvider:
    """Generates real-time AI streaming responses."""

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
    ):
        self._transport = transport

    @staticmethod
    def _read_nonnegative_int(
        data: dict,
        field: str,
    ) -> int:

        value = data[field]

        if type(value) is not int or value < 0:
            raise ValueError(
                "Invalid streaming response metadata."
            )

        return value

    def stream_chat(
        self,
        messages: list[ChatMessage],
    ) -> Generator[StreamEvent, None, None]:

        url = f"{OLLAMA_BASE_URL}/api/chat"

        payload = {
            "model": MODEL_NAME,
            "messages": [
                message.model_dump()
                for message in messages
            ],
            "stream": True,
            "options": {
                "num_ctx": CONTEXT_LENGTH,
                "num_predict": MAX_OUTPUT_TOKENS,
                "temperature": TEMPERATURE,
            },
        }

        chunks: list[str] = []

        start_time = time.perf_counter()
        first_chunk_time: float | None = None

        final_data: dict | None = None

        try:

            with httpx.Client(
                timeout=httpx.Timeout(
                    REQUEST_TIMEOUT,
                    connect=5.0,
                ),
                trust_env=False,
                transport=self._transport,
            ) as client:

                with client.stream(
                    "POST",
                    url,
                    json=payload,
                ) as response:

                    response.raise_for_status()

                    for line in response.iter_lines():

                        if not line.strip():
                            continue

                        data = json.loads(line)

                        if not isinstance(data, dict):
                            raise ValueError(
                                "Invalid streaming event."
                            )

                        if "error" in data:
                            raise ProviderError(
                                "API_ERROR",
                                "Ollama streaming failed.",
                            )

                        done = data.get("done")

                        if type(done) is not bool:
                            raise ValueError(
                                "Invalid completion flag."
                            )

                        message = data.get("message")

                        if not isinstance(message, dict):
                            raise ValueError(
                                "Invalid streaming message."
                            )

                        if message.get("role") != "assistant":
                            raise ValueError(
                                "Invalid streaming message role."
                            )

                        content = message.get("content")

                        if not isinstance(content, str):
                            raise ValueError(
                                "Invalid streaming content."
                            )

                        if content:

                            if first_chunk_time is None:

                                first_chunk_time = (
                                    time.perf_counter()
                                    - start_time
                                )

                            chunks.append(content)

                            yield StreamDelta(
                                content=content
                            )

                        if done:

                            final_data = data
                            break

            if final_data is None:

                raise ProviderError(
                    "INCOMPLETE_RESPONSE",
                    "The AI stream ended before completion.",
                )

            output_tokens = self._read_nonnegative_int(
                final_data,
                "eval_count",
            )

            if output_tokens > MAX_OUTPUT_TOKENS:

                raise ProviderError(
                    "INVALID_RESPONSE",
                    "The AI response exceeded its token limit.",
                )

            done_reason = final_data.get(
                "done_reason"
            )

            if done_reason == "length":

                raise ProviderError(
                    "OUTPUT_LIMIT_REACHED",
                    "The AI response reached its output limit.",
                )

            if done_reason != "stop":

                raise ProviderError(
                    "INCOMPLETE_RESPONSE",
                    "The AI stream did not finish normally.",
                )

            complete_answer = "".join(chunks)

            if (
                not complete_answer.strip()
                or first_chunk_time is None
            ):

                raise ProviderError(
                    "EMPTY_RESPONSE",
                    "The AI model returned an empty answer.",
                )

            model = final_data["model"]

            if not isinstance(model, str) or not model.strip():

                raise ValueError(
                    "Invalid model metadata."
                )

            result = ChatResult(
                answer=complete_answer,
                model=model,
                input_tokens=self._read_nonnegative_int(
                    final_data,
                    "prompt_eval_count",
                ),
                output_tokens=output_tokens,
                total_time=(
                    self._read_nonnegative_int(
                        final_data,
                        "total_duration",
                    ) / 1e9
                ),
                load_time=(
                    self._read_nonnegative_int(
                        final_data,
                        "load_duration",
                    ) / 1e9
                ),
                generation_time=(
                    self._read_nonnegative_int(
                        final_data,
                        "eval_duration",
                    ) / 1e9
                ),
                done=True,
                done_reason=done_reason,
            )

            yield StreamCompleted(
                result=result,
                time_to_first_chunk=first_chunk_time,
                chunk_count=len(chunks),
            )

        except httpx.TimeoutException:

            raise ProviderError(
                "REQUEST_TIMEOUT",
                "AI streaming took too long to respond.",
            ) from None

        except httpx.HTTPStatusError as error:

            if error.response.status_code == 404:

                raise ProviderError(
                    "MODEL_OR_ENDPOINT_NOT_FOUND",
                    "The configured model or API endpoint is unavailable.",
                ) from None

            raise ProviderError(
                "API_ERROR",
                "Ollama returned an unsuccessful response.",
            ) from None

        except httpx.RequestError:

            raise ProviderError(
                "SERVER_UNAVAILABLE",
                "Unable to communicate with the Ollama server.",
            ) from None

        except (
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
        ):

            raise ProviderError(
                "INVALID_RESPONSE",
                "Ollama returned an invalid streaming response.",
            ) from None