
import httpx

from ai_engine.config import (
    OLLAMA_BASE_URL,
    MODEL_NAME,
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    REQUEST_TIMEOUT,
    TEMPERATURE,
)

from ai_engine.schemas import ChatMessage, ChatResult
from ai_engine.providers.base import BaseModelProvider
from ai_engine.exceptions import ProviderError


class OllamaProvider(BaseModelProvider):

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        response_schema: dict | None = None,
    ) -> ChatResult:

        url = f"{OLLAMA_BASE_URL}/api/chat"

        payload = {
            "model": MODEL_NAME,
            "messages": [
                message.model_dump()
                for message in messages
            ],
            "stream": False,
            "options": {
                "num_ctx": CONTEXT_LENGTH,
                "num_predict": MAX_OUTPUT_TOKENS,
                "temperature": TEMPERATURE,
            }
        }

        if response_schema is not None:
            payload["format"] = response_schema
            payload["options"]["temperature"] = 0

        try:

            response = httpx.post(
                url,
                json=payload,
                timeout=httpx.Timeout(
                    REQUEST_TIMEOUT,
                    connect=5.0
                ),
                trust_env=False
            )

            response.raise_for_status()

        except httpx.TimeoutException:

            raise ProviderError(
                "REQUEST_TIMEOUT",
                "AI model took too long to respond."
            )

        except httpx.HTTPStatusError as exc:

            if exc.response.status_code == 404:

                raise ProviderError(
                    "MODEL_OR_ENDPOINT_NOT_FOUND",
                    "The configured model or API endpoint is unavailable."
                )

            raise ProviderError(
                "API_ERROR",
                "Ollama returned an unsuccessful response."
            )

        except httpx.RequestError:

            raise ProviderError(
                "SERVER_UNAVAILABLE",
                "Unable to communicate with the Ollama server."
            )

        try:

            data = response.json()

            result = ChatResult(
                answer=data["message"]["content"],
                model=data["model"],
                input_tokens=data["prompt_eval_count"],
                output_tokens=data["eval_count"],
                total_time=data["total_duration"] / 1e9,
                load_time=data["load_duration"] / 1e9,
                generation_time=data["eval_duration"] / 1e9,
                done=data["done"],
                done_reason=data.get("done_reason")
            )

        except (ValueError, KeyError, TypeError):

            raise ProviderError(
                "INVALID_RESPONSE",
                "Ollama returned an invalid response."
            )

        if not result.answer.strip():

            raise ProviderError(
                "EMPTY_RESPONSE",
                "The AI model returned an empty answer."
            )

        if not result.done:

            raise ProviderError(
                "INCOMPLETE_RESPONSE",
                "The AI response was not completed."
            )

        if result.output_tokens > MAX_OUTPUT_TOKENS:

            raise ProviderError(
                "INVALID_RESPONSE",
                "The reported output exceeds the configured token limit."
            )

        if result.done_reason == "length":

            raise ProviderError(
                "OUTPUT_LIMIT_REACHED",
                "AI reached the output token limit. "
                "Please request a shorter answer."
            )

        return result
