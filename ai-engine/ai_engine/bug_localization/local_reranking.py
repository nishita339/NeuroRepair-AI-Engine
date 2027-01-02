"""Local structured Ollama adapter for constrained reranking."""

import json
import time

from urllib.parse import urlparse

from ai_engine.config import (
    OLLAMA_BASE_URL,
    MODEL_NAME,
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
)

from ai_engine.schemas import ChatMessage
from ai_engine.providers.ollama import OllamaProvider


MAX_INPUT_BYTES = 2800


class LocalRerankingProvider:

    def __init__(self, provider=None):

        endpoint = urlparse(OLLAMA_BASE_URL)

        if endpoint.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:

            raise ValueError(
                "Local Ollama endpoint required."
            )

        if (
            endpoint.scheme != "http"
            or endpoint.username
            or endpoint.password
        ):

            raise ValueError(
                "Invalid local endpoint."
            )

        self.provider = (
            provider
            if provider is not None
            else OllamaProvider()
        )

        self.actual_model_calls = 0

        self.metrics = {}


    def __call__(self, system, payload):

        if self.actual_model_calls:

            raise RuntimeError(
                "Model request budget exhausted."
            )

        input_bytes = len(
            (system + payload).encode("utf-8")
        )

        if input_bytes > MAX_INPUT_BYTES:

            raise ValueError(
                "Input byte budget exceeded."
            )

        data = json.loads(payload)

        ids = [
            item["id"]
            for item in data["candidates"]
        ]

        expected = [
            f"C{i}"
            for i in range(1, len(ids) + 1)
        ]

        if not 2 <= len(ids) <= 5:

            raise ValueError(
                "Invalid candidate count."
            )

        if ids != expected:

            raise ValueError(
                "Invalid candidate identities."
            )

        response_schema = {
            "type": "object",
            "properties": {
                "ranking": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ids,
                    },
                    "minItems": len(ids),
                    "maxItems": len(ids),
                },
            },
            "required": ["ranking"],
            "additionalProperties": False,
        }

        messages = [
            ChatMessage(
                role="system",
                content=system,
            ),
            ChatMessage(
                role="user",
                content=payload,
            ),
        ]

        self.actual_model_calls += 1

        started = time.perf_counter()

        response = self.provider.chat(
            messages,
            response_schema=response_schema,
        )

        self.metrics = {
            "model": response.model,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "input_bytes": input_bytes,
            "wall_seconds": (
                time.perf_counter() - started
            ),
            "done_reason": response.done_reason,
        }

        if response.model != MODEL_NAME:

            raise ValueError(
                "Unexpected model identity."
            )

        if (
            not response.done
            or response.done_reason == "length"
        ):

            raise ValueError(
                "Incomplete model response."
            )

        if response.input_tokens > (
            CONTEXT_LENGTH - MAX_OUTPUT_TOKENS
        ):

            raise ValueError(
                "Input token budget exceeded."
            )

        if response.output_tokens > MAX_OUTPUT_TOKENS:

            raise ValueError(
                "Output token budget exceeded."
            )

        return response.answer
