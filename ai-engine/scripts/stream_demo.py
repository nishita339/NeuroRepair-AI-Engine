
import json
import time

import httpx

from ai_engine.config import (
    OLLAMA_BASE_URL,
    MODEL_NAME,
    CONTEXT_LENGTH,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    REQUEST_TIMEOUT,
)


def main():

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain artificial intelligence "
                    "in three simple sentences."
                )
            }
        ],
        "stream": True,
        "options": {
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": MAX_OUTPUT_TOKENS,
            "temperature": TEMPERATURE,
        }
    }

    start_time = time.perf_counter()

    first_chunk_time = None

    chunks = []

    final_event = None

    print("\nNeuroRepair:\n", flush=True)

    with httpx.Client(
        timeout=httpx.Timeout(
            REQUEST_TIMEOUT,
            connect=5.0
        ),
        trust_env=False
    ) as client:

        with client.stream(
            "POST",
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines():

                if not line.strip():
                    continue

                data = json.loads(line)

                if "error" in data:
                    raise RuntimeError(
                        "Ollama streaming failed."
                    )

                content = data.get(
                    "message", {}
                ).get("content", "")

                if content:

                    if first_chunk_time is None:

                        first_chunk_time = (
                            time.perf_counter()
                            - start_time
                        )

                    chunks.append(content)

                    print(
                        content,
                        end="",
                        flush=True
                    )

                if data.get("done") is True:

                    final_event = data

                    break

    total_time = time.perf_counter() - start_time

    if final_event is None:
        raise RuntimeError(
            "Stream ended before completion."
        )

    complete_answer = "".join(chunks)

    if not complete_answer.strip():
        raise RuntimeError(
            "Model returned empty content."
        )

    output_tokens = final_event.get("eval_count")
    finish_reason = final_event.get("done_reason")

    print("\n\n--- Streaming Metrics ---")

    print("Received text chunks:", len(chunks))

    print(
        "Time to first text chunk:",
        round(first_chunk_time, 3),
        "seconds"
    )

    print(
        "Total response time:",
        round(total_time, 3),
        "seconds"
    )

    print("Input tokens:", final_event.get("prompt_eval_count"))

    print("Output tokens:", output_tokens)

    print("Finish reason:", finish_reason)

    if (
        finish_reason == "stop"
        and isinstance(output_tokens, int)
        and output_tokens <= MAX_OUTPUT_TOKENS
    ):
        print("\nSTREAMING EXPERIMENT: PASSED")

    else:
        raise RuntimeError(
            "Stream did not complete normally."
        )


if __name__ == "__main__":
    main()
