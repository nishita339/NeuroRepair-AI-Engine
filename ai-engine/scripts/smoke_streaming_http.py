import os
import sys
import json
import time
import socket
import secrets
import subprocess

import httpx


HOST = "127.0.0.1"
PORT = 8003
BASE_URL = f"http://{HOST}:{PORT}"


def check_port():

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as sock:

        try:

            sock.bind((HOST, PORT))

        except OSError:

            raise RuntimeError(
                f"Port {PORT} is already in use."
            ) from None


def wait_for_server(server, client):

    deadline = time.monotonic() + 30

    while time.monotonic() < deadline:

        if server.poll() is not None:

            raise RuntimeError(
                "Uvicorn stopped unexpectedly."
            )

        try:

            response = client.get(
                f"{BASE_URL}/health",
                timeout=1,
            )

            if response.status_code == 200:

                print(
                    "Uvicorn server ready.",
                    flush=True,
                )

                return

        except httpx.RequestError:

            pass

        time.sleep(0.5)

    raise RuntimeError(
        "Uvicorn startup timed out."
    )


def read_sse(response):

    event_type = None
    data_lines = []

    for line in response.iter_lines():

        if line == "":

            if data_lines:

                yield (
                    event_type,
                    json.loads(
                        "\n".join(data_lines)
                    ),
                )

            event_type = None
            data_lines = []

        elif line.startswith("event:"):

            event_type = line[6:].strip()

        elif line.startswith("data:"):

            data_lines.append(
                line[5:].lstrip(" ")
            )


def stream_question(
    client,
    headers,
    conversation_id,
    question,
):

    url = (
        f"{BASE_URL}/api/conversations/"
        f"{conversation_id}/chat/stream"
    )

    chunks = []
    completed = None
    first_chunk_time = None

    start_time = time.perf_counter()

    print("\nYou:", question)
    print("NeuroRepair: ", end="", flush=True)

    with client.stream(
        "POST",
        url,
        headers=headers,
        json={"message": question},
    ) as response:

        response.raise_for_status()

        assert "text/event-stream" in (
            response.headers["content-type"]
        )

        assert response.headers.get(
            "cache-control"
        ) == "no-store"

        for event_type, data in read_sse(response):

            if completed is not None:

                raise RuntimeError(
                    "Unexpected event after completion."
                )

            if event_type == "delta":

                assert data["type"] == "delta"

                if first_chunk_time is None:

                    first_chunk_time = (
                        time.perf_counter() - start_time
                    )

                content = data["content"]

                chunks.append(content)

                print(
                    content,
                    end="",
                    flush=True,
                )

            elif event_type == "completed":

                assert data["type"] == "completed"

                completed = data

            elif event_type == "error":

                raise RuntimeError(
                    f"Streaming failed: {data['code']}"
                )

            else:

                raise RuntimeError(
                    "Unexpected SSE event."
                )

    assert completed is not None
    assert first_chunk_time is not None
    assert chunks

    result = completed["result"]

    assert "".join(chunks) == result["answer"]
    assert completed["chunk_count"] == len(chunks)
    assert result["done"] is True
    assert result["done_reason"] == "stop"

    elapsed = time.perf_counter() - start_time

    print("\n\n--- Streaming Metrics ---")
    print("Received chunks:", len(chunks))
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("HTTP first chunk:", round(first_chunk_time, 3))
    print("HTTP total time:", round(elapsed, 3))
    print("Finish reason:", result["done_reason"])

    return result["answer"]


def main():

    check_port()

    token = secrets.token_urlsafe(32)

    env = os.environ.copy()

    env["NEUROREPAIR_LAB_TOKEN"] = token

    headers = {
        "X-NeuroRepair-Lab-Token": token
    }

    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api_server:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--workers",
            "1",
        ],
        env=env,
    )

    try:

        with httpx.Client(
            timeout=httpx.Timeout(
                150.0,
                connect=5.0,
            ),
            trust_env=False,
        ) as client:

            wait_for_server(server, client)

            print("\n--- Test 1: Health ---")

            response = client.get(
                f"{BASE_URL}/health"
            )

            assert response.status_code == 200

            print("Health: PASSED")

            print("\n--- Test 2: Authentication ---")

            response = client.post(
                f"{BASE_URL}/api/conversations",
                json={"temporary": True},
            )

            assert response.status_code == 401

            print("Unauthorized access blocked.")

            print("\n--- Test 3: Create Conversation ---")

            response = client.post(
                f"{BASE_URL}/api/conversations",
                headers=headers,
                json={"temporary": True},
            )

            assert response.status_code == 201

            conversation_id = (
                response.json()["conversation_id"]
            )

            print("Conversation ID:", conversation_id)

            print("\n--- Test 4: Streaming Authentication ---")

            response = client.post(
                f"{BASE_URL}/api/conversations/"
                f"{conversation_id}/chat/stream",
                json={"message": "Hello"},
            )

            assert response.status_code == 401

            print("Streaming access protected.")

            print("\n--- Test 5: Real AI Streaming ---")

            first_answer = stream_question(
                client,
                headers,
                conversation_id,
                "Remember that my demo project is called Crimson Phoenix. Reply briefly.",
            )

            second_answer = stream_question(
                client,
                headers,
                conversation_id,
                "What is my demo project called? Answer only with its name.",
            )

            assert "crimson phoenix" in (
                second_answer.lower()
            )

            print("\nContext recall: PASSED")

            print("\n--- Test 6: Verify History ---")

            response = client.get(
                f"{BASE_URL}/api/conversations/"
                f"{conversation_id}",
                headers=headers,
            )

            assert response.status_code == 200

            history = response.json()["messages"]

            assert len(history) == 4

            assert [
                message["role"]
                for message in history
            ] == [
                "user",
                "assistant",
                "user",
                "assistant",
            ]

            assert history[1]["content"] == first_answer

            assert history[3]["content"] == second_answer

            print("Saved messages:", len(history))
            print("Conversation history: PASSED")

            print("\n--- Test 7: Delete Conversation ---")

            response = client.delete(
                f"{BASE_URL}/api/conversations/"
                f"{conversation_id}",
                headers=headers,
            )

            assert response.status_code == 204

            print("Deletion: PASSED")

            print("\n--- Test 8: Verify Deletion ---")

            response = client.get(
                f"{BASE_URL}/api/conversations/"
                f"{conversation_id}",
                headers=headers,
            )

            assert response.status_code == 404

            print("Deleted conversation unavailable.")

            print(
                "\nREAL HTTP STREAMING SMOKE TEST: PASSED"
            )

    finally:

        if server.poll() is None:

            server.terminate()

            try:

                server.wait(timeout=15)

            except subprocess.TimeoutExpired:

                server.kill()
                server.wait()

        print("\nSmoke-test server stopped.")


if __name__ == "__main__":
    main()
