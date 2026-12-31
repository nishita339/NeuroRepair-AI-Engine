import os
import sys
import json
import time
import socket
import secrets
import tempfile
import subprocess

from pathlib import Path
from unittest.mock import patch

import httpx


HOST = "127.0.0.1"
PORT = 8004
BASE_URL = f"http://{HOST}:{PORT}"


def serve(marker_path):

    import uvicorn

    from api_server import app

    from ai_engine.schemas import ChatResult

    from ai_engine.streaming.provider import (
        OllamaStreamingProvider,
    )

    from ai_engine.streaming.schemas import (
        StreamDelta,
        StreamCompleted,
    )

    marker = Path(marker_path)

    def fake_stream(self, messages):

        user_message = messages[-1].content

        if user_message == "Recovery test":

            answer = "Recovery successful."

            yield StreamDelta(
                content=answer
            )

            yield StreamCompleted(
                result=ChatResult(
                    answer=answer,
                    model="simulated-test-model",
                    input_tokens=10,
                    output_tokens=3,
                    total_time=0.1,
                    load_time=0.0,
                    generation_time=0.1,
                    done=True,
                    done_reason="stop",
                ),
                time_to_first_chunk=0.05,
                chunk_count=1,
            )

            return

        naturally_completed = False

        chunks = ["Beginning answer"]

        try:

            yield StreamDelta(
                content=chunks[0]
            )

            for _ in range(100):

                time.sleep(0.2)

                chunks.append(" more")

                yield StreamDelta(
                    content=" more"
                )

            naturally_completed = True

            yield StreamCompleted(
                result=ChatResult(
                    answer="".join(chunks),
                    model="simulated-test-model",
                    input_tokens=10,
                    output_tokens=101,
                    total_time=20.0,
                    load_time=0.0,
                    generation_time=20.0,
                    done=True,
                    done_reason="stop",
                ),
                time_to_first_chunk=0.05,
                chunk_count=len(chunks),
            )

        finally:

            marker.write_text(
                "completed"
                if naturally_completed
                else "cancelled"
            )

    with patch.object(
        OllamaStreamingProvider,
        "stream_chat",
        fake_stream,
    ):

        uvicorn.run(
            app,
            host=HOST,
            port=PORT,
            workers=1,
            access_log=False,
        )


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

                return

        except httpx.RequestError:

            pass

        time.sleep(0.2)

    raise RuntimeError(
        "Server startup timed out."
    )


def main():

    with socket.socket() as sock:

        try:

            sock.bind((HOST, PORT))

        except OSError:

            raise RuntimeError(
                f"Port {PORT} is already in use."
            ) from None

    token = secrets.token_urlsafe(32)

    env = os.environ.copy()

    env["NEUROREPAIR_LAB_TOKEN"] = token

    headers = {
        "X-NeuroRepair-Lab-Token": token
    }

    with tempfile.TemporaryDirectory() as directory:

        marker = (
            Path(directory) / "stream_state.txt"
        )

        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.smoke_streaming_disconnect",
                "--serve",
                str(marker),
            ],
            env=env,
        )

        try:

            with httpx.Client(
                timeout=30,
                trust_env=False,
            ) as client:

                wait_for_server(
                    server,
                    client,
                )

                print(
                    "Uvicorn test server ready."
                )

                print(
                    "\n--- Test 1: Create Conversation ---"
                )

                response = client.post(
                    f"{BASE_URL}/api/conversations",
                    headers=headers,
                    json={"temporary": True},
                )

                assert response.status_code == 201

                conversation_id = (
                    response.json()["conversation_id"]
                )

                conversation_url = (
                    f"{BASE_URL}/api/conversations/"
                    f"{conversation_id}"
                )

                stream_url = (
                    f"{conversation_url}/chat/stream"
                )

                print(
                    "\n--- Test 2: Disconnect During Stream ---"
                )

                received_delta = False

                with client.stream(
                    "POST",
                    stream_url,
                    headers=headers,
                    json={
                        "message":
                            "Simulate a long response."
                    },
                ) as response:

                    assert response.status_code == 200

                    for line in response.iter_lines():

                        if line.startswith("data:"):

                            event = json.loads(
                                line[5:].strip()
                            )

                            if event["type"] == "delta":

                                print(
                                    "First chunk:",
                                    event["content"],
                                )

                                received_delta = True

                                print(
                                    "Disconnecting HTTP client..."
                                )

                                break

                assert received_delta

                print(
                    "\n--- Test 3: Verify Generator Cleanup ---"
                )

                deadline = time.monotonic() + 10

                while (
                    not marker.exists()
                    and time.monotonic() < deadline
                ):

                    time.sleep(0.1)

                assert marker.exists(), (
                    "Streaming generator was not closed."
                )

                stream_state = marker.read_text()

                assert stream_state == "cancelled", (
                    "Stream completed instead of cancelling."
                )

                print(
                    "Generator cleanup: PASSED"
                )

                print(
                    "\n--- Test 4: Verify No Partial History ---"
                )

                response = client.get(
                    conversation_url,
                    headers=headers,
                )

                assert response.status_code == 200

                history = response.json()["messages"]

                assert history == []

                print(
                    "Saved messages after cancellation:",
                    len(history),
                )

                print(
                    "Partial history protection: PASSED"
                )

                print(
                    "\n--- Test 5: Verify Recovery ---"
                )

                response = client.post(
                    stream_url,
                    headers=headers,
                    json={
                        "message": "Recovery test"
                    },
                )

                assert response.status_code == 200

                completed = None

                for line in response.text.splitlines():

                    if line.startswith("data:"):

                        event = json.loads(
                            line[5:].strip()
                        )

                        assert event["type"] != "error"

                        if event["type"] == "completed":

                            completed = event

                assert completed is not None

                assert completed["result"]["answer"] == (
                    "Recovery successful."
                )

                print(
                    "Shared lock released: PASSED"
                )

                response = client.get(
                    conversation_url,
                    headers=headers,
                )

                assert response.status_code == 200

                history = response.json()["messages"]

                assert len(history) == 2

                assert history[-1]["content"] == (
                    "Recovery successful."
                )

                print(
                    "Recovery history: PASSED"
                )

                response = client.delete(
                    conversation_url,
                    headers=headers,
                )

                assert response.status_code == 204

                print(
                    "\nHTTP DISCONNECT SMOKE TEST: PASSED"
                )

        finally:

            if server.poll() is None:

                server.terminate()

                try:

                    server.wait(timeout=15)

                except subprocess.TimeoutExpired:

                    server.kill()
                    server.wait()

            print(
                "\nDisconnect-test server stopped."
            )


if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "--serve":

        serve(sys.argv[2])

    else:

        main()
