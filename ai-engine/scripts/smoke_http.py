
import os
import secrets
import socket
import subprocess
import sys
import time

from pathlib import Path

import httpx


HOST = "127.0.0.1"
PORT = 8002

BASE_URL = f"http://{HOST}:{PORT}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_port_available():

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as sock:

        try:
            sock.bind((HOST, PORT))

        except OSError as error:
            raise RuntimeError(
                f"Port {PORT} is already in use."
            ) from error


def wait_for_server(process, timeout=20):

    deadline = time.monotonic() + timeout

    with httpx.Client(
        timeout=1.0,
        trust_env=False
    ) as client:

        while time.monotonic() < deadline:

            if process.poll() is not None:
                raise RuntimeError(
                    "Uvicorn stopped during startup."
                )

            try:

                response = client.get(
                    f"{BASE_URL}/health"
                )

                if response.status_code == 200:
                    return

            except httpx.RequestError:
                pass

            time.sleep(0.25)

    raise RuntimeError(
        "Uvicorn did not become ready."
    )


def run_http_test(token):

    headers = {
        "X-NeuroRepair-Lab-Token": token
    }

    with httpx.Client(
        base_url=BASE_URL,
        timeout=150.0,
        trust_env=False
    ) as client:

        print("\n--- Test 1: Health Check ---")

        response = client.get("/health")

        assert response.status_code == 200

        print("Health:", response.json())

        print("\n--- Test 2: Unauthorized Access ---")

        response = client.post(
            "/api/conversations",
            json={}
        )

        assert response.status_code == 401

        print("Unauthorized status:", response.status_code)

        print("\n--- Test 3: Create Conversation ---")

        response = client.post(
            "/api/conversations",
            headers=headers,
            json={"temporary": True}
        )

        response.raise_for_status()

        assert response.status_code == 201

        conversation_id = response.json()[
            "conversation_id"
        ]

        print("Conversation ID:", conversation_id)

        questions = [
            "Remember that my demo project is called Silver Falcon. Reply briefly.",
            "What is my demo project called? Answer only with its name."
        ]

        print("\n--- Test 4: Real AI Conversation ---")

        answers = []

        for question in questions:

            print("\nYou:", question, flush=True)

            response = client.post(
                f"/api/conversations/{conversation_id}/chat",
                headers=headers,
                json={"message": question}
            )

            response.raise_for_status()

            result = response.json()

            answers.append(result["answer"])

            print("NeuroRepair:", result["answer"])
            print("Input tokens:", result["input_tokens"])
            print("Output tokens:", result["output_tokens"])
            print("Response time:", result["total_time"])

            assert result["output_tokens"] <= 1024

        assert "silver falcon" in answers[-1].lower()

        print("\n--- Test 5: Conversation History ---")

        response = client.get(
            f"/api/conversations/{conversation_id}",
            headers=headers
        )

        response.raise_for_status()

        history = response.json()["messages"]

        assert len(history) == 4

        print("Saved messages:", len(history))

        print("\n--- Test 6: Delete Conversation ---")

        response = client.delete(
            f"/api/conversations/{conversation_id}",
            headers=headers
        )

        assert response.status_code == 204

        print("Delete status:", response.status_code)

        print("\n--- Test 7: Verify Deletion ---")

        response = client.get(
            f"/api/conversations/{conversation_id}",
            headers=headers
        )

        assert response.status_code == 404

        print("After deletion:", response.status_code)

        print("\nREAL HTTP SMOKE TEST: PASSED")


def main():

    check_port_available()

    token = secrets.token_urlsafe(32)

    environment = os.environ.copy()

    environment["NEUROREPAIR_LAB_TOKEN"] = token

    process = subprocess.Popen(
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
        cwd=PROJECT_ROOT,
        env=environment,
    )

    try:

        wait_for_server(process)

        print("\nUvicorn is ready.")

        run_http_test(token)

    finally:

        if process.poll() is None:

            process.terminate()

            try:
                process.wait(timeout=10)

            except subprocess.TimeoutExpired:

                process.kill()
                process.wait()

        print("\nSmoke-test server stopped.")


if __name__ == "__main__":
    main()
