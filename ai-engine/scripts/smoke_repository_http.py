import os
import sys
import time
import socket
import secrets
import hashlib
import tempfile
import subprocess

from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HOST = "127.0.0.1"
PORT = 8005

BASE_URL = f"http://{HOST}:{PORT}"

API_URL = f"{BASE_URL}/api/repository/analyze"

STARTUP_TIMEOUT = 30.0

REQUEST_TIMEOUT = 180.0


def file_hash(path: Path) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def check_port():

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as sock:

        try:

            sock.bind((HOST, PORT))

        except OSError:

            raise RuntimeError(
                f"Port {PORT} is already in use."
            ) from None


def wait_for_server(process, client):

    deadline = time.monotonic() + STARTUP_TIMEOUT

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(
                "Uvicorn stopped during startup."
            )

        try:

            response = client.get(
                f"{BASE_URL}/health",
                timeout=1.0
            )

            if response.status_code == 200:

                if response.json().get("status") == "ok":

                    print(
                        "\nUvicorn is ready.",
                        flush=True
                    )

                    return

        except httpx.RequestError:

            pass

        time.sleep(0.25)

    raise TimeoutError(
        "Uvicorn startup timed out."
    )


def run_tests(client, headers, source_file):

    original_hash = file_hash(source_file)

    print("\n--- Test 1: Health Check ---")

    response = client.get(
        f"{BASE_URL}/health"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    print("Health check: PASSED")

    print("\n--- Test 2: Missing Access Token ---")

    response = client.post(
        API_URL,
        json={"question": "Explain health"}
    )

    assert response.status_code == 401

    print("Unauthorized access rejected:", 401)

    print("\n--- Test 3: Invalid Access Token ---")

    response = client.post(
        API_URL,
        headers={
            "X-NeuroRepair-Lab-Token": "invalid-token"
        },
        json={"question": "Explain health"}
    )

    assert response.status_code == 401

    print("Invalid token rejected:", 401)

    print("\n--- Test 4: Arbitrary Path Rejection ---")

    response = client.post(
        API_URL,
        headers=headers,
        json={
            "question": "Explain repository",
            "repository_path": "/etc"
        }
    )

    assert response.status_code == 422

    print("User-supplied path rejected:", 422)

    print("\n--- Test 5: Real Repository AI Analysis ---")

    question = (
        "What dictionary key and value does "
        "the health function in health.py return? "
        "Cite the evidence."
    )

    print("You:", question, flush=True)

    response = client.post(
        API_URL,
        headers=headers,
        json={"question": question}
    )

    response.raise_for_status()

    assert response.status_code == 200

    data = response.json()

    print("\nNeuroRepair:")
    print(data["answer"])

    answer = data["answer"].lower()

    assert "status" in answer
    assert "ready" in answer

    assert data["cited_evidence_ids"]
    assert data["context_bytes"] > 0

    assert (
        data["context_bytes"]
        <= data["selected_context_budget"]
    )

    evidence_ids = {
        item["evidence_id"]
        for item in data["evidence"]
    }

    assert set(
        data["cited_evidence_ids"]
    ).issubset(evidence_ids)

    assert any(
        item["relative_path"] == "health.py"
        and item["evidence_id"]
        in data["cited_evidence_ids"]
        for item in data["evidence"]
    )

    print("\nRetrieved Evidence:")

    for item in data["evidence"]:

        print(
            item["evidence_id"],
            item["relative_path"],
            f'lines {item["start_line"]}-{item["end_line"]}'
        )

        assert "content" not in item

    assert str(source_file.parent) not in response.text

    assert response.headers.get(
        "cache-control"
    ) == "no-store"

    metrics = data["metrics"]

    assert metrics is not None
    assert metrics["input_tokens"] > 0
    assert metrics["output_tokens"] > 0

    print("\n--- Metrics ---")

    print("Model:", metrics["model"])
    print("Context bytes:", data["context_bytes"])
    print("Input tokens:", metrics["input_tokens"])
    print("Output tokens:", metrics["output_tokens"])
    print("Total model time:", metrics["total_time"])

    print("\n--- Test 6: Insufficient Evidence ---")

    response = client.post(
        API_URL,
        headers=headers,
        json={
            "question": "zzzxqvunknownsymbol999"
        }
    )

    response.raise_for_status()

    data = response.json()

    assert data["answer"] == (
        "Insufficient evidence in retrieved context."
    )

    assert data["metrics"] is None
    assert data["cited_evidence_ids"] == []

    print("Insufficient evidence handling: PASSED")

    print("\n--- Test 7: Validation Privacy ---")

    response = client.post(
        API_URL,
        headers=headers,
        json={
            "question": {
                "private": "DEMO_PRIVATE_DATA"
            }
        }
    )

    assert response.status_code == 422

    assert "DEMO_PRIVATE_DATA" not in response.text

    print("Private validation input protected.")

    print("\n--- Test 8: Read-Only Integrity ---")

    assert file_hash(source_file) == original_hash

    print("Source file remains unchanged.")

    print("\nREAL REPOSITORY HTTP SMOKE TEST: PASSED")


def main():

    check_port()

    token = secrets.token_urlsafe(32)

    headers = {
        "X-NeuroRepair-Lab-Token": token
    }

    with tempfile.TemporaryDirectory(
        prefix="neurorepair_repo_smoke_"
    ) as directory:

        repository_root = Path(directory)

        source_file = repository_root / "health.py"

        source_file.write_text(
            'def health():\n'
            '    return {"status": "ready"}\n',
            encoding="utf-8"
        )

        environment = os.environ.copy()

        environment["NEUROREPAIR_LAB_TOKEN"] = token

        environment["NEUROREPAIR_REPOSITORY_ROOT"] = (
            str(repository_root)
        )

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
            ],
            cwd=PROJECT_ROOT,
            env=environment
        )

        try:

            with httpx.Client(
                timeout=httpx.Timeout(
                    REQUEST_TIMEOUT,
                    connect=5.0
                ),
                trust_env=False
            ) as client:

                wait_for_server(process, client)

                run_tests(
                    client,
                    headers,
                    source_file
                )

        finally:

            if process.poll() is None:

                process.terminate()

                try:

                    process.wait(timeout=10)

                except subprocess.TimeoutExpired:

                    process.kill()
                    process.wait()

            print("\nSmoke-test server stopped.")

    print("Temporary repository removed.")


if __name__ == "__main__":

    main()