import os
import sys
import time
import socket
import secrets
import tempfile
import subprocess

from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PORT = 8006
BASE_URL = f"http://{HOST}:{PORT}"


def main():

    with socket.socket() as sock:
        sock.bind((HOST, PORT))

    with tempfile.TemporaryDirectory() as directory:

        root = Path(directory)

        source = (
            "def divide(a, b):\n"
            "    return a / b\n"
        )

        source_path = root / "calculator.py"

        source_path.write_text(
            source,
            encoding="utf-8"
        )

        token = secrets.token_urlsafe(32)

        env = os.environ.copy()

        env["NEUROREPAIR_LAB_TOKEN"] = token
        env["NEUROREPAIR_REPOSITORY_ROOT"] = directory

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api_server:app",
                "--host", HOST,
                "--port", str(PORT),
            ],
            cwd=ROOT,
            env=env
        )

        try:

            with httpx.Client(
                timeout=180,
                trust_env=False
            ) as client:

                deadline = time.monotonic() + 30

                ready = False

                while time.monotonic() < deadline:

                    if process.poll() is not None:
                        raise RuntimeError("Server stopped.")

                    try:

                        response = client.get(
                            f"{BASE_URL}/health",
                            timeout=1.0
                        )

                        if (
                            response.status_code == 200
                            and response.json().get("status") == "ok"
                        ):
                            ready = True
                            break

                    except httpx.RequestError:
                        pass

                    time.sleep(0.25)

                if not ready:
                    raise TimeoutError("Server startup timed out.")

                print("Uvicorn server ready.")

                headers = {
                    "X-NeuroRepair-Lab-Token": token
                }

                url = (
                    f"{BASE_URL}/api/repository/localize"
                )

                report = {
                    "title": "Division by zero",
                    "description": (
                        "The divide function crashes "
                        "when the denominator is zero."
                    ),
                    "traceback": (
                        'Traceback (most recent call last):\n'
                        '  File "calculator.py", line 2, in divide\n'
                        'ZeroDivisionError: division by zero\n'
                    ),
                    "use_history": False,
                    "explain": False,
                }

                print("\nTest 1: Missing token")

                response = client.post(url, json=report)

                assert response.status_code == 401

                print("PASSED")

                print("\nTest 2: Path injection rejection")

                response = client.post(
                    url,
                    headers=headers,
                    json={
                        **report,
                        "repository_path": "/etc"
                    }
                )

                assert response.status_code == 422

                print("PASSED")

                print("\nTest 3: Deterministic localization")

                response = client.post(
                    url,
                    headers=headers,
                    json=report
                )

                response.raise_for_status()

                data = response.json()

                assert (
                    data["files"][0]["relative_path"]
                    == "calculator.py"
                )

                assert (
                    data["functions"][0]["qualified_name"]
                    == "divide"
                )

                assert data["explanation"] is None
                assert data["diagnosis_verified"] is False

                print("Top file:", data["files"][0])
                print("Top function:", data["functions"][0])

                print("PASSED")

                print("\nTest 4: AI explanation")

                response = client.post(
                    url,
                    headers=headers,
                    json={
                        **report,
                        "explain": True
                    }
                )

                response.raise_for_status()

                data = response.json()

                explanation = data["explanation"]

                assert explanation is not None

                print("Answer:", explanation["answer"])
                print("Evidence:", explanation["evidence"])
                print("Metrics:", explanation.get("metrics"))

                citations = explanation["cited_evidence_ids"]

                if citations:

                    valid_ids = {
                        item["evidence_id"]
                        for item in explanation["evidence"]
                    }

                    assert set(citations).issubset(valid_ids)

                    print("Cited explanation returned.")

                else:

                    assert explanation["answer"] == (
                        "Insufficient evidence in retrieved context."
                    )

                    print("Explanation system abstained.")

                assert data["diagnosis_verified"] is False

                print("\nTest 5: Source integrity")

                assert source_path.read_text(
                    encoding="utf-8"
                ) == source

                print("PASSED")

                print(
                    "\nREAL BUG LOCALIZATION HTTP TEST: PASSED"
                )

        finally:

            if process.poll() is None:

                process.terminate()

                try:
                    process.wait(timeout=10)

                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            print("Server stopped.")


if __name__ == "__main__":
    main()
