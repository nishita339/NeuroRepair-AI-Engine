import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time

from pathlib import Path

import httpx


def main():

    with tempfile.TemporaryDirectory(
        prefix="neurorepair-http-",
    ) as temp:

        root = Path(temp)

        original = (
            "def divide(a, b):\n"
            "    return a / b\n"
        )

        source = root / "calculator.py"

        source.write_text(
            original,
            encoding="utf-8",
        )

        tests = root / "tests"
        tests.mkdir()

        (tests / "test_calculator.py").write_text(
            "import unittest\n"
            "from calculator import divide\n\n"
            "class TestCalculator(unittest.TestCase):\n"
            "    def test_zero(self):\n"
            "        self.assertEqual(divide(10, 0), 0)\n\n"
            "    def test_normal(self):\n"
            "        self.assertEqual(divide(10, 2), 5)\n\n"
            "    def test_negative(self):\n"
            "        self.assertEqual(divide(-10, 2), -5)\n",
            encoding="utf-8",
        )

        token = secrets.token_urlsafe(32)

        environment = os.environ.copy()

        environment.update({
            "NEUROREPAIR_LAB_TOKEN": token,
            "NEUROREPAIR_ENABLE_EXECUTION": "1",
            "NEUROREPAIR_REPOSITORY_ROOT": temp,
        })

        with socket.socket() as sock:

            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        base_url = f"http://127.0.0.1:{port}"

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api_server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            env=environment,
        )

        try:

            with httpx.Client(
                base_url=base_url,
                timeout=240.0,
                trust_env=False,
            ) as client:

                for _ in range(60):

                    if process.poll() is not None:
                        raise RuntimeError(
                            "Uvicorn exited unexpectedly."
                        )

                    try:

                        response = client.get(
                            "/health",
                            timeout=1.0,
                        )

                        if response.status_code == 200:
                            break

                    except httpx.RequestError:
                        pass

                    time.sleep(0.5)

                else:

                    raise RuntimeError(
                        "API startup timed out."
                    )

                payload = {
                    "report": {
                        "title": "Division by zero",
                        "description": (
                            "Fix calculator.py divide function. "
                            "Return 0 for a zero denominator "
                            "and preserve normal division."
                        ),
                        "traceback": (
                            "Traceback (most recent call last):\n"
                            '  File "calculator.py", line 2, in divide\n'
                            "    return a / b\n"
                            "ZeroDivisionError: division by zero\n"
                        ),
                    },
                    "verify": True,
                }

                unauthorized = client.post(
                    "/api/repository/repair",
                    json=payload,
                )

                assert unauthorized.status_code == 401

                print(
                    "\nUnauthorized access rejected."
                )

                print(
                    "\nRunning complete AI repair workflow...",
                    flush=True,
                )

                start = time.monotonic()

                response = client.post(
                    "/api/repository/repair",
                    headers={
                        "X-NeuroRepair-Lab-Token": token,
                    },
                    json=payload,
                )

                response.raise_for_status()

                result = response.json()

                print("\nHTTP status:", response.status_code)
                print("Repair status:", result["status"])

                print(
                    "Execution verified:",
                    result["execution_verified"],
                )

                print(
                    "Automatically applied:",
                    result["applied"],
                )

                print("\nProposed diff:")
                print(result["proposal"]["diff"])

                print(
                    "\nVerification:",
                    result["verification"],
                )

                print(
                    "Total workflow time:",
                    round(time.monotonic() - start, 3),
                    "seconds",
                )

                assert response.headers.get(
                    "Cache-Control"
                ) == "no-store"

                assert result["execution_verified"]
                assert result["status"] == "verified"
                assert not result["applied"]

                assert source.read_text() == original

                print("\nOriginal repository unchanged.")

                print(
                    "\nEND-TO-END REAL HTTP REPAIR: PASSED"
                )

        finally:

            process.terminate()

            try:

                process.wait(timeout=15)

            except subprocess.TimeoutExpired:

                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
