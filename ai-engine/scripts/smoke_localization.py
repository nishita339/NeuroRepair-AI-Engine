import os
import secrets
import tempfile

from pathlib import Path

from fastapi.testclient import TestClient


def main():

    with tempfile.TemporaryDirectory() as directory:

        root = Path(directory)

        (root / "calculator.py").write_text(
            "def divide(a, b):\n"
            "    return a / b\n",
            encoding="utf-8"
        )

        (root / "helper.py").write_text(
            "def greet():\n"
            "    return 'hello'\n",
            encoding="utf-8"
        )

        token = secrets.token_urlsafe(32)

        os.environ["NEUROREPAIR_LAB_TOKEN"] = token

        os.environ["NEUROREPAIR_REPOSITORY_ROOT"] = (
            directory
        )

        from api_server import app

        with TestClient(app) as client:

            response = client.post(
                "/api/repository/localize",
                headers={
                    "X-NeuroRepair-Lab-Token": token
                },
                json={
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
                    "explain": True,
                    "use_history": False,
                }
            )

            response.raise_for_status()

            data = response.json()

            print("Top suspicious file:", data["files"][0])

            print(
                "Top suspicious function:",
                data["functions"][0]
            )

            assert (
                data["files"][0]["relative_path"]
                == "calculator.py"
            )

            assert (
                data["functions"][0]["qualified_name"]
                == "divide"
            )

            explanation = data["explanation"]

            assert explanation is not None

            print("\nNeuroRepair explanation:")
            print(explanation["answer"])

            if explanation["cited_evidence_ids"]:

                print(
                    "Citations:",
                    explanation["cited_evidence_ids"]
                )

                print("Metrics:", explanation.get("metrics"))

            else:

                assert explanation["answer"] == (
                    "Insufficient evidence in retrieved context."
                )

                print("Model abstained.")

            assert not data["diagnosis_verified"]

            print(
                "\nREAL BUG LOCALIZATION API SMOKE TEST: PASSED"
            )


if __name__ == "__main__":
    main()
