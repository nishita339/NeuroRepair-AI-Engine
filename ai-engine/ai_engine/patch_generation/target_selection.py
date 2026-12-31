from pathlib import PurePosixPath


def is_test_source(relative_path: str) -> bool:

    normalized = relative_path.replace("\\", "/")

    path = PurePosixPath(normalized)

    parts = tuple(
        part.lower()
        for part in path.parts
    )

    filename = path.name.lower()

    return (
        any(
            part in {"test", "tests", "testing"}
            for part in parts[:-1]
        )
        or filename in {
            "test.py",
            "tests.py",
            "conftest.py",
        }
        or filename.startswith("test_")
        or filename.endswith("_test.py")
        or filename.endswith("_tests.py")
    )


def select_repair_candidate(candidates):

    for candidate in candidates:

        if not is_test_source(
            candidate.relative_path
        ):

            return candidate

    return None
