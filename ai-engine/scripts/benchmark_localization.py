import tempfile
import time

from pathlib import Path
from unittest.mock import Mock

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.service import (
    BugLocalizationService,
)


CASES = [
    (
        "calculator.py",
        "divide",
        "def divide(a, b):\n    return a / b\n",
        "Division by zero",
        "The divide operation fails when the denominator is zero.",
        "ZeroDivisionError"
    ),
    (
        "reader.py",
        "first",
        "def first(items):\n    return items[0]\n",
        "Empty sequence error",
        "The first operation fails for an empty sequence.",
        "IndexError"
    ),
    (
        "settings.py",
        "get_port",
        'def get_port(config):\n    return config["port"]\n',
        "Configuration key missing",
        "The get_port operation fails for incomplete configuration.",
        "KeyError"
    ),
    (
        "converter.py",
        "convert",
        "def convert(value):\n    return int(value)\n",
        "Invalid integer conversion",
        "The convert operation fails for nonnumeric text.",
        "ValueError"
    ),
]


def rank_of(items, expected_path, expected_function=None):

    for rank, item in enumerate(items, start=1):

        if item.relative_path != expected_path:
            continue

        if expected_function is not None:

            if item.qualified_name != expected_function:
                continue

        return rank

    return None


def metrics(ranks):

    count = len(ranks)

    return {
        "Top-1": sum(rank == 1 for rank in ranks) / count,
        "Top-5": sum(
            rank is not None and rank <= 5
            for rank in ranks
        ) / count,
        "MRR": sum(
            1 / rank if rank else 0
            for rank in ranks
        ) / count,
    }


def main():

    provider = Mock()

    service = BugLocalizationService(provider)

    for with_traceback in (False, True):

        file_ranks = []
        function_ranks = []
        elapsed = []

        print("\nTRACEBACK ENABLED:", with_traceback)

        for path, function, source, title, description, error in CASES:

            with tempfile.TemporaryDirectory() as directory:

                root = Path(directory)

                (root / path).write_text(
                    source,
                    encoding="utf-8"
                )

                (root / "helpers.py").write_text(
                    "def helper(x):\n    return x\n",
                    encoding="utf-8"
                )

                (root / "main.py").write_text(
                    "def start():\n    return True\n",
                    encoding="utf-8"
                )

                traceback = None

                if with_traceback:

                    traceback = (
                        "Traceback (most recent call last):\n"
                        f'  File "{path}", line 2, in {function}\n'
                        f"{error}: simulated failure\n"
                    )

                report = BugReport(
                    title=title,
                    description=description,
                    traceback=traceback
                )

                start = time.perf_counter()

                result = service.analyze(
                    directory,
                    report,
                    explain=False,
                    use_history=False
                ).localization

                elapsed.append(
                    time.perf_counter() - start
                )

                file_rank = rank_of(result.files, path)

                function_rank = rank_of(
                    result.functions,
                    path,
                    function
                )

                file_ranks.append(file_rank)
                function_ranks.append(function_rank)

                print(
                    path,
                    "file_rank=", file_rank,
                    "function_rank=", function_rank
                )

        print("File metrics:", metrics(file_ranks))

        print(
            "Function metrics:",
            metrics(function_ranks)
        )

        print(
            "Mean analysis time:",
            round(sum(elapsed) / len(elapsed), 6)
        )

    provider.chat.assert_not_called()

    print("\nSYNTHETIC LOCALIZATION BENCHMARK: COMPLETED")


if __name__ == "__main__":
    main()
