"""Deterministic reciprocal rank fusion.

Combines lexical and symbolic file rankings.
No model inference, oracle access or source execution.
"""

from dataclasses import dataclass


RRF_K = 10
MAX_RANKED_FILES = 10


@dataclass(frozen=True, slots=True)
class FusedFile:

    relative_path: str

    score: float

    lexical_rank: int | None

    symbolic_rank: int | None


def build_ranks(paths):

    if isinstance(paths, (str, bytes)):
        raise ValueError("Expected a sequence of paths.")

    ranks = {}

    for rank, path in enumerate(
        paths[:MAX_RANKED_FILES],
        start=1,
    ):

        if not isinstance(path, str) or not path.strip():
            raise ValueError("Invalid ranked path.")

        if path in ranks:
            raise ValueError("Duplicate ranked path.")

        ranks[path] = rank

    return ranks


def fuse_file_rankings(
    lexical_paths,
    symbolic_paths,
):

    lexical = build_ranks(lexical_paths)
    symbolic = build_ranks(symbolic_paths)

    candidates = []

    for path in lexical.keys() | symbolic.keys():

        lr = lexical.get(path)
        sr = symbolic.get(path)

        score = 0.0

        if lr is not None:
            score += 1 / (RRF_K + lr)

        if sr is not None:
            score += 1 / (RRF_K + sr)

        candidates.append(
            FusedFile(
                relative_path=path,
                score=score,
                lexical_rank=lr,
                symbolic_rank=sr,
            )
        )

    candidates.sort(
        key=lambda item: (
            -item.score,
            item.lexical_rank or float("inf"),
            item.symbolic_rank or float("inf"),
            item.relative_path,
        )
    )

    return tuple(
        candidates[:MAX_RANKED_FILES]
    )
