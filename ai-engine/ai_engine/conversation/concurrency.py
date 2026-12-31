from contextlib import contextmanager
from _thread import LockType

from ai_engine.exceptions import ProviderError


@contextmanager
def acquire_turn(lock: LockType):
    """Allow one active memory-aware generation."""

    acquired = lock.acquire(
        blocking=False
    )

    if not acquired:

        raise ProviderError(
            "CONVERSATION_BUSY",
            "Another AI conversation is being processed."
        )

    try:

        yield

    finally:

        lock.release()