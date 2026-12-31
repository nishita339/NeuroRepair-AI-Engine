
import asyncio
import logging

from contextlib import asynccontextmanager, suppress
from math import isfinite

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)


logger = logging.getLogger(__name__)


async def cleanup_loop(
    store: InMemoryConversationStore,
    interval_seconds: float,
):
    """Periodically remove expired conversations."""

    while True:

        await asyncio.sleep(interval_seconds)

        try:

            removed_count = store.cleanup_expired()

            if removed_count > 0:
                logger.info(
                    "Removed %d expired conversations.",
                    removed_count
                )

        except Exception:
            logger.error(
                "Conversation cleanup failed. Will retry."
            )


@asynccontextmanager
async def memory_cleanup_lifespan(
    store: InMemoryConversationStore,
    interval_seconds: float = 30,
):
    """Start and stop the cleanup worker safely."""

    if (
        not isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError(
            "Cleanup interval must be positive."
        )

    task = asyncio.create_task(
        cleanup_loop(
            store=store,
            interval_seconds=interval_seconds
        )
    )

    try:
        yield

    finally:

        task.cancel()

        with suppress(asyncio.CancelledError):
            await task
