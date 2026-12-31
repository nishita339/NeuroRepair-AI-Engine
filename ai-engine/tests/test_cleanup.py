
import asyncio
import unittest

from threading import Event
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from conversation_api import build_conversation_router

from ai_engine.providers.base import BaseModelProvider

from ai_engine.conversation.store import (
    InMemoryConversationStore,
)

from ai_engine.conversation.cleanup import (
    memory_cleanup_lifespan,
)


class TestMemoryCleanup(unittest.IsolatedAsyncioTestCase):

    async def test_invalid_cleanup_interval(self):

        store = InMemoryConversationStore()

        with self.assertRaises(ValueError):

            async with memory_cleanup_lifespan(
                store,
                interval_seconds=0
            ):
                pass

    async def test_periodic_cleanup_runs(self):

        store = InMemoryConversationStore()

        cleanup_called = asyncio.Event()

        def cleanup():
            cleanup_called.set()
            return 0

        with patch.object(
            store,
            "cleanup_expired",
            side_effect=cleanup
        ) as mock_cleanup:

            async with memory_cleanup_lifespan(
                store,
                interval_seconds=0.01
            ):

                await asyncio.wait_for(
                    cleanup_called.wait(),
                    timeout=2
                )

            mock_cleanup.assert_called()

    async def test_worker_stops_on_shutdown(self):

        store = InMemoryConversationStore()

        cleanup_called = asyncio.Event()

        def cleanup():
            cleanup_called.set()
            return 0

        with patch.object(
            store,
            "cleanup_expired",
            side_effect=cleanup
        ) as mock_cleanup:

            async with memory_cleanup_lifespan(
                store,
                interval_seconds=0.01
            ):

                await asyncio.wait_for(
                    cleanup_called.wait(),
                    timeout=2
                )

            completed_calls = mock_cleanup.call_count

            await asyncio.sleep(0.03)

            self.assertEqual(
                mock_cleanup.call_count,
                completed_calls
            )


class TestCleanupRouterIntegration(unittest.TestCase):

    def test_router_cleans_expired_conversation(self):

        now = [0.0]

        store = InMemoryConversationStore(
            temporary_ttl=15,
            clock=lambda: now[0]
        )

        store.create(temporary=True)

        now[0] = 15

        removed_event = Event()

        original_cleanup = store.cleanup_expired

        def tracked_cleanup():

            removed = original_cleanup()

            if removed == 1:
                removed_event.set()

            return removed

        provider = Mock(spec=BaseModelProvider)

        test_app = FastAPI()

        test_app.include_router(
            build_conversation_router(
                provider,
                store=store,
                cleanup_interval_seconds=0.01
            )
        )

        with patch.object(
            store,
            "cleanup_expired",
            side_effect=tracked_cleanup
        ):

            with TestClient(test_app):

                self.assertTrue(
                    removed_event.wait(timeout=2)
                )

        self.assertEqual(store.count(), 0)


if __name__ == "__main__":
    unittest.main()
