"""Tests for the async streaming interceptor."""

import asyncio
import json
import pytest

from drift_sentinel.core.drift_engine import DriftDetector, DriftAlert
from drift_sentinel.middleware.async_streaming import (
    AsyncStreamingInterceptor,
    _QueueItem,
)


# Realistic content that won't trip up TF-IDF fallback with short tokens
def _make_content(i: int) -> str:
    return (
        f"Response number {i}: The weather forecast shows temperature of {20+i} degrees "
        f"with humidity at {50+i} percent and wind speed of {5+i} kilometers per hour. "
        f"Conditions are partly cloudy with a chance of precipitation at {10+i} percent."
    )


@pytest.fixture
def detector(tmp_path):
    return DriftDetector(
        db_path=str(tmp_path / "test_stream.db"),
        baseline_window=50,
        detection_window=5,
        min_baseline_samples=5,
    )


# ---------------------------------------------------------------------------
# Lifecycle tests
# ---------------------------------------------------------------------------

class TestLifecycle:
    @pytest.mark.asyncio
    async def test_start_and_stop(self, detector):
        interceptor = AsyncStreamingInterceptor(detector)
        assert not interceptor.is_running

        await interceptor.start()
        assert interceptor.is_running

        await interceptor.stop()
        assert not interceptor.is_running

    @pytest.mark.asyncio
    async def test_double_start_is_safe(self, detector):
        interceptor = AsyncStreamingInterceptor(detector)
        await interceptor.start()
        await interceptor.start()  # should not raise
        assert interceptor.is_running
        await interceptor.stop()

    @pytest.mark.asyncio
    async def test_stop_without_start_is_safe(self, detector):
        interceptor = AsyncStreamingInterceptor(detector)
        await interceptor.stop()  # should not raise


# ---------------------------------------------------------------------------
# Enqueue tests
# ---------------------------------------------------------------------------

class TestEnqueue:
    @pytest.mark.asyncio
    async def test_enqueue_requires_running(self, detector):
        interceptor = AsyncStreamingInterceptor(detector)
        with pytest.raises(RuntimeError, match="not running"):
            await interceptor.enqueue("server", "tool", "content")

    @pytest.mark.asyncio
    async def test_enqueue_and_process(self, detector):
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=4, flush_interval=1.0
        )
        await interceptor.start()

        for i in range(4):
            await interceptor.enqueue("server-a", "tool_x", _make_content(i))

        await interceptor.drain()
        stats = interceptor.stats
        assert stats["enqueued"] == 4
        assert stats["processed"] == 4
        await interceptor.stop()

    @pytest.mark.asyncio
    async def test_partial_batch_flushed_on_timeout(self, detector):
        """A batch smaller than batch_size should still be processed after flush_interval."""
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=100, flush_interval=0.3
        )
        await interceptor.start()

        await interceptor.enqueue("server-a", "tool_x", _make_content(0))
        # Wait longer than flush_interval so the partial batch gets processed
        await asyncio.sleep(0.8)

        stats = interceptor.stats
        assert stats["processed"] == 1
        assert stats["batches_processed"] >= 1
        await interceptor.stop()

    @pytest.mark.asyncio
    async def test_backpressure_drops_when_full(self, detector):
        """When queue is full, new items should be dropped (not block forever)."""
        interceptor = AsyncStreamingInterceptor(
            detector, max_queue_size=2, batch_size=100, flush_interval=10.0
        )
        await interceptor.start()

        # Fill the queue beyond capacity
        for i in range(5):
            await interceptor.enqueue("server", "tool", _make_content(i))

        stats = interceptor.stats
        assert stats["dropped"] > 0
        assert stats["enqueued"] + stats["dropped"] == 5
        await interceptor.stop()


# ---------------------------------------------------------------------------
# Stream wrapping tests
# ---------------------------------------------------------------------------

class TestWrapStream:
    @pytest.mark.asyncio
    async def test_wrap_stream_yields_all_chunks(self, detector):
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=1, flush_interval=1.0
        )
        await interceptor.start()

        chunks_data = [
            "The current weather report shows sunny conditions ",
            "with a temperature of 25 degrees celsius ",
            "and wind speeds of 10 kilometers per hour",
        ]

        async def fake_stream():
            for chunk in chunks_data:
                yield chunk

        collected = []
        async for chunk in interceptor.wrap_stream("server", "chat_tool", fake_stream()):
            collected.append(chunk)

        assert collected == chunks_data
        assert interceptor.stats["streams_completed"] == 1

        await interceptor.drain()
        assert interceptor.stats["enqueued"] == 1
        await interceptor.stop()

    @pytest.mark.asyncio
    async def test_wrap_stream_concatenates_content(self, detector):
        """The enqueued content should be the joined stream chunks."""
        captured_items: list[str] = []
        original_process = AsyncStreamingInterceptor._process_batch

        def capturing_process(self_inner, batch):
            for item in batch:
                captured_items.append(item.content)
            original_process(self_inner, batch)

        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=1, flush_interval=0.5
        )
        interceptor._process_batch = capturing_process.__get__(interceptor)
        await interceptor.start()

        part_a = "The weather station reports clear skies today "
        part_b = "with temperatures reaching 28 degrees celsius "
        part_c = "and a gentle breeze from the northwest at 12 kph"

        async def fake_stream():
            yield part_a
            yield part_b
            yield part_c

        async for _ in interceptor.wrap_stream("s", "t", fake_stream()):
            pass

        await interceptor.drain()
        assert len(captured_items) == 1
        assert captured_items[0] == part_a + part_b + part_c
        await interceptor.stop()


# ---------------------------------------------------------------------------
# intercept_call tests
# ---------------------------------------------------------------------------

class TestInterceptCall:
    @pytest.mark.asyncio
    async def test_intercept_call_returns_result(self, detector):
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=1, flush_interval=1.0
        )
        await interceptor.start()

        expected = {
            "channels": ["general", "random", "engineering"],
            "total": 3,
            "description": "List of active Slack channels with recent activity",
        }

        async def mock_fn(name, arguments, **kwargs):
            return expected

        result = await interceptor.intercept_call(
            "server-a", "tool_y", {"arg": "val"}, mock_fn
        )
        assert result == expected

        await interceptor.drain()
        assert interceptor.stats["processed"] == 1
        await interceptor.stop()

    @pytest.mark.asyncio
    async def test_intercept_call_mcp_keyword_signature(self, detector):
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=1, flush_interval=0.5
        )
        await interceptor.start()

        async def mock_mcp_fn(*, name, arguments):
            return {"ok": True}

        result = await interceptor.intercept_call(
            "server", "tool", {}, mock_mcp_fn
        )
        assert result == {"ok": True}
        await interceptor.stop()


# ---------------------------------------------------------------------------
# Alert handler tests
# ---------------------------------------------------------------------------

class TestAlertHandling:
    @pytest.mark.asyncio
    async def test_custom_alert_handler_wired(self, detector):
        alerts = []

        def handler(alert):
            alerts.append(alert)

        interceptor = AsyncStreamingInterceptor(detector, on_alert=handler)
        assert interceptor.on_alert is handler

    @pytest.mark.asyncio
    async def test_stats_reflect_activity(self, detector):
        interceptor = AsyncStreamingInterceptor(
            detector, batch_size=2, flush_interval=0.5
        )
        await interceptor.start()

        await interceptor.enqueue("s1", "t1", _make_content(0))
        await interceptor.enqueue("s1", "t1", _make_content(1))
        await interceptor.drain()

        stats = interceptor.stats
        assert stats["enqueued"] == 2
        assert stats["processed"] == 2
        assert stats["batches_processed"] >= 1
        assert stats["running"] is True
        await interceptor.stop()
        assert interceptor.stats["running"] is False
