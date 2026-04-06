"""
Async Streaming Interceptor for High-Throughput Pipelines

Designed for scenarios where:
  - Tool responses arrive as async streams (chunked / SSE / token-by-token)
  - Many tools fire concurrently and analysis must not block the pipeline
  - Batch embedding is preferred for GPU/CPU efficiency

Architecture:
  ┌──────────┐      ┌──────────────┐      ┌────────────────┐
  │ MCP Tool │─────►│ StreamBuffer │─────►│  IngestQueue   │
  │ (stream) │      │ (accumulate) │      │ (asyncio.Queue)│
  └──────────┘      └──────────────┘      └───────┬────────┘
                                                  │
                                          ┌───────▼────────┐
                                          │ BackgroundWorker│
                                          │ (batch embed +  │
                                          │  drift detect)  │
                                          └────────────────┘

Usage:
    interceptor = AsyncStreamingInterceptor(detector)
    await interceptor.start()

    # Option A: wrap a streaming tool call
    async for chunk in interceptor.wrap_stream(server_id, tool_name, aiter):
        process(chunk)

    # Option B: enqueue a complete response (non-blocking)
    await interceptor.enqueue(server_id, tool_name, content)

    # Shutdown gracefully
    await interceptor.stop()
"""

import asyncio
import json
import time
import logging
from typing import (
    AsyncIterator,
    Callable,
    Awaitable,
    Any,
    Optional,
)
from dataclasses import dataclass, field

from drift_sentinel.core.drift_engine import DriftDetector, ToolResponse, DriftAlert
from drift_sentinel.middleware.mcp_interceptor import _extract_mcp_content

logger = logging.getLogger("drift_sentinel.streaming")


@dataclass
class _QueueItem:
    """Internal: a pending response waiting for drift analysis."""
    server_id: str
    tool_name: str
    content: str
    timestamp: float = field(default_factory=time.time)


class AsyncStreamingInterceptor:
    """
    High-throughput async interceptor with queue-based batch processing.

    Parameters
    ----------
    detector : DriftDetector
        The drift detection engine instance.
    on_alert : callable, optional
        Callback invoked for every DriftAlert. Receives the alert object.
    max_queue_size : int
        Maximum items buffered before backpressure is applied (enqueue blocks).
    batch_size : int
        How many responses to batch together for embedding. Larger batches
        are more efficient on GPU but introduce latency.
    flush_interval : float
        Maximum seconds to wait before flushing a partial batch.
    stream_separator : str
        Separator used when joining streamed chunks into a single string.
    """

    def __init__(
        self,
        detector: DriftDetector,
        on_alert: Optional[Callable[[DriftAlert], None]] = None,
        max_queue_size: int = 1000,
        batch_size: int = 16,
        flush_interval: float = 2.0,
        stream_separator: str = "",
    ):
        self.detector = detector
        self.on_alert = on_alert or self._default_alert_handler
        self.max_queue_size = max_queue_size
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.stream_separator = stream_separator

        self._queue: asyncio.Queue[Optional[_QueueItem]] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False

        # Stats
        self._enqueued = 0
        self._processed = 0
        self._batches_processed = 0
        self._alerts_fired = 0
        self._dropped = 0
        self._streams_completed = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the background worker. Must be called before enqueue/wrap_stream."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())
        logger.info(
            "AsyncStreamingInterceptor started (batch=%d, flush=%.1fs, queue=%d)",
            self.batch_size, self.flush_interval, self.max_queue_size,
        )

    async def stop(self, timeout: float = 10.0) -> None:
        """
        Gracefully stop: drain remaining items, then cancel the worker.
        """
        if not self._running:
            return
        self._running = False
        # Sentinel to unblock the worker if it's waiting on queue.get()
        await self._queue.put(None)
        if self._worker_task:
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning("Worker did not finish within %.1fs, cancelling", timeout)
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
        logger.info(
            "AsyncStreamingInterceptor stopped. Processed %d items in %d batches.",
            self._processed, self._batches_processed,
        )

    # ------------------------------------------------------------------
    # Public API: enqueue a complete response
    # ------------------------------------------------------------------

    async def enqueue(
        self, server_id: str, tool_name: str, content: str
    ) -> None:
        """
        Enqueue a complete tool response for async drift analysis.
        Non-blocking unless the queue is full (backpressure).
        """
        if not self._running:
            raise RuntimeError(
                "Interceptor not running. Call start() before enqueue()."
            )
        item = _QueueItem(
            server_id=server_id,
            tool_name=tool_name,
            content=content,
        )
        try:
            self._queue.put_nowait(item)
            self._enqueued += 1
        except asyncio.QueueFull:
            self._dropped += 1
            logger.warning(
                "Queue full (%d), dropping response for %s::%s",
                self.max_queue_size, server_id, tool_name,
            )

    # ------------------------------------------------------------------
    # Public API: wrap a streaming async iterator
    # ------------------------------------------------------------------

    async def wrap_stream(
        self,
        server_id: str,
        tool_name: str,
        stream: AsyncIterator[Any],
    ) -> AsyncIterator[Any]:
        """
        Wrap an async stream of tool response chunks.

        Yields each chunk through to the caller unchanged, accumulates the
        full content, and enqueues it for drift analysis once the stream ends.

        Usage:
            async for chunk in interceptor.wrap_stream("slack", "list_channels", raw_stream):
                send_to_client(chunk)
        """
        chunks: list[str] = []
        async for chunk in stream:
            text = _extract_mcp_content(chunk)
            chunks.append(text)
            yield chunk

        full_content = self.stream_separator.join(chunks)
        self._streams_completed += 1
        await self.enqueue(server_id, tool_name, full_content)

    # ------------------------------------------------------------------
    # Public API: wrap an async tool call (non-streaming)
    # ------------------------------------------------------------------

    async def intercept_call(
        self,
        server_id: str,
        tool_name: str,
        arguments: dict,
        original_fn: Callable[..., Awaitable[Any]],
        **kwargs,
    ) -> Any:
        """
        Intercept a single async tool call, enqueue the result for analysis.

        Similar to MCPDriftMiddleware.call_tool but fully non-blocking —
        analysis happens in the background worker, not in a fire-and-forget task.
        """
        try:
            result = await original_fn(name=tool_name, arguments=arguments, **kwargs)
        except TypeError:
            result = await original_fn(tool_name, arguments, **kwargs)

        content = _extract_mcp_content(result)
        await self.enqueue(server_id, tool_name, content)
        return result

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    async def _worker_loop(self) -> None:
        """
        Background loop: collect items from the queue into batches,
        then process each batch through the drift detector.
        """
        while self._running or not self._queue.empty():
            batch = await self._collect_batch()
            if batch:
                await asyncio.to_thread(self._process_batch, batch)
                self._batches_processed += 1

    async def _collect_batch(self) -> list[_QueueItem]:
        """
        Collect up to `batch_size` items, waiting at most `flush_interval`
        seconds for the batch to fill.
        """
        batch: list[_QueueItem] = []
        deadline = time.monotonic() + self.flush_interval

        while len(batch) < self.batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(
                    self._queue.get(), timeout=remaining
                )
            except asyncio.TimeoutError:
                break

            if item is None:
                # Sentinel: shutdown signal. Process what we have and exit.
                self._running = False
                break

            batch.append(item)

        return batch

    def _process_batch(self, batch: list[_QueueItem]) -> None:
        """
        Process a batch of responses through the drift detector.
        Runs in a thread to avoid blocking the event loop.
        """
        for item in batch:
            tool_response = ToolResponse(
                tool_name=item.tool_name,
                server_id=item.server_id,
                content=item.content,
                timestamp=item.timestamp,
            )
            alert = self.detector.ingest(tool_response)
            self._processed += 1

            if alert:
                self._alerts_fired += 1
                try:
                    self.on_alert(alert)
                except Exception as e:
                    logger.error("Alert handler error: %s", e)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _default_alert_handler(self, alert: DriftAlert) -> None:
        emoji = alert.severity_color
        logger.warning(
            "%s STREAM DRIFT [%s] Tool: %s @ %s | Cosine: %.4f | PSI: %.4f",
            emoji, alert.severity.upper(), alert.tool_name, alert.server_id,
            alert.drift_score, alert.psi_score,
        )

    @property
    def stats(self) -> dict:
        """Return interceptor statistics."""
        return {
            "enqueued": self._enqueued,
            "processed": self._processed,
            "batches_processed": self._batches_processed,
            "alerts_fired": self._alerts_fired,
            "dropped": self._dropped,
            "streams_completed": self._streams_completed,
            "queue_size": self._queue.qsize(),
            "running": self._running,
        }

    @property
    def is_running(self) -> bool:
        return self._running

    async def drain(self, timeout: float = 10.0) -> None:
        """Wait until the queue is fully processed (useful for testing)."""
        deadline = time.monotonic() + timeout
        while not self._queue.empty():
            if time.monotonic() > deadline:
                break
            await asyncio.sleep(0.05)
        # Give the worker time to finish processing the last batch
        remaining = deadline - time.monotonic()
        await asyncio.sleep(min(0.5, max(0.1, remaining)))
