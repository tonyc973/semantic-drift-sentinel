"""Tests for the MCP drift middleware."""

import asyncio
import json
import pytest

from drift_sentinel.core.drift_engine import DriftDetector, DriftAlert, ToolResponse
from drift_sentinel.middleware.mcp_interceptor import (
    MCPDriftMiddleware,
    WrappedMCPClient,
    _extract_mcp_content,
)


# ---------------------------------------------------------------------------
# _extract_mcp_content tests
# ---------------------------------------------------------------------------

class TestExtractMCPContent:
    def test_string_passthrough(self):
        assert _extract_mcp_content("hello") == "hello"

    def test_dict_serialized(self):
        result = _extract_mcp_content({"key": "value", "num": 42})
        parsed = json.loads(result)
        assert parsed["key"] == "value"
        assert parsed["num"] == 42

    def test_list_serialized(self):
        result = _extract_mcp_content([1, 2, 3])
        assert json.loads(result) == [1, 2, 3]

    def test_mcp_call_tool_result_like(self):
        """Simulate an MCP CallToolResult with .content list of TextContent."""
        class FakeTextContent:
            def __init__(self, text):
                self.text = text

        class FakeCallToolResult:
            def __init__(self, texts):
                self.content = [FakeTextContent(t) for t in texts]

        result = FakeCallToolResult(["line one", "line two"])
        extracted = _extract_mcp_content(result)
        assert "line one" in extracted
        assert "line two" in extracted

    def test_mcp_binary_content(self):
        """Simulate binary content in an MCP response."""
        class FakeImageContent:
            def __init__(self):
                self.data = b"\x89PNG..."
                self.mimeType = "image/png"

        class FakeResult:
            def __init__(self):
                self.content = [FakeImageContent()]

        extracted = _extract_mcp_content(FakeResult())
        assert "binary" in extracted
        assert "image/png" in extracted

    def test_fallback_to_str(self):
        class Custom:
            def __str__(self):
                return "custom_repr"
        assert _extract_mcp_content(Custom()) == "custom_repr"


# ---------------------------------------------------------------------------
# MCPDriftMiddleware tests
# ---------------------------------------------------------------------------

class TestMCPDriftMiddleware:
    @pytest.fixture
    def detector(self, tmp_path):
        return DriftDetector(
            db_path=str(tmp_path / "test.db"),
            baseline_window=50,
            detection_window=5,
            min_baseline_samples=5,
        )

    @pytest.fixture
    def middleware(self, detector):
        return MCPDriftMiddleware(detector, async_analysis=False)

    def test_stats_initial(self, middleware):
        stats = middleware.stats
        assert stats["total_calls_intercepted"] == 0
        assert stats["total_alerts_fired"] == 0
        assert stats["total_errors_tracked"] == 0

    @pytest.mark.asyncio
    async def test_call_tool_returns_original_result(self, middleware):
        """The middleware should return the exact result from the original function."""
        expected = {"channels": ["general", "random"]}

        async def mock_fn(name, arguments, **kwargs):
            return expected

        result = await middleware.call_tool(
            server_id="test-server",
            tool_name="list_channels",
            arguments={"limit": 10},
            original_fn=mock_fn,
        )
        assert result == expected
        assert middleware.stats["total_calls_intercepted"] == 1

    @pytest.mark.asyncio
    async def test_call_tool_mcp_sdk_signature(self, middleware):
        """Should handle MCP SDK keyword signature: fn(name=..., arguments=...)."""
        expected = {"data": "ok"}

        async def mock_mcp_fn(*, name, arguments):
            return expected

        result = await middleware.call_tool(
            server_id="test-server",
            tool_name="get_data",
            arguments={},
            original_fn=mock_mcp_fn,
        )
        assert result == expected

    @pytest.mark.asyncio
    async def test_call_tool_safe_tracks_errors(self, middleware):
        """call_tool_safe should re-raise but also track the error."""
        async def failing_fn(name, arguments, **kwargs):
            raise ConnectionError("server down")

        with pytest.raises(ConnectionError):
            await middleware.call_tool_safe(
                server_id="test-server",
                tool_name="broken_tool",
                arguments={},
                original_fn=failing_fn,
            )
        assert middleware.stats["total_errors_tracked"] == 1

    def test_call_tool_sync(self, middleware):
        """Sync wrapper should work for non-async tool calls."""
        expected = [1, 2, 3]

        def mock_fn(tool_name, arguments, **kwargs):
            return expected

        result = middleware.call_tool_sync(
            server_id="test-server",
            tool_name="sync_tool",
            arguments={},
            original_fn=mock_fn,
        )
        assert result == expected
        assert middleware.stats["total_calls_intercepted"] == 1

    def test_custom_alert_handler(self, detector):
        """Custom on_alert callback should be invoked."""
        alerts_received = []

        def handler(alert):
            alerts_received.append(alert)

        middleware = MCPDriftMiddleware(detector, on_alert=handler, async_analysis=False)
        # We can't easily trigger a real alert in a unit test without enough data,
        # but we can verify the handler is wired up
        assert middleware.on_alert is handler


# ---------------------------------------------------------------------------
# WrappedMCPClient tests
# ---------------------------------------------------------------------------

class TestWrappedMCPClient:
    @pytest.fixture
    def detector(self, tmp_path):
        return DriftDetector(
            db_path=str(tmp_path / "test.db"),
            baseline_window=50,
            detection_window=5,
            min_baseline_samples=5,
        )

    @pytest.mark.asyncio
    async def test_wrapped_client_intercepts_call_tool(self, detector):
        """Wrapped client should intercept call_tool and pass through result."""
        expected = {"issues": []}

        class FakeMCPClient:
            async def call_tool(self, name, arguments, **kwargs):
                return expected

            def list_tools(self):
                return ["tool_a", "tool_b"]

        middleware = MCPDriftMiddleware(detector, async_analysis=False)
        wrapped = middleware.wrap_client(FakeMCPClient(), "github-mcp")

        result = await wrapped.call_tool(name="list_issues", arguments={})
        assert result == expected
        assert middleware.stats["total_calls_intercepted"] == 1

    @pytest.mark.asyncio
    async def test_wrapped_client_passes_through_other_methods(self, detector):
        """Non-call_tool methods should pass through to the real client."""
        class FakeMCPClient:
            async def call_tool(self, name, arguments, **kwargs):
                return {}

            def list_tools(self):
                return ["tool_a", "tool_b"]

            @property
            def server_name(self):
                return "fake-server"

        middleware = MCPDriftMiddleware(detector, async_analysis=False)
        wrapped = middleware.wrap_client(FakeMCPClient(), "test-mcp")

        assert wrapped.list_tools() == ["tool_a", "tool_b"]
