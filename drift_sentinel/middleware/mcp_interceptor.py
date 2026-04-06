"""
MCP Drift Middleware
Transparent proxy layer between MCP client and MCP servers.
Intercepts every tool response, feeds it to the DriftDetector.

Supports:
  - Real MCP SDK ClientSession (mcp package)
  - Any generic async/sync callable
  - Full client wrapping with automatic interception

Usage:
    middleware = MCPDriftMiddleware(detector)

    # Option A: wrap a single call
    result = await middleware.call_tool(server_id, tool_name, arguments, original_call_fn)

    # Option B: wrap an entire MCP client
    wrapped = middleware.wrap_client(mcp_client, "slack-mcp")
    result = await wrapped.call_tool("list_channels", {})
"""

import asyncio
import json
import time
import logging
from typing import Callable, Awaitable, Any, Optional

from drift_sentinel.core.drift_engine import DriftDetector, ToolResponse, DriftAlert

logger = logging.getLogger("drift_sentinel.middleware")


def _extract_mcp_content(result: Any) -> str:
    """
    Extract text content from an MCP CallToolResult or any other response type.

    Handles:
      - mcp.types.CallToolResult  -> joins .content[*].text
      - str                       -> passthrough
      - dict / list               -> JSON serialize
      - anything else             -> str()
    """
    # Real MCP SDK: CallToolResult has .content list of TextContent/ImageContent
    if hasattr(result, "content") and isinstance(result.content, list):
        parts = []
        for item in result.content:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif hasattr(item, "data"):
                parts.append(f"[binary:{getattr(item, 'mimeType', 'unknown')}]")
            else:
                parts.append(str(item))
        if parts:
            return "\n".join(parts)

    if isinstance(result, str):
        return result
    elif isinstance(result, dict):
        return json.dumps(result, sort_keys=True, default=str)
    elif isinstance(result, list):
        return json.dumps(result, default=str)
    else:
        return str(result)


class MCPDriftMiddleware:
    """
    Drop-in middleware wrapper for MCP tool calls.

    Intercepts responses, runs drift analysis, emits alerts via callback.
    Zero latency impact (async, non-blocking analysis).
    """

    def __init__(self,
                 detector: DriftDetector,
                 on_alert: Optional[Callable[[DriftAlert], None]] = None,
                 async_analysis: bool = True,
                 log_all_responses: bool = False,
                 track_errors: bool = True):

        self.detector = detector
        self.on_alert = on_alert or self._default_alert_handler
        self.async_analysis = async_analysis
        self.log_all_responses = log_all_responses
        self.track_errors = track_errors
        self._call_count = 0
        self._alert_count = 0
        self._error_count = 0

    def _default_alert_handler(self, alert: DriftAlert):
        emoji = alert.severity_color
        logger.warning(
            "%s DRIFT ALERT [%s] Tool: %s @ %s | Cosine: %.4f | PSI: %.4f",
            emoji, alert.severity.upper(), alert.tool_name, alert.server_id,
            alert.drift_score, alert.psi_score,
        )

    def _analyze(self, server_id: str, tool_name: str, content: str):
        """Run drift analysis (called sync or async)."""
        self._call_count += 1
        tool_response = ToolResponse(
            tool_name=tool_name,
            server_id=server_id,
            content=content,
            timestamp=time.time()
        )
        alert = self.detector.ingest(tool_response)
        if alert:
            self._alert_count += 1
            try:
                self.on_alert(alert)
            except Exception as e:
                logger.error("Alert handler error: %s", e)
        if self.log_all_responses:
            logger.debug("[%s::%s] ingested (call #%d)", server_id, tool_name, self._call_count)

    async def call_tool(self,
                        server_id: str,
                        tool_name: str,
                        arguments: dict,
                        original_fn: Callable[..., Awaitable[Any]],
                        **kwargs) -> Any:
        """
        Async wrapper. Use this to intercept any async MCP tool call.

        Works with both:
          - Real MCP SDK: session.call_tool(name="...", arguments={...})
          - Generic callables: fn(tool_name, arguments)

        Example:
            result = await middleware.call_tool(
                "slack-mcp", "list_channels", {"limit": 100},
                original_fn=session.call_tool
            )
        """
        # Try MCP SDK keyword signature first, fall back to positional
        try:
            result = await original_fn(name=tool_name, arguments=arguments, **kwargs)
        except TypeError:
            result = await original_fn(tool_name, arguments, **kwargs)

        content = _extract_mcp_content(result)

        if self.async_analysis:
            asyncio.create_task(
                asyncio.to_thread(self._analyze, server_id, tool_name, content)
            )
        else:
            self._analyze(server_id, tool_name, content)

        return result

    async def call_tool_safe(self,
                             server_id: str,
                             tool_name: str,
                             arguments: dict,
                             original_fn: Callable[..., Awaitable[Any]],
                             **kwargs) -> Any:
        """
        Like call_tool, but also tracks errors as drift signals.
        A tool that starts raising exceptions is itself a form of drift.
        """
        try:
            return await self.call_tool(server_id, tool_name, arguments, original_fn, **kwargs)
        except Exception as exc:
            self._error_count += 1
            if self.track_errors:
                error_content = json.dumps({
                    "__error__": True,
                    "type": type(exc).__name__,
                    "message": str(exc),
                })
                if self.async_analysis:
                    asyncio.create_task(
                        asyncio.to_thread(self._analyze, server_id, tool_name, error_content)
                    )
                else:
                    self._analyze(server_id, tool_name, error_content)
            raise

    def call_tool_sync(self,
                       server_id: str,
                       tool_name: str,
                       arguments: dict,
                       original_fn: Callable[..., Any],
                       **kwargs) -> Any:
        """
        Sync wrapper. Use this to intercept synchronous MCP tool calls.
        """
        result = original_fn(tool_name, arguments, **kwargs)
        content = _extract_mcp_content(result)
        self._analyze(server_id, tool_name, content)
        return result

    def wrap_client(self, client: Any, server_id: str) -> "WrappedMCPClient":
        """
        Wraps an entire MCP client object so all tool calls are intercepted.

        Works with:
          - mcp.ClientSession (real MCP SDK)
          - Any object with a .call_tool() method

        Usage:
            wrapped = middleware.wrap_client(session, "slack-mcp")
            result = await wrapped.call_tool(name="list_channels", arguments={})
        """
        return WrappedMCPClient(client, server_id, self)

    @property
    def stats(self) -> dict:
        return {
            "total_calls_intercepted": self._call_count,
            "total_alerts_fired": self._alert_count,
            "total_errors_tracked": self._error_count,
            "alert_rate": round(self._alert_count / max(1, self._call_count), 4),
        }


class WrappedMCPClient:
    """
    Transparent wrapper around an MCP client.
    All .call_tool() calls are automatically intercepted for drift analysis.
    All other methods/attributes pass through to the original client.
    """

    def __init__(self, client: Any, server_id: str, middleware: MCPDriftMiddleware):
        self._client = client
        self._server_id = server_id
        self._middleware = middleware

    async def call_tool(self, name: str = "", arguments: Optional[dict] = None,
                        tool_name: str = "", **kwargs) -> Any:
        """
        Intercepts call_tool with support for both calling conventions:
          - MCP SDK style:  call_tool(name="...", arguments={...})
          - Legacy style:   call_tool("tool_name", {...})
        """
        # Normalize: accept both 'name' (MCP SDK) and 'tool_name' (legacy)
        resolved_name = name or tool_name
        resolved_args = arguments if arguments is not None else {}

        return await self._middleware.call_tool(
            self._server_id,
            resolved_name,
            resolved_args,
            self._client.call_tool,
            **kwargs
        )

    def __getattr__(self, attr: str):
        """Pass through any other attributes/methods to original client."""
        return getattr(self._client, attr)


# ---------------------------------------------------------------------------
# Webhook alert forwarder
# ---------------------------------------------------------------------------

def create_alert_webhook_forwarder(webhook_url: str) -> Callable[[DriftAlert], None]:
    """
    Returns an alert handler that POSTs alerts to a webhook endpoint.
    Useful for Slack notifications, PagerDuty, etc.
    """
    import urllib.request

    def handler(alert: DriftAlert):
        payload = {
            "text": f"Drift Alert [{alert.severity.upper()}]: {alert.tool_name} @ {alert.server_id}",
            "drift_score": alert.drift_score,
            "psi_score": alert.psi_score,
            "severity": alert.severity,
            "timestamp": alert.timestamp,
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(webhook_url, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            logger.warning("Webhook delivery failed: %s", e)

    return handler
