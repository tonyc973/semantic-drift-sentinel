"""
MCP Drift Middleware
Transparent proxy layer between MCP client and MCP servers.
Intercepts every tool response, feeds it to the DriftDetector.

Usage:
    middleware = MCPDriftMiddleware(detector)
    # Wrap any tool call:
    result = await middleware.call_tool(server_id, tool_name, arguments, original_call_fn)
"""

import asyncio
import json
import time
import logging
from typing import Callable, Awaitable, Any, Optional
from functools import wraps

# Add parent to path
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.drift_engine import DriftDetector, ToolResponse, DriftAlert

logger = logging.getLogger("drift.middleware")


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
                 log_all_responses: bool = False):

        self.detector = detector
        self.on_alert = on_alert or self._default_alert_handler
        self.async_analysis = async_analysis
        self.log_all_responses = log_all_responses
        self._call_count = 0
        self._alert_count = 0

    def _default_alert_handler(self, alert: DriftAlert):
        emoji = alert.severity_color
        print(f"\n{'='*60}")
        print(f"{emoji} DRIFT ALERT [{alert.severity.upper()}]")
        print(f"   Tool:   {alert.tool_name} @ {alert.server_id}")
        print(f"   Cosine: {alert.drift_score:.4f}  |  PSI: {alert.psi_score:.4f}")
        print(f"   Time:   {time.strftime('%H:%M:%S')}")
        print(f"{'='*60}\n")

    def _serialize_response(self, response: Any) -> str:
        """Convert any MCP response to a string for embedding."""
        if isinstance(response, str):
            return response
        elif isinstance(response, dict):
            return json.dumps(response, sort_keys=True, default=str)
        elif isinstance(response, list):
            return json.dumps(response, default=str)
        else:
            return str(response)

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
                logger.error(f"Alert handler error: {e}")
        if self.log_all_responses:
            logger.debug(f"[{server_id}::{tool_name}] ingested (call #{self._call_count})")

    async def call_tool(self,
                        server_id: str,
                        tool_name: str,
                        arguments: dict,
                        original_fn: Callable[..., Awaitable[Any]],
                        **kwargs) -> Any:
        """
        Async wrapper. Use this to intercept any async MCP tool call.

        Example:
            result = await middleware.call_tool(
                "slack-mcp", "list_channels", {"limit": 100},
                original_fn=slack_client.call_tool
            )
        """
        result = await original_fn(tool_name, arguments, **kwargs)
        content = self._serialize_response(result)

        if self.async_analysis:
            asyncio.create_task(
                asyncio.to_thread(self._analyze, server_id, tool_name, content)
            )
        else:
            self._analyze(server_id, tool_name, content)

        return result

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
        content = self._serialize_response(result)
        self._analyze(server_id, tool_name, content)
        return result

    def wrap_client(self, client: Any, server_id: str) -> "WrappedMCPClient":
        """
        Wraps an entire MCP client object so all tool calls are intercepted.

        Usage:
            wrapped = middleware.wrap_client(slack_mcp_client, "slack-mcp")
            result = await wrapped.call_tool("list_channels", {})
        """
        return WrappedMCPClient(client, server_id, self)

    @property
    def stats(self) -> dict:
        return {
            "total_calls_intercepted": self._call_count,
            "total_alerts_fired": self._alert_count,
            "alert_rate": round(self._alert_count / max(1, self._call_count), 4),
        }


class WrappedMCPClient:
    """
    Transparent wrapper around an MCP client.
    All .call_tool() calls are automatically intercepted.
    """

    def __init__(self, client: Any, server_id: str, middleware: MCPDriftMiddleware):
        self._client = client
        self._server_id = server_id
        self._middleware = middleware

    async def call_tool(self, tool_name: str, arguments: dict, **kwargs) -> Any:
        return await self._middleware.call_tool(
            self._server_id,
            tool_name,
            arguments,
            self._client.call_tool,
            **kwargs
        )

    def __getattr__(self, name: str):
        """Pass through any other attributes/methods to original client."""
        return getattr(self._client, name)


# ---------------------------------------------------------------------------
# FastAPI webhook receiver for alert forwarding
# ---------------------------------------------------------------------------

def create_alert_webhook_forwarder(webhook_url: str) -> Callable[[DriftAlert], None]:
    """
    Returns an alert handler that POSTs alerts to a webhook endpoint.
    Useful for Slack notifications, PagerDuty, etc.
    """
    import urllib.request

    def handler(alert: DriftAlert):
        payload = {
            "text": f"🚨 Drift Alert [{alert.severity.upper()}]: {alert.tool_name} @ {alert.server_id}",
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
            logger.warning(f"Webhook delivery failed: {e}")

    return handler
