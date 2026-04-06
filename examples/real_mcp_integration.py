"""
Real MCP Server Integration Example
====================================

This script shows how to connect Drift Sentinel to REAL MCP servers.
Three practical examples:

  1. Filesystem MCP server (npx @modelcontextprotocol/server-filesystem)
  2. Any stdio-based MCP server
  3. Manual ingestion via HTTP API (for servers you can't wrap directly)

Requirements:
    pip install "drift-sentinel[all]" mcp
    npm install -g @modelcontextprotocol/server-filesystem  (for example 1)
"""

import asyncio
import logging
import os

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from drift_sentinel import DriftDetector, MCPDriftMiddleware

# Show drift alerts in console
logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")


# =====================================================================
# EXAMPLE 1: Filesystem MCP Server
# =====================================================================
# This connects to the official filesystem MCP server and monitors
# every tool call for semantic drift.
#
# Why would a filesystem server drift? Think about:
#   - OS updates changing ls output format
#   - Filesystem server version upgrade changing response schema
#   - Mounting a different filesystem (S3 vs local) that returns
#     differently structured metadata

async def example_filesystem_server():
    """Connect to a real filesystem MCP server and monitor tool output."""

    # --- Step 1: Create the drift detector ---
    detector = DriftDetector(
        db_path="/tmp/drift_filesystem_demo.db",
        baseline_window=50,
        detection_window=10,
        min_baseline_samples=8,
    )

    # --- Step 2: Create the middleware ---
    middleware = MCPDriftMiddleware(
        detector,
        async_analysis=False,  # sync so we see results immediately in this demo
        log_all_responses=True,
    )

    # --- Step 3: Connect to the MCP server ---
    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # --- Step 4: Wrap the session ---
            wrapped = middleware.wrap_client(session, "filesystem-mcp")

            # List available tools
            tools = await session.list_tools()
            print(f"\nAvailable tools: {[t.name for t in tools.tools]}")

            # --- Step 5: Make repeated tool calls (builds baseline) ---
            print("\n--- Building baseline (reading /tmp repeatedly) ---")
            for i in range(12):
                result = await wrapped.call_tool(
                    name="list_directory",
                    arguments={"path": "/tmp"},
                )
                # Result is a real CallToolResult — middleware extracts .content[*].text
                print(f"  Call {i+1}: got {len(result.content)} content blocks")

            # --- Step 6: Check status ---
            print("\n--- Tool status ---")
            for s in detector.get_tool_status():
                print(f"  {s['tool_name']}: severity={s['last_severity']}, "
                      f"PSI={s['last_psi']:.3f}, cos={s['last_drift_score']:.3f}")

            print(f"\nMiddleware stats: {middleware.stats}")


# =====================================================================
# EXAMPLE 2: Generic stdio MCP server
# =====================================================================
# Replace the command/args with ANY MCP server you have.
# This is the general pattern.

async def example_any_mcp_server(command: str, args: list[str], server_id: str):
    """
    Generic pattern: connect to any stdio MCP server with drift monitoring.

    Usage:
        await example_any_mcp_server(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-github"],
            server_id="github-mcp",
        )
    """
    detector = DriftDetector(db_path=f"/tmp/drift_{server_id}.db")

    # Custom alert handler — send to your own system
    def on_alert(alert):
        print(f"\n{'='*50}")
        print(f"  DRIFT DETECTED on {alert.tool_name} @ {server_id}")
        print(f"  Severity: {alert.severity}")
        print(f"  PSI: {alert.psi_score:.4f}  Cosine: {alert.drift_score:.4f}")
        print(f"{'='*50}\n")
        # In production, you'd do:
        # send_to_slack(alert)
        # pagerduty.trigger(alert)
        # datadog.metric("drift.psi", alert.psi_score, tags=[f"tool:{alert.tool_name}"])

    middleware = MCPDriftMiddleware(detector, on_alert=on_alert)

    server_params = StdioServerParameters(command=command, args=args)

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            wrapped = middleware.wrap_client(session, server_id)

            # Now use `wrapped` exactly like `session` in your agent code.
            # Every call_tool() is automatically monitored.
            tools = await session.list_tools()
            print(f"Connected to {server_id}, tools: {[t.name for t in tools.tools]}")

            # Return the wrapped session for use in your agent loop
            return wrapped


# =====================================================================
# EXAMPLE 3: Monitor without wrapping (HTTP ingestion)
# =====================================================================
# If you can't wrap the MCP client (e.g., it's in a different process,
# or you're using Claude Desktop), you can POST tool outputs directly
# to the dashboard API.

def example_http_ingestion():
    """
    Send tool outputs to Drift Sentinel via HTTP.

    First, start the dashboard:
        drift-sentinel-dashboard

    Then POST from your agent/proxy/logging pipeline:
    """
    import urllib.request
    import json

    # Simulate what your agent proxy would do
    tool_outputs = [
        {
            "tool_name": "get_thread_replies",
            "server_id": "slack-mcp-server",
            "content": json.dumps({
                "channel": "general",
                "ts": "1700000001.000",
                "reply_count": 3,
                "text": "Team standup complete"
            }),
        },
        # ... more outputs from your agent's tool calls
    ]

    for output in tool_outputs:
        data = json.dumps(output).encode()
        req = urllib.request.Request(
            "http://localhost:8765/api/ingest",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=5)
            result = json.loads(resp.read())
            print(f"Ingested {output['tool_name']}: {result}")
        except Exception as e:
            print(f"Error (is dashboard running?): {e}")


# =====================================================================
# EXAMPLE 4: Integration with an existing agent loop
# =====================================================================
# This shows how you'd integrate Drift Sentinel into an agent that
# already uses MCP sessions.

async def example_agent_loop():
    """
    Minimal agent loop showing where Drift Sentinel plugs in.
    This is pseudo-code for the pattern — replace with your real agent.
    """
    detector = DriftDetector(db_path="/tmp/drift_agent.db")
    middleware = MCPDriftMiddleware(detector)

    # Your agent already connects to MCP servers:
    servers = {
        # "slack": StdioServerParameters(command="npx", args=["-y", "@anthropic/slack-mcp"]),
        # "github": StdioServerParameters(command="npx", args=["-y", "@modelcontextprotocol/server-github"]),
        # "postgres": StdioServerParameters(command="npx", args=["-y", "@modelcontextprotocol/server-postgres"]),
    }

    # For each server, wrap the session:
    # async with stdio_client(params) as (read, write):
    #     async with ClientSession(read, write) as session:
    #         await session.initialize()
    #
    #         # THIS IS THE ONLY LINE YOU ADD:
    #         wrapped = middleware.wrap_client(session, server_id)
    #
    #         # Then use `wrapped` instead of `session` in your agent loop:
    #         while task := get_next_task():
    #             result = await wrapped.call_tool(name=task.tool, arguments=task.args)
    #             # ^ Drift analysis happens automatically in background
    #             process_result(result)

    print("See the code comments for the integration pattern.")
    print("The only change to your existing code: wrap the session.")
    print("  wrapped = middleware.wrap_client(session, 'server-name')")
    print("  # Then use `wrapped` instead of `session`")


# =====================================================================

if __name__ == "__main__":
    import sys

    examples = {
        "filesystem": example_filesystem_server,
        "http": lambda: example_http_ingestion(),
        "agent": example_agent_loop,
    }

    if len(sys.argv) < 2 or sys.argv[1] not in examples:
        print("Usage: python examples/real_mcp_integration.py <example>")
        print()
        print("Available examples:")
        print("  filesystem  — Connect to filesystem MCP server (needs npx)")
        print("  http        — POST tool outputs to dashboard API")
        print("  agent       — Shows integration pattern for existing agents")
        sys.exit(1)

    example = examples[sys.argv[1]]
    if asyncio.iscoroutinefunction(example):
        asyncio.run(example())
    else:
        example()
