# Drift Sentinel 🛰️
### Semantic Drift Detection for MCP Agent Tool Chains

> **The gap it fills:** Existing ML observability tools (Arize, WhyLabs, Galileo) monitor *model output* drift. Nobody monitors *tool output* drift — when the external services your agents depend on silently change. This is that tool.

---

## The Problem

When a Slack MCP server changes thread ordering, or a database server starts returning dates in a different format, or a weather API adds decimal precision — these shifts propagate silently through agent chains causing cascading misinterpretation. No existing tool catches this.

**Concrete failure modes this catches:**

| Scenario | What drifts | Agent failure |
|---|---|---|
| Slack API v2.1 | Thread ordering DESC→ASC, field renames | Agent reads oldest message as latest |
| DB migration | `user_id`→`account_id`, nested `mrr` | Agent extracts wrong field, breaks billing logic |
| Weather API v3 | Nested temperature, added AQI/UV | Agent parses `temp_f` field that no longer exists |
| GitHub API v5 | GraphQL-style responses, wrapped counts | Agent misreads comment count as nested object |

---

## Architecture

```
MCP Client
    │
    ▼
┌───────────────────────┐
│  MCPDriftMiddleware   │  ← Drop-in interceptor (zero latency impact)
│  (mcp_interceptor.py) │
└───────────┬───────────┘
            │  ToolResponse
            ▼
┌───────────────────────┐
│   DriftDetector       │
│   (drift_engine.py)   │
│                       │
│  1. Embed response    │  ← Sentence-BERT all-MiniLM-L6-v2
│     with SBERT        │     (TF-IDF fallback if unavailable)
│                       │
│  2. Maintain rolling  │  ← Per-tool rolling window (configurable)
│     baseline per tool │
│                       │
│  3. Calculate PSI     │  ← Population Stability Index on
│     on embedding      │     1st PCA projection of embeddings
│     distribution      │
│                       │
│  4. Calculate cosine  │  ← Distance between baseline centroid
│     distance from     │     and recent window centroid
│     baseline centroid │
│                       │
│  5. Fire DriftAlert   │  ← Severity: low/medium/high/critical
│     if thresholds     │
│     exceeded          │
└───────────┬───────────┘
            │
            ▼
┌───────────────────────┐
│   SQLite baseline DB  │  ← Persists embeddings, alerts, history
│   (drift_baselines.db)│
└───────────────────────┘
            │
            ▼
┌───────────────────────┐
│   FastAPI Dashboard   │  ← REST API at localhost:8765
│   (api_server.py)     │     + real-time event stream
└───────────────────────┘
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the quickstart demo (no MCP servers needed)
python quickstart.py

# 3. Start the dashboard API
python dashboard/api_server.py
# → Open http://localhost:8765/docs for the API explorer
```

---

## Integration: Wrap Any MCP Client

### Option 1: Wrap a single tool call

```python
from core.drift_engine import DriftDetector
from middleware.mcp_interceptor import MCPDriftMiddleware

detector = DriftDetector(db_path="drift.db")
middleware = MCPDriftMiddleware(detector)

# In your agent loop:
result = await middleware.call_tool(
    server_id="slack-mcp-server",
    tool_name="get_thread_replies",
    arguments={"channel": "general", "limit": 50},
    original_fn=slack_client.call_tool
)
```

### Option 2: Wrap an entire MCP client

```python
wrapped_slack = middleware.wrap_client(slack_mcp_client, "slack-mcp-server")

# Now use wrapped_slack exactly like the original client
result = await wrapped_slack.call_tool("get_thread_replies", {"channel": "general"})
# ↑ Drift analysis happens automatically in background
```

### Option 3: Custom alert handling

```python
def my_alert_handler(alert):
    if alert.severity in ("high", "critical"):
        send_pagerduty_alert(alert.tool_name, alert.drift_score)
    log_to_datadog(alert)

middleware = MCPDriftMiddleware(detector, on_alert=my_alert_handler)
```

### Option 4: Webhook forwarding (Slack, PagerDuty, etc.)

```python
from middleware.mcp_interceptor import create_alert_webhook_forwarder

handler = create_alert_webhook_forwarder("https://hooks.slack.com/services/YOUR/WEBHOOK")
middleware = MCPDriftMiddleware(detector, on_alert=handler)
```

---

## Configuration

```python
detector = DriftDetector(
    db_path="drift.db",          # SQLite path for persistence
    baseline_window=50,           # Rolling baseline size per tool
    detection_window=20,          # Recent responses to compare against baseline
    min_baseline_samples=10,      # Min samples before drift detection starts
    embedding_model="all-MiniLM-L6-v2"  # SBERT model (or swap for domain-specific)
)
```

### Severity thresholds (customize in drift_engine.py)

| Severity | PSI threshold | Cosine threshold |
|---|---|---|
| low | 0.05 | 0.05 |
| medium | 0.15 | 0.12 |
| high | 0.30 | 0.25 |
| critical | 0.50 | 0.40 |

**PSI interpretation:** < 0.1 stable · 0.1–0.2 moderate drift · > 0.2 significant drift

---

## Dashboard API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/tools` | Status of all monitored tools |
| GET | `/api/alerts?limit=50` | Recent drift alerts |
| GET | `/api/timeline` | Time series data for charts |
| GET | `/api/events/recent` | Live event stream |
| POST | `/api/simulation/start` | Start demo simulation |
| POST | `/api/acknowledge/{server}/{tool}` | Reset baseline after review |
| POST | `/api/ingest` | Manual ingestion from real agents |

---

## Roadmap

- [ ] Async streaming interceptor for high-throughput pipelines
- [ ] Schema-level structural diffing (field add/remove detection)  
- [ ] Per-tool embedding model selection (domain-specific)
- [ ] Grafana dashboard template
- [ ] LangChain / LlamaIndex native integration
- [ ] Baseline versioning with rollback
- [ ] Multi-agent coordination drift detection (cross-tool correlation)

---

## Why This Matters

From arXiv:2601.04170 (Agent Stability Index paper): simulations show a **42% reduction in task success rates** from accumulated drift across multi-agent systems. This is the first implementation targeting the specific problem of *tool output* semantic drift rather than model output drift.

---

*Built with Python · Sentence-BERT · PSI · FastAPI · SQLite*
