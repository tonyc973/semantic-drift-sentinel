"""
Drift Sentinel - Semantic Drift Detection for MCP Agent Tool Chains

Monitors tool output drift in AI agent pipelines using embedding-based
statistical analysis (PSI + cosine distance).
"""

from drift_sentinel.core.drift_engine import (
    DriftDetector,
    DriftAlert,
    ToolResponse,
    ToolBaseline,
    EmbeddingEngine,
    calculate_psi,
    cosine_drift_score,
)
from drift_sentinel.core.schema_diff import (
    SchemaTracker,
    SchemaDiff,
    FieldChange,
    extract_schema,
    diff_schemas,
)
from drift_sentinel.middleware.mcp_interceptor import (
    MCPDriftMiddleware,
    WrappedMCPClient,
    create_alert_webhook_forwarder,
)
from drift_sentinel.middleware.async_streaming import (
    AsyncStreamingInterceptor,
)

__version__ = "0.1.0"

__all__ = [
    "DriftDetector",
    "DriftAlert",
    "ToolResponse",
    "ToolBaseline",
    "EmbeddingEngine",
    "MCPDriftMiddleware",
    "WrappedMCPClient",
    "AsyncStreamingInterceptor",
    "SchemaTracker",
    "SchemaDiff",
    "FieldChange",
    "extract_schema",
    "diff_schemas",
    "calculate_psi",
    "cosine_drift_score",
    "create_alert_webhook_forwarder",
]
