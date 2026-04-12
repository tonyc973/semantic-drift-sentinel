"""
Semantic Drift Detection Engine
Core logic: embeddings, PSI calculation, cosine drift scoring
"""

import numpy as np
import json
import time
import hashlib
import logging
from datetime import datetime, timedelta
from typing import Optional
from dataclasses import dataclass, field, asdict
from collections import deque
import sqlite3
import os

logger = logging.getLogger("drift_sentinel.engine")

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ToolResponse:
    tool_name: str
    server_id: str
    content: str
    timestamp: float = field(default_factory=time.time)
    response_id: str = field(default="")

    def __post_init__(self):
        if not self.response_id:
            raw = f"{self.tool_name}:{self.content}:{self.timestamp}"
            self.response_id = hashlib.md5(raw.encode()).hexdigest()[:12]


@dataclass
class DriftAlert:
    tool_name: str
    server_id: str
    drift_score: float          # 0-1 cosine distance from baseline centroid
    psi_score: float            # Population Stability Index
    severity: str               # "low" | "medium" | "high" | "critical"
    timestamp: float
    baseline_size: int
    window_size: int
    details: dict = field(default_factory=dict)

    @property
    def severity_color(self) -> str:
        colors = {"low": "\U0001f7e1", "medium": "\U0001f7e0", "high": "\U0001f534", "critical": "\U0001f480"}
        return colors[self.severity]


@dataclass
class ToolBaseline:
    tool_name: str
    server_id: str
    embeddings: list            # list of np arrays serialized as lists
    created_at: float
    updated_at: float
    sample_count: int
    acknowledged_drift_at: Optional[float] = None


# ---------------------------------------------------------------------------
# Embedding engine (uses sentence-transformers if available, else TF-IDF fallback)
# ---------------------------------------------------------------------------

class EmbeddingEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._vectorizer = None
        self._use_sbert: bool = False
        self._embedding_dim: int = 384
        self._init_model()

    def _init_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._use_sbert = True
            self._embedding_dim = self._model.get_sentence_embedding_dimension()
            logger.info("Using Sentence-BERT: %s (dim=%d)", self.model_name, self._embedding_dim)
        except ImportError:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(max_features=256, ngram_range=(1, 2))
            self._svd = None
            self._fitted = False
            self._use_sbert = False
            self._embedding_dim = 32
            logger.warning(
                "sentence-transformers not installed, falling back to TF-IDF + SVD. "
                "Install sentence-transformers for production use."
            )

    def embed(self, text: str) -> np.ndarray:
        if self._use_sbert:
            return self._model.encode([text], show_progress_bar=False)[0]
        else:
            # TF-IDF + SVD fallback
            from sklearn.decomposition import TruncatedSVD
            if not self._fitted:
                self._vectorizer.fit([text])
                tfidf = self._vectorizer.transform([text]).toarray()
                n_features = tfidf.shape[1]
                n_components = min(32, max(1, n_features - 1))
                self._svd = TruncatedSVD(n_components=n_components)
                self._svd.fit(tfidf)
                self._fitted = True
                self._embedding_dim = n_components
                return self._svd.transform(tfidf)[0]
            tfidf = self._vectorizer.transform([text]).toarray()
            try:
                return self._svd.transform(tfidf)[0]
            except Exception:
                logger.warning(
                    "TF-IDF embedding failed for text (len=%d), returning zero vector", len(text)
                )
                return np.zeros(self._embedding_dim)

    def embed_batch(self, texts: list) -> np.ndarray:
        if self._use_sbert:
            return self._model.encode(texts, show_progress_bar=False)
        else:
            return np.array([self.embed(t) for t in texts])


# ---------------------------------------------------------------------------
# Embedding Registry — per-tool model selection with shared model caching
# ---------------------------------------------------------------------------

class EmbeddingRegistry:
    """
    Manages per-tool embedding model assignment.

    Models are loaded lazily and cached — if multiple tools use the same model,
    only one copy is loaded into memory.

    Usage:
        registry = EmbeddingRegistry(default_model="all-MiniLM-L6-v2")

        # Assign domain-specific models to specific tools
        registry.set_model("github-mcp::list_issues", "all-MiniLM-L6-v2")
        registry.set_model("postgres-mcp::query_users", "all-mpnet-base-v2")

        # Match by server (all tools on a server) or by pattern
        registry.set_model("slack-mcp::*", "paraphrase-MiniLM-L3-v2")

        # Get the right embedder for a tool
        embedder = registry.get_embedder("slack-mcp::get_threads")
        # -> returns the paraphrase-MiniLM-L3-v2 engine (matched via wildcard)

    Parameters
    ----------
    default_model : str
        The model used for any tool without a specific assignment.
    tool_model_map : dict, optional
        Initial mapping of tool keys or patterns to model names.
        Keys can be:
          - Exact: "server_id::tool_name"
          - Server wildcard: "server_id::*"
          - Tool wildcard: "*::tool_name"
    """

    def __init__(self,
                 default_model: str = "all-MiniLM-L6-v2",
                 tool_model_map: Optional[dict[str, str]] = None):
        self.default_model = default_model
        self._tool_model_map: dict[str, str] = dict(tool_model_map or {})
        self._cache: dict[str, EmbeddingEngine] = {}
        # Resolved cache: tool_key -> model_name (avoids re-matching patterns)
        self._resolved: dict[str, str] = {}

    def set_model(self, tool_key_or_pattern: str, model_name: str) -> None:
        """
        Assign a model to a tool key or pattern.

        Patterns:
          - "server_id::tool_name" — exact match
          - "server_id::*"         — all tools on a server
          - "*::tool_name"         — a tool name across all servers
        """
        self._tool_model_map[tool_key_or_pattern] = model_name
        # Invalidate resolved cache for entries that might be affected
        self._resolved.clear()

    def remove_model(self, tool_key_or_pattern: str) -> None:
        """Remove a model assignment."""
        self._tool_model_map.pop(tool_key_or_pattern, None)
        self._resolved.clear()

    def resolve_model(self, tool_key: str) -> str:
        """
        Resolve which model a tool_key should use.

        Priority:
          1. Exact match: "server_id::tool_name"
          2. Server wildcard: "server_id::*"
          3. Tool wildcard: "*::tool_name"
          4. Default model
        """
        if tool_key in self._resolved:
            return self._resolved[tool_key]

        model = self._match(tool_key)
        self._resolved[tool_key] = model
        return model

    def _match(self, tool_key: str) -> str:
        # 1. Exact match
        if tool_key in self._tool_model_map:
            return self._tool_model_map[tool_key]

        # Parse "server_id::tool_name"
        parts = tool_key.split("::", 1)
        if len(parts) == 2:
            server_id, tool_name = parts

            # 2. Server wildcard
            server_pattern = f"{server_id}::*"
            if server_pattern in self._tool_model_map:
                return self._tool_model_map[server_pattern]

            # 3. Tool wildcard
            tool_pattern = f"*::{tool_name}"
            if tool_pattern in self._tool_model_map:
                return self._tool_model_map[tool_pattern]

        # 4. Default
        return self.default_model

    def get_embedder(self, tool_key: str) -> EmbeddingEngine:
        """Get the EmbeddingEngine for a tool key, loading from cache if possible."""
        model_name = self.resolve_model(tool_key)
        if model_name not in self._cache:
            logger.info("Loading embedding model '%s' for %s", model_name, tool_key)
            self._cache[model_name] = EmbeddingEngine(model_name)
        return self._cache[model_name]

    @property
    def loaded_models(self) -> list[str]:
        """Return list of model names currently loaded in memory."""
        return list(self._cache.keys())

    @property
    def assignments(self) -> dict[str, str]:
        """Return a copy of the current tool-to-model assignments."""
        return dict(self._tool_model_map)

    def get_stats(self) -> dict:
        """Return registry statistics."""
        return {
            "default_model": self.default_model,
            "assignments": len(self._tool_model_map),
            "models_loaded": len(self._cache),
            "loaded_models": self.loaded_models,
            "resolved_cache_size": len(self._resolved),
        }


# ---------------------------------------------------------------------------
# PSI Calculator
# ---------------------------------------------------------------------------

def calculate_psi(baseline_embeddings: np.ndarray,
                  window_embeddings: np.ndarray,
                  n_bins: int = 10) -> float:
    """
    Population Stability Index on the first principal component of embeddings.
    PSI < 0.1  -> stable
    PSI 0.1-0.2 -> moderate drift
    PSI > 0.2  -> significant drift
    """
    if len(baseline_embeddings) < 5 or len(window_embeddings) < 3:
        return 0.0

    # Project to 1D via PCA for PSI calculation
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=1)
        combined = np.vstack([baseline_embeddings, window_embeddings])
        pca.fit(combined)
        base_proj = pca.transform(baseline_embeddings).flatten()
        wind_proj = pca.transform(window_embeddings).flatten()
    except Exception:
        # fallback: use first dimension
        base_proj = baseline_embeddings[:, 0]
        wind_proj = window_embeddings[:, 0]

    # Bin boundaries from baseline
    min_val = min(base_proj.min(), wind_proj.min()) - 1e-9
    max_val = max(base_proj.max(), wind_proj.max()) + 1e-9
    bins = np.linspace(min_val, max_val, n_bins + 1)

    base_counts, _ = np.histogram(base_proj, bins=bins)
    wind_counts, _ = np.histogram(wind_proj, bins=bins)

    base_pct = (base_counts + 0.5) / (len(base_proj) + 0.5 * n_bins)
    wind_pct = (wind_counts + 0.5) / (len(wind_proj) + 0.5 * n_bins)

    psi = np.sum((wind_pct - base_pct) * np.log(wind_pct / base_pct))
    return float(np.abs(psi))


def cosine_drift_score(baseline_embeddings: np.ndarray,
                       window_embeddings: np.ndarray) -> float:
    """
    Average cosine distance from baseline centroid to window centroid.
    Returns value in [0, 1] -- higher = more drift.
    """
    if len(baseline_embeddings) == 0 or len(window_embeddings) == 0:
        return 0.0

    base_centroid = baseline_embeddings.mean(axis=0)
    wind_centroid = window_embeddings.mean(axis=0)

    norm_b = np.linalg.norm(base_centroid)
    norm_w = np.linalg.norm(wind_centroid)
    if norm_b == 0 or norm_w == 0:
        return 0.0

    cosine_sim = np.dot(base_centroid, wind_centroid) / (norm_b * norm_w)
    return float(1.0 - np.clip(cosine_sim, -1, 1))


# ---------------------------------------------------------------------------
# Drift Detector -- main class
# ---------------------------------------------------------------------------

class DriftDetector:
    SEVERITY_THRESHOLDS = {
        # (psi_threshold, cosine_threshold) -> severity
        "critical": (0.5, 0.4),
        "high":     (0.3, 0.25),
        "medium":   (0.15, 0.12),
        "low":      (0.05, 0.05),
    }

    def __init__(self,
                 db_path: str = "drift_baselines.db",
                 baseline_window: int = 50,
                 detection_window: int = 20,
                 min_baseline_samples: int = 10,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 tool_model_map: Optional[dict[str, str]] = None):
        """
        Parameters
        ----------
        embedding_model : str
            Default SBERT model for all tools.
        tool_model_map : dict, optional
            Per-tool or per-server model overrides. Keys can be:
              - "server_id::tool_name" (exact)
              - "server_id::*" (all tools on a server)
              - "*::tool_name" (a tool across all servers)

            Example:
                tool_model_map={
                    "github-mcp::*": "all-mpnet-base-v2",
                    "postgres-mcp::query_users": "all-MiniLM-L12-v2",
                }
        """
        self.db_path = db_path
        self.baseline_window = baseline_window
        self.detection_window = detection_window
        self.min_baseline_samples = min_baseline_samples

        self.embedding_registry = EmbeddingRegistry(
            default_model=embedding_model,
            tool_model_map=tool_model_map,
        )
        # Keep .embedder as the default for backward compatibility
        self.embedder = self.embedding_registry.get_embedder("__default__")
        self._recent_embeddings: dict[str, deque] = {}  # key -> deque of np arrays
        self._alerts: list[DriftAlert] = []
        self._init_db()

    def _tool_key(self, tool_name: str, server_id: str) -> str:
        return f"{server_id}::{tool_name}"

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS baselines (
                tool_key TEXT PRIMARY KEY,
                tool_name TEXT,
                server_id TEXT,
                embeddings_json TEXT,
                created_at REAL,
                updated_at REAL,
                sample_count INTEGER,
                acknowledged_drift_at REAL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_key TEXT,
                tool_name TEXT,
                server_id TEXT,
                drift_score REAL,
                psi_score REAL,
                severity TEXT,
                timestamp REAL,
                baseline_size INTEGER,
                window_size INTEGER,
                details_json TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_key TEXT,
                response_id TEXT,
                content_snippet TEXT,
                timestamp REAL,
                embedding_json TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _save_baseline(self, key: str, tool_name: str, server_id: str,
                       embeddings: list, created_at: float):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            INSERT OR REPLACE INTO baselines
            (tool_key, tool_name, server_id, embeddings_json, created_at, updated_at, sample_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (key, tool_name, server_id,
              json.dumps([e.tolist() for e in embeddings]),
              created_at, time.time(), len(embeddings)))
        conn.commit()
        conn.close()

    def _load_baseline(self, key: str) -> Optional[tuple]:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        row = c.execute("SELECT * FROM baselines WHERE tool_key=?", (key,)).fetchone()
        conn.close()
        if row:
            embs = [np.array(e) for e in json.loads(row[3])]
            return embs, row[4]  # embeddings, created_at
        return None

    def _save_alert(self, alert: DriftAlert, key: str):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            INSERT INTO alerts
            (tool_key, tool_name, server_id, drift_score, psi_score, severity,
             timestamp, baseline_size, window_size, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (key, alert.tool_name, alert.server_id, alert.drift_score,
              alert.psi_score, alert.severity, alert.timestamp,
              alert.baseline_size, alert.window_size, json.dumps(alert.details)))
        conn.commit()
        conn.close()

    def _determine_severity(self, psi: float, cosine: float) -> str:
        if psi >= self.SEVERITY_THRESHOLDS["critical"][0] or cosine >= self.SEVERITY_THRESHOLDS["critical"][1]:
            return "critical"
        elif psi >= self.SEVERITY_THRESHOLDS["high"][0] or cosine >= self.SEVERITY_THRESHOLDS["high"][1]:
            return "high"
        elif psi >= self.SEVERITY_THRESHOLDS["medium"][0] or cosine >= self.SEVERITY_THRESHOLDS["medium"][1]:
            return "medium"
        elif psi >= self.SEVERITY_THRESHOLDS["low"][0] or cosine >= self.SEVERITY_THRESHOLDS["low"][1]:
            return "low"
        return "none"

    def ingest(self, response: ToolResponse) -> Optional[DriftAlert]:
        """
        Main entry point. Call this for every tool response.
        Returns a DriftAlert if drift is detected, else None.
        """
        key = self._tool_key(response.tool_name, response.server_id)

        # Embed the response (using per-tool model if configured)
        embedder = self.embedding_registry.get_embedder(key)
        embedding = embedder.embed(response.content)

        # Store in memory window
        if key not in self._recent_embeddings:
            self._recent_embeddings[key] = deque(maxlen=self.baseline_window)
        self._recent_embeddings[key].append(embedding)

        # Persist response snippet
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO responses (tool_key, response_id, content_snippet, timestamp, embedding_json)
            VALUES (?, ?, ?, ?, ?)
        """, (key, response.response_id, response.content[:200],
              response.timestamp, json.dumps(embedding.tolist())))
        conn.commit()
        conn.close()

        window = list(self._recent_embeddings[key])
        n = len(window)

        # Build baseline if we don't have one yet
        baseline_data = self._load_baseline(key)
        if baseline_data is None:
            if n >= self.min_baseline_samples:
                self._save_baseline(key, response.tool_name, response.server_id,
                                    window[:self.min_baseline_samples], time.time())
            return None  # not enough data yet

        baseline_embs, _ = baseline_data
        baseline_arr = np.array(baseline_embs)

        # Need enough recent data for detection
        if n < self.detection_window:
            return None

        recent_arr = np.array(window[-self.detection_window:])

        # Calculate drift metrics
        psi = calculate_psi(baseline_arr, recent_arr)
        cosine = cosine_drift_score(baseline_arr, recent_arr)
        severity = self._determine_severity(psi, cosine)

        if severity == "none":
            return None

        alert = DriftAlert(
            tool_name=response.tool_name,
            server_id=response.server_id,
            drift_score=cosine,
            psi_score=psi,
            severity=severity,
            timestamp=time.time(),
            baseline_size=len(baseline_embs),
            window_size=self.detection_window,
            details={
                "psi": round(psi, 4),
                "cosine_distance": round(cosine, 4),
                "baseline_samples": len(baseline_embs),
                "detection_window": self.detection_window,
            }
        )
        self._alerts.append(alert)
        self._save_alert(alert, key)
        return alert

    def acknowledge_drift(self, tool_name: str, server_id: str):
        """Reset baseline to current distribution after operator review."""
        key = self._tool_key(tool_name, server_id)
        window = list(self._recent_embeddings.get(key, []))
        if window:
            self._save_baseline(key, tool_name, server_id, window, time.time())
            conn = sqlite3.connect(self.db_path)
            conn.execute("UPDATE baselines SET acknowledged_drift_at=? WHERE tool_key=?",
                        (time.time(), key))
            conn.commit()
            conn.close()

    def get_tool_status(self) -> list[dict]:
        """Return status summary for all monitored tools."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        baselines = c.execute("SELECT tool_name, server_id, sample_count, updated_at FROM baselines").fetchall()
        conn.close()

        statuses = []
        for tool_name, server_id, sample_count, updated_at in baselines:
            key = self._tool_key(tool_name, server_id)
            recent_alerts = [a for a in self._alerts
                             if a.tool_name == tool_name and a.server_id == server_id]
            last_alert = recent_alerts[-1] if recent_alerts else None

            statuses.append({
                "tool_name": tool_name,
                "server_id": server_id,
                "baseline_samples": sample_count,
                "last_updated": datetime.fromtimestamp(updated_at).strftime("%H:%M:%S"),
                "alert_count": len(recent_alerts),
                "last_severity": last_alert.severity if last_alert else "none",
                "last_drift_score": round(last_alert.drift_score, 3) if last_alert else 0.0,
                "last_psi": round(last_alert.psi_score, 3) if last_alert else 0.0,
            })
        return statuses

    def get_recent_alerts(self, limit: int = 50) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        rows = c.execute("""
            SELECT tool_name, server_id, drift_score, psi_score, severity, timestamp
            FROM alerts ORDER BY timestamp DESC LIMIT ?
        """, (limit,)).fetchall()
        conn.close()
        return [{"tool": r[0], "server": r[1], "drift": round(r[2],3),
                 "psi": round(r[3],3), "severity": r[4],
                 "time": datetime.fromtimestamp(r[5]).strftime("%H:%M:%S")}
                for r in rows]
