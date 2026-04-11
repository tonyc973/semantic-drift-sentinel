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

from drift_sentinel.core.schema_diff import SchemaTracker, SchemaDiff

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
                 enable_schema_diff: bool = True):

        self.db_path = db_path
        self.baseline_window = baseline_window
        self.detection_window = detection_window
        self.min_baseline_samples = min_baseline_samples
        self.enable_schema_diff = enable_schema_diff

        self.embedder = EmbeddingEngine(embedding_model)
        self.schema_tracker = SchemaTracker(
            min_observations=min_baseline_samples,
        ) if enable_schema_diff else None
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

        Runs two complementary detection strategies:
          1. Embedding-based (PSI + cosine) — catches semantic drift
          2. Schema-based (structural diff) — catches shape changes
        Either can trigger an alert independently.
        """
        key = self._tool_key(response.tool_name, response.server_id)

        # --- Schema-level structural diffing ---
        schema_diff: Optional[SchemaDiff] = None
        if self.schema_tracker is not None:
            schema_diff = self.schema_tracker.observe(key, response.content)

        # --- Embedding-based detection ---
        embedding = self.embedder.embed(response.content)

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
            # Even without embedding baseline, schema diff alone can trigger alert
            if schema_diff and schema_diff.has_changes:
                return self._build_alert(
                    response, psi=0.0, cosine=0.0,
                    severity=schema_diff.severity,
                    baseline_size=0, schema_diff=schema_diff,
                )
            return None  # not enough data yet

        baseline_embs, _ = baseline_data
        baseline_arr = np.array(baseline_embs)

        # Need enough recent data for embedding detection
        if n < self.detection_window:
            # But schema diff can still fire early
            if schema_diff and schema_diff.has_changes:
                return self._build_alert(
                    response, psi=0.0, cosine=0.0,
                    severity=schema_diff.severity,
                    baseline_size=len(baseline_embs), schema_diff=schema_diff,
                )
            return None

        recent_arr = np.array(window[-self.detection_window:])

        # Calculate embedding drift metrics
        psi = calculate_psi(baseline_arr, recent_arr)
        cosine = cosine_drift_score(baseline_arr, recent_arr)
        embedding_severity = self._determine_severity(psi, cosine)

        # Combine severities: take the worse of embedding vs schema
        schema_severity = schema_diff.severity if schema_diff else "none"
        severity = self._worse_severity(embedding_severity, schema_severity)

        if severity == "none":
            return None

        return self._build_alert(
            response, psi=psi, cosine=cosine,
            severity=severity, baseline_size=len(baseline_embs),
            schema_diff=schema_diff,
        )

    _SEVERITY_ORDER = ["none", "low", "medium", "high", "critical"]

    def _worse_severity(self, a: str, b: str) -> str:
        """Return the more severe of two severity levels."""
        return a if self._SEVERITY_ORDER.index(a) >= self._SEVERITY_ORDER.index(b) else b

    def _build_alert(self, response: ToolResponse, psi: float, cosine: float,
                     severity: str, baseline_size: int,
                     schema_diff: Optional[SchemaDiff] = None) -> DriftAlert:
        """Construct, store, and return a DriftAlert."""
        details: dict = {
            "psi": round(psi, 4),
            "cosine_distance": round(cosine, 4),
            "baseline_samples": baseline_size,
            "detection_window": self.detection_window,
        }
        if schema_diff and schema_diff.has_changes:
            details["schema_diff"] = {
                "summary": schema_diff.summary,
                "severity": schema_diff.severity,
                "added": [c.path for c in schema_diff.added_fields],
                "removed": [c.path for c in schema_diff.removed_fields],
                "type_changed": [
                    {"path": c.path, "from": c.baseline_type, "to": c.observed_type}
                    for c in schema_diff.type_changes
                ],
                "possible_renames": [
                    {"from": c.rename_from, "to": c.path, "confidence": c.confidence}
                    for c in schema_diff.possible_renames
                ],
            }

        alert = DriftAlert(
            tool_name=response.tool_name,
            server_id=response.server_id,
            drift_score=cosine,
            psi_score=psi,
            severity=severity,
            timestamp=time.time(),
            baseline_size=baseline_size,
            window_size=self.detection_window,
            details=details,
        )
        self._alerts.append(alert)
        key = self._tool_key(response.tool_name, response.server_id)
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
        # Also reset the schema baseline so it re-learns the new structure
        if self.schema_tracker is not None:
            self.schema_tracker.reset_baseline(key)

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
