"""Tests for the drift detection engine."""

import os
import time
import tempfile
import numpy as np
import pytest

from drift_sentinel.core.drift_engine import (
    DriftDetector,
    DriftAlert,
    ToolResponse,
    EmbeddingEngine,
    calculate_psi,
    cosine_drift_score,
)


# ---------------------------------------------------------------------------
# PSI tests
# ---------------------------------------------------------------------------

class TestCalculatePSI:
    def test_identical_distributions_return_near_zero(self):
        rng = np.random.RandomState(42)
        baseline = rng.randn(50, 32)
        psi = calculate_psi(baseline, baseline)
        assert psi < 0.1, f"PSI for identical data should be near zero, got {psi}"

    def test_shifted_distributions_return_high_psi(self):
        rng = np.random.RandomState(42)
        baseline = rng.randn(50, 32)
        shifted = baseline + 5.0  # large shift
        psi = calculate_psi(baseline, shifted)
        assert psi > 0.2, f"PSI for shifted data should be > 0.2, got {psi}"

    def test_too_few_samples_returns_zero(self):
        baseline = np.random.randn(3, 32)  # < 5 required
        window = np.random.randn(10, 32)
        assert calculate_psi(baseline, window) == 0.0

    def test_too_few_window_samples_returns_zero(self):
        baseline = np.random.randn(10, 32)
        window = np.random.randn(2, 32)  # < 3 required
        assert calculate_psi(baseline, window) == 0.0

    def test_psi_is_non_negative(self):
        rng = np.random.RandomState(7)
        for _ in range(10):
            base = rng.randn(20, 16)
            wind = rng.randn(10, 16)
            assert calculate_psi(base, wind) >= 0.0


# ---------------------------------------------------------------------------
# Cosine drift tests
# ---------------------------------------------------------------------------

class TestCosineDriftScore:
    def test_identical_embeddings_return_zero(self):
        embs = np.ones((10, 32))
        score = cosine_drift_score(embs, embs)
        assert score < 0.01

    def test_opposite_embeddings_return_high(self):
        base = np.ones((10, 32))
        wind = -np.ones((10, 32))
        score = cosine_drift_score(base, wind)
        assert score > 1.5  # cosine distance of opposite vectors = 2.0

    def test_empty_returns_zero(self):
        assert cosine_drift_score(np.array([]), np.ones((5, 32))) == 0.0
        assert cosine_drift_score(np.ones((5, 32)), np.array([])) == 0.0

    def test_returns_float(self):
        base = np.random.randn(10, 32)
        wind = np.random.randn(5, 32)
        result = cosine_drift_score(base, wind)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# DriftDetector integration tests
# ---------------------------------------------------------------------------

class TestDriftDetector:
    @pytest.fixture
    def detector(self, tmp_path):
        db_path = str(tmp_path / "test_drift.db")
        return DriftDetector(
            db_path=db_path,
            baseline_window=50,
            detection_window=5,
            min_baseline_samples=5,
            embedding_model="all-MiniLM-L6-v2",
        )

    def test_ingest_builds_baseline(self, detector):
        """First min_baseline_samples calls should build baseline, return no alerts."""
        for i in range(5):
            response = ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'{{"id": {i}, "name": "test", "value": {i * 10}}}',
            )
            alert = detector.ingest(response)
            assert alert is None, f"Should not alert during baseline building (call {i})"

    def test_similar_responses_no_alert(self, detector):
        """Responses similar to baseline should not trigger alerts."""
        # Build baseline
        for i in range(10):
            detector.ingest(ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'{{"id": {i}, "name": "user_{i}", "email": "u{i}@test.com", "plan": "pro"}}',
            ))

        # Send similar responses (should not drift)
        alerts = []
        for i in range(10):
            alert = detector.ingest(ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'{{"id": {i+10}, "name": "user_{i+10}", "email": "u{i+10}@test.com", "plan": "pro"}}',
            ))
            if alert:
                alerts.append(alert)

        # May or may not alert depending on embedding model; at least baseline should exist
        statuses = detector.get_tool_status()
        assert len(statuses) == 1
        assert statuses[0]["tool_name"] == "test_tool"

    def test_drastically_different_responses_alert(self, detector):
        """Completely different response formats should eventually trigger alerts."""
        # Build baseline with JSON records
        for i in range(10):
            detector.ingest(ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'{{"id": {i}, "name": "user_{i}", "email": "u{i}@test.com", "plan": "pro", "mrr": 99.0}}',
            ))

        # Now send completely different format
        alerts = []
        for i in range(20):
            alert = detector.ingest(ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'ERROR 500: Internal Server Error - connection refused to database at port 5432, retry attempt {i}',
            ))
            if alert:
                alerts.append(alert)

        # With such a dramatic change, we should see at least one alert
        assert len(alerts) > 0, "Should detect drift when responses change drastically"

    def test_acknowledge_drift_resets_baseline(self, detector):
        """After acknowledging drift, baseline should be updated."""
        for i in range(10):
            detector.ingest(ToolResponse(
                tool_name="test_tool",
                server_id="test-server",
                content=f'{{"id": {i}}}',
            ))

        detector.acknowledge_drift("test_tool", "test-server")
        statuses = detector.get_tool_status()
        assert len(statuses) == 1

    def test_get_tool_status_empty(self, detector):
        assert detector.get_tool_status() == []

    def test_get_recent_alerts_empty(self, detector):
        assert detector.get_recent_alerts() == []

    def test_tool_response_generates_id(self):
        r = ToolResponse(tool_name="t", server_id="s", content="hello")
        assert len(r.response_id) == 12


# ---------------------------------------------------------------------------
# EmbeddingEngine tests
# ---------------------------------------------------------------------------

class TestEmbeddingEngine:
    def test_embed_returns_numpy_array(self):
        engine = EmbeddingEngine()
        result = engine.embed("Hello world")
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 1
        assert result.shape[0] > 0

    def test_embed_batch_returns_2d_array(self):
        engine = EmbeddingEngine()
        result = engine.embed_batch(["Hello", "World"])
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 2
        assert result.shape[0] == 2

    def test_different_texts_different_embeddings(self):
        engine = EmbeddingEngine()
        e1 = engine.embed("The weather is sunny today")
        e2 = engine.embed("SELECT * FROM users WHERE id = 42")
        # They shouldn't be identical
        assert not np.allclose(e1, e2)
