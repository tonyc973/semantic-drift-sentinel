"""Tests for per-tool embedding model selection via EmbeddingRegistry."""

import json
import pytest
import numpy as np

from drift_sentinel.core.drift_engine import (
    EmbeddingEngine,
    EmbeddingRegistry,
    DriftDetector,
    ToolResponse,
)


# ---------------------------------------------------------------------------
# EmbeddingRegistry — model resolution
# ---------------------------------------------------------------------------

class TestEmbeddingRegistryResolution:
    def test_default_model_when_no_map(self):
        reg = EmbeddingRegistry(default_model="model-A")
        assert reg.resolve_model("any-server::any-tool") == "model-A"

    def test_exact_match(self):
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={"slack-mcp::get_threads": "model-slack"},
        )
        assert reg.resolve_model("slack-mcp::get_threads") == "model-slack"
        assert reg.resolve_model("slack-mcp::other_tool") == "default"

    def test_server_wildcard(self):
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={"github-mcp::*": "model-code"},
        )
        assert reg.resolve_model("github-mcp::list_issues") == "model-code"
        assert reg.resolve_model("github-mcp::search_code") == "model-code"
        assert reg.resolve_model("slack-mcp::get_threads") == "default"

    def test_tool_wildcard(self):
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={"*::query_users": "model-db"},
        )
        assert reg.resolve_model("postgres-mcp::query_users") == "model-db"
        assert reg.resolve_model("mysql-mcp::query_users") == "model-db"
        assert reg.resolve_model("postgres-mcp::query_orders") == "default"

    def test_priority_exact_over_server_wildcard(self):
        """Exact match should win over server wildcard."""
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={
                "slack-mcp::*": "model-general",
                "slack-mcp::get_threads": "model-specific",
            },
        )
        assert reg.resolve_model("slack-mcp::get_threads") == "model-specific"
        assert reg.resolve_model("slack-mcp::list_channels") == "model-general"

    def test_priority_server_wildcard_over_tool_wildcard(self):
        """Server wildcard should win over tool wildcard."""
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={
                "github-mcp::*": "model-github",
                "*::list_issues": "model-issues-global",
            },
        )
        assert reg.resolve_model("github-mcp::list_issues") == "model-github"
        assert reg.resolve_model("jira-mcp::list_issues") == "model-issues-global"

    def test_set_model_dynamic(self):
        reg = EmbeddingRegistry(default_model="default")
        assert reg.resolve_model("slack-mcp::get_threads") == "default"

        reg.set_model("slack-mcp::*", "model-new")
        assert reg.resolve_model("slack-mcp::get_threads") == "model-new"

    def test_remove_model(self):
        reg = EmbeddingRegistry(
            default_model="default",
            tool_model_map={"slack-mcp::*": "model-slack"},
        )
        assert reg.resolve_model("slack-mcp::get_threads") == "model-slack"

        reg.remove_model("slack-mcp::*")
        assert reg.resolve_model("slack-mcp::get_threads") == "default"

    def test_assignments_returns_copy(self):
        mapping = {"a::b": "model-x"}
        reg = EmbeddingRegistry(tool_model_map=mapping)
        assignments = reg.assignments
        assignments["c::d"] = "model-y"  # mutate the copy
        assert "c::d" not in reg.assignments  # original unchanged


# ---------------------------------------------------------------------------
# EmbeddingRegistry — model caching
# ---------------------------------------------------------------------------

class TestEmbeddingRegistryCaching:
    def test_same_model_returns_same_instance(self):
        reg = EmbeddingRegistry(default_model="all-MiniLM-L6-v2")
        e1 = reg.get_embedder("server-a::tool-1")
        e2 = reg.get_embedder("server-b::tool-2")
        # Both use default model, should be the same cached instance
        assert e1 is e2

    def test_different_models_different_instances(self):
        reg = EmbeddingRegistry(
            default_model="all-MiniLM-L6-v2",
            tool_model_map={"special::*": "all-MiniLM-L6-v2"},
            # Same model name, so still same instance
        )
        e1 = reg.get_embedder("default-server::tool")
        e2 = reg.get_embedder("special::tool")
        assert e1 is e2  # same model name = same cached engine

    def test_loaded_models_list(self):
        reg = EmbeddingRegistry(default_model="all-MiniLM-L6-v2")
        assert reg.loaded_models == []  # nothing loaded yet

        reg.get_embedder("server::tool")
        assert "all-MiniLM-L6-v2" in reg.loaded_models

    def test_stats(self):
        reg = EmbeddingRegistry(
            default_model="all-MiniLM-L6-v2",
            tool_model_map={"a::b": "all-MiniLM-L6-v2"},
        )
        stats = reg.get_stats()
        assert stats["default_model"] == "all-MiniLM-L6-v2"
        assert stats["assignments"] == 1
        assert stats["models_loaded"] == 0

        reg.get_embedder("a::b")
        stats = reg.get_stats()
        assert stats["models_loaded"] == 1


# ---------------------------------------------------------------------------
# DriftDetector integration with tool_model_map
# ---------------------------------------------------------------------------

class TestDriftDetectorPerToolModel:
    @pytest.fixture
    def detector_with_map(self, tmp_path):
        return DriftDetector(
            db_path=str(tmp_path / "test.db"),
            baseline_window=50,
            detection_window=5,
            min_baseline_samples=5,
            embedding_model="all-MiniLM-L6-v2",
            tool_model_map={
                # In practice you'd use different models; for testing we use
                # the same one to avoid downloading multiple models in CI
                "special-server::*": "all-MiniLM-L6-v2",
            },
        )

    def test_registry_is_accessible(self, detector_with_map):
        d = detector_with_map
        assert isinstance(d.embedding_registry, EmbeddingRegistry)
        assert d.embedding_registry.resolve_model("special-server::any_tool") == "all-MiniLM-L6-v2"

    def test_backward_compat_embedder_attr(self, detector_with_map):
        """The .embedder attribute should still work for backward compatibility."""
        d = detector_with_map
        assert isinstance(d.embedder, EmbeddingEngine)
        vec = d.embedder.embed("test")
        assert isinstance(vec, np.ndarray)

    def test_ingest_uses_registry(self, detector_with_map):
        """Ingestion should work with per-tool model routing."""
        d = detector_with_map
        for i in range(10):
            alert = d.ingest(ToolResponse(
                tool_name="custom_tool",
                server_id="special-server",
                content=json.dumps({"id": i, "data": f"item_{i}"}),
            ))

        # Baseline should be built
        statuses = d.get_tool_status()
        assert len(statuses) == 1
        assert statuses[0]["tool_name"] == "custom_tool"

    def test_no_tool_model_map_uses_default(self, tmp_path):
        """When no tool_model_map is given, all tools use the default."""
        d = DriftDetector(
            db_path=str(tmp_path / "default.db"),
            min_baseline_samples=5,
            detection_window=5,
        )
        assert d.embedding_registry.resolve_model("any::tool") == "all-MiniLM-L6-v2"

    def test_dynamic_model_assignment(self, detector_with_map):
        """Models can be assigned after construction."""
        d = detector_with_map
        d.embedding_registry.set_model("new-server::*", "all-MiniLM-L6-v2")
        assert d.embedding_registry.resolve_model("new-server::some_tool") == "all-MiniLM-L6-v2"

    def test_multiple_tools_share_cached_model(self, detector_with_map):
        """Tools using the same model should share the engine instance."""
        d = detector_with_map
        e1 = d.embedding_registry.get_embedder("special-server::tool_a")
        e2 = d.embedding_registry.get_embedder("special-server::tool_b")
        assert e1 is e2  # same model name, cached
