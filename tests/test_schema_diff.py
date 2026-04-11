"""Tests for schema-level structural diffing."""

import json
import pytest

from drift_sentinel.core.drift_engine import DriftDetector, ToolResponse
from drift_sentinel.core.schema_diff import (
    extract_schema,
    diff_schemas,
    SchemaTracker,
    SchemaDiff,
    SchemaFingerprint,
    FieldChange,
    _name_similarity,
    _parse_content,
)


# ---------------------------------------------------------------------------
# extract_schema tests
# ---------------------------------------------------------------------------

class TestExtractSchema:
    def test_flat_object(self):
        obj = {"name": "Alice", "age": 30, "active": True}
        schema = extract_schema(obj)
        assert schema["$"] == "object"
        assert schema["$.name"] == "string"
        assert schema["$.age"] == "number"
        assert schema["$.active"] == "boolean"

    def test_nested_object(self):
        obj = {"user": {"name": "Alice", "email": "a@b.com"}, "count": 1}
        schema = extract_schema(obj)
        assert schema["$.user"] == "object"
        assert schema["$.user.name"] == "string"
        assert schema["$.user.email"] == "string"
        assert schema["$.count"] == "number"

    def test_array_with_objects(self):
        obj = {"items": [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}]}
        schema = extract_schema(obj)
        assert schema["$.items"] == "array"
        assert schema["$.items[].id"] == "number"
        assert schema["$.items[].name"] == "string"

    def test_null_value(self):
        obj = {"value": None}
        schema = extract_schema(obj)
        assert schema["$.value"] == "null"

    def test_empty_array(self):
        obj = {"items": []}
        schema = extract_schema(obj)
        assert schema["$.items"] == "array"
        # No element schema for empty array
        assert "$.items[]" not in schema

    def test_deeply_nested(self):
        obj = {"a": {"b": {"c": {"d": "deep"}}}}
        schema = extract_schema(obj)
        assert schema["$.a.b.c.d"] == "string"

    def test_max_depth(self):
        obj = {"a": {"b": {"c": "deep"}}}
        schema = extract_schema(obj, max_depth=2)
        assert "$.a.b" in schema
        # At depth 2, c should be truncated to its type
        assert schema["$.a.b"] == "object"

    def test_scalar_root(self):
        schema = extract_schema("hello")
        assert schema["$"] == "string"

    def test_mixed_types(self):
        obj = {"str": "x", "int": 1, "float": 1.5, "bool": False, "null": None}
        schema = extract_schema(obj)
        assert schema["$.str"] == "string"
        assert schema["$.int"] == "number"
        assert schema["$.float"] == "number"
        assert schema["$.bool"] == "boolean"
        assert schema["$.null"] == "null"


# ---------------------------------------------------------------------------
# diff_schemas tests
# ---------------------------------------------------------------------------

class TestDiffSchemas:
    def test_identical_schemas(self):
        schema = {"$": "object", "$.id": "number", "$.name": "string"}
        diff = diff_schemas(schema, schema)
        assert not diff.has_changes
        assert diff.severity == "none"

    def test_added_fields(self):
        baseline = {"$": "object", "$.id": "number"}
        observed = {"$": "object", "$.id": "number", "$.email": "string"}
        diff = diff_schemas(baseline, observed)
        assert len(diff.added_fields) == 1
        assert diff.added_fields[0].path == "$.email"
        assert diff.added_fields[0].observed_type == "string"

    def test_removed_fields(self):
        baseline = {"$": "object", "$.id": "number", "$.name": "string"}
        observed = {"$": "object", "$.id": "number"}
        diff = diff_schemas(baseline, observed)
        assert len(diff.removed_fields) == 1
        assert diff.removed_fields[0].path == "$.name"
        assert diff.removed_fields[0].is_breaking

    def test_type_changed(self):
        baseline = {"$": "object", "$.count": "number"}
        observed = {"$": "object", "$.count": "string"}
        diff = diff_schemas(baseline, observed)
        assert len(diff.type_changes) == 1
        assert diff.type_changes[0].path == "$.count"
        assert diff.type_changes[0].baseline_type == "number"
        assert diff.type_changes[0].observed_type == "string"
        assert diff.type_changes[0].is_breaking

    def test_field_became_nested(self):
        baseline = {"$": "object", "$.temperature": "number"}
        observed = {"$": "object", "$.temperature": "object",
                    "$.temperature.fahrenheit": "number",
                    "$.temperature.celsius": "number"}
        diff = diff_schemas(baseline, observed)
        # temperature changed from number to object
        assert any(c.change_type == "type_changed" and c.path == "$.temperature"
                   for c in diff.changes)
        # new nested fields added
        assert any(c.change_type == "added" and "fahrenheit" in c.path
                   for c in diff.changes)

    def test_rename_detection(self):
        baseline = {"$": "object", "$.user_id": "string", "$.name": "string"}
        observed = {"$": "object", "$.account_id": "string", "$.name": "string"}
        diff = diff_schemas(baseline, observed)
        # Should detect user_id -> account_id as a possible rename
        renames = diff.possible_renames
        assert len(renames) >= 1
        rename = renames[0]
        assert rename.rename_from == "$.user_id"
        assert rename.path == "$.account_id"

    def test_summary_format(self):
        baseline = {"$": "object", "$.a": "number", "$.b": "string"}
        observed = {"$": "object", "$.a": "string", "$.c": "number"}
        diff = diff_schemas(baseline, observed)
        summary = diff.summary
        assert "type changed" in summary or "removed" in summary or "added" in summary

    def test_severity_scaling(self):
        # No changes
        diff = SchemaDiff(changes=[], baseline_field_count=5, observed_field_count=5)
        assert diff.severity == "none"

        # One added (non-breaking)
        diff = SchemaDiff(
            changes=[FieldChange(change_type="added", path="$.new", observed_type="string")],
            baseline_field_count=5, observed_field_count=6,
        )
        assert diff.severity == "low"

        # One removed (breaking)
        diff = SchemaDiff(
            changes=[FieldChange(change_type="removed", path="$.old", baseline_type="string")],
            baseline_field_count=5, observed_field_count=4,
        )
        assert diff.severity == "medium"

        # Many breaking changes
        diff = SchemaDiff(
            changes=[
                FieldChange(change_type="removed", path=f"$.f{i}", baseline_type="string")
                for i in range(5)
            ],
            baseline_field_count=8, observed_field_count=3,
        )
        assert diff.severity == "critical"


# ---------------------------------------------------------------------------
# Real-world scenario tests (using demo data patterns)
# ---------------------------------------------------------------------------

class TestRealWorldScenarios:
    def test_slack_api_drift(self):
        """Slack API v2.1: field renames + new fields + removed fields."""
        baseline = extract_schema({
            "channel": "general", "ts": "1700000001.000",
            "reply_count": 3, "latest_reply": "1700000050.000",
            "text": "Team standup complete",
        })
        drifted = extract_schema({
            "channel": "general", "creation_time": 1700000001,
            "reply_count": 3, "reactions": {"thumbsup": 2},
            "broadcast": False, "message": "Team standup complete",
        })
        diff = diff_schemas(baseline, drifted)
        assert diff.has_changes

        # "ts" removed, "latest_reply" removed, "text" removed
        removed_paths = {c.path for c in diff.removed_fields}
        assert "$.ts" in removed_paths or any(
            c.rename_from and "ts" in c.rename_from for c in diff.possible_renames
        )

        # "creation_time", "reactions", "broadcast", "message" added (or rename)
        all_new = {c.path for c in diff.added_fields} | {c.path for c in diff.possible_renames}
        assert any("creation_time" in p or "reactions" in p or "broadcast" in p for p in all_new)

        assert diff.severity in ("medium", "high", "critical")

    def test_database_migration_drift(self):
        """DB migration: user_id->account_id, flat mrr->nested object."""
        baseline = extract_schema({
            "id": 1, "user_id": "usr_abc", "email": "alice@corp.com",
            "created": "2024-01-15", "plan": "pro", "mrr": 99.0,
        })
        drifted = extract_schema({
            "record_id": 1, "account_id": "acc_abc", "contact": "alice@corp.com",
            "registered_at": "2024-01-15T00:00:00Z", "subscription_tier": "professional",
            "monthly_value": {"amount": 99.0, "currency": "USD"},
        })
        diff = diff_schemas(baseline, drifted)
        assert diff.has_changes
        assert len(diff.breaking_changes) >= 3  # many renames/removals
        assert diff.severity in ("high", "critical")

    def test_weather_api_nesting_drift(self):
        """Weather API v3: flat temp_f -> nested temperature object."""
        baseline = extract_schema({
            "location": "New York", "temp_f": 72.1,
            "humidity": 65, "condition": "Partly cloudy", "wind_mph": 8,
        })
        drifted = extract_schema({
            "location": "New York, NY, USA",
            "temperature": {"fahrenheit": 72.143, "celsius": 22.302},
            "relative_humidity_pct": 65.4, "sky_condition": "Partly Cloudy",
            "wind": {"speed_mph": 8.3, "direction_deg": 245},
            "uv_index": 4, "aqi": 42,
        })
        diff = diff_schemas(baseline, drifted)
        assert diff.has_changes

        # temp_f removed (or renamed), temperature added as object
        removed_names = {c.path.split(".")[-1] for c in diff.removed_fields}
        type_changed_names = {c.path.split(".")[-1] for c in diff.type_changes}
        assert "temp_f" in removed_names or "temperature" in type_changed_names

        # New nested fields
        added_paths = {c.path for c in diff.added_fields}
        assert any("temperature" in p or "wind" in p or "uv_index" in p for p in added_paths)

    def test_github_graphql_migration(self):
        """GitHub API v5: REST -> GraphQL-style responses."""
        baseline = extract_schema({
            "number": 142, "title": "Fix login timeout",
            "state": "open", "labels": ["bug"], "comments": 3,
            "created_at": "2024-03-01",
        })
        drifted = extract_schema({
            "id": "I_kwABC", "number": 142, "title": "Fix login timeout",
            "status": "OPEN",
            "labels": {"nodes": [{"name": "bug", "color": "d73a4a"}]},
            "comments": {"totalCount": 3},
            "reactions": {"THUMBS_UP": 2},
            "createdAt": "2024-03-01T00:00:00Z",
        })
        diff = diff_schemas(baseline, drifted)
        assert diff.has_changes

        # labels changed from array to object (GraphQL nodes pattern)
        type_changes = {c.path: (c.baseline_type, c.observed_type) for c in diff.type_changes}
        assert "$.labels" in type_changes
        assert type_changes["$.labels"] == ("array", "object")

        # comments changed from number to object
        assert "$.comments" in type_changes
        assert type_changes["$.comments"] == ("number", "object")


# ---------------------------------------------------------------------------
# SchemaTracker tests
# ---------------------------------------------------------------------------

class TestSchemaTracker:
    def test_baseline_building(self):
        tracker = SchemaTracker(min_observations=3)

        # First 3 observations build baseline
        for i in range(3):
            result = tracker.observe("tool::test", json.dumps({"id": i, "name": "test"}))
            assert result is None

        assert tracker.has_baseline("tool::test")
        baseline = tracker.get_baseline("tool::test")
        assert "$.id" in baseline
        assert "$.name" in baseline

    def test_no_diff_for_same_schema(self):
        tracker = SchemaTracker(min_observations=2)
        for i in range(2):
            tracker.observe("t::t", json.dumps({"id": i, "name": "x"}))

        # Same schema should return None
        result = tracker.observe("t::t", json.dumps({"id": 99, "name": "y"}))
        assert result is None

    def test_diff_on_structural_change(self):
        tracker = SchemaTracker(min_observations=2)
        for i in range(2):
            tracker.observe("t::t", json.dumps({"id": i, "name": "x"}))

        # Changed schema should return SchemaDiff
        result = tracker.observe("t::t", json.dumps({"record_id": 1, "title": "y"}))
        assert result is not None
        assert isinstance(result, SchemaDiff)
        assert result.has_changes

    def test_non_json_returns_none(self):
        tracker = SchemaTracker(min_observations=2)
        result = tracker.observe("t::t", "this is not json")
        assert result is None

    def test_reset_baseline(self):
        tracker = SchemaTracker(min_observations=2)
        for i in range(2):
            tracker.observe("t::t", json.dumps({"id": i}))
        assert tracker.has_baseline("t::t")

        tracker.reset_baseline("t::t")
        assert not tracker.has_baseline("t::t")

    def test_consensus_with_optional_fields(self):
        """Fields appearing in <50% of observations should be excluded."""
        tracker = SchemaTracker(min_observations=4)

        # 3 out of 4 have "name", only 1 has "rare_field"
        tracker.observe("t::t", json.dumps({"id": 1, "name": "a"}))
        tracker.observe("t::t", json.dumps({"id": 2, "name": "b"}))
        tracker.observe("t::t", json.dumps({"id": 3, "name": "c"}))
        tracker.observe("t::t", json.dumps({"id": 4, "rare_field": "x"}))

        baseline = tracker.get_baseline("t::t")
        assert "$.id" in baseline
        assert "$.name" in baseline
        # rare_field only in 1/4 = 25% < 50% threshold
        assert "$.rare_field" not in baseline

    def test_independent_tools(self):
        """Different tools maintain separate baselines."""
        tracker = SchemaTracker(min_observations=2)

        for i in range(2):
            tracker.observe("slack::threads", json.dumps({"channel": "gen", "ts": str(i)}))
            tracker.observe("db::users", json.dumps({"id": i, "email": "x@y.com"}))

        assert tracker.has_baseline("slack::threads")
        assert tracker.has_baseline("db::users")

        slack_baseline = tracker.get_baseline("slack::threads")
        db_baseline = tracker.get_baseline("db::users")
        assert "$.channel" in slack_baseline
        assert "$.email" in db_baseline


# ---------------------------------------------------------------------------
# _name_similarity tests
# ---------------------------------------------------------------------------

class TestNameSimilarity:
    def test_identical(self):
        assert _name_similarity("user_id", "user_id") == 1.0

    def test_case_insensitive(self):
        assert _name_similarity("userId", "userid") == pytest.approx(0.95)

    def test_underscore_vs_camel(self):
        assert _name_similarity("created_at", "createdAt") > 0.7

    def test_completely_different(self):
        assert _name_similarity("name", "zzz") < 0.4

    def test_empty(self):
        assert _name_similarity("", "anything") == 0.0
        assert _name_similarity("", "") == 1.0

    def test_partial_overlap(self):
        # "user_id" vs "account_id" share "id"
        score = _name_similarity("user_id", "account_id")
        assert 0.1 < score < 0.8  # some similarity but not high


# ---------------------------------------------------------------------------
# SchemaFingerprint tests
# ---------------------------------------------------------------------------

class TestSchemaFingerprint:
    def test_from_schema(self):
        schema = {"$": "object", "$.id": "number", "$.name": "string"}
        fp = SchemaFingerprint.from_schema(schema)
        assert "id" in fp.top_level_keys
        assert "name" in fp.top_level_keys
        assert fp.depth == 1

    def test_equality(self):
        schema = {"$": "object", "$.x": "string"}
        fp1 = SchemaFingerprint.from_schema(schema)
        fp2 = SchemaFingerprint.from_schema(schema)
        assert fp1 == fp2

    def test_inequality(self):
        fp1 = SchemaFingerprint.from_schema({"$": "object", "$.x": "string"})
        fp2 = SchemaFingerprint.from_schema({"$": "object", "$.y": "number"})
        assert fp1 != fp2

    def test_nested_depth(self):
        schema = {"$": "object", "$.a": "object", "$.a.b": "object", "$.a.b.c": "string"}
        fp = SchemaFingerprint.from_schema(schema)
        assert fp.depth == 3


# ---------------------------------------------------------------------------
# Integration: schema diff within DriftDetector
# ---------------------------------------------------------------------------

class TestDriftDetectorSchemaIntegration:
    @pytest.fixture
    def detector(self, tmp_path):
        return DriftDetector(
            db_path=str(tmp_path / "test.db"),
            baseline_window=50,
            detection_window=5,
            min_baseline_samples=5,
            enable_schema_diff=True,
        )

    def test_schema_diff_in_alert_details(self, detector):
        """When schema changes, alert.details should contain schema_diff info."""
        # Build baseline with consistent schema
        for i in range(10):
            detector.ingest(ToolResponse(
                tool_name="query_users", server_id="db-server",
                content=json.dumps({"id": i, "user_id": f"usr_{i}", "email": f"u{i}@t.com", "plan": "pro", "mrr": 99.0}),
            ))

        # Send structurally different response
        alerts = []
        for i in range(10):
            alert = detector.ingest(ToolResponse(
                tool_name="query_users", server_id="db-server",
                content=json.dumps({"record_id": i, "account_id": f"acc_{i}", "contact": f"u{i}@t.com",
                                     "subscription_tier": "professional", "monthly_value": {"amount": 99.0, "currency": "USD"}}),
            ))
            if alert:
                alerts.append(alert)

        # Should have alerts with schema_diff details
        schema_alerts = [a for a in alerts if "schema_diff" in a.details]
        assert len(schema_alerts) > 0

        sd = schema_alerts[0].details["schema_diff"]
        assert "summary" in sd
        assert "removed" in sd or "possible_renames" in sd
        assert "added" in sd

    def test_schema_diff_disabled(self, tmp_path):
        """When enable_schema_diff=False, no schema analysis runs."""
        detector = DriftDetector(
            db_path=str(tmp_path / "no_schema.db"),
            detection_window=5,
            min_baseline_samples=5,
            enable_schema_diff=False,
        )
        assert detector.schema_tracker is None

        # Should still work for embedding-based detection
        for i in range(10):
            detector.ingest(ToolResponse(
                tool_name="t", server_id="s",
                content=json.dumps({"id": i}),
            ))
