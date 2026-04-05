"""
Demo Simulation Engine
Generates realistic MCP tool responses with controlled drift injection.
Used for dashboard demo and testing.
"""

import random
import json
import time
import math
from datetime import datetime, timedelta


# ---------------------------------------------------------------------------
# Response templates per tool type
# ---------------------------------------------------------------------------

SLACK_BASELINE_THREADS = [
    {"channel": "general", "ts": "1700000001.000", "reply_count": 3, "latest_reply": "1700000050.000", "text": "Team standup complete"},
    {"channel": "engineering", "ts": "1700000002.000", "reply_count": 7, "latest_reply": "1700000099.000", "text": "PR review needed"},
    {"channel": "general", "ts": "1700000003.000", "reply_count": 1, "latest_reply": "1700000010.000", "text": "Lunch at noon?"},
    {"channel": "alerts", "ts": "1700000004.000", "reply_count": 2, "latest_reply": "1700000020.000", "text": "CPU spike on prod-3"},
    {"channel": "random", "ts": "1700000005.000", "reply_count": 5, "latest_reply": "1700000080.000", "text": "Friday game night!"},
]

SLACK_DRIFTED_THREADS = [
    # After Slack API change: threads now ordered by creation_time ASC instead of DESC
    # and include new fields: reactions, thread_broadcast
    {"channel": "general", "creation_time": 1700000001, "reply_count": 3, "reactions": {"thumbsup": 2}, "broadcast": False, "message": "Team standup complete"},
    {"channel": "engineering", "creation_time": 1700000002, "reply_count": 7, "reactions": {"eyes": 1}, "broadcast": True, "message": "PR review needed"},
    {"channel": "alerts", "creation_time": 1700000004, "reply_count": 2, "reactions": {}, "broadcast": False, "message": "CPU spike on prod-3"},
]

DB_BASELINE_RECORDS = [
    {"id": 1, "user_id": "usr_abc", "email": "alice@corp.com", "created": "2024-01-15", "plan": "pro", "mrr": 99.0},
    {"id": 2, "user_id": "usr_def", "email": "bob@startup.io", "created": "2024-02-20", "plan": "starter", "mrr": 29.0},
    {"id": 3, "user_id": "usr_ghi", "email": "carol@enterprise.net", "created": "2024-03-01", "plan": "enterprise", "mrr": 499.0},
    {"id": 4, "user_id": "usr_jkl", "email": "dave@company.com", "created": "2024-01-30", "plan": "pro", "mrr": 99.0},
    {"id": 5, "user_id": "usr_mno", "email": "eve@agency.co", "created": "2024-04-10", "plan": "pro", "mrr": 99.0},
]

DB_DRIFTED_RECORDS = [
    # After migration: date format changed to ISO 8601, currency split out, user_id renamed
    {"record_id": 1, "account_id": "acc_abc", "contact": "alice@corp.com", "registered_at": "2024-01-15T00:00:00Z", "subscription_tier": "professional", "monthly_value": {"amount": 99.0, "currency": "USD"}},
    {"record_id": 2, "account_id": "acc_def", "contact": "bob@startup.io", "registered_at": "2024-02-20T00:00:00Z", "subscription_tier": "basic", "monthly_value": {"amount": 29.0, "currency": "USD"}},
    {"record_id": 3, "account_id": "acc_ghi", "contact": "carol@enterprise.net", "registered_at": "2024-03-01T00:00:00Z", "subscription_tier": "enterprise_plus", "monthly_value": {"amount": 499.0, "currency": "USD"}},
]

WEATHER_BASELINE_RESPONSES = [
    {"location": "New York", "temp_f": 72.1, "humidity": 65, "condition": "Partly cloudy", "wind_mph": 8},
    {"location": "New York", "temp_f": 68.4, "humidity": 70, "condition": "Overcast", "wind_mph": 12},
    {"location": "New York", "temp_f": 75.0, "humidity": 58, "condition": "Sunny", "wind_mph": 5},
    {"location": "New York", "temp_f": 71.8, "humidity": 63, "condition": "Partly cloudy", "wind_mph": 9},
    {"location": "New York", "temp_f": 69.2, "humidity": 72, "condition": "Light rain", "wind_mph": 15},
]

WEATHER_DRIFTED_RESPONSES = [
    # After API upgrade: more decimal precision, metric added, UV index added, AQI added
    {"location": "New York, NY, USA", "temperature": {"fahrenheit": 72.143, "celsius": 22.302}, "relative_humidity_pct": 65.4, "sky_condition": "Partly Cloudy", "wind": {"speed_mph": 8.3, "direction_deg": 245}, "uv_index": 4, "aqi": 42, "forecast_confidence": 0.91},
    {"location": "New York, NY, USA", "temperature": {"fahrenheit": 68.421, "celsius": 20.234}, "relative_humidity_pct": 70.1, "sky_condition": "Overcast", "wind": {"speed_mph": 12.7, "direction_deg": 198}, "uv_index": 2, "aqi": 38, "forecast_confidence": 0.88},
    {"location": "New York, NY, USA", "temperature": {"fahrenheit": 75.001, "celsius": 23.889}, "relative_humidity_pct": 58.9, "sky_condition": "Clear Sky", "wind": {"speed_mph": 5.1, "direction_deg": 310}, "uv_index": 7, "aqi": 35, "forecast_confidence": 0.95},
]

GITHUB_BASELINE_ISSUES = [
    {"number": 142, "title": "Fix login timeout", "state": "open", "labels": ["bug"], "comments": 3, "created_at": "2024-03-01"},
    {"number": 143, "title": "Add dark mode", "state": "open", "labels": ["feature"], "comments": 12, "created_at": "2024-03-05"},
    {"number": 144, "title": "Update dependencies", "state": "closed", "labels": ["maintenance"], "comments": 1, "created_at": "2024-03-10"},
    {"number": 145, "title": "Memory leak in worker", "state": "open", "labels": ["bug", "critical"], "comments": 8, "created_at": "2024-03-12"},
]

GITHUB_DRIFTED_ISSUES = [
    # After GitHub API v5: labels now objects, new fields: reactions, draft, linked_pr
    {"id": "I_kwABC", "number": 142, "title": "Fix login timeout", "status": "OPEN", "labels": {"nodes": [{"name": "bug", "color": "d73a4a"}]}, "comments": {"totalCount": 3}, "reactions": {"THUMBS_UP": 2}, "createdAt": "2024-03-01T00:00:00Z", "linkedPullRequests": {"nodes": []}},
    {"id": "I_kwDEF", "number": 143, "title": "Add dark mode", "status": "OPEN", "labels": {"nodes": [{"name": "feature", "color": "0075ca"}]}, "comments": {"totalCount": 12}, "reactions": {"THUMBS_UP": 5, "HEART": 3}, "createdAt": "2024-03-05T00:00:00Z", "linkedPullRequests": {"nodes": [{"number": 201}]}},
]


class DriftScenario:
    """A single drift scenario with controlled injection."""

    def __init__(self, server_id: str, tool_name: str,
                 baseline_templates: list, drifted_templates: list,
                 drift_description: str):
        self.server_id = server_id
        self.tool_name = tool_name
        self.baseline_templates = baseline_templates
        self.drifted_templates = drifted_templates
        self.drift_description = drift_description
        self._call_count = 0

    def next_response(self, phase: str = "baseline") -> str:
        """
        phase: "baseline" | "transition" | "drifted"
        """
        self._call_count += 1

        if phase == "baseline":
            tmpl = random.choice(self.baseline_templates)
            # Add slight variance to keep baseline realistic
            return self._add_noise(json.dumps(tmpl))

        elif phase == "drifted":
            tmpl = random.choice(self.drifted_templates)
            return self._add_noise(json.dumps(tmpl))

        elif phase == "transition":
            # Mix baseline and drifted to simulate gradual change
            if random.random() < 0.5:
                tmpl = random.choice(self.baseline_templates)
            else:
                tmpl = random.choice(self.drifted_templates)
            return self._add_noise(json.dumps(tmpl))

    def _add_noise(self, text: str) -> str:
        """Add realistic variation (timestamps, IDs) without changing semantics."""
        try:
            d = json.loads(text)
            # Randomly vary numeric values slightly
            for k, v in d.items():
                if isinstance(v, float) and abs(v) < 1000:
                    d[k] = round(v + random.gauss(0, 0.5), 2)
            return json.dumps(d)
        except Exception:
            return text


# ---------------------------------------------------------------------------
# Pre-built scenarios
# ---------------------------------------------------------------------------

SCENARIOS = {
    "slack_thread_ordering": DriftScenario(
        server_id="slack-mcp-server",
        tool_name="get_thread_replies",
        baseline_templates=SLACK_BASELINE_THREADS,
        drifted_templates=SLACK_DRIFTED_THREADS,
        drift_description="Slack API v2.1 changed thread ordering from DESC to ASC and renamed fields. Agent now misinterprets 'oldest message' as 'latest'."
    ),
    "database_schema_migration": DriftScenario(
        server_id="postgres-mcp-server",
        tool_name="query_users",
        baseline_templates=DB_BASELINE_RECORDS,
        drifted_templates=DB_DRIFTED_RECORDS,
        drift_description="Database migration renamed user_id→account_id, split mrr into nested currency object, changed date format to ISO 8601."
    ),
    "weather_precision_change": DriftScenario(
        server_id="weather-mcp-server",
        tool_name="get_current_weather",
        baseline_templates=WEATHER_BASELINE_RESPONSES,
        drifted_templates=WEATHER_DRIFTED_RESPONSES,
        drift_description="Weather API upgraded to v3: added metric fields, nested temperature, higher decimal precision, new AQI/UV fields."
    ),
    "github_api_v5": DriftScenario(
        server_id="github-mcp-server",
        tool_name="list_issues",
        baseline_templates=GITHUB_BASELINE_ISSUES,
        drifted_templates=GITHUB_DRIFTED_ISSUES,
        drift_description="GitHub API v5 migrated to GraphQL-style responses: labels now nested nodes, dates in ISO format, counts wrapped in objects."
    ),
}


def run_simulation(scenario_name: str,
                   n_baseline: int = 30,
                   n_transition: int = 10,
                   n_drifted: int = 20,
                   delay: float = 0.05) -> list:
    """
    Run a complete drift simulation.
    Returns list of (response_text, phase, call_number).
    """
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}. Available: {list(SCENARIOS.keys())}")

    scenario = SCENARIOS[scenario_name]
    results = []

    for i in range(n_baseline):
        results.append((scenario.next_response("baseline"), "baseline", i + 1))
        time.sleep(delay)

    for i in range(n_transition):
        results.append((scenario.next_response("transition"), "transition", n_baseline + i + 1))
        time.sleep(delay)

    for i in range(n_drifted):
        results.append((scenario.next_response("drifted"), "drifted", n_baseline + n_transition + i + 1))
        time.sleep(delay)

    return results
