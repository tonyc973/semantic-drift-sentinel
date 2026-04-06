"""
Drift Monitor API Server
FastAPI backend serving dashboard data and simulation endpoints.
"""

import json
import time
import threading
import random
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import os

from drift_sentinel.core.drift_engine import DriftDetector, ToolResponse
from drift_sentinel.demo.simulation import SCENARIOS, run_simulation

logger = logging.getLogger("drift_sentinel.dashboard")

# ---------------------------------------------------------------------------
# Load dashboard HTML from templates/
# ---------------------------------------------------------------------------

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _load_dashboard_html() -> str:
    html_path = _TEMPLATE_DIR / "dashboard.html"
    if not html_path.exists():
        return "<h1>Dashboard template not found</h1><p>Expected at: {}</p>".format(html_path)
    return html_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Drift Sentinel", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = os.environ.get("DRIFT_DB_PATH", "/tmp/drift_demo.db")

detector = DriftDetector(
    db_path=DB_PATH,
    baseline_window=50,
    detection_window=15,
    min_baseline_samples=10,
)

_simulation_lock = threading.Lock()
_simulation_running = False
_simulation_thread = None
_live_events: list[dict] = []
_call_timeline: list[dict] = []

# ---------------------------------------------------------------------------
# Background simulation runner
# ---------------------------------------------------------------------------

def _run_demo_simulation():
    global _simulation_running

    scenario_names = list(SCENARIOS.keys())
    random.shuffle(scenario_names)

    for scenario_name in scenario_names:
        if not _simulation_running:
            break

        scenario = SCENARIOS[scenario_name]
        phases = [("baseline", 25), ("transition", 8), ("drifted", 25)]

        for phase, count in phases:
            if not _simulation_running:
                break
            for i in range(count):
                if not _simulation_running:
                    break

                content = scenario.next_response(phase)
                response = ToolResponse(
                    tool_name=scenario.tool_name,
                    server_id=scenario.server_id,
                    content=content,
                    timestamp=time.time()
                )
                alert = detector.ingest(response)

                event = {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "ts_raw": time.time(),
                    "scenario": scenario_name,
                    "tool": scenario.tool_name,
                    "server": scenario.server_id,
                    "phase": phase,
                    "has_alert": alert is not None,
                    "severity": alert.severity if alert else "none",
                    "drift_score": round(alert.drift_score, 4) if alert else 0.0,
                    "psi": round(alert.psi_score, 4) if alert else 0.0,
                    "description": scenario.drift_description,
                }

                with _simulation_lock:
                    _live_events.append(event)
                    if len(_live_events) > 200:
                        _live_events.pop(0)

                    _call_timeline.append({
                        "t": time.time(),
                        "tool": scenario.tool_name,
                        "server": scenario.server_id,
                        "phase": phase,
                        "drift": round(alert.drift_score, 4) if alert else 0.0,
                        "psi": round(alert.psi_score, 4) if alert else 0.0,
                        "severity": alert.severity if alert else "none",
                    })
                    if len(_call_timeline) > 500:
                        _call_timeline.pop(0)

                time.sleep(0.15)

    _simulation_running = False


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    return HTMLResponse(content=_load_dashboard_html())


@app.get("/api/status")
def get_status():
    return {
        "status": "running",
        "simulation_active": _simulation_running,
        "total_events": len(_live_events),
        "tools_monitored": len(detector.get_tool_status()),
    }


@app.post("/api/simulation/start")
def start_simulation(background_tasks: BackgroundTasks):
    global _simulation_running, _simulation_thread, detector

    if _simulation_running:
        return {"status": "already_running"}

    # Reset
    with _simulation_lock:
        _live_events.clear()
        _call_timeline.clear()

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    # Reinit detector
    detector = DriftDetector(
        db_path=DB_PATH,
        baseline_window=50,
        detection_window=15,
        min_baseline_samples=10,
    )

    _simulation_running = True
    _simulation_thread = threading.Thread(target=_run_demo_simulation, daemon=True)
    _simulation_thread.start()
    return {"status": "started"}


@app.post("/api/simulation/stop")
def stop_simulation():
    global _simulation_running
    _simulation_running = False
    return {"status": "stopped"}


@app.get("/api/tools")
def get_tools():
    return {"tools": detector.get_tool_status()}


@app.get("/api/alerts")
def get_alerts(limit: int = 50):
    return {"alerts": detector.get_recent_alerts(limit)}


@app.get("/api/events/recent")
def get_recent_events(limit: int = 30):
    with _simulation_lock:
        return {"events": _live_events[-limit:]}


@app.get("/api/timeline")
def get_timeline():
    with _simulation_lock:
        return {"timeline": _call_timeline[-200:]}


@app.post("/api/acknowledge/{server_id}/{tool_name}")
def acknowledge_drift(server_id: str, tool_name: str):
    detector.acknowledge_drift(tool_name, server_id)
    return {"status": "acknowledged", "tool": tool_name, "server": server_id}


class IngestBody(BaseModel):
    tool_name: str = "unknown"
    server_id: str = "unknown"
    content: str = ""


@app.post("/api/ingest")
def ingest_response(body: IngestBody):
    """Manual ingestion endpoint for real MCP integrations."""
    response = ToolResponse(
        tool_name=body.tool_name,
        server_id=body.server_id,
        content=body.content,
        timestamp=time.time()
    )
    alert = detector.ingest(response)
    if alert:
        return {
            "drift_detected": True,
            "severity": alert.severity,
            "drift_score": alert.drift_score,
            "psi_score": alert.psi_score,
        }
    return {"drift_detected": False}


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)


if __name__ == "__main__":
    main()
