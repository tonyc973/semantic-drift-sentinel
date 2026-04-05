"""
Drift Sentinel — Quickstart Demo
Run this to see semantic drift detection in action without any MCP servers.
Simulates 4 real-world drift scenarios with console output.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import json
from core.drift_engine import DriftDetector, ToolResponse
from demo.simulation import SCENARIOS, run_simulation

COLORS = {
    "reset": "\033[0m", "bold": "\033[1m",
    "green": "\033[92m", "yellow": "\033[93m",
    "orange": "\033[38;5;208m", "red": "\033[91m",
    "purple": "\033[95m", "cyan": "\033[96m",
    "gray": "\033[90m", "blue": "\033[94m",
    "bg_red": "\033[41m", "bg_yellow": "\033[43m",
}

def c(color, text):
    return f"{COLORS.get(color,'')}{text}{COLORS['reset']}"

def print_header():
    print("\n" + "═"*65)
    print(c("cyan", c("bold", " DRIFT SENTINEL — Semantic Drift Detection for MCP Tool Chains")))
    print("═"*65)
    print(c("gray", " Monitoring: Sentence-BERT embeddings + PSI + Cosine distance"))
    print(c("gray", " Mode: Quickstart simulation (4 real-world scenarios)"))
    print("═"*65 + "\n")

def print_alert(alert, call_num):
    sev_colors = {"low": "yellow", "medium": "orange", "high": "red", "critical": "purple"}
    sev_icons  = {"low": "⚠", "medium": "⚠⚠", "high": "🚨", "critical": "💀"}
    sc = sev_colors.get(alert.severity, "red")
    si = sev_icons.get(alert.severity, "!")

    print("\n" + c(sc, "┌" + "─"*60 + "┐"))
    print(c(sc, f"│  {si} DRIFT ALERT [{alert.severity.upper()}]" + " "*(55-len(alert.severity)) + "│"))
    print(c(sc, "│" + " "*62 + "│"))
    print(c(sc, f"│  Tool:   {alert.tool_name:<52}│"))
    print(c(sc, f"│  Server: {alert.server_id:<52}│"))
    print(c(sc, f"│  Call #: {call_num:<52}│"))
    print(c(sc, "│" + " "*62 + "│"))
    psi_bar   = "█" * min(int(alert.psi_score * 20), 20)
    cos_bar   = "█" * min(int(alert.drift_score * 20), 20)
    print(c(sc, f"│  PSI:    {alert.psi_score:.4f}  [{psi_bar:<20}]              │"))
    print(c(sc, f"│  Cosine: {alert.drift_score:.4f}  [{cos_bar:<20}]              │"))
    print(c(sc, "└" + "─"*60 + "┘"))

def print_scenario_start(name, scenario):
    print(c("blue", "\n" + "─"*65))
    print(c("bold", f"  Scenario: {c('cyan', name)}"))
    print(c("gray",  f"  Tool:     {scenario.tool_name} @ {scenario.server_id}"))
    print(c("gray",  f"  Drift:    {scenario.drift_description[:60]}..."))
    print(c("blue",  "─"*65))

def print_phase_transition(phase, call_num):
    phase_styles = {
        "baseline":   ("green",  "● BASELINE   — building embedding baseline"),
        "transition": ("yellow", "⟳ TRANSITION — gradual drift begins injecting"),
        "drifted":    ("red",    "⚡ DRIFTED    — tool output fully changed"),
    }
    col, label = phase_styles.get(phase, ("gray", phase))
    print(f"\n  {c(col, label)}  {c('gray', f'(call #{call_num})')}")

def run_demo():
    print_header()

    db_path = "/tmp/drift_demo_quickstart.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    detector = DriftDetector(
        db_path=db_path,
        baseline_window=50,
        detection_window=15,
        min_baseline_samples=10,
    )

    total_calls = 0
    total_alerts = 0
    results_by_scenario = {}

    for scenario_name in ["database_schema_migration", "slack_thread_ordering",
                          "weather_precision_change", "github_api_v5"]:
        scenario = SCENARIOS[scenario_name]
        print_scenario_start(scenario_name, scenario)

        scenario_alerts = 0
        last_phase = None
        first_alert_call = None

        responses = run_simulation(
            scenario_name,
            n_baseline=20, n_transition=8, n_drifted=15,
            delay=0.0
        )

        for content, phase, call_num in responses:
            total_calls += 1
            global_call = total_calls

            if phase != last_phase:
                print_phase_transition(phase, global_call)
                last_phase = phase

            response = ToolResponse(
                tool_name=scenario.tool_name,
                server_id=scenario.server_id,
                content=content,
                timestamp=time.time()
            )

            alert = detector.ingest(response)

            if alert:
                total_alerts += 1
                scenario_alerts += 1
                if first_alert_call is None:
                    first_alert_call = global_call
                    print_alert(alert, global_call)
            else:
                if total_calls % 5 == 0:
                    snippet = content[:50].replace('\n', ' ')
                    print(c("gray", f"  [{global_call:>4}] ingested: {snippet}..."))

        results_by_scenario[scenario_name] = {
            "alerts": scenario_alerts,
            "first_alert_call": first_alert_call,
            "total_calls": len(responses),
        }

        if scenario_alerts > 0:
            print(c("green", f"\n  ✓ Drift detected after {first_alert_call} calls — {scenario_alerts} alerts fired"))
        else:
            print(c("yellow", f"\n  ⚠ No drift detected (may need more calls for baseline)"))

    # Summary
    print("\n\n" + "═"*65)
    print(c("bold", c("cyan", " SUMMARY")))
    print("═"*65)
    print(f"  Total tool calls intercepted: {c('cyan', str(total_calls))}")
    print(f"  Total drift alerts fired:     {c('red', str(total_alerts))}")
    print(f"  Alert rate:                   {c('yellow', f'{total_alerts/max(1,total_calls)*100:.1f}%')}")
    print()

    for sname, r in results_by_scenario.items():
        status = c("green", "✓ CAUGHT") if r["alerts"] > 0 else c("yellow", "⚪ MISSED")
        first = f"call #{r['first_alert_call']}" if r["first_alert_call"] else "—"
        print(f"  {status}  {sname:<35} {c('gray', f'first alert: {first}')}")

    print("═"*65)

    print("\n" + c("green", c("bold", " Tool statuses:")))
    for s in detector.get_tool_status():
        sev = s["last_severity"]
        sev_col = {"none":"green","low":"yellow","medium":"orange","high":"red","critical":"purple"}.get(sev,"gray")
        psi_val = "{:.3f}".format(s["last_psi"])
        cos_val = "{:.3f}".format(s["last_drift_score"])
        sev_label = c(sev_col, "[{:<8}]".format(sev.upper()))
        tool_col = "{:<30}".format(s["tool_name"])
        print("  {}  {} PSI={}  cos={}".format(
            sev_label, tool_col, c("yellow", psi_val), c("orange", cos_val)))

    print("\n" + c("gray", " Baseline DB saved to: ") + c("cyan", db_path))
    print(c("gray", " Dashboard: run  python dashboard/api_server.py  then open http://localhost:8765"))
    print()


if __name__ == "__main__":
    run_demo()