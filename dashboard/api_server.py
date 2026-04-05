"""
Drift Monitor API Server
FastAPI backend serving dashboard data and simulation endpoints.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
import threading
import random
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Drift Sentinel — MCP Tool Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@300;400;500;600&display=swap');
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #080d18; --surface: #0f1623; --s2: #161f30; --s3: #1c2640;
    --border: #1e2d45; --border2: #2a3f5f;
    --text: #e2e8f0; --muted: #4a6080; --dim: #7a9ab8;
    --green: #22c55e; --yellow: #f59e0b; --orange: #f97316;
    --red: #ef4444; --blue: #3b82f6; --purple: #a855f7;
    --teal: #14b8a6; --cyan: #06b6d4;
    --mono: 'JetBrains Mono', monospace;
    --sans: 'Inter', sans-serif;
  }

  body { background: var(--bg); color: var(--text); font-family: var(--sans);
    font-size: 13px; line-height: 1.5; overflow-x: hidden; }

  /* ── HEADER ── */
  .header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 24px; background: var(--surface);
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 50;
  }
  .logo { display: flex; align-items: center; gap: 10px; }
  .logo-icon {
    width: 32px; height: 32px; border-radius: 8px;
    background: linear-gradient(135deg, #3b82f6, #a855f7);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 14px; color: #fff; font-family: var(--mono);
  }
  .logo-name { font-weight: 600; font-size: 15px; letter-spacing: -0.3px; }
  .logo-tag { font-size: 10px; color: var(--muted); font-family: var(--mono); margin-top: 1px; }
  .header-pills { display: flex; gap: 10px; align-items: center; }
  .pill {
    display: flex; align-items: center; gap: 6px;
    background: var(--s2); border: 1px solid var(--border);
    border-radius: 20px; padding: 5px 12px; font-size: 11px; font-family: var(--mono);
  }
  .pill-label { color: var(--muted); }
  .pill-value { font-weight: 600; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
  .dot.active { background: var(--green); animation: blink 2s infinite; }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.4} }

  /* ── LAYOUT ── */
  .layout { display: grid; grid-template-columns: 260px 1fr; min-height: calc(100vh - 57px); }

  /* ── SIDEBAR ── */
  .sidebar {
    background: var(--surface); border-right: 1px solid var(--border);
    padding: 16px 12px; display: flex; flex-direction: column; gap: 20px;
    overflow-y: auto;
  }
  .sidebar-section-label {
    font-size: 9px; font-weight: 700; letter-spacing: 1.5px;
    text-transform: uppercase; color: var(--muted); padding: 0 4px; margin-bottom: 8px;
  }
  .tool-card {
    background: var(--s2); border: 1px solid var(--border);
    border-left: 3px solid var(--muted);
    border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; cursor: default;
    transition: border-color .3s;
  }
  .tool-card.sev-low    { border-left-color: var(--yellow); }
  .tool-card.sev-medium { border-left-color: var(--orange); }
  .tool-card.sev-high   { border-left-color: var(--red); }
  .tool-card.sev-critical { border-left-color: var(--purple); animation: glow 1.5s infinite; }
  .tool-card.sev-none   { border-left-color: var(--green); }
  @keyframes glow { 0%,100%{box-shadow:none} 50%{box-shadow:0 0 8px rgba(168,85,247,.3)} }
  .tc-name { font-family: var(--mono); font-size: 11px; font-weight: 600; margin-bottom: 2px; }
  .tc-server { font-size: 10px; color: var(--muted); margin-bottom: 8px; }
  .tc-metrics { display: flex; gap: 6px; flex-wrap: wrap; }
  .tc-chip {
    background: var(--s3); border: 1px solid var(--border); border-radius: 4px;
    padding: 2px 6px; font-size: 10px; font-family: var(--mono);
  }
  .tc-chip span { color: var(--muted); }
  .tc-badge {
    float: right; font-size: 9px; font-weight: 700; text-transform: uppercase;
    padding: 2px 6px; border-radius: 8px; font-family: var(--mono); letter-spacing: .5px;
  }
  .badge-none     { background: rgba(34,197,94,.15); color: var(--green); }
  .badge-low      { background: rgba(245,158,11,.15); color: var(--yellow); }
  .badge-medium   { background: rgba(249,115,22,.15); color: var(--orange); }
  .badge-high     { background: rgba(239,68,68,.15);  color: var(--red); }
  .badge-critical { background: rgba(168,85,247,.2);  color: var(--purple); }

  /* ── MAIN CONTENT ── */
  .main { display: flex; flex-direction: column; overflow: hidden; }

  .topbar {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 12px 20px; display: flex; align-items: center; justify-content: space-between;
  }
  .topbar-left h2 { font-size: 14px; font-weight: 600; }
  .topbar-left p  { font-size: 11px; color: var(--dim); margin-top: 2px; max-width: 520px; }
  .btn-row { display: flex; gap: 8px; }
  .btn {
    padding: 7px 16px; border-radius: 7px; font-size: 12px; font-weight: 600;
    border: none; cursor: pointer; transition: all .15s; font-family: var(--sans);
  }
  .btn-run  { background: var(--blue); color: #fff; }
  .btn-run:hover { background: #2563eb; }
  .btn-stop { background: rgba(239,68,68,.15); color: var(--red); border: 1px solid rgba(239,68,68,.3); }
  .btn-stop:hover { background: rgba(239,68,68,.25); }
  .btn-reset { background: var(--s2); color: var(--dim); border: 1px solid var(--border); }
  .btn-reset:hover { background: var(--s3); }
  .phase-tag {
    padding: 5px 12px; border-radius: 6px; font-size: 10px; font-weight: 700;
    font-family: var(--mono); letter-spacing: .5px;
  }
  .phase-idle       { background: var(--s2); color: var(--muted); border: 1px solid var(--border); }
  .phase-baseline   { background: rgba(34,197,94,.12);  color: var(--green);  border: 1px solid rgba(34,197,94,.25); }
  .phase-transition { background: rgba(245,158,11,.12); color: var(--yellow); border: 1px solid rgba(245,158,11,.25); }
  .phase-drifted    { background: rgba(239,68,68,.12);  color: var(--red);    border: 1px solid rgba(239,68,68,.25); }

  /* ── STAT CARDS ── */
  .stat-row {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
    padding: 14px 20px; background: var(--surface); border-bottom: 1px solid var(--border);
  }
  .stat {
    background: var(--s2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  .stat-label { font-size: 9px; text-transform: uppercase; letter-spacing: .8px; color: var(--muted); margin-bottom: 6px; }
  .stat-val   { font-size: 26px; font-weight: 600; font-family: var(--mono); line-height: 1; }
  .stat-sub   { font-size: 10px; color: var(--muted); margin-top: 4px; }

  /* ── CHARTS ── */
  .charts-row {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
    padding: 14px 20px;
  }
  .chart-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .chart-label {
    font-size: 9px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1px; color: var(--muted);
  }
  .chart-wrap { position: relative; width: 100%; height: 140px; }

  /* ── LEGEND ── */
  .legend {
    display: flex; gap: 12px; flex-wrap: wrap;
  }
  .legend-item { display: flex; align-items: center; gap: 5px; font-size: 10px; color: var(--dim); }
  .legend-dot  { width: 8px; height: 8px; border-radius: 2px; }

  /* ── BOTTOM ROW ── */
  .bottom-row {
    display: grid; grid-template-columns: 1fr 300px; gap: 12px;
    padding: 0 20px 20px;
  }
  .feed-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column;
  }
  .feed-head {
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    background: var(--s2); display: flex; align-items: center; justify-content: space-between;
  }
  .feed-title { font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); }
  .feed-count { font-size: 10px; font-family: var(--mono); color: var(--dim); }
  .feed-body  { flex: 1; overflow-y: auto; max-height: 240px; padding: 6px; }
  .feed-body::-webkit-scrollbar { width: 3px; }
  .feed-body::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

  .ev {
    display: flex; gap: 8px; padding: 6px 8px; border-radius: 6px;
    border-bottom: 1px solid var(--border); font-size: 11px; margin-bottom: 3px;
  }
  .ev:last-child { border-bottom: none; margin-bottom: 0; }
  .ev.ev-alert { background: rgba(239,68,68,.05); border-bottom-color: rgba(239,68,68,.15); }
  .ev-time { font-family: var(--mono); color: var(--muted); min-width: 52px; font-size: 10px; padding-top: 1px; }
  .ev-body { flex: 1; }
  .ev-tool { font-weight: 600; font-family: var(--mono); font-size: 11px; }
  .ev-phase-tag {
    display: inline-block; margin-left: 6px; padding: 1px 5px;
    border-radius: 3px; font-size: 9px; font-weight: 700; vertical-align: middle;
  }
  .pt-baseline   { background: rgba(34,197,94,.15); color: var(--green); }
  .pt-transition { background: rgba(245,158,11,.15); color: var(--yellow); }
  .pt-drifted    { background: rgba(239,68,68,.15);  color: var(--red); }
  .ev-drift { font-size: 10px; color: var(--red); margin-top: 3px; font-weight: 500; }

  /* alert log panel */
  .alerts-panel { display: flex; flex-direction: column; gap: 6px; }
  .al {
    background: var(--s2); border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 11px; font-size: 11px;
  }
  .al-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; }
  .al-tool { font-family: var(--mono); font-weight: 600; font-size: 11px; }
  .al-time { font-size: 10px; color: var(--muted); font-family: var(--mono); }
  .al-metrics { display: flex; gap: 8px; font-size: 10px; color: var(--dim); font-family: var(--mono); }

  .empty-state { padding: 20px; text-align: center; color: var(--muted); font-size: 11px; }

  /* threshold lines on charts drawn via plugin */
</style>
</head>
<body>

<div class="header">
  <div class="logo">
    <div class="logo-icon">DS</div>
    <div>
      <div class="logo-name">Drift Sentinel</div>
      <div class="logo-tag">MCP Tool Output Monitor v1.0</div>
    </div>
  </div>
  <div class="header-pills">
    <div class="pill">
      <div class="dot" id="runDot"></div>
      <span class="pill-label">status</span>
      <span class="pill-value" id="runLabel">idle</span>
    </div>
    <div class="pill">
      <span class="pill-label">calls</span>
      <span class="pill-value" style="color:var(--cyan)" id="hCalls">0</span>
    </div>
    <div class="pill">
      <span class="pill-label">alerts</span>
      <span class="pill-value" style="color:var(--red)" id="hAlerts">0</span>
    </div>
  </div>
</div>

<div class="layout">
  <!-- SIDEBAR -->
  <div class="sidebar">
    <div>
      <div class="sidebar-section-label">Monitored Tools</div>
      <div id="toolList"><div class="empty-state">No tools yet</div></div>
    </div>
    <div>
      <div class="sidebar-section-label">Legend</div>
      <div class="legend" style="flex-direction:column;gap:6px;padding:0 4px">
        <div class="legend-item"><div class="legend-dot" style="background:var(--green)"></div>Stable — no drift</div>
        <div class="legend-item"><div class="legend-dot" style="background:var(--yellow)"></div>Low drift (PSI &gt; 0.05)</div>
        <div class="legend-item"><div class="legend-dot" style="background:var(--orange)"></div>Medium (PSI &gt; 0.15)</div>
        <div class="legend-item"><div class="legend-dot" style="background:var(--red)"></div>High (PSI &gt; 0.30)</div>
        <div class="legend-item"><div class="legend-dot" style="background:var(--purple)"></div>Critical (PSI &gt; 0.50)</div>
      </div>
    </div>
  </div>

  <!-- MAIN -->
  <div class="main">
    <div class="topbar">
      <div class="topbar-left">
        <h2 id="scTitle">Ready — click Run Demo to start</h2>
        <p id="scDesc">Monitors 4 MCP server scenarios: Slack, PostgreSQL, Weather API, GitHub. Watch PSI and cosine scores rise as drift is injected.</p>
      </div>
      <div style="display:flex;gap:10px;align-items:center">
        <span class="phase-tag phase-idle" id="phaseTag">● IDLE</span>
        <div class="btn-row">
          <button class="btn btn-run"   id="btnRun"   onclick="startSim()">▶ Run Demo</button>
          <button class="btn btn-stop"  id="btnStop"  onclick="stopSim()"  style="display:none">■ Stop</button>
          <button class="btn btn-reset"               onclick="resetSim()">↺ Reset</button>
        </div>
      </div>
    </div>

    <div class="stat-row">
      <div class="stat">
        <div class="stat-label">Total Calls</div>
        <div class="stat-val" style="color:var(--cyan)"  id="sCalls">0</div>
        <div class="stat-sub">intercepted</div>
      </div>
      <div class="stat">
        <div class="stat-label">Drift Alerts</div>
        <div class="stat-val" style="color:var(--red)"   id="sAlerts">0</div>
        <div class="stat-sub">fired</div>
      </div>
      <div class="stat">
        <div class="stat-label">Avg PSI</div>
        <div class="stat-val" style="color:var(--yellow)" id="sPsi">0.000</div>
        <div class="stat-sub">population stability</div>
      </div>
      <div class="stat">
        <div class="stat-label">Max Cosine Drift</div>
        <div class="stat-val" style="color:var(--orange)" id="sCos">0.000</div>
        <div class="stat-sub">from baseline centroid</div>
      </div>
    </div>

    <div class="charts-row">
      <div class="chart-card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div class="chart-label">PSI — Population Stability Index</div>
          <div class="legend" style="gap:8px">
            <div class="legend-item"><div class="legend-dot" style="background:#06b6d4"></div>Slack</div>
            <div class="legend-item"><div class="legend-dot" style="background:#a855f7"></div>Postgres</div>
            <div class="legend-item"><div class="legend-dot" style="background:#f59e0b"></div>Weather</div>
            <div class="legend-item"><div class="legend-dot" style="background:#22c55e"></div>GitHub</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="psiChart"></canvas></div>
      </div>
      <div class="chart-card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div class="chart-label">Cosine Distance from Baseline</div>
          <div class="legend" style="gap:8px">
            <div class="legend-item"><div class="legend-dot" style="background:#06b6d4"></div>Slack</div>
            <div class="legend-item"><div class="legend-dot" style="background:#a855f7"></div>Postgres</div>
            <div class="legend-item"><div class="legend-dot" style="background:#f59e0b"></div>Weather</div>
            <div class="legend-item"><div class="legend-dot" style="background:#22c55e"></div>GitHub</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="cosChart"></canvas></div>
      </div>
    </div>

    <div class="bottom-row">
      <div class="feed-card">
        <div class="feed-head">
          <span class="feed-title">Live Event Stream</span>
          <span class="feed-count" id="evCount">0 events</span>
        </div>
        <div class="feed-body" id="feedBody">
          <div class="empty-state">Waiting for events…</div>
        </div>
      </div>
      <div class="feed-card">
        <div class="feed-head">
          <span class="feed-title">Drift Alerts</span>
          <span class="feed-count" id="alCount">0</span>
        </div>
        <div class="feed-body" id="alertBody">
          <div class="empty-state">No alerts yet</div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const TOOL_COLORS = {
  'get_thread_replies':    '#06b6d4',
  'query_users':           '#a855f7',
  'get_current_weather':   '#f59e0b',
  'list_issues':           '#22c55e',
};
const TOOL_LABELS = {
  'get_thread_replies':   'Slack',
  'query_users':          'Postgres',
  'get_current_weather':  'Weather',
  'list_issues':          'GitHub',
};
const TOOL_KEYS = ['get_thread_replies','query_users','get_current_weather','list_issues'];

let psiChart, cosChart;
let seenEventTs = new Set();
let seenAlertCount = 0;
let polling = null;

function initCharts() {
  if (psiChart) psiChart.destroy();
  if (cosChart)  cosChart.destroy();

  const gridColor = 'rgba(30,45,69,.8)';
  const tickColor = '#4a6080';

  const makeDatasets = () => TOOL_KEYS.map(k => ({
    label: TOOL_LABELS[k],
    data: [],
    borderColor: TOOL_COLORS[k],
    backgroundColor: TOOL_COLORS[k] + '18',
    tension: .4, pointRadius: 0, borderWidth: 1.5, fill: false,
  }));

  const opts = (yMax) => ({
    responsive: true, maintainAspectRatio: false, animation: { duration: 0 },
    plugins: { legend: { display: false } },
    scales: {
      x: { display: false },
      y: { min: 0, max: yMax, grid: { color: gridColor },
           ticks: { color: tickColor, font: { size: 9 }, callback: v => v.toFixed(2) },
           border: { display: false } }
    }
  });

  psiChart = new Chart(document.getElementById('psiChart'), {
    type: 'line', data: { labels: [], datasets: makeDatasets() }, options: opts(.8)
  });
  cosChart = new Chart(document.getElementById('cosChart'), {
    type: 'line', data: { labels: [], datasets: makeDatasets() }, options: opts(.6)
  });
}

function pushChartPoint(toolName, psi, cosine, label) {
  const idx = TOOL_KEYS.indexOf(toolName);
  if (idx === -1) return;
  const maxPts = 80;

  [psiChart, cosChart].forEach((ch, ci) => {
    ch.data.labels.push(label);
    if (ch.data.labels.length > maxPts) ch.data.labels.shift();
    const val = ci === 0 ? psi : cosine;
    ch.data.datasets[idx].data.push(parseFloat(val.toFixed(4)));
    if (ch.data.datasets[idx].data.length > maxPts)
      ch.data.datasets[idx].data.shift();
    ch.update('none');
  });
}

function renderToolList(tools) {
  const el = document.getElementById('toolList');
  if (!tools.length) { el.innerHTML = '<div class="empty-state">No tools yet</div>'; return; }
  el.innerHTML = tools.map(t => {
    const sev = t.last_severity || 'none';
    return `<div class="tool-card sev-${sev}">
      <span class="tc-badge badge-${sev}">${sev}</span>
      <div class="tc-name">${t.tool_name}</div>
      <div class="tc-server">${t.server_id}</div>
      <div class="tc-metrics">
        <div class="tc-chip"><span>PSI </span>${(t.last_psi||0).toFixed(3)}</div>
        <div class="tc-chip"><span>cos </span>${(t.last_drift_score||0).toFixed(3)}</div>
        <div class="tc-chip"><span>n </span>${t.baseline_samples||0}</div>
      </div>
    </div>`;
  }).join('');
}

function renderFeed(events) {
  const el = document.getElementById('feedBody');
  const newEvs = events.filter(e => !seenEventTs.has(e.time + e.tool));
  if (!newEvs.length) return;
  newEvs.forEach(e => seenEventTs.add(e.time + e.tool));

  if (el.querySelector('.empty-state')) el.innerHTML = '';
  document.getElementById('evCount').textContent = seenEventTs.size + ' events';

  newEvs.reverse().forEach(e => {
    const alertHtml = e.has_alert
      ? `<div class="ev-drift">⚠ ${e.severity.toUpperCase()} — PSI:${e.psi.toFixed(3)} cos:${e.drift_score.toFixed(3)}</div>`
      : '';
    const row = document.createElement('div');
    row.className = 'ev' + (e.has_alert ? ' ev-alert' : '');
    row.innerHTML = `
      <div class="ev-time">${e.timestamp}</div>
      <div class="ev-body">
        <span class="ev-tool">${e.tool}</span>
        <span class="ev-phase-tag pt-${e.phase}">${e.phase}</span>
        ${alertHtml}
      </div>`;
    el.insertBefore(row, el.firstChild);
    if (el.children.length > 60) el.removeChild(el.lastChild);
  });

  // Update phase tag from latest event
  const latest = events[events.length - 1];
  if (latest) {
    const ph = latest.phase;
    const pt = document.getElementById('phaseTag');
    pt.className = 'phase-tag phase-' + ph;
    pt.textContent = '● ' + ph.toUpperCase();
    if (latest.has_alert) {
      document.getElementById('scTitle').textContent = '⚠ Drift detected: ' + latest.tool;
      document.getElementById('scDesc').textContent = latest.description;
    }
  }
}

function renderAlerts(alerts) {
  if (alerts.length <= seenAlertCount) return;
  const newAlerts = alerts.slice(seenAlertCount);
  seenAlertCount = alerts.length;
  document.getElementById('alCount').textContent = alerts.length;

  const el = document.getElementById('alertBody');
  if (el.querySelector('.empty-state')) el.innerHTML = '';

  newAlerts.reverse().forEach(a => {
    const div = document.createElement('div');
    div.className = 'al';
    div.innerHTML = `
      <div class="al-header">
        <span class="al-tool">${a.tool}</span>
        <span class="tc-badge badge-${a.severity}">${a.severity}</span>
      </div>
      <div class="al-metrics">
        <span>PSI ${a.psi.toFixed(3)}</span>
        <span>cos ${a.drift.toFixed(3)}</span>
        <span style="color:var(--muted)">${a.time}</span>
      </div>`;
    el.insertBefore(div, el.firstChild);
    if (el.children.length > 30) el.removeChild(el.lastChild);
  });
}

function updateStats(tools, alerts) {
  const totalCalls = tools.reduce((s, t) => s + (t.baseline_samples || 0), 0);
  const totalAlerts = alerts.length;
  const avgPsi = tools.length
    ? tools.reduce((s, t) => s + (t.last_psi || 0), 0) / tools.length : 0;
  const maxCos = tools.length
    ? Math.max(...tools.map(t => t.last_drift_score || 0)) : 0;

  document.getElementById('sCalls').textContent  = totalCalls;
  document.getElementById('sAlerts').textContent = totalAlerts;
  document.getElementById('sPsi').textContent    = avgPsi.toFixed(3);
  document.getElementById('sCos').textContent    = maxCos.toFixed(3);
  document.getElementById('hCalls').textContent  = totalCalls;
  document.getElementById('hAlerts').textContent = totalAlerts;
}

async function poll() {
  try {
    const [toolsRes, eventsRes, alertsRes, statusRes] = await Promise.all([
      fetch('/api/tools').then(r => r.json()),
      fetch('/api/events/recent?limit=50').then(r => r.json()),
      fetch('/api/alerts?limit=30').then(r => r.json()),
      fetch('/api/status').then(r => r.json()),
    ]);

    const tools  = toolsRes.tools   || [];
    const events = eventsRes.events || [];
    const alerts = alertsRes.alerts || [];

    renderToolList(tools);
    renderFeed(events);
    renderAlerts(alerts);
    updateStats(tools, alerts);

    // Push timeline chart data
    events.filter(e => !seenEventTs.has('chart_' + e.time + e.tool)).forEach(e => {
      seenEventTs.add('chart_' + e.time + e.tool);
      pushChartPoint(e.tool, e.psi, e.drift_score, e.timestamp);
    });

    const running = statusRes.simulation_active;
    document.getElementById('runDot').className   = 'dot' + (running ? ' active' : '');
    document.getElementById('runLabel').textContent = running ? 'running' : 'idle';
    document.getElementById('runLabel').style.color = running ? 'var(--green)' : 'var(--muted)';
  } catch(e) {
    console.warn('Poll error', e);
  }
}

async function startSim() {
  await fetch('/api/simulation/start', { method: 'POST' });
  document.getElementById('btnRun').style.display  = 'none';
  document.getElementById('btnStop').style.display = 'inline-block';
  document.getElementById('scTitle').textContent   = 'Simulation running — monitoring 4 MCP servers';
  document.getElementById('scDesc').textContent    = 'Building embedding baselines, then injecting drift. Watch PSI and cosine scores climb.';
  const pt = document.getElementById('phaseTag');
  pt.className = 'phase-tag phase-baseline';
  pt.textContent = '● BASELINE';
  if (polling) clearInterval(polling);
  polling = setInterval(poll, 800);
  poll();
}

async function stopSim() {
  await fetch('/api/simulation/stop', { method: 'POST' });
  document.getElementById('btnRun').style.display  = 'inline-block';
  document.getElementById('btnStop').style.display = 'none';
  const pt = document.getElementById('phaseTag');
  pt.className = 'phase-tag phase-idle';
  pt.textContent = '● PAUSED';
}

async function resetSim() {
  await fetch('/api/simulation/stop', { method: 'POST' });
  document.getElementById('btnRun').style.display  = 'inline-block';
  document.getElementById('btnStop').style.display = 'none';
  seenEventTs.clear(); seenAlertCount = 0;
  document.getElementById('feedBody').innerHTML  = '<div class="empty-state">Waiting for events…</div>';
  document.getElementById('alertBody').innerHTML = '<div class="empty-state">No alerts yet</div>';
  document.getElementById('evCount').textContent = '0 events';
  document.getElementById('alCount').textContent = '0';
  document.getElementById('scTitle').textContent = 'Ready — click Run Demo to start';
  document.getElementById('scDesc').textContent  = 'Monitors 4 MCP server scenarios: Slack, PostgreSQL, Weather API, GitHub.';
  const pt = document.getElementById('phaseTag');
  pt.className = 'phase-tag phase-idle'; pt.textContent = '● IDLE';
  document.getElementById('runDot').className   = 'dot';
  document.getElementById('runLabel').textContent = 'idle';
  document.getElementById('runLabel').style.color = 'var(--muted)';
  initCharts();
  renderToolList([]);
  ['sCalls','sAlerts','hCalls','hAlerts'].forEach(id => document.getElementById(id).textContent = '0');
  ['sPsi','sCos'].forEach(id => document.getElementById(id).textContent = '0.000');
  if (polling) clearInterval(polling);
}

// Init
initCharts();
// Passive poll to pick up state if server already running
setInterval(poll, 2000);
poll();
</script>
</body>
</html>
"""

from core.drift_engine import DriftDetector, ToolResponse
from demo.simulation import SCENARIOS, run_simulation

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Semantic Drift Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "/tmp/drift_demo.db"
detector = DriftDetector(
    db_path=DB_PATH,
    baseline_window=50,
    detection_window=15,
    min_baseline_samples=10,
)

_simulation_running = False
_simulation_thread = None
_live_events = []  # in-memory event stream for dashboard
_call_timeline = []  # (timestamp, tool, psi, cosine, severity)

# ---------------------------------------------------------------------------
# Background simulation runner
# ---------------------------------------------------------------------------

def _run_demo_simulation():
    global _simulation_running, _live_events, _call_timeline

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

                # Retrieve most recent metrics
                statuses = detector.get_tool_status()
                tool_status = next(
                    (s for s in statuses if s["tool_name"] == scenario.tool_name),
                    {}
                )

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
    return HTMLResponse(content=DASHBOARD_HTML)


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
    global _simulation_running, _simulation_thread, _live_events, _call_timeline
    if _simulation_running:
        return {"status": "already_running"}

    # Reset
    _live_events.clear()
    _call_timeline.clear()
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    # Reinit detector
    global detector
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
    return {"events": _live_events[-limit:]}


@app.get("/api/timeline")
def get_timeline():
    return {"timeline": _call_timeline[-200:]}


@app.post("/api/acknowledge/{server_id}/{tool_name}")
def acknowledge_drift(server_id: str, tool_name: str):
    detector.acknowledge_drift(tool_name, server_id)
    return {"status": "acknowledged", "tool": tool_name, "server": server_id}


@app.post("/api/ingest")
def ingest_response(body: dict):
    """Manual ingestion endpoint for real MCP integrations."""
    response = ToolResponse(
        tool_name=body.get("tool_name", "unknown"),
        server_id=body.get("server_id", "unknown"),
        content=body.get("content", ""),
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)