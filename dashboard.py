"""
Live Gauge-Reading Dashboard
============================
Streams your webcam through the trained YOLO-pose model and shows:
  • live annotated video (bbox, pivot, tip, needle line)
  • detected angle (0-360°)
  • gauge reading estimate (low / normal / high)

Usage:
  python dashboard.py --weights runs/pose/gauge_pose/weights/best.pt
  Then open http://localhost:5000 in your browser.
"""

import io
import os
import sys
import math
import time
import json
import argparse
import threading
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
#  Attempt to import ultralytics — fall back gracefully
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
except ImportError:
    # If installed in pylibs
    pylibs = os.path.join(os.path.dirname(__file__), "pylibs")
    if os.path.isdir(pylibs):
        sys.path.insert(0, pylibs)
    from ultralytics import YOLO

try:
    from flask import Flask, Response, render_template_string, jsonify
except ImportError:
    pylibs = os.path.join(os.path.dirname(__file__), "pylibs")
    if os.path.isdir(pylibs):
        sys.path.insert(0, pylibs)
    from flask import Flask, Response, render_template_string, jsonify

# ---------------------------------------------------------------------------
#  App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Global state shared between camera thread and web server
latest_frame = None
latest_data = {
    "angle": None,
    "status": "No Detection",
    "confidence": 0.0,
    "pivot": None,
    "tip": None,
}
frame_lock = threading.Lock()
data_lock = threading.Lock()

# ---------------------------------------------------------------------------
#  Angle → reading logic
# ---------------------------------------------------------------------------
def angle_to_reading(angle_deg, arc_start=220, arc_end=-40):
    """
    Convert a detected needle angle to a 0-100% reading.
    Default assumes gauge sweeps from 220° (empty/low) to -40°/320° (full/high)
    going clockwise — the most common analog gauge layout.
    """
    # Normalise to 0-360
    arc_start = arc_start % 360
    arc_end = arc_end % 360
    angle_deg = angle_deg % 360

    sweep = (arc_start - arc_end) % 360
    pos = (arc_start - angle_deg) % 360
    pct = (pos / sweep) * 100.0
    return max(0.0, min(100.0, pct))


def pct_to_status(pct):
    if pct < 25:
        return "LOW"
    elif pct > 75:
        return "HIGH"
    else:
        return "NORMAL"


# ---------------------------------------------------------------------------
#  Camera + inference thread
# ---------------------------------------------------------------------------
def camera_loop(model, camera_id, conf_thresh):
    global latest_frame, latest_data

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[dashboard] ERROR: cannot open camera", camera_id)
        return

    print(f"[dashboard] Camera {camera_id} opened — streaming…")

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        display = frame.copy()
        det_data = {
            "angle": None,
            "reading_pct": None,
            "status": "No Detection",
            "confidence": 0.0,
            "pivot": None,
            "tip": None,
        }

        # Run YOLO-pose inference
        results = model.predict(frame, conf=conf_thresh, verbose=False)

        for r in results:
            if r.keypoints is None or len(r.keypoints) == 0:
                continue

            boxes = r.boxes
            kpts = r.keypoints.data  # shape (N, K, 3) — x, y, conf

            for i in range(len(kpts)):
                # Keypoints: 0 = pivot, 1 = tip
                pivot = kpts[i][0]
                tip = kpts[i][1]
                px, py = int(pivot[0].item()), int(pivot[1].item())
                tx, ty = int(tip[0].item()), int(tip[1].item())

                # Angle in degrees (atan2 gives standard math angle)
                angle = math.degrees(math.atan2(ty - py, tx - px)) % 360

                # Reading percentage
                reading_pct = angle_to_reading(angle)
                status = pct_to_status(reading_pct)

                conf = float(boxes.conf[i].item()) if i < len(boxes) else 0.0

                # Draw on frame
                # Bounding box
                if i < len(boxes):
                    x1, y1, x2, y2 = boxes.xyxy[i].int().tolist()
                    color = (0, 255, 255)  # cyan
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

                # Needle line
                cv2.line(display, (px, py), (tx, ty), (255, 255, 255), 2, cv2.LINE_AA)

                # Pivot (magenta)
                cv2.circle(display, (px, py), 8, (255, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(display, (px, py), 8, (255, 255, 255), 2, cv2.LINE_AA)

                # Tip (green)
                cv2.circle(display, (tx, ty), 8, (0, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(display, (tx, ty), 8, (255, 255, 255), 2, cv2.LINE_AA)

                # Angle text near the gauge
                label = f"{angle:.1f} deg | {reading_pct:.0f}% | {status}"
                if i < len(boxes):
                    lx, ly = x1, y1 - 12
                else:
                    lx, ly = px, py - 20
                cv2.putText(display, label, (lx, max(20, ly)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255), 2, cv2.LINE_AA)

                det_data = {
                    "angle": round(angle, 1),
                    "reading_pct": round(reading_pct, 1),
                    "status": status,
                    "confidence": round(conf, 3),
                    "pivot": [px, py],
                    "tip": [tx, ty],
                }
                break  # use the first (highest-conf) detection

        # Encode frame as JPEG
        _, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])

        with frame_lock:
            latest_frame = buf.tobytes()
        with data_lock:
            latest_data = det_data


# ---------------------------------------------------------------------------
#  Flask routes
# ---------------------------------------------------------------------------
def gen_frames():
    """Yield MJPEG frames."""
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)  # ~30 fps cap


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/data")
def data():
    with data_lock:
        return jsonify(latest_data)


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


# ---------------------------------------------------------------------------
#  Dashboard HTML
# ---------------------------------------------------------------------------
DASHBOARD_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gauge Vision — Live Dashboard</title>
<meta name="description" content="Real-time analog gauge reading dashboard powered by YOLO-pose deep learning">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.7);
    --bg-glass: rgba(255, 255, 255, 0.04);
    --border: rgba(255, 255, 255, 0.08);
    --border-glow: rgba(99, 102, 241, 0.3);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --accent: #6366f1;
    --accent-light: #818cf8;
    --green: #10b981;
    --green-glow: rgba(16, 185, 129, 0.25);
    --yellow: #f59e0b;
    --yellow-glow: rgba(245, 158, 11, 0.25);
    --red: #ef4444;
    --red-glow: rgba(239, 68, 68, 0.25);
    --cyan: #22d3ee;
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: 'Inter', -apple-system, sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Animated background */
  body::before {
    content: '';
    position: fixed;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background:
      radial-gradient(ellipse 600px 600px at 20% 20%, rgba(99, 102, 241, 0.08), transparent),
      radial-gradient(ellipse 500px 500px at 80% 80%, rgba(16, 185, 129, 0.06), transparent),
      radial-gradient(ellipse 400px 400px at 50% 50%, rgba(34, 211, 238, 0.04), transparent);
    animation: bgDrift 20s ease-in-out infinite alternate;
    z-index: 0;
    pointer-events: none;
  }
  @keyframes bgDrift {
    0% { transform: translate(0, 0) rotate(0deg); }
    100% { transform: translate(-3%, -2%) rotate(3deg); }
  }

  /* Header */
  .header {
    position: relative;
    z-index: 10;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 32px;
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(20px);
    background: rgba(10, 14, 26, 0.8);
  }

  .header-left {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--accent), var(--cyan));
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    font-weight: 800;
    color: #fff;
    box-shadow: 0 0 20px rgba(99, 102, 241, 0.3);
  }

  .header h1 {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, var(--text-primary), var(--accent-light));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  .header h1 span {
    font-weight: 400;
    color: var(--text-secondary);
    -webkit-text-fill-color: var(--text-secondary);
  }

  .live-badge {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 20px;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
    font-size: 13px;
    font-weight: 600;
    color: var(--green);
  }

  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    animation: pulse 2s ease-in-out infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.5); }
    50% { opacity: 0.7; box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
  }

  /* Main layout */
  .main {
    position: relative;
    z-index: 10;
    display: grid;
    grid-template-columns: 1fr 380px;
    gap: 24px;
    padding: 24px 32px;
    max-width: 1600px;
    margin: 0 auto;
    min-height: calc(100vh - 90px);
  }

  /* Cards */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    backdrop-filter: blur(20px);
    overflow: hidden;
    transition: border-color 0.3s ease;
  }

  .card:hover {
    border-color: var(--border-glow);
  }

  .card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
  }

  .card-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  /* Video feed */
  .video-card {
    display: flex;
    flex-direction: column;
  }

  .video-wrapper {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px;
    background: #000;
    min-height: 480px;
    position: relative;
  }

  .video-wrapper img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    border-radius: 8px;
  }

  .no-signal {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 16px;
    color: var(--text-muted);
    font-size: 15px;
  }

  .no-signal-icon {
    font-size: 48px;
    opacity: 0.3;
  }

  /* Sidebar panels */
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  /* Angle display */
  .angle-display {
    text-align: center;
    padding: 28px 20px;
  }

  .angle-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 64px;
    font-weight: 700;
    line-height: 1;
    background: linear-gradient(135deg, #fff, var(--cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
    transition: all 0.3s ease;
  }

  .angle-unit {
    font-size: 14px;
    color: var(--text-muted);
    font-weight: 500;
    letter-spacing: 1px;
  }

  /* Gauge meter visual */
  .gauge-meter {
    padding: 24px 20px;
  }

  .meter-svg {
    width: 100%;
    max-width: 280px;
    margin: 0 auto;
    display: block;
  }

  .meter-track {
    fill: none;
    stroke: rgba(255,255,255,0.06);
    stroke-width: 18;
    stroke-linecap: round;
  }

  .meter-fill {
    fill: none;
    stroke-width: 18;
    stroke-linecap: round;
    transition: stroke-dashoffset 0.5s ease, stroke 0.5s ease;
    filter: drop-shadow(0 0 8px var(--accent));
  }

  .meter-label {
    text-anchor: middle;
    font-family: 'JetBrains Mono', monospace;
    fill: var(--text-primary);
    font-size: 32px;
    font-weight: 700;
  }

  .meter-sublabel {
    text-anchor: middle;
    fill: var(--text-muted);
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 1px;
  }

  /* Status badge */
  .status-section {
    padding: 20px;
  }

  .status-badge {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 14px 20px;
    border-radius: 12px;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 1px;
    transition: all 0.4s ease;
  }

  .status-badge.low {
    background: var(--red-glow);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: var(--red);
  }

  .status-badge.normal {
    background: var(--green-glow);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: var(--green);
  }

  .status-badge.high {
    background: var(--yellow-glow);
    border: 1px solid rgba(245, 158, 11, 0.4);
    color: var(--yellow);
  }

  .status-badge.none {
    background: var(--bg-glass);
    border: 1px solid var(--border);
    color: var(--text-muted);
  }

  .status-icon {
    font-size: 22px;
  }

  /* Stats grid */
  .stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    padding: 20px;
  }

  .stat-item {
    background: var(--bg-glass);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    transition: border-color 0.3s ease;
  }

  .stat-item:hover {
    border-color: var(--border-glow);
  }

  .stat-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 4px;
  }

  .stat-label {
    font-size: 11px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 500;
  }

  /* History log */
  .history {
    padding: 16px 20px;
    max-height: 180px;
    overflow-y: auto;
  }

  .history::-webkit-scrollbar { width: 4px; }
  .history::-webkit-scrollbar-track { background: transparent; }
  .history::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

  .history-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
    animation: fadeIn 0.3s ease;
  }

  .history-item:last-child { border-bottom: none; }

  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(-4px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .history-time {
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
  }

  .history-angle {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: var(--cyan);
  }

  .history-status {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
  }

  .history-status.low { background: var(--red-glow); color: var(--red); }
  .history-status.normal { background: var(--green-glow); color: var(--green); }
  .history-status.high { background: var(--yellow-glow); color: var(--yellow); }

  /* Responsive */
  @media (max-width: 900px) {
    .main {
      grid-template-columns: 1fr;
      padding: 16px;
    }
    .video-wrapper { min-height: 300px; }
    .angle-value { font-size: 48px; }
  }
</style>
</head>
<body>

<header class="header">
  <div class="header-left">
    <div class="logo">G</div>
    <h1>Gauge Vision <span>— Live Dashboard</span></h1>
  </div>
  <div class="live-badge">
    <div class="live-dot"></div>
    LIVE
  </div>
</header>

<main class="main">
  <!-- Left: Video Feed -->
  <div class="card video-card">
    <div class="card-header">
      <span class="card-title">📹 Webcam Feed</span>
      <span class="card-title" id="fps-display" style="color: var(--cyan);">-- FPS</span>
    </div>
    <div class="video-wrapper">
      <img id="video-stream" src="/video_feed" alt="Live webcam feed">
    </div>
  </div>

  <!-- Right: Sidebar -->
  <div class="sidebar">

    <!-- Angle readout -->
    <div class="card">
      <div class="card-header">
        <span class="card-title">🎯 Detected Angle</span>
      </div>
      <div class="angle-display">
        <div class="angle-value" id="angle-value">--</div>
        <div class="angle-unit">DEGREES</div>
      </div>
    </div>

    <!-- Gauge meter -->
    <div class="card">
      <div class="card-header">
        <span class="card-title">📊 Gauge Reading</span>
      </div>
      <div class="gauge-meter">
        <svg class="meter-svg" viewBox="0 0 200 130">
          <path class="meter-track"
                d="M 20 110 A 80 80 0 0 1 180 110" />
          <path class="meter-fill" id="meter-fill"
                d="M 20 110 A 80 80 0 0 1 180 110"
                stroke="var(--accent)"
                stroke-dasharray="251"
                stroke-dashoffset="251" />
          <text class="meter-label" x="100" y="100" id="meter-pct">--%</text>
          <text class="meter-sublabel" x="100" y="118">READING</text>
        </svg>
      </div>

      <!-- Status -->
      <div class="status-section">
        <div class="status-badge none" id="status-badge">
          <span class="status-icon">⏳</span>
          <span id="status-text">Waiting…</span>
        </div>
      </div>
    </div>

    <!-- Stats -->
    <div class="card">
      <div class="card-header">
        <span class="card-title">📈 Detection Stats</span>
      </div>
      <div class="stats-grid">
        <div class="stat-item">
          <div class="stat-value" id="conf-value">--</div>
          <div class="stat-label">Confidence</div>
        </div>
        <div class="stat-item">
          <div class="stat-value" id="detect-count">0</div>
          <div class="stat-label">Detections</div>
        </div>
        <div class="stat-item">
          <div class="stat-value" id="pivot-display">--</div>
          <div class="stat-label">Pivot (px)</div>
        </div>
        <div class="stat-item">
          <div class="stat-value" id="tip-display">--</div>
          <div class="stat-label">Tip (px)</div>
        </div>
      </div>
    </div>

    <!-- History -->
    <div class="card" style="flex: 1;">
      <div class="card-header">
        <span class="card-title">🕐 Recent Readings</span>
      </div>
      <div class="history" id="history-log"></div>
    </div>

  </div>
</main>

<script>
  const ARC_LEN = 251;
  let detectCount = 0;
  let lastStatus = null;
  let frameCount = 0;
  let lastFpsTime = Date.now();

  // FPS counter from MJPEG stream
  const stream = document.getElementById('video-stream');
  stream.onload = () => {
    frameCount++;
    const now = Date.now();
    if (now - lastFpsTime >= 1000) {
      document.getElementById('fps-display').textContent = frameCount + ' FPS';
      frameCount = 0;
      lastFpsTime = now;
    }
  };

  function getStatusColor(status) {
    switch(status) {
      case 'LOW': return { color: '#ef4444', stroke: '#ef4444' };
      case 'NORMAL': return { color: '#10b981', stroke: '#10b981' };
      case 'HIGH': return { color: '#f59e0b', stroke: '#f59e0b' };
      default: return { color: '#64748b', stroke: '#6366f1' };
    }
  }

  function getStatusIcon(status) {
    switch(status) {
      case 'LOW': return '🔴';
      case 'NORMAL': return '🟢';
      case 'HIGH': return '🟡';
      default: return '⏳';
    }
  }

  function addHistory(angle, status) {
    const log = document.getElementById('history-log');
    const now = new Date().toLocaleTimeString();
    const cls = status.toLowerCase();
    const item = document.createElement('div');
    item.className = 'history-item';
    item.innerHTML = `
      <span class="history-time">${now}</span>
      <span class="history-angle">${angle}°</span>
      <span class="history-status ${cls}">${status}</span>
    `;
    log.insertBefore(item, log.firstChild);
    // Keep max 30 items
    while (log.children.length > 30) log.removeChild(log.lastChild);
  }

  async function pollData() {
    try {
      const res = await fetch('/data');
      const d = await res.json();

      const angleEl = document.getElementById('angle-value');
      const meterFill = document.getElementById('meter-fill');
      const meterPct = document.getElementById('meter-pct');
      const badge = document.getElementById('status-badge');
      const statusText = document.getElementById('status-text');

      if (d.angle !== null && d.angle !== undefined) {
        angleEl.textContent = d.angle.toFixed(1) + '°';

        const pct = d.reading_pct || 0;
        const offset = ARC_LEN - (ARC_LEN * pct / 100);
        meterFill.style.strokeDashoffset = offset;
        meterPct.textContent = pct.toFixed(0) + '%';

        const sc = getStatusColor(d.status);
        meterFill.style.stroke = sc.stroke;
        meterFill.style.filter = `drop-shadow(0 0 8px ${sc.stroke})`;

        badge.className = 'status-badge ' + d.status.toLowerCase();
        statusText.textContent = d.status;
        badge.querySelector('.status-icon').textContent = getStatusIcon(d.status);

        document.getElementById('conf-value').textContent =
          (d.confidence * 100).toFixed(1) + '%';

        if (d.pivot)
          document.getElementById('pivot-display').textContent =
            d.pivot[0] + ',' + d.pivot[1];
        if (d.tip)
          document.getElementById('tip-display').textContent =
            d.tip[0] + ',' + d.tip[1];

        detectCount++;
        document.getElementById('detect-count').textContent = detectCount;

        // Log history every ~2 seconds (poll is 200ms, so every 10th)
        if (detectCount % 10 === 0 || d.status !== lastStatus) {
          addHistory(d.angle.toFixed(1), d.status);
          lastStatus = d.status;
        }
      } else {
        angleEl.textContent = '--';
        meterPct.textContent = '--%';
        meterFill.style.strokeDashoffset = ARC_LEN;
        badge.className = 'status-badge none';
        statusText.textContent = 'No Detection';
        badge.querySelector('.status-icon').textContent = '⏳';
      }
    } catch (e) {
      console.error('Poll error:', e);
    }
  }

  // Poll detection data every 200ms
  setInterval(pollData, 200);
</script>

</body>
</html>
"""


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Live Gauge-Reading Dashboard")
    ap.add_argument("--weights", default="runs/pose/gauge_pose/weights/best.pt",
                    help="path to trained YOLO-pose weights")
    ap.add_argument("--camera", type=int, default=0,
                    help="camera index (default 0)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="detection confidence threshold")
    ap.add_argument("--port", type=int, default=5000,
                    help="web server port")
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        print(f"[dashboard] ERROR: weights file not found: {args.weights}")
        print("  Run train_pose.py first, or pass --weights /path/to/best.pt")
        sys.exit(1)

    print(f"[dashboard] Loading model from {args.weights} …")
    model = YOLO(args.weights)

    # Start camera thread
    cam_thread = threading.Thread(target=camera_loop,
                                  args=(model, args.camera, args.conf),
                                  daemon=True)
    cam_thread.start()

    print(f"[dashboard] Dashboard running at http://localhost:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
