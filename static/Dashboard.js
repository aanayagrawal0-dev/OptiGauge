const EMPTY_ANGLE = 210;
const FULL_ANGLE = 330;
const R = 80;
const CIRC = 2 * Math.PI * R;

const trend = [];
const MAX_TREND = 24;
let peak = null;
let low = null;

function updateClock() {
  document.getElementById("clock").textContent = new Date().toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

function renderSpark() {
  if (trend.length < 2) return;
  const min = Math.min(...trend);
  const max = Math.max(...trend);
  const range = (max - min) || 1;
  const w = 300, h = 60;
  const points = trend
    .map((v, i) => {
      const x = (i / (trend.length - 1)) * w;
      const y = h - ((v - min) / range) * (h - 8) - 4;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  document.getElementById("spark-line").setAttribute("points", points);
}

function statusColor(status) {
  if (status === "LOW ALERT") return "#ff5555";
  if (status === "HIGH ALERT") return "#ffb84d";
  return "#39ff9c";
}

async function poll() {
  try {
    const res = await fetch("/reading");
    const data = await res.json();
    document.getElementById("sync-status").textContent = "SYNC_STATUS: OK";

    if (!data.detected) {
      const badge = document.getElementById("status-badge");
      badge.textContent = "NO SIGNAL";
      badge.style.color = "#ff5555";
      badge.style.borderColor = "#ff5555";
      document.getElementById("conf-readout").textContent = "CONF: --";
      return;
    }

    const pct = data.percent;
    const angle = data.angle;

    trend.push(pct);
    if (trend.length > MAX_TREND) trend.shift();
    peak = peak === null ? pct : Math.max(peak, pct);
    low = low === null ? pct : Math.min(low, pct);

    const sweepFrac = (angle - EMPTY_ANGLE) / (FULL_ANGLE - EMPTY_ANGLE);
    const dash = CIRC * Math.max(0, Math.min(1, sweepFrac)) * 0.75;
    document.getElementById("gauge-arc").setAttribute("stroke-dasharray", `${dash} ${CIRC}`);
    document.getElementById("pct-text").textContent = pct.toFixed(1) + "%";
    document.getElementById("angle-text").textContent = "Angle: " + angle.toFixed(1) + "\u00b0";

    const color = statusColor(data.status);
    const badge = document.getElementById("status-badge");
    badge.textContent = data.status;
    badge.style.color = color;
    badge.style.borderColor = color;

    document.getElementById("peak-value").textContent = peak.toFixed(1) + "%";
    document.getElementById("low-value").textContent = low.toFixed(1) + "%";
    document.getElementById("conf-readout").textContent =
      "CONF: " + (data.confidence * 100).toFixed(0) + "%";

    renderSpark();
  } catch (e) {
    document.getElementById("sync-status").textContent = "SYNC_STATUS: ERROR";
  }
}

setInterval(poll, 500);
poll();