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
  if (status.includes("LOW ALERT")) return "#ff5555"; // Red
  if (status.includes("HIGH ALERT") || status.includes("WARNING")) return "#ffb84d"; // Orange
  return "#39ff9c"; // Cyberpunk Neon Green
}

async function poll() {
  try {
    const res = await fetch("/reading");
    const data = await res.json();
    document.getElementById("sync-status").textContent = "SYNC_STATUS: OK";

    if (!data.detected) {
      const badge = document.getElementById("status-badge");
      badge.textContent = "NO SIGNAL";
      badge.style.color = "#888888"; // Gray out when signal is lost
      badge.style.borderColor = "#888888";
      document.getElementById("conf-readout").textContent = "CONF: --";
      document.getElementById("pct-text").style.color = "#ffffff";
    } else {
      const pct = data.percent;
      const angle = data.angle;

      // Analytics tracking
      trend.push(pct);
      if (trend.length > MAX_TREND) trend.shift();
      peak = peak === null ? pct : Math.max(peak, pct);
      low = low === null ? pct : Math.min(low, pct);

      // Visual Gauge SVG update
      const sweepFrac = (angle - EMPTY_ANGLE) / (FULL_ANGLE - EMPTY_ANGLE);
      const dash = CIRC * Math.max(0, Math.min(1, sweepFrac)) * 0.75;
      document.getElementById("gauge-arc").setAttribute("stroke-dasharray", `${dash} ${CIRC}`);
      
      // Update Text
      const pctText = document.getElementById("pct-text");
      pctText.textContent = pct.toFixed(1) + "%";
      document.getElementById("angle-text").textContent = "Angle: " + angle.toFixed(1) + "\u00b0";

      // --- DYNAMIC ALERT STYLING ---
      const color = statusColor(data.status);
      const badge = document.getElementById("status-badge");
      badge.textContent = data.status;
      badge.style.color = color;
      badge.style.borderColor = color;
      
      // Update the Gauge Ring Color (SVG uses 'stroke')
      document.getElementById("gauge-arc").style.stroke = color;
      
      // Update the Text Color (SVG uses 'fill', standard HTML uses 'color')
      if (data.status !== "NORMAL") {
          pctText.style.color = color;
          pctText.style.fill = color; 
      } else {
          pctText.style.color = "#ffffff";
          pctText.style.fill = "#ffffff"; 
      }

      // Update minor stats
      document.getElementById("peak-value").textContent = peak.toFixed(1) + "%";
      document.getElementById("low-value").textContent = low.toFixed(1) + "%";
      document.getElementById("conf-readout").textContent = "CONF: " + (data.confidence * 100).toFixed(0) + "%";

      renderSpark();
    }

    // CRASH-PROOF POLLING: Schedule the next fetch only after this one successfully updates the UI
    setTimeout(poll, 100); 

  } catch (e) {
    document.getElementById("sync-status").textContent = "SYNC_STATUS: ERROR";
    console.error("Telemetry fetch error:", e);
    // Wait 1 full second before retrying if the server drops out
    setTimeout(poll, 1000);
  }
}

// Kick off the very first poll (removed setInterval)
poll();