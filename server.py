"""
Flask backend for the gauge dashboard. Runs entirely on onnxruntime --
no PyTorch required for inference. Reads the webcam in a background
thread, runs inference on each frame, and serves both an MJPEG video
stream (with the needle overlay burned in) and a JSON /reading endpoint
that the frontend polls.

If onnxruntime can't load (e.g. still blocked by the missing VC++
runtime), this falls back to a MOCK reader that produces a slowly
oscillating fake signal -- so you can fully test the Flask routes, the
MJPEG stream, and the frontend polling/SVG logic tonight, independent of
whether the real model loads. Swap happens automatically, no code
changes needed once onnxruntime works.
"""
import math
import time
import threading

import cv2
from flask import Flask, Response, jsonify, render_template, request 

app = Flask(__name__)

# -- Load the real reader, or fall back to mock data ----------------------
try:
    from inference import GaugeReader
    reader = GaugeReader(model_path="best.onnx")
    MOCK_MODE = False
    print("[OK] onnxruntime loaded -- running with the real model.")
except Exception as e:
    print(f"[WARN] Could not load the ONNX model ({e!r}).")
    print("[WARN] Running in MOCK MODE -- dashboard will show simulated data.")
    MOCK_MODE = True

    class MockReader:
        """Fakes a needle slowly sweeping so the frontend has something
        real to render and animate while onnxruntime is unavailable."""
        def read(self, frame):
            t = time.time()
            pct = 74 + 8 * math.sin(t / 6)
            angle = 210 + (pct / 100) * (330 - 210)
            h, w = frame.shape[:2]
            px, py = w // 2, h // 2
            tx = px + int(min(h, w) * 0.2 * math.cos(math.radians(angle)))
            ty = py + int(min(h, w) * 0.2 * math.sin(math.radians(angle)))
            return {
                "detected": True,
                "confidence": 0.93,
                "pivot": (px, py),
                "tip": (tx, ty),
                "angle": angle,
                "percent": max(0.0, min(100.0, pct)),
                "status": "LOW ALERT" if pct < 20 else "NORMAL",
            }
            
        def set_calibration(self, empty, full):
            # Mock reader doesn't really need to calibrate, but we add the 
            # method so it doesn't crash if you click the button in mock mode!
            pass

    reader = MockReader()

# -- Shared state between the camera thread and the Flask routes ---------
state_lock = threading.Lock()
state = {"frame": None, "result": {"detected": False, "confidence": 0.0}}


def classify_range(percent):
    """
    Returns 'LOW ALERT' when percent is below 25, otherwise 'NORMAL'.
    """
    if percent < 25:
        return "LOW ALERT"
    return "NORMAL"


def get_interval(percent, major_step=20):
    """
    Returns the (lower, upper) minor-interval bucket for a given percent.
    Default: major_step=20 gives minor buckets of 2.0 units each.
    """
    minor_step = major_step / 10.0
    lower = (percent // minor_step) * minor_step
    upper = lower + minor_step
    return round(lower, 2), round(upper, 2)


def camera_loop():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (index 0). Check camera permissions/index.")
        return
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        frame = cv2.resize(frame, (800, 600))
        result = reader.read(frame)
        
        # --- INJECT CUSTOM ALERT LOGIC HERE ---
        if result and result.get("detected") and "percent" in result:
            pct = result["percent"]
            result["status"] = classify_range(pct)
            result["interval"] = get_interval(pct)
        # --------------------------------------
        
        with state_lock:
            state["frame"] = frame
            state["result"] = result


def draw_overlay(frame, result):
    frame = frame.copy()
    if result.get("detected"):
        px, py = int(result["pivot"][0]), int(result["pivot"][1])
        tx, ty = int(result["tip"][0]), int(result["tip"][1])
        color = (156, 255, 57)  # BGR -- matches the dashboard's #39ff9c accent
        cv2.line(frame, (px, py), (tx, ty), color, 2, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 6, color, -1)
        cv2.circle(frame, (tx, ty), 5, color, -1)
    return frame


def mjpeg_generator():
    while True:
        with state_lock:
            frame = state["frame"]
            result = state["result"]
        if frame is None:
            time.sleep(0.05)
            continue
        annotated = draw_overlay(frame, result)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        time.sleep(0.03)  # roughly caps stream at ~30fps


@app.route("/")
def index():
    return render_template("index.html", mock_mode=MOCK_MODE)


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/reading")
def reading():
    with state_lock:
        result = dict(state["result"])
    return jsonify(result)


# --- NEW ROUTE: DYNAMIC CALIBRATION ---
@app.route("/calibrate", methods=["POST"])
def calibrate():
    """Receives new angle bounds from the dashboard UI and updates the AI."""
    data = request.json
    if data and "empty_angle" in data and "full_angle" in data:
        # Update the real AI model (or the mock model)
        if hasattr(reader, 'set_calibration'):
            reader.set_calibration(data["empty_angle"], data["full_angle"])
        return jsonify({"status": "success", "message": "Calibration updated!"})
    return jsonify({"status": "error"}), 400


if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)