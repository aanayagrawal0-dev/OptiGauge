"""
Torch-free gauge inference using onnxruntime.

Wraps the exported YOLO11n-pose ONNX model (best.onnx). No PyTorch
dependency -- this is the piece that runs locally without needing the
VC++ redistributable torch requires.
"""
import math
import threading

import cv2
import numpy as np
import onnxruntime as ort

IMG_SIZE    = 640
CONF_THRESH = 0.25

# Match this to your alert_logic.py thresholds.
LOW_ALERT_THRESHOLD = 20.0


def calculate_tip_angle(pivot, tip):
    """
    Returns needle tip angle in degrees (0-360).
    Uses custom Cartesian logic to invert Y (up = positive).
    """
    cx, cy = pivot
    tx, ty = tip

    dx = tx - cx
    dy = cy - ty      # invert Y → standard Cartesian (up = positive)

    angle = math.degrees(math.atan2(dy, dx)) % 360
    return float(angle)


def angle_to_percent(angle, empty_angle, full_angle):
    span = (full_angle - empty_angle) % 360
    pos  = (angle       - empty_angle) % 360
    
    if span == 0: 
        return 0.0 # Safety check to prevent division by zero
        
    pct  = (pos / span) * 100
    return max(0.0, min(100.0, pct))


class GaugeReader:
    """
    Thread-safe wrapper around one onnxruntime session. Construct ONCE at
    startup and reuse across frames.
    """

    def __init__(self, model_path="best.onnx"):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        
        # Default calibration (can now be changed dynamically via the UI)
        self.empty_angle = 210.0
        self.full_angle = 330.0

    def set_calibration(self, empty, full):
        """Updates the calibration angles on the fly."""
        with self._lock:
            self.empty_angle = float(empty)
            self.full_angle = float(full)

    def read(self, frame):
        """
        frame: BGR numpy array (as read by cv2.VideoCapture).
        Returns a dict with detection status, coordinates, and calculated angles/percentages.
        """
        h0, w0 = frame.shape[:2]
        scale = IMG_SIZE / max(h0, w0)
        nh, nw = int(h0 * scale), int(w0 * scale)
        resized = cv2.resize(frame, (nw, nh))
        canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        with self._lock:
            out = self.session.run(None, {self.input_name: blob})[0]

        out = out[0].T  # (8400, 11): [cx,cy,w,h,conf, kx1,ky1,kv1, kx2,ky2,kv2]
        best_idx = int(np.argmax(out[:, 4]))
        conf = float(out[best_idx, 4])

        if conf < CONF_THRESH:
            return {"detected": False, "confidence": conf}

        row = out[best_idx]
        pivot = (float(row[5]) / scale, float(row[6]) / scale)
        tip   = (float(row[8]) / scale, float(row[9]) / scale)

        # --- THIS IS THE LINE THAT WAS MISSING ---
        angle   = calculate_tip_angle(pivot, tip)
        
        # Use the dynamic calibration variables
        percent = angle_to_percent(angle, self.empty_angle, self.full_angle)
        status  = "LOW ALERT" if percent < LOW_ALERT_THRESHOLD else "NORMAL"

        return {
            "detected": True,
            "confidence": conf,
            "pivot": pivot,
            "tip": tip,
            "angle": angle,
            "percent": percent,
            }