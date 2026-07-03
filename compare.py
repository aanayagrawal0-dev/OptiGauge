"""
Head-to-head: your CLASSICAL detector vs the trained YOLO-pose model,
on a folder of REAL frames. This is the de-risk verdict.

Because real frames have no ground-truth angle, the decisive signal is:
    "On frames where classical DIES (glare/obstruction), does YOLO still
     find the needle?"  -> the detection-rate gap is the headline number.

Where both fire, we also report angle agreement (sanity: they should mostly
concur on clean frames).

Usage:
    python compare.py --frames /path/to/real_frames --weights runs/pose/gauge_pose/weights/best.pt \
        --mode color --out compare_out

Put your hardest glare frames in a subfolder and point --frames at it to get
the number that actually matters.
"""
import os, glob, math, argparse
import cv2, numpy as np

# --- your existing classical pipeline (must be importable / on PYTHONPATH) --
from preprocessing import preprocess_image
from needle_detection import detect_needle
from angle_calculation import calculate_tip_angle, get_pivot

from ultralytics import YOLO


def classical_angle(frame, mode):
    """Returns (angle_deg or None, status). Mirrors your main loop's gate."""
    edges, _ = preprocess_image(frame, mode=mode, return_confidence=True)
    line, status, _ = detect_needle(edges)
    if status == "HEALTHY" and line is not None:
        return calculate_tip_angle(line, frame.shape), status
    return None, status


def yolo_angle(frame, model, conf=0.25):
    """Returns (angle_deg or None, pivot_xy, tip_xy). angle = atan2(tip-pivot)."""
    res = model.predict(frame, conf=conf, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return None, None, None
    # pick the highest-confidence gauge instance
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return None, None, None
    best = int(np.argmax(boxes.conf.cpu().numpy()))
    kp = res.keypoints.xy.cpu().numpy()[best]      # (2,2): [pivot, tip]
    pivot, tip = kp[0], kp[1]
    ang = math.degrees(math.atan2(tip[1] - pivot[1], tip[0] - pivot[0])) % 360
    return ang, pivot, tip


def ang_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mode", default="color", choices=["color", "black"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="compare_out")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)

    paths = sorted(sum([glob.glob(os.path.join(args.frames, e))
                        for e in ("*.jpg", "*.png", "*.jpeg")], []))
    if not paths:
        print(f"No frames found in {args.frames}"); return

    n = len(paths)
    c_hits = y_hits = both = 0
    diffs = []
    y_only = c_only = 0

    for p in paths:
        frame = cv2.imread(p)
        frame = cv2.resize(frame, (800, 600))

        c_ang, c_stat = classical_angle(frame, args.mode)
        y_ang, piv, tip = yolo_angle(frame, model, args.conf)

        c_ok, y_ok = c_ang is not None, y_ang is not None
        c_hits += c_ok; y_hits += y_ok
        if c_ok and y_ok:
            both += 1; diffs.append(ang_diff(c_ang, y_ang))
        elif y_ok and not c_ok:
            y_only += 1
        elif c_ok and not y_ok:
            c_only += 1

        # ---- overlay: classical=cyan, YOLO=green ----
        px, py = get_pivot(frame.shape)
        if c_ok:
            L = 220
            cx2 = int(px + L * math.cos(math.radians(c_ang)))
            cy2 = int(py + L * math.sin(math.radians(c_ang)))
            cv2.line(frame, (px, py), (cx2, cy2), (255, 255, 0), 2)
            cv2.putText(frame, f"CLASSICAL {c_ang:5.1f}", (20, 560),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(frame, f"CLASSICAL: {c_stat}", (20, 560),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if y_ok:
            cv2.line(frame, (int(piv[0]), int(piv[1])), (int(tip[0]), int(tip[1])),
                     (0, 255, 0), 2)
            cv2.circle(frame, (int(piv[0]), int(piv[1])), 5, (0, 200, 255), -1)
            cv2.putText(frame, f"YOLO {y_ang:5.1f}", (20, 585),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "YOLO: no detection", (20, 585),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imwrite(os.path.join(args.out, os.path.basename(p)), frame)

    # ---------------- verdict ----------------
    print("\n" + "=" * 52)
    print(f"  DE-RISK VERDICT   ({n} real frames)")
    print("=" * 52)
    print(f"  Classical detection rate : {c_hits/n:6.1%}  ({c_hits}/{n})")
    print(f"  YOLO detection rate      : {y_hits/n:6.1%}  ({y_hits}/{n})")
    print(f"  YOLO fired, classical did NOT : {y_only:4d}   <-- the win column")
    print(f"  Classical fired, YOLO did NOT : {c_only:4d}   <-- YOLO's misses")
    if diffs:
        d = np.array(diffs)
        print(f"  Both fired ({both}): angle diff "
              f"mean {d.mean():.1f} deg / median {np.median(d):.1f} deg")
    print(f"\n  Overlays written to: {args.out}/")
    print("  (cyan = classical, green = YOLO)")
    print("=" * 52)


if __name__ == "__main__":
    main()
