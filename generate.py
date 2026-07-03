"""
Synthetic analog-gauge generator for YOLO-pose fine-tuning.

Emits, per sample:
  - an RGB image with a gauge + needle at a KNOWN angle
  - a YOLO-pose label:  class cx cy w h  px_pivot py_pivot v  px_tip py_tip v
    (one class "gauge", two keypoints: 0=pivot, 1=tip; coords normalised 0-1)

Design goals (why this exists):
  * Labels are FREE and PERFECT because we draw the needle ourselves, so the
    pivot/tip pixel coords are known before any augmentation. We warp the
    points with the same homography as the image, so labels stay exact.
  * Domain randomisation is aggressive and GLARE-heavy on purpose — glare is
    the failure mode the classical detector dies on, so it's the thing the
    model most needs to learn to see through.
  * "not-needle" clutter (faces/hands/shapes/backgrounds) is composited in so
    the model learns gaugeness, not just "elongated blob near centre" — the
    exact weakness that let a face score as a needle in the classical path.

CLI:
  python generate.py --out data/gauge_pose --n_train 12000 --n_val 1500 --size 640
"""

import os
import cv2
import math
import glob
import random
import argparse
import numpy as np


# --------------------------------------------------------------------------- #
#  Low-level drawing helpers
# --------------------------------------------------------------------------- #
def _rand_color(lo=0, hi=255):
    return tuple(int(random.randint(lo, hi)) for _ in range(3))


def _clutter_background(size):
    """A noisy, structured background so the net can't cheat on 'plain wall'."""
    h = w = size
    style = random.choice(["noise", "gradient", "blocks", "lines"])
    bg = np.zeros((h, w, 3), np.uint8)

    if style == "noise":
        base = _rand_color(30, 200)
        bg[:] = base
        noise = np.random.randint(-40, 40, (h, w, 3), np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    elif style == "gradient":
        c1, c2 = np.array(_rand_color()), np.array(_rand_color())
        t = np.linspace(0, 1, w)[None, :, None]
        bg = (c1 * (1 - t) + c2 * t).astype(np.uint8)
        bg = np.repeat(bg, h, axis=0) if bg.shape[0] == 1 else bg
        bg = cv2.resize(bg, (w, h))
    elif style == "blocks":
        bg[:] = _rand_color(20, 120)
        for _ in range(random.randint(6, 20)):
            x, y = random.randint(0, w), random.randint(0, h)
            ww, hh = random.randint(20, w // 2), random.randint(20, h // 2)
            cv2.rectangle(bg, (x, y), (x + ww, y + hh), _rand_color(), -1)
    else:  # lines — mimics ducts/pipes/ceiling structure from your real feed
        bg[:] = _rand_color(40, 160)
        for _ in range(random.randint(8, 25)):
            p1 = (random.randint(0, w), random.randint(0, h))
            p2 = (random.randint(0, w), random.randint(0, h))
            cv2.line(bg, p1, p2, _rand_color(), random.randint(1, 6))
    return bg


def _draw_gauge(img, cx, cy, R, needle_angle_deg):
    """Draw dial + needle. Returns (pivot_xy, tip_xy) in pixel coords."""
    # --- dial face -------------------------------------------------------- #
    face = _rand_color(150, 255) if random.random() < 0.7 else _rand_color(10, 80)
    cv2.circle(img, (cx, cy), R, face, -1, cv2.LINE_AA)
    rim = _rand_color(0, 90)
    cv2.circle(img, (cx, cy), R, rim, random.randint(2, 6), cv2.LINE_AA)

    # --- tick marks over a random arc ------------------------------------- #
    arc_start = random.uniform(120, 220)
    arc_sweep = random.uniform(180, 300)
    n_ticks   = random.randint(9, 15)
    tick_col  = _rand_color(0, 100)
    for k in range(n_ticks):
        a = math.radians(arc_start + arc_sweep * k / (n_ticks - 1))
        r_in  = R * random.uniform(0.80, 0.88)
        r_out = R * 0.96
        x1 = int(cx + r_in  * math.cos(a)); y1 = int(cy + r_in  * math.sin(a))
        x2 = int(cx + r_out * math.cos(a)); y2 = int(cy + r_out * math.sin(a))
        cv2.line(img, (x1, y1), (x2, y2), tick_col, random.randint(1, 3), cv2.LINE_AA)

    # --- optional numerals (teaches "text near needle is NOT needle") ----- #
    if random.random() < 0.6:
        for k in range(0, n_ticks, max(1, n_ticks // 5)):
            a = math.radians(arc_start + arc_sweep * k / (n_ticks - 1))
            r = R * 0.70
            tx = int(cx + r * math.cos(a)); ty = int(cy + r * math.sin(a))
            cv2.putText(img, str(random.randint(0, 200)), (tx - 10, ty + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, R / 400.0, tick_col, 1, cv2.LINE_AA)

    # --- needle ----------------------------------------------------------- #
    a = math.radians(needle_angle_deg)
    needle_len = R * random.uniform(0.72, 0.90)
    tip = (cx + needle_len * math.cos(a), cy + needle_len * math.sin(a))

    # tapered polygon needle so it isn't a perfectly uniform bar
    half_w = R * random.uniform(0.015, 0.045)
    perp   = (math.cos(a + math.pi / 2), math.sin(a + math.pi / 2))
    base1  = (cx + half_w * perp[0], cy + half_w * perp[1])
    base2  = (cx - half_w * perp[0], cy - half_w * perp[1])
    poly   = np.array([base1, tip, base2], np.int32)

    needle_col = _rand_color(0, 60) if random.random() < 0.5 else _rand_color(120, 255)
    cv2.fillConvexPoly(img, poly, needle_col, cv2.LINE_AA)

    # sometimes a counterweight tail on the far side (real needles have these)
    if random.random() < 0.5:
        tail = (cx - needle_len * 0.25 * math.cos(a),
                cy - needle_len * 0.25 * math.sin(a))
        cv2.line(img, (cx, cy), (int(tail[0]), int(tail[1])),
                 needle_col, random.randint(3, 8), cv2.LINE_AA)

    # hub
    cv2.circle(img, (cx, cy), int(R * random.uniform(0.04, 0.09)),
               _rand_color(0, 90), -1, cv2.LINE_AA)

    return (float(cx), float(cy)), (float(tip[0]), float(tip[1]))


# --------------------------------------------------------------------------- #
#  Geometry: perspective warp (image + keypoints together)
# --------------------------------------------------------------------------- #
def _random_homography(size, strength=0.18):
    s = size
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    j = s * strength
    dst = src + np.random.uniform(-j, j, src.shape).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def _warp_points(pts, H):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


# --------------------------------------------------------------------------- #
#  Photometric augmentation — GLARE is the headline act
# --------------------------------------------------------------------------- #
def _add_glare(img):
    """The augmentation that buys real-world robustness. Several glare types."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # 1) specular hot-spots: a few bright soft blobs, some ON the dial
    for _ in range(random.randint(1, 4)):
        gx, gy = random.randint(0, w), random.randint(0, h)
        rad    = random.randint(w // 12, w // 3)
        layer  = np.zeros((h, w), np.float32)
        cv2.circle(layer, (gx, gy), rad, 1.0, -1)
        layer  = cv2.GaussianBlur(layer, (0, 0), rad / 2.5)
        gain   = random.uniform(80, 230)
        out   += layer[..., None] * gain

    # 2) directional streak (glass reflection band)
    if random.random() < 0.5:
        streak = np.zeros((h, w), np.float32)
        y0 = random.randint(0, h)
        cv2.line(streak, (0, y0), (w, y0 + random.randint(-h // 3, h // 3)),
                 1.0, random.randint(20, 80))
        streak = cv2.GaussianBlur(streak, (0, 0), 25)
        out += streak[..., None] * random.uniform(60, 160)

    # 3) global brightness / washout
    out = out * random.uniform(0.85, 1.25) + random.uniform(-15, 45)

    return np.clip(out, 0, 255).astype(np.uint8)


def _degrade(img):
    """Camera-realistic degradation: blur, sensor noise, JPEG artefacts."""
    # motion / defocus blur
    if random.random() < 0.5:
        k = random.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.3:  # directional motion blur
        k = random.choice([9, 15])
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2),
                                                          random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, ker)
    # sensor noise
    if random.random() < 0.6:
        n = np.random.randn(*img.shape).astype(np.float32) * random.uniform(3, 14)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    # JPEG recompression
    if random.random() < 0.6:
        q = random.randint(30, 85)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def _add_occluders(img, real_patches=None):
    """Composite 'not-needle' clutter so gaugeness must be learned."""
    h, w = img.shape[:2]
    for _ in range(random.randint(0, 3)):
        if real_patches and random.random() < 0.5:
            patch = cv2.imread(random.choice(real_patches))
            if patch is None:
                continue
            ph = random.randint(h // 6, h // 2)
            pw = int(ph * patch.shape[1] / max(1, patch.shape[0]))
            patch = cv2.resize(patch, (max(1, pw), max(1, ph)))
            x, y = random.randint(0, w - 1), random.randint(0, h - 1)
            x2, y2 = min(w, x + patch.shape[1]), min(h, y + patch.shape[0])
            img[y:y2, x:x2] = patch[:y2 - y, :x2 - x]
        else:
            shape = random.choice(["rect", "circle", "bar"])
            col = _rand_color()
            if shape == "rect":
                p1 = (random.randint(0, w), random.randint(0, h))
                p2 = (p1[0] + random.randint(20, w // 3), p1[1] + random.randint(20, h // 3))
                cv2.rectangle(img, p1, p2, col, -1)
            elif shape == "circle":
                cv2.circle(img, (random.randint(0, w), random.randint(0, h)),
                           random.randint(15, w // 6), col, -1)
            else:  # bar — deliberately needle-shaped decoy elsewhere in frame
                cx, cy = random.randint(0, w), random.randint(0, h)
                ang = random.uniform(0, math.pi)
                L = random.randint(w // 6, w // 2)
                p1 = (int(cx - L * math.cos(ang)), int(cy - L * math.sin(ang)))
                p2 = (int(cx + L * math.cos(ang)), int(cy + L * math.sin(ang)))
                cv2.line(img, p1, p2, col, random.randint(3, 10))
    return img


# --------------------------------------------------------------------------- #
#  One full sample
# --------------------------------------------------------------------------- #
def make_sample(size=640, real_patches=None):
    img = _clutter_background(size)

    R  = random.randint(int(size * 0.18), int(size * 0.42))
    cx = random.randint(R, size - R)
    cy = random.randint(R, size - R)
    needle_angle = random.uniform(0, 360)

    pivot, tip = _draw_gauge(img, cx, cy, R, needle_angle)

    # rim sample points (for bbox after warp)
    rim = [(cx + R * math.cos(t), cy + R * math.sin(t))
           for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]

    # perspective warp (image + all points together -> labels stay exact)
    if random.random() < 0.7:
        H = _random_homography(size)
        img = cv2.warpPerspective(img, H, (size, size),
                                  borderMode=cv2.BORDER_REFLECT)
        pivot = _warp_points([pivot], H)[0]
        tip   = _warp_points([tip], H)[0]
        rim   = _warp_points(rim, H)

    img = _add_occluders(img, real_patches)
    img = _add_glare(img)
    img = _degrade(img)

    # bbox from (possibly warped) rim points, clipped to frame
    rim = np.asarray(rim)
    x0, y0 = rim[:, 0].min(), rim[:, 1].min()
    x1, y1 = rim[:, 0].max(), rim[:, 1].max()
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(size, x1), min(size, y1)
    bx, by = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0), (y1 - y0)

    # skip degenerate samples (gauge warped mostly out of frame)
    if bw < size * 0.05 or bh < size * 0.05:
        return None

    def vis(p):
        return 2 if (0 <= p[0] < size and 0 <= p[1] < size) else 1

    label = {
        "cls": 0,
        "bbox": (bx / size, by / size, bw / size, bh / size),
        "kpts": [
            (pivot[0] / size, pivot[1] / size, vis(pivot)),
            (tip[0]   / size, tip[1]   / size, vis(tip)),
        ],
        "angle_deg": needle_angle,  # ground truth, handy for eval
    }
    return img, label


def label_to_line(lbl):
    b = lbl["bbox"]
    parts = [lbl["cls"], *b]
    for (x, y, v) in lbl["kpts"]:
        parts += [x, y, v]
    return " ".join(f"{p:.6f}" if isinstance(p, float) else str(p) for p in parts)


# --------------------------------------------------------------------------- #
#  Dataset writer
# --------------------------------------------------------------------------- #
def build(out, n_train, n_val, size, real_dir=None, seed=0):
    random.seed(seed); np.random.seed(seed)
    real_patches = None
    if real_dir and os.path.isdir(real_dir):
        real_patches = glob.glob(os.path.join(real_dir, "*"))
        print(f"[gen] using {len(real_patches)} real occluder patches from {real_dir}")

    for split, n in [("train", n_train), ("val", n_val)]:
        idir = os.path.join(out, "images", split)
        ldir = os.path.join(out, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        made = 0
        while made < n:
            s = make_sample(size, real_patches)
            if s is None:
                continue
            img, lbl = s
            name = f"{split}_{made:06d}"
            cv2.imwrite(os.path.join(idir, name + ".jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(ldir, name + ".txt"), "w") as f:
                f.write(label_to_line(lbl) + "\n")
            made += 1
            if made % 1000 == 0:
                print(f"[gen] {split}: {made}/{n}")
        print(f"[gen] {split} done: {made} images")

    yaml = os.path.join(out, "dataset.yaml")
    with open(yaml, "w") as f:
        f.write(
            f"path: {os.path.abspath(out)}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"kpt_shape: [2, 3]\n"
            f"flip_idx: [0, 1]\n"
            f"names:\n  0: gauge\n"
        )
    print(f"[gen] wrote {yaml}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gauge_pose")
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--n_val", type=int, default=1500)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--real_dir", default=None,
                    help="optional folder of real background/occluder crops")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build(args.out, args.n_train, args.n_val, args.size, args.real_dir, args.seed)
