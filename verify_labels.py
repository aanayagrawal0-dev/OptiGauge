"""Draw parsed YOLO-pose labels back onto images -> contact sheet.
If pivot lands on the hub and tip on the needle end, labels are correct."""
import os, glob, cv2, numpy as np

root = "data/gauge_pose"
idir = os.path.join(root, "images/train")
ldir = os.path.join(root, "labels/train")
imgs = sorted(glob.glob(os.path.join(idir, "*.jpg")))[:16]

tiles = []
for p in imgs:
    img = cv2.imread(p)
    H, W = img.shape[:2]
    lp = os.path.join(ldir, os.path.basename(p).replace(".jpg", ".txt"))
    vals = list(map(float, open(lp).read().split()))
    _, cx, cy, bw, bh = vals[:5]
    kpts = vals[5:]
    # bbox
    x0 = int((cx - bw / 2) * W); y0 = int((cy - bh / 2) * H)
    x1 = int((cx + bw / 2) * W); y1 = int((cy + bh / 2) * H)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
    # keypoints: 0=pivot (magenta), 1=tip (green), plus the line between
    px, py = int(kpts[0] * W), int(kpts[1] * H)
    tx, ty = int(kpts[3] * W), int(kpts[4] * H)
    cv2.line(img, (px, py), (tx, ty), (255, 255, 255), 1)
    cv2.circle(img, (px, py), 7, (255, 0, 255), -1)   # pivot
    cv2.circle(img, (tx, ty), 7, (0, 255, 0), -1)     # tip
    tiles.append(cv2.resize(img, (320, 320)))

rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]
sheet = np.vstack(rows)
cv2.imwrite("label_check.png", sheet)
print("wrote label_check.png", sheet.shape)
