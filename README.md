# Gauge DL de-risk — does a learned detector beat the classical one on glare?

Goal: cheaply prove (or kill) the deep-learning approach **before** building a
custom keypoint net. We fine-tune a tiny off-the-shelf YOLO-pose model on
*synthetic* gauges (free perfect labels) and race it against your existing
classical detector on your *real* frames — especially the glare frames that
currently break the classical path.

## What each file does
- `generate.py` — synthesises gauge images + YOLO-pose labels (bbox + 2 keypoints:
  pivot, tip). Heavy domain randomisation, glare-forward. Labels are exact
  because we draw the needle and warp its points with the image.
- `verify_labels.py` — draws parsed labels back onto samples so you can eyeball
  that pivot/tip land correctly. Run this first, always.
- `train_pose.py` — fine-tunes `yolo11n-pose` on the synthetic set.
- `compare.py` — the verdict: classical vs YOLO on real frames, with a
  detection-rate table and overlay images.

## Run order

```bash
pip install ultralytics opencv-python numpy

# 1. Generate + sanity-check labels (start small, verify, then scale up)
python generate.py --out data/gauge_pose --n_train 200 --n_val 40 --size 640
python verify_labels.py          # look at label_check.png before trusting anything
python generate.py --out data/gauge_pose --n_train 12000 --n_val 1500 --size 640

# (optional but recommended) drop 50-300 real crops in real_crops/ so occluders
# and backgrounds look like YOUR site, then regenerate with --real_dir real_crops

# 2. Fine-tune the nano model (fast)
python train_pose.py --data data/gauge_pose/dataset.yaml --epochs 40 --batch 32

# 3. The de-risk verdict — point at your HARDEST real frames
python compare.py --frames /path/to/real_glare_frames \
    --weights runs/pose/gauge_pose/weights/best.pt --mode color --out compare_out
```

## Reading the verdict
`compare.py` prints a table. The number that matters:

    YOLO fired, classical did NOT : N   <-- the win column

If that's large and the overlays look right, the DL approach is validated —
build the real keypoint net. If it's ~0, or YOLO's angles disagree wildly with
classical on clean frames, DL isn't buying you enough here and you've spent a day,
not a month, finding out. Either way you have your answer.

## Notes / gotchas
- `compare.py` imports your classical modules (`preprocessing`, `needle_detection`,
  `angle_calculation`) — run it from a dir where those import, or set PYTHONPATH.
- YOLO angle = `atan2(tip - pivot)`; feed that straight into your existing
  `angle_to_percent(...)`. The scale/calibration stage (empty/full) is unchanged —
  DL only replaces detection.
- Nano first. If nano already wins, that's the strongest possible de-risk result.
- If YOLO confuses tip vs counterweight-tail on real needles, raise the tail-vs-tip
  visual asymmetry in `generate.py` (`_draw_gauge`: make tips more tapered, tails
  more stub-like) and retrain.
