"""
Fine-tune YOLO-pose on the synthetic gauge dataset.

De-risk run (fast, proves the idea):
    python train_pose.py --data data/gauge_pose/dataset.yaml --model yolo11n-pose.pt \
        --epochs 40 --imgsz 640 --batch 32

Notes
  * yolo11n-pose (nano) is the right size to START — it's tiny, trains fast, and
    if the NANO model already beats your classical detector on glare, that's a
    decisive de-risk result. Scale up to -s/-m only if nano underperforms.
  * kpt_shape [2,3] and flip_idx [0,1] are already set in dataset.yaml.
  * On first run Ultralytics downloads the pretrained backbone from GitHub.
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=0, help="0 for first GPU, or 'cpu'")
    ap.add_argument("--name", default="gauge_pose")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        # keep YOLO's own heavy aug modest — our synthetic set is ALREADY
        # domain-randomised, so we don't want double augmentation fighting it.
        hsv_h=0.0, hsv_s=0.2, hsv_v=0.2,
        degrees=10.0, translate=0.05, scale=0.3, shear=2.0,
        mosaic=0.5, mixup=0.0, flipud=0.0, fliplr=0.5,
    )
    print(f"[train] done. Best weights: runs/pose/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
