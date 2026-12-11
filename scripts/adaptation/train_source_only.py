"""YOLOv8-AugOnly baseline (Ours method §4 下界 baseline).

Same backbone (YOLOv8-Cx) + same hyperparams + strong augmentation suite,
**no** IBN, AdaBN, GRL, EDL head. Used to prove Ours improvement is not
augmentation-only.

Stage 1 sanity goal: train 30 epoch on AGAR cross-dish split,
report in-test + cross-test mAP@.5 / mAP@[.5:.95].
"""
import argparse
import os
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/agar_yolo_full/data.yaml")
    p.add_argument("--model", default="yolov8s.pt", help="yolov8 size: n/s/m/l/x")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", default="runs/stage1")
    p.add_argument("--name", default="augonly_v1")
    p.add_argument("--add-randomrain", action="store_true", default=True,
                   help="v1 default: include RandomRain p=0.10 (see method §4)")
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLO

    yolo = YOLO(args.model)
    yolo.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        project=args.project,
        name=args.name,
        # AugOnly strong aug suite (method §4)
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        scale=0.5,
        shear=2.0,
        translate=0.1,
        flipud=0.5,
        fliplr=0.5,
        # weight decay / lr / warmup default ultralytics
        cos_lr=True,
        warmup_epochs=3,
        # save full eval on both in-test + cross-test (TODO: post-val cross-test in eval_cross.py)
        save_period=10,
    )

    print(f"== AugOnly done, weights @ {args.project}/{args.name}/weights/best.pt")
    print("Next: python scripts/eval_cross.py --weights .../best.pt --cross data/agar_yolo_cross/data.yaml")


if __name__ == "__main__":
    main()
