"""Ours-Stage2-PhaseA: EvidentialDetect + v8EvidentialDetectionLoss (soft target EDL).

FIX (2026-06-15): 改用 EvidentialDetectionTrainer。旧版在 yolo.model 上 swap 后
直接 yolo.train(), 但 DetectionTrainer.get_model() 会重建模型, 导致 swap+EDL 被丢弃,
训练实际跑标准 Detect+BCE。新版子类化 trainer, 在 get_model 内做 swap + 注入 EDL loss。

验收: in-domain mAP@.5 >= AugOnly - 1.5 pt (Stage 2 §9 验收条件)
"""
import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/agar_yolo_full/data.yaml")
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--T-warm", type=int, default=10, help="EDL KL warmup epochs")
    p.add_argument("--edl-mode", default="soft_kl", choices=["soft_kl", "mse_only"],
                   help="soft_kl=scheme A (default), mse_only=scheme C ablation")
    p.add_argument("--project", default="runs/stage2")
    p.add_argument("--name", default="phaseA_v1")
    p.add_argument("--use-ibn", action="store_true", help="inject IBN-Block into backbone layers 1-4 (Phase B)")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
    from evidential_trainer import EvidentialDetectionTrainer

    torch.manual_seed(args.seed)
    print(f"[phaseA] device={args.device} seed={args.seed} epochs={args.epochs} "
          f"T_warm={args.T_warm} edl_mode={args.edl_mode}")

    EvidentialDetectionTrainer.edl_mode = args.edl_mode
    EvidentialDetectionTrainer.edl_T_warm = args.T_warm
    EvidentialDetectionTrainer.use_ibn = args.use_ibn

    yolo = YOLO(args.model)

    def on_epoch(trainer):
        if hasattr(trainer, "_update_edl_epoch"):
            trainer._update_edl_epoch()

    yolo.add_callback("on_train_epoch_start", on_epoch)

    yolo.train(
        trainer=EvidentialDetectionTrainer,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        project=args.project,
        name=args.name,
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, scale=0.5, shear=2.0,
        translate=0.1,
        flipud=0.5, fliplr=0.5,
        cos_lr=True,
        warmup_epochs=3,
        amp=False,
    )
    print(f"== Phase A done, weights @ {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
