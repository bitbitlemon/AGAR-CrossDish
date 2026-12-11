"""Ours Phase B: REAL DANN-into-backbone (domain-invariant colony detector).

Main contribution experiment. Pure DANN (no EDL). Source = AGAR in-domain
(labeled). Target = AGAR cross-domain holdout (images only, unsupervised).

v1 is transductive (uses cross_dom_test as the unlabeled target pool AND the
eval set) — a fast falsification of "does GRL-into-backbone move cross mAP vs
AugOnly 0.302". If it lifts, we redo with an inductive target-train / target-test
split for the paper number.

Make-or-break vs:
  AugOnly  in mAP50 0.942 / cross mAP50 0.302
  (Ours-Minimal 0.352 was variance — DANN never reached the backbone)
"""
import argparse
import glob
import os
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/agar_yolo_full/data.yaml")
    p.add_argument("--target-imgs", default="data/agar_yolo_full/images/cross_dom_test")
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--target-batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lam-dann", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/stage2")
    p.add_argument("--name", default="phaseB_dann_v1")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from torchvision import transforms
    from ultralytics import YOLO

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
    from dann_trainer import DANNDetectionTrainer, _de_parallel
    from dann_modules import grl_beta

    torch.manual_seed(args.seed)
    print(f"[phaseB-dann] device={args.device} seed={args.seed} epochs={args.epochs} "
          f"lam_dann={args.lam_dann} target={args.target_imgs}")

    # ----- unlabeled target image dataset -----
    class TargetImgDataset(Dataset):
        def __init__(self, img_dir, imgsz):
            pats = []
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                pats += glob.glob(os.path.join(img_dir, ext))
            self.paths = sorted(pats)
            assert self.paths, f"no target images in {img_dir}"
            self.tf = transforms.Compose([
                transforms.Resize((imgsz, imgsz)),
                transforms.ToTensor(),  # [0,1], matches ultralytics img/255 preprocessing
            ])

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            return self.tf(Image.open(self.paths[i]).convert("RGB"))

    tgt_ds = TargetImgDataset(args.target_imgs, args.imgsz)
    tgt_dl = DataLoader(tgt_ds, batch_size=args.target_batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=True)
    print(f"[phaseB-dann] target imgs: {len(tgt_ds)}  target_batches/epoch: {len(tgt_dl)}")
    tgt_holder = {"iter": iter(tgt_dl)}

    DANNDetectionTrainer.dann_lam = args.lam_dann
    DANNDetectionTrainer.dann_imgsz = args.imgsz

    yolo = YOLO(args.model)

    def on_batch_start(trainer):
        m = _de_parallel(trainer.model)
        try:
            xb = next(tgt_holder["iter"])
        except StopIteration:
            tgt_holder["iter"] = iter(tgt_dl)
            xb = next(tgt_holder["iter"])
        m._dann_tgt = xb.to(trainer.device, non_blocking=True)
        m._dann_beta = grl_beta(trainer.epoch, args.epochs)
        m._dann_on = True

    def on_batch_end(trainer):
        m = _de_parallel(trainer.model)
        m._dann_tgt = None  # free + keep ckpt clean
        idx = getattr(m, "_dann_feat_idx", None)
        if idx is not None:
            m.model[idx]._dann_feat = None
        it = getattr(trainer, "_iter_count", 0) + 1
        trainer._iter_count = it
        if it % 50 == 0:
            print(f"[phaseB-dann] ep={trainer.epoch} beta={m._dann_beta:.3f} "
                  f"L_dann={getattr(m,'_last_dann',0):.4f} dom_acc={getattr(m,'_last_dom_acc',0):.3f} "
                  f"(target dom_acc->0.5)")

    yolo.add_callback("on_train_batch_start", on_batch_start)
    yolo.add_callback("on_train_batch_end", on_batch_end)

    yolo.train(
        trainer=DANNDetectionTrainer,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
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
    print(f"== Phase B (DANN) done, weights @ {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
