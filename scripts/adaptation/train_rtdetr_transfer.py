#!/usr/bin/env python3
"""Stage 5 (R1-4): Validate 'self-training + 50 random few-shot' recipe on RT-DETR-L (Transformer).

Runs strictly leakage-free 3-stage pipeline:
  Stage A: Source-only RT-DETR-L (6,277 source plates -> eval on in-test 785 & cross_target_test 2,212)
  Stage B: Self-training RT-DETR-L (pseudo-labels at conf>=0.40 on target pool 2,212 -> train 30 ep)
  Stage C: + 50 Random few-shot RT-DETR-L (exact same seed-42 random 50 target plates -> train 30 ep)

Also runs full counting/FN evaluation on all 3 RT-DETR checkpoints!
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
from pathlib import Path


def eval_rtdetr(weights, data_in, data_cross, out_json, imgsz=640, batch=16, device="0"):
    from ultralytics import RTDETR

    model = RTDETR(weights)
    r_in = model.val(data=data_in, imgsz=imgsz, batch=batch, split="test", device=device, verbose=False)
    r_cr = model.val(data=data_cross, imgsz=imgsz, batch=batch, split="test", device=device, verbose=False)
    names = ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]

    def pack(r):
        return {
            "mAP50": float(r.box.map50),
            "mAP5095": float(r.box.map),
            "per_class_mAP50": {names[i]: float(r.box.maps[i]) for i in range(len(names))},
        }

    res = {"weights": str(weights), "in": pack(r_in), "cross": pack(r_cr)}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(
        f"[RTDETR EVAL] {Path(out_json).name}: "
        f"in50={res['in']['mAP50']:.4f} cross50={res['cross']['mAP50']:.4f} "
        f"cross95={res['cross']['mAP5095']:.4f} C.alb={res['cross']['per_class_mAP50']['C.albicans']:.4f}",
        flush=True,
    )
    return res


def gen_rtdetr_pl(weights, yolo_root: Path, conf=0.40, imgsz=640, batch=16, device="0"):
    from ultralytics import RTDETR

    model = RTDETR(weights)
    src_dir = yolo_root / "images" / "cross_target_train"
    img_paths = sorted(glob.glob(str(src_dir / "*.jpg")))
    out_img = yolo_root / "images" / "target_pl_rtdetr_conf40"
    out_lbl = yolo_root / "labels" / "target_pl_rtdetr_conf40"
    for d in (out_img, out_lbl):
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    n_kept = 0
    n_box = 0
    per_cls = {i: 0 for i in range(5)}
    for i in range(0, len(img_paths), batch):
        chunk = img_paths[i : i + batch]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, device=device, verbose=False)
        for p, r in zip(chunk, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            lines = []
            xywhn = r.boxes.xywhn.cpu().numpy()
            cls_arr = r.boxes.cls.cpu().numpy().astype(int)
            for c, b in zip(cls_arr, xywhn):
                lines.append(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}")
                per_cls[int(c)] += 1
                n_box += 1
            fn = os.path.basename(p)
            stem = os.path.splitext(fn)[0]
            (out_img / fn).symlink_to(os.path.relpath(Path(p).resolve(), out_img))
            (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
            n_kept += 1

    print(f"[RTDETR PL] kept={n_kept}/{len(img_paths)} boxes={n_box} per_cls={per_cls}", flush=True)
    return out_img, out_lbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-root", default="/workspace/agar_data/agar_yolo_full")
    ap.add_argument("--project", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/runs/rtdetr")
    ap.add_argument("--results-dir", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/results")
    ap.add_argument("--model", default="rtdetr-l.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16, help="16 fits cleanly at true 640x640 on 24GB 4090")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from ultralytics import RTDETR

    R = Path(args.yolo_root)
    res_dir = Path(args.results_dir)
    proj = Path(args.project)
    data_in = str(R / "data.yaml")
    data_cross = str(R / "data_cross_targettest.yaml")
    count_script = str(Path(__file__).resolve().parent / "eval_counting_full.py")

    train_kw = dict(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
        project=str(proj),
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        scale=0.5,
        shear=2.0,
        translate=0.1,
        flipud=0.5,
        fliplr=0.5,
        cos_lr=True,
        warmup_epochs=3,
        exist_ok=True,
    )

    # --- Stage A: Source-only ---
    w_src = proj / "rtdetr_source_only/weights/best.pt"
    if not w_src.exists():
        print("=== [RTDETR Stage A] Source-only ===", flush=True)
        RTDETR(args.model).train(data=data_in, name="rtdetr_source_only", **train_kw)
    eval_rtdetr(w_src, data_in, data_cross, res_dir / "rtdetr_source_only_indeval.json", args.imgsz, args.batch, args.device)

    # --- Generate RT-DETR pseudo-labels ---
    pl_img, pl_lbl = gen_rtdetr_pl(w_src, R, conf=0.40, imgsz=args.imgsz, batch=args.batch, device=args.device)
    yaml_st = R / "data_rtdetr_st.yaml"
    yaml_st.write_text(
        f"""path: {R.resolve()}
train:
  - images/train
  - images/target_pl_rtdetr_conf40
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
"""
    )

    # --- Stage B: Self-training ---
    w_st = proj / "rtdetr_st_vanilla/weights/best.pt"
    if not w_st.exists():
        print("=== [RTDETR Stage B] Self-training ===", flush=True)
        RTDETR(args.model).train(data=str(yaml_st), name="rtdetr_st_vanilla", **train_kw)
    eval_rtdetr(w_st, data_in, data_cross, res_dir / "rtdetr_st_vanilla_indeval.json", args.imgsz, args.batch, args.device)

    # --- Build +50 Random few-shot (exact same seed-42 50 plates as YOLOv8s Random-50!) ---
    manifest = (R / "inductive_split_seed42.txt").read_text().splitlines()
    train_pool = sorted(l.split("\t")[1] for l in manifest if l.startswith("train\t"))
    selected = sorted(random.Random(args.seed).sample(train_pool, 50))
    sel_set = set(selected)
    pl_names = sorted(p.name for p in pl_img.glob("*.jpg"))
    all_imgs = sorted(set(pl_names) | sel_set)

    di = R / "images" / "target_semisup_rtdetr_random_50"
    dl = R / "labels" / "target_semisup_rtdetr_random_50"
    for d in (di, dl):
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)
    src_img = R / "images" / "cross_dom_test"
    real_lbl = R / "labels" / "cross_dom_test"
    for fn in all_imgs:
        stem = fn.rsplit(".", 1)[0] + ".txt"
        (di / fn).symlink_to(os.path.relpath(src_img / fn, di))
        if fn in sel_set:
            (dl / stem).symlink_to(os.path.relpath(real_lbl / stem, dl))
        else:
            (dl / stem).symlink_to(os.path.relpath(pl_lbl / stem, dl))

    yaml_fs = R / "data_rtdetr_random_50.yaml"
    yaml_fs.write_text(
        f"""path: {R.resolve()}
train:
  - images/train
  - images/target_semisup_rtdetr_random_50
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
"""
    )

    # --- Stage C: +50 Random few-shot ---
    w_fs = proj / "rtdetr_random_50/weights/best.pt"
    if not w_fs.exists():
        print("=== [RTDETR Stage C] +50 Random few-shot ===", flush=True)
        RTDETR(args.model).train(data=str(yaml_fs), name="rtdetr_random_50", **train_kw)
    eval_rtdetr(w_fs, data_in, data_cross, res_dir / "rtdetr_random_50_indeval.json", args.imgsz, args.batch, args.device)

    # --- Counting & FN eval for all 3 RT-DETR models ---
    for tag, w in [("rtdetr_source_only", w_src), ("rtdetr_st_vanilla", w_st), ("rtdetr_random_50", w_fs)]:
        subprocess.run(
            [
                sys.executable,
                count_script,
                "--weights", str(w),
                "--img-dir", str(R / "images/cross_target_test"),
                "--lbl-dir", str(R / "labels/cross_target_test"),
                "--out", str(res_dir / f"count_{tag}_cross.json"),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.batch),
                "--device", str(args.device),
                "--confs", "0.25,0.35,0.50",
                "--rtdetr",
            ],
            check=True,
        )
    print("=== RTDETR ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
