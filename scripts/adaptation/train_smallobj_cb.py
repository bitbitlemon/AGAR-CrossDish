#!/usr/bin/env python3
"""Stage 2B (R1-2): Training-time small-object & class-balanced ablations (seed 42).

1) highres_src_1024: Source-only YOLOv8s trained at imgsz=1024 (batch=8) to test whether
   higher native resolution during training overcomes C. albicans micro-colony dropout.
2) cb_src_calb3x: Source-only YOLOv8s with 3x C. albicans plate oversampling + cls=1.5
   (class-balanced reweighting) to test whether source-side class balancing solves target collapse.
3) cb_rand50_calb3x: Random-50 semi-supervised YOLOv8s with 3x oversampling of the real-labeled
   C. albicans target plates (from the same 50 random plates) + cls=1.0.
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path


def write_list_txt(paths, out_txt: Path):
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(str(p) for p in paths) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-root", default="/workspace/agar_data/agar_yolo_full")
    ap.add_argument("--project", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/runs/smallobj")
    ap.add_argument("--results-dir", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/results")
    ap.add_argument("--scripts-dir", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/scripts")
    ap.add_argument("--rev-scripts-dir", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/rev_scripts")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    R = Path(args.yolo_root)
    res_dir = Path(args.results_dir)
    proj = Path(args.project)
    data_in = str(R / "data.yaml")
    data_cross = str(R / "data_cross_targettest.yaml")
    eval_cross_py = str(Path(args.scripts_dir) / "eval_cross.py")
    count_py = str(Path(args.rev_scripts_dir) / "eval_counting_full.py")

    def run_eval(tag, weights, imgsz=640):
        # eval_cross.py hardcodes imgsz=640 unless patched, so run inline for exact imgsz!
        model = YOLO(str(weights))
        r_in = model.val(data=data_in, imgsz=imgsz, batch=16 if imgsz == 640 else 8, split="test", device=args.device, verbose=False)
        r_cr = model.val(data=data_cross, imgsz=imgsz, batch=16 if imgsz == 640 else 8, split="test", device=args.device, verbose=False)
        names = ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]

        def pack(r):
            return {
                "mAP50": float(r.box.map50),
                "mAP5095": float(r.box.map),
                "per_class_mAP50": {names[i]: float(r.box.maps[i]) for i in range(len(names))},
            }

        out_j = res_dir / f"{tag}_indeval.json"
        out_j.write_text(json.dumps({"weights": str(weights), "imgsz": imgsz, "in": pack(r_in), "cross": pack(r_cr)}, indent=2))
        print(
            f"[SMALLOBJ EVAL] {tag} (imgsz={imgsz}): in50={r_in.box.map50:.4f} "
            f"cr50={r_cr.box.map50:.4f} cr95={r_cr.box.map:.4f} C.alb={r_cr.box.maps[1]:.4f}",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable, count_py,
                "--weights", str(weights),
                "--img-dir", str(R / "images/cross_target_test"),
                "--lbl-dir", str(R / "labels/cross_target_test"),
                "--out", str(res_dir / f"count_{tag}_cross.json"),
                "--imgsz", str(imgsz),
                "--batch", "16" if imgsz == 640 else "8",
                "--device", str(args.device),
                "--confs", "0.25",
            ],
            check=True,
        )

    base_kw = dict(
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        workers=8,
        project=str(proj),
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.15,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, scale=0.5, shear=2.0,
        translate=0.1, flipud=0.5, fliplr=0.5,
        cos_lr=True, warmup_epochs=3,
        exist_ok=True,
    )

    # --- 1) Class-balanced Source-only (3x C.albicans oversampling + cls=1.5) ---
    src_imgs = sorted((R / "images/train").glob("*.jpg"))
    cb_list = []
    n_calb_src = 0
    for p in src_imgs:
        lbl = R / "labels/train" / f"{p.stem}.txt"
        has_calb = lbl.exists() and any(l.split()[0] == "1" for l in lbl.read_text().splitlines() if l.strip())
        cb_list.append(p)
        if has_calb:
            n_calb_src += 1
            cb_list.append(p)
            cb_list.append(p)
    cb_txt = R / "train_cb_src_calb3x.txt"
    write_list_txt(cb_list, cb_txt)
    yaml_cb_src = R / "data_cb_src_calb3x.yaml"
    yaml_cb_src.write_text(
        f"path: {R.resolve()}\ntrain: {cb_txt.resolve()}\nval: images/val\ntest: images/cross_target_test\n"
        f"nc: 5\nnames: ['B.subtilis', 'C.albicans', 'E.coli', 'P.aeruginosa', 'S.aureus']\n"
    )
    print(f"[cb_src_calb3x] total train entries={len(cb_list)} (C.alb plates={n_calb_src} x3)", flush=True)
    w_cb_src = proj / "cb_src_calb3x/weights/best.pt"
    if not w_cb_src.exists():
        YOLO("yolov8s.pt").train(data=str(yaml_cb_src), imgsz=640, batch=16, cls=1.5, name="cb_src_calb3x", **base_kw)
    run_eval("cb_src_calb3x", w_cb_src, imgsz=640)

    # --- 2) High-res Source-only (imgsz=1024, batch=8) ---
    w_hr_src = proj / "highres_src_1024/weights/best.pt"
    if not w_hr_src.exists():
        YOLO("yolov8s.pt").train(data=data_in, imgsz=1024, batch=8, name="highres_src_1024", **base_kw)
    run_eval("highres_src_1024", w_hr_src, imgsz=1024)

    # --- 3) Class-balanced Random-50 (3x oversampling of real-labeled C.alb target plates + cls=1.0) ---
    # Reconstruct exact seed-42 Random-50 semisup folder (built earlier or build here)
    r50_dir = R / "images/target_semisup_active_random_50"
    if not r50_dir.exists():
        # Fallback: check seed-suffixed
        r50_dir = R / "images/target_semisup_active_random_50_s42"
    if r50_dir.exists():
        manifest = (R / "inductive_split_seed42.txt").read_text().splitlines()
        train_pool = sorted(l.split("\t")[1] for l in manifest if l.startswith("train\t"))
        sel50 = set(random.Random(42).sample(train_pool, 50))
        r50_list = [p for p in src_imgs]
        n_calb_t = 0
        for p in sorted(r50_dir.glob("*.jpg")):
            r50_list.append(p)
            if p.name in sel50:
                lbl = R / "labels/cross_dom_test" / f"{p.stem}.txt"
                has_calb = lbl.exists() and any(l.split()[0] == "1" for l in lbl.read_text().splitlines() if l.strip())
                if has_calb:
                    n_calb_t += 1
                    r50_list.append(p)
                    r50_list.append(p)
        cb_r50_txt = R / "train_cb_rand50_calb3x.txt"
        write_list_txt(r50_list, cb_r50_txt)
        yaml_cb_r50 = R / "data_cb_rand50_calb3x.yaml"
        yaml_cb_r50.write_text(
            f"path: {R.resolve()}\ntrain: {cb_r50_txt.resolve()}\nval: images/val\ntest: images/cross_target_test\n"
            f"nc: 5\nnames: ['B.subtilis', 'C.albicans', 'E.coli', 'P.aeruginosa', 'S.aureus']\n"
        )
        print(f"[cb_rand50_calb3x] entries={len(r50_list)} (real C.alb target plates={n_calb_t} x3)", flush=True)
        w_cb_r50 = proj / "cb_rand50_calb3x/weights/best.pt"
        if not w_cb_r50.exists():
            YOLO("yolov8s.pt").train(data=str(yaml_cb_r50), imgsz=640, batch=16, cls=1.0, name="cb_rand50_calb3x", **base_kw)
        run_eval("cb_rand50_calb3x", w_cb_r50, imgsz=640)


if __name__ == "__main__":
    main()
