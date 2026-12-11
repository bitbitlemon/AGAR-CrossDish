#!/usr/bin/env python3
"""SAHI tiled inference evaluation (detection mAP@50, mAP@[50:95], per-class mAP,
plus counting MAE/MAPE/Bias/r/R^2/FNR) on held-out cross_target_test (2,212 plates).

Uses official sahi.slicing.slice_image + batched Ultralytics YOLO inference +
sahi.postprocess.combine (NMSPostprocess / GreedyNMMPostprocess) for 10x speedup
while remaining 100% faithful to SAHI tiled inference.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sahi.prediction import ObjectPrediction
from sahi.postprocess.combine import GreedyNMMPostprocess, NMSPostprocess
from sahi.slicing import slice_image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_counting_full import SPECIES, box_iou_matrix, evaluate_at_threshold, load_gt_boxes


def compute_map_metrics(all_records):
    """Compute mAP@50, mAP@[50:95], and per-class mAP@[50:95] using Ultralytics ap_per_class."""
    iouv = np.linspace(0.5, 0.95, 10)
    stats = []
    for rec in all_records:
        gts = rec["gts"]  # (cls, x1, y1, x2, y2) normalized
        preds = sorted(rec["preds"], key=lambda x: -x[1])  # (cls, conf, x1, y1, x2, y2)
        if not preds:
            if gts:
                stats.append((
                    np.zeros((0, len(iouv)), dtype=bool),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    np.array([g[0] for g in gts], dtype=np.int64),
                ))
            continue
        p_cls = np.array([p[0] for p in preds], dtype=np.int64)
        p_conf = np.array([p[1] for p in preds], dtype=np.float32)
        p_box = np.array([p[2:] for p in preds], dtype=np.float32)
        correct = np.zeros((len(preds), len(iouv)), dtype=bool)
        if gts:
            g_cls = np.array([g[0] for g in gts], dtype=np.int64)
            g_box = np.array([g[1:] for g in gts], dtype=np.float32)
            iou = box_iou_matrix(p_box, g_box)
            for ti, thr in enumerate(iouv):
                matched = set()
                for pi in range(len(preds)):
                    best_j = -1
                    best_iou = thr
                    for gj in range(len(gts)):
                        if gj in matched or g_cls[gj] != p_cls[pi]:
                            continue
                        if iou[pi, gj] >= best_iou:
                            best_iou = iou[pi, gj]
                            best_j = gj
                    if best_j >= 0:
                        matched.add(best_j)
                        correct[pi, ti] = True
        else:
            g_cls = np.zeros((0,), dtype=np.int64)
        stats.append((correct, p_conf, p_cls, g_cls))

    tp = np.concatenate([s[0] for s in stats], 0)
    conf = np.concatenate([s[1] for s in stats], 0)
    pred_cls = np.concatenate([s[2] for s in stats], 0)
    target_cls = np.concatenate([s[3] for s in stats], 0)

    _, _, _, _, _, ap, unique_classes, *_ = ap_per_class(
        tp, conf, pred_cls, target_cls, plot=False, names={i: s for i, s in enumerate(SPECIES)}
    )
    ap50 = ap[:, 0]
    ap5095 = ap.mean(1)
    per_class_50 = {s: 0.0 for s in SPECIES}
    per_class_5095 = {s: 0.0 for s in SPECIES}
    for idx, cid in enumerate(unique_classes):
        per_class_50[SPECIES[int(cid)]] = float(ap50[idx])
        per_class_5095[SPECIES[int(cid)]] = float(ap5095[idx])
    return {
        "mAP50": float(np.mean(list(per_class_50.values()))),
        "mAP5095": float(np.mean(list(per_class_5095.values()))),
        "per_class_mAP50": per_class_50,
        "per_class_mAP5095": per_class_5095,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--lbl-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice-size", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf-min", type=float, default=0.01)
    ap.add_argument("--iou-merge", type=float, default=0.5)
    ap.add_argument("--postprocess", default="NMS", choices=["NMS", "GREEDYNMM"])
    ap.add_argument("--include-full", action="store_true", default=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-imgs", type=int, default=0, help="0=all images")
    args = ap.parse_args()

    model = YOLO(args.weights)
    img_paths = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    if args.max_imgs > 0:
        img_paths = img_paths[: args.max_imgs]
    assert img_paths, f"No images in {args.img_dir}"

    if args.postprocess == "GREEDYNMM":
        post = GreedyNMMPostprocess(
            match_threshold=args.iou_merge, match_metric="IOS", class_agnostic=False
        )
    else:
        post = NMSPostprocess(
            match_threshold=args.iou_merge, match_metric="IOU", class_agnostic=False
        )

    t0 = time.time()
    all_records = []
    for idx, p in enumerate(img_paths, 1):
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        sliced = slice_image(
            image=img_rgb,
            slice_height=args.slice_size,
            slice_width=args.slice_size,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
            verbose=False,
        )
        # Convert slices back to BGR numpy for Ultralytics predict
        inputs = [cv2.cvtColor(s["image"], cv2.COLOR_RGB2BGR) for s in sliced]
        offsets = [s["starting_pixel"] for s in sliced]  # [x0, y0]
        if args.include_full:
            inputs.append(img_bgr)
            offsets.append(None)

        obj_preds = []
        for bi in range(0, len(inputs), args.batch):
            chunk_in = inputs[bi : bi + args.batch]
            chunk_off = offsets[bi : bi + args.batch]
            res_list = model.predict(
                chunk_in,
                imgsz=args.imgsz,
                conf=args.conf_min,
                iou=0.6,
                max_det=300,
                device=args.device,
                verbose=False,
            )
            for res, off in zip(res_list, chunk_off):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls_arr = res.boxes.cls.cpu().numpy().astype(int)
                conf_arr = res.boxes.conf.cpu().numpy()
                sx, sy = (0, 0) if off is None else (int(off[0]), int(off[1]))
                for b, c, cf in zip(xyxy, cls_arr, conf_arr):
                    x1 = max(0.0, min(float(W), float(b[0]) + sx))
                    y1 = max(0.0, min(float(H), float(b[1]) + sy))
                    x2 = max(0.0, min(float(W), float(b[2]) + sx))
                    y2 = max(0.0, min(float(H), float(b[3]) + sy))
                    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                        continue
                    obj_preds.append(
                        ObjectPrediction(
                            bbox=[x1, y1, x2, y2],
                            score=float(cf),
                            category_id=int(c),
                            category_name=SPECIES[int(c)],
                            full_shape=[H, W],
                        )
                    )

        merged = post(obj_preds) if obj_preds else []
        merged = sorted(merged, key=lambda o: -float(o.score.value))[:300]
        preds_norm = []
        for o in merged:
            bb = o.bbox.to_xyxy()
            preds_norm.append((
                int(o.category.id),
                float(o.score.value),
                float(bb[0]) / W,
                float(bb[1]) / H,
                float(bb[2]) / W,
                float(bb[3]) / H,
            ))

        name = os.path.basename(p)
        stem = os.path.splitext(name)[0]
        gts = load_gt_boxes(Path(args.lbl_dir) / f"{stem}.txt")
        all_records.append({"name": name, "gts": gts, "preds": preds_norm})

        if idx % 300 == 0 or idx == len(img_paths):
            dt = time.time() - t0
            print(f"[SAHI] {idx}/{len(img_paths)} imgs ({idx/dt:.1f} img/s, elapsed={dt:.0f}s)", flush=True)

    det_metrics = compute_map_metrics(all_records)
    count_025, _ = evaluate_at_threshold(all_records, conf_thresh=0.25, iou_match=0.5)
    count_035, _ = evaluate_at_threshold(all_records, conf_thresh=0.35, iou_match=0.5)

    out_data = {
        "weights": args.weights,
        "sahi_config": {
            "slice_size": args.slice_size,
            "overlap": args.overlap,
            "imgsz": args.imgsz,
            "conf_min": args.conf_min,
            "iou_merge": args.iou_merge,
            "postprocess": args.postprocess,
            "include_full": args.include_full,
        },
        "n_images": len(all_records),
        "detection": det_metrics,
        "counting_025": count_025,
        "counting_035": count_035,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=2)

    print(
        f"[SAHI DONE] {Path(args.out).name}: "
        f"mAP50={det_metrics['mAP50']:.4f} mAP5095={det_metrics['mAP5095']:.4f} "
        f"C.alb_5095={det_metrics['per_class_mAP5095']['C.albicans']:.4f} | "
        f"MAE@0.25={count_025['overall_count']['MAE']:.2f} "
        f"r={count_025['overall_count']['Pearson_r']:.4f} "
        f"C.alb_FNR={count_025['per_species']['C.albicans']['box_FNR']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
