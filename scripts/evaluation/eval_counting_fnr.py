#!/usr/bin/env python3
"""Comprehensive microbiology counting, correlation, bias, per-species error, and FN evaluation.

Addresses Reviewer #1 (R1-1: MAE, Pearson r, R^2) and Reviewer #3 (R3-1: MAE, MAPE, bias,
correlation, per-species count errors, and false negative rate for pathogen detection).

Supports standard YOLOv8, Evidential YOLOv8 (--evidential), and RT-DETR (--rtdetr).
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SPECIES = ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]


def load_gt_boxes(lbl_path: Path):
    """Return list of (cls_id, x1, y1, x2, y2) in normalized [0, 1] coords."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((cid, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N, 4), b: (M, 4) -> (N, M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def greedy_match_per_class(preds, gts, iou_thresh=0.5):
    """preds: list of (cls, conf, x1, y1, x2, y2); gts: list of (cls, x1, y1, x2, y2).
    Returns dict[cid] = (tp, fp, fn).
    """
    out = {}
    for cid in range(len(SPECIES)):
        p_c = sorted([p for p in preds if p[0] == cid], key=lambda x: -x[1])
        g_c = [g for g in gts if g[0] == cid]
        if not g_c:
            out[cid] = (0, len(p_c), 0)
            continue
        if not p_c:
            out[cid] = (0, 0, len(g_c))
            continue
        p_arr = np.array([p[2:] for p in p_c], dtype=np.float32)
        g_arr = np.array([g[1:] for g in g_c], dtype=np.float32)
        iou = box_iou_matrix(p_arr, g_arr)
        matched_g = set()
        tp = 0
        for i in range(len(p_c)):
            best_j = -1
            best_iou = iou_thresh
            for j in range(len(g_c)):
                if j in matched_g:
                    continue
                if iou[i, j] >= best_iou:
                    best_iou = iou[i, j]
                    best_j = j
            if best_j >= 0:
                matched_g.add(best_j)
                tp += 1
        fp = len(p_c) - tp
        fn = len(g_c) - tp
        out[cid] = (tp, fp, fn)
    return out


def compute_count_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    mdae = float(np.median(abs_err))

    pos = y_true > 0
    if np.any(pos):
        rel = abs_err[pos] / y_true[pos]
        mape = float(np.mean(rel) * 100.0)
        mdape = float(np.median(rel) * 100.0)
    else:
        mape = float("nan")
        mdape = float("nan")

    if len(y_true) >= 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        r, p_val = stats.pearsonr(y_true, y_pred)
        rho, _ = stats.spearmanr(y_true, y_pred)
        r = float(r)
        r2_pearson = float(r ** 2)
        p_val = float(p_val)
        rho = float(rho)
    else:
        r = r2_pearson = rho = 0.0
        p_val = 1.0

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_coeff = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    tol_10_or_2 = float(np.mean((abs_err <= 2) | (abs_err <= 0.10 * y_true)) * 100.0)
    tol_20_or_3 = float(np.mean((abs_err <= 3) | (abs_err <= 0.20 * y_true)) * 100.0)

    return {
        "n_plates": int(len(y_true)),
        "total_gt": int(np.sum(y_true)),
        "total_pred": int(np.sum(y_pred)),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MdAE": round(mdae, 4),
        "Bias": round(bias, 4),
        "MAPE_pct": round(mape, 4) if not math.isnan(mape) else None,
        "MdAPE_pct": round(mdape, 4) if not math.isnan(mdape) else None,
        "Pearson_r": round(r, 4),
        "Pearson_r2": round(r2_pearson, 4),
        "Pearson_p": p_val,
        "Spearman_rho": round(rho, 4),
        "R2_score": round(r2_coeff, 4) if not math.isnan(r2_coeff) else None,
        "within_10pct_or_2_pct": round(tol_10_or_2, 2),
        "within_20pct_or_3_pct": round(tol_20_or_3, 2),
    }


def evaluate_at_threshold(all_records, conf_thresh: float, iou_match: float = 0.5):
    gt_tot = []
    pr_tot = []
    sp_gt = {c: [] for c in range(len(SPECIES))}
    sp_pr = {c: [] for c in range(len(SPECIES))}
    sp_tp = {c: 0 for c in range(len(SPECIES))}
    sp_fp = {c: 0 for c in range(len(SPECIES))}
    sp_fn = {c: 0 for c in range(len(SPECIES))}
    # Plate-level presence/absence (pathogen screening)
    sp_plate_pos = {c: 0 for c in range(len(SPECIES))}
    sp_plate_det = {c: 0 for c in range(len(SPECIES))}
    sp_plate_fp = {c: 0 for c in range(len(SPECIES))}
    sp_plate_neg = {c: 0 for c in range(len(SPECIES))}

    per_plate_rows = []
    for rec in all_records:
        gts = rec["gts"]
        preds = [p for p in rec["preds"] if p[1] >= conf_thresh]
        gt_tot.append(len(gts))
        pr_tot.append(len(preds))
        m = greedy_match_per_class(preds, gts, iou_thresh=iou_match)
        row = {"image": rec["name"], "gt_total": len(gts), "pred_total": len(preds)}
        for c in range(len(SPECIES)):
            ng = sum(1 for g in gts if g[0] == c)
            np_ = sum(1 for p in preds if p[0] == c)
            sp_gt[c].append(ng)
            sp_pr[c].append(np_)
            tp, fp, fn = m[c]
            sp_tp[c] += tp
            sp_fp[c] += fp
            sp_fn[c] += fn
            if ng > 0:
                sp_plate_pos[c] += 1
                if np_ > 0:
                    sp_plate_det[c] += 1
            else:
                sp_plate_neg[c] += 1
                if np_ > 0:
                    sp_plate_fp[c] += 1
            row[f"gt_{SPECIES[c]}"] = ng
            row[f"pred_{SPECIES[c]}"] = np_
        per_plate_rows.append(row)

    overall_count = compute_count_metrics(np.array(gt_tot, dtype=float), np.array(pr_tot, dtype=float))
    tot_tp = sum(sp_tp.values())
    tot_fp = sum(sp_fp.values())
    tot_fn = sum(sp_fn.values())
    rec_all = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    prec_all = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    f1_all = 2 * prec_all * rec_all / (prec_all + rec_all) if (prec_all + rec_all) > 0 else 0.0
    overall_box = {
        "TP": tot_tp,
        "FP": tot_fp,
        "FN": tot_fn,
        "Precision": round(prec_all, 4),
        "Recall": round(rec_all, 4),
        "FNR": round(1.0 - rec_all, 4),
        "F1": round(f1_all, 4),
    }

    per_species = {}
    for c, name in enumerate(SPECIES):
        gt_arr = np.array(sp_gt[c], dtype=float)
        pr_arr = np.array(sp_pr[c], dtype=float)
        pos_mask = gt_arr > 0
        all_m = compute_count_metrics(gt_arr, pr_arr)
        pos_m = compute_count_metrics(gt_arr[pos_mask], pr_arr[pos_mask]) if np.any(pos_mask) else None
        tp, fp, fn = sp_tp[c], sp_fp[c], sp_fn[c]
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
        plate_sens = sp_plate_det[c] / sp_plate_pos[c] if sp_plate_pos[c] > 0 else 0.0
        plate_fnr = 1.0 - plate_sens
        plate_fpr = sp_plate_fp[c] / sp_plate_neg[c] if sp_plate_neg[c] > 0 else 0.0
        per_species[name] = {
            "all_plates_count": all_m,
            "present_plates_count": pos_m,
            "box_TP": tp,
            "box_FP": fp,
            "box_FN": fn,
            "box_Precision": round(pr, 4),
            "box_Recall": round(rc, 4),
            "box_FNR": round(1.0 - rc, 4),
            "box_F1": round(f1, 4),
            "plate_pos_n": sp_plate_pos[c],
            "plate_sensitivity": round(plate_sens, 4),
            "plate_FNR": round(plate_fnr, 4),
            "plate_FPR": round(plate_fpr, 4),
        }

    return {
        "conf_thresh": conf_thresh,
        "overall_count": overall_count,
        "overall_box": overall_box,
        "per_species": per_species,
    }, per_plate_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--lbl-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv-out", default=None, help="Optional per-plate count CSV at primary conf")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--iou-nms", type=float, default=0.6)
    ap.add_argument("--confs", default="0.25", help="Comma-separated confidence thresholds, e.g. 0.15,0.25,0.35,0.50")
    ap.add_argument("--evidential", action="store_true")
    ap.add_argument("--rtdetr", action="store_true")
    ap.add_argument("--code-dir", default=None, help="Path containing evidential_detect.py if --evidential")
    args = ap.parse_args()

    if args.code_dir and args.code_dir not in sys.path:
        sys.path.insert(0, args.code_dir)
    for mod_name in ("evidential_detect", "dann_trainer"):
        try:
            __import__(mod_name)
        except Exception:
            pass

    from ultralytics import YOLO, RTDETR

    model = RTDETR(args.weights) if args.rtdetr else YOLO(args.weights)
    if args.evidential:
        from evidential_detect import swap_detect_to_evidential
        swap_detect_to_evidential(model.model)

    img_paths = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    assert img_paths, f"No jpgs in {args.img_dir}"
    confs = [float(x) for x in args.confs.split(",")]
    min_conf = min(confs)

    all_records = []
    # Run batched predict once at min_conf (with NMS iou=args.iou_nms)
    for i in range(0, len(img_paths), args.batch):
        chunk = img_paths[i : i + args.batch]
        results = model.predict(
            chunk,
            imgsz=args.imgsz,
            conf=min_conf,
            iou=args.iou_nms,
            max_det=300,
            device=args.device,
            verbose=False,
        )
        for p, r in zip(chunk, results):
            name = os.path.basename(p)
            stem = os.path.splitext(name)[0]
            gts = load_gt_boxes(Path(args.lbl_dir) / f"{stem}.txt")
            preds = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxyn = r.boxes.xyxyn.cpu().numpy()
                cls_arr = r.boxes.cls.cpu().numpy().astype(int)
                conf_arr = r.boxes.conf.cpu().numpy()
                for c, cf, box in zip(cls_arr, conf_arr, xyxyn):
                    preds.append((int(c), float(cf), float(box[0]), float(box[1]), float(box[2]), float(box[3])))
            all_records.append({"name": name, "gts": gts, "preds": preds})

    out_data = {
        "weights": args.weights,
        "img_dir": args.img_dir,
        "n_images": len(img_paths),
        "imgsz": args.imgsz,
        "iou_nms": args.iou_nms,
        "thresholds": {},
    }
    primary_rows = None
    primary_conf = 0.25 if 0.25 in confs else confs[0]
    for cf in confs:
        res, rows = evaluate_at_threshold(all_records, conf_thresh=cf, iou_match=0.5)
        out_data["thresholds"][str(cf)] = res
        if cf == primary_conf:
            primary_rows = rows

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=2)

    if args.csv_out and primary_rows:
        Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(primary_rows[0].keys()))
            w.writeheader()
            w.writerows(primary_rows)

    p_res = out_data["thresholds"][str(primary_conf)]
    oc = p_res["overall_count"]
    ob = p_res["overall_box"]
    ca = p_res["per_species"]["C.albicans"]
    print(
        f"[COUNT @{primary_conf}] {Path(args.out).name}: "
        f"MAE={oc['MAE']:.2f} Bias={oc['Bias']:+.2f} MAPE={oc['MAPE_pct']:.1f}% "
        f"r={oc['Pearson_r']:.4f} R2={oc['R2_score']:.4f} | "
        f"Box Rec={ob['Recall']:.4f} FNR={ob['FNR']:.4f} | "
        f"C.alb MAE(pos)={ca['present_plates_count']['MAE']:.2f} FNR={ca['box_FNR']:.4f} "
        f"PlateFNR={ca['plate_FNR']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
