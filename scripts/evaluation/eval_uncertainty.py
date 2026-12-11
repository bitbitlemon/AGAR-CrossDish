"""UQ + counting eval for AGAR colony detector.

Computes per-box ECE (calibration), Counting MAE/MAPE on in-domain and
cross-domain splits. Works for both baseline (sigmoid conf) and evidential
(Dirichlet alpha/S expected prob) checkpoints.

Why a separate script: eval_cross.py only fills mAP via yolo.val(); ECE needs
per-box confidence matched to TP/FP, which val() does not expose cleanly.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-in", default="data/agar_yolo_full/data.yaml")
    p.add_argument("--data-cross", default="data/agar_yolo_full/data_cross.yaml")
    p.add_argument("--evidential", action="store_true",
                   help="re-class head to EvidentialDetect (Stage-2 ckpts)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.001, help="NMS conf floor for ECE pool")
    p.add_argument("--iou-nms", type=float, default=0.6)
    p.add_argument("--iou-match", type=float, default=0.5)
    p.add_argument("--count-conf", type=float, default=0.25, help="conf thr for counting")
    p.add_argument("--max-images", type=int, default=0, help="0 = all (per split)")
    p.add_argument("--out", default="results/eval_uq.json")
    return p.parse_args()


def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return None
    bins = np.linspace(0, 1, n_bins + 1)
    n = len(conf)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc = correct[m].mean()
        c = conf[m].mean()
        e += (m.sum() / n) * abs(acc - c)
    return float(e)


def load_images(data_yaml):
    import yaml
    d = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(d.get("path", "."))
    split = d.get("test") or d.get("val")
    if split is None:
        raise ValueError(f"no test/val in {data_yaml}")
    p = Path(split)
    if not p.is_absolute():
        p = root / split
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    if p.is_dir():
        imgs = sorted(q for q in p.rglob("*") if q.suffix.lower() in exts)
    else:  # txt list of image paths
        imgs = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            q = Path(line)
            imgs.append(q if q.is_absolute() else (root / q))
    return imgs


def gt_boxes(img_path):
    """Return list of (cls, xc, yc, w, h) normalized from the YOLO label txt."""
    s = str(img_path)
    if "/images/" in s:
        lp = s.replace("/images/", "/labels/")
    else:
        lp = str(Path(img_path).parent.parent / "labels" / img_path.name)
    lp = str(Path(lp).with_suffix(".txt"))
    out = []
    if os.path.exists(lp):
        for line in Path(lp).read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                out.append((int(float(t[0])), float(t[1]), float(t[2]),
                            float(t[3]), float(t[4])))
    return out


def iou_matrix(a, b):
    """a (N,4) b (M,4) xyxy pixel -> IoU (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter + 1e-9
    return inter / union


def eval_split(model, imgs, args):
    confs, corrects = [], []
    cnt_abs_err, cnt_ape = [], []
    n_pred_tp = 0
    n_imgs = 0
    for img in imgs:
        r = model.predict(source=str(img), imgsz=args.imgsz, conf=args.conf,
                          iou=args.iou_nms, device=args.device, verbose=False)[0]
        H, W = r.orig_shape
        gts = gt_boxes(img)
        # build GT xyxy pixel
        gt_xyxy = np.array([[ (xc - w / 2) * W, (yc - h / 2) * H,
                              (xc + w / 2) * W, (yc + h / 2) * H ] for (_, xc, yc, w, h) in gts],
                           dtype=np.float64) if gts else np.zeros((0, 4))
        gt_cls = np.array([c for (c, *_ ) in gts], dtype=int) if gts else np.zeros((0,), dtype=int)

        pb = r.boxes
        if pb is None or len(pb) == 0:
            cnt_abs_err.append(abs(0 - len(gts)))
            if len(gts) > 0:
                cnt_ape.append(abs(0 - len(gts)) / len(gts))
            n_imgs += 1
            continue
        p_xyxy = pb.xyxy.cpu().numpy().astype(np.float64)
        p_conf = pb.conf.cpu().numpy().astype(np.float64)
        p_cls = pb.cls.cpu().numpy().astype(int)

        order = np.argsort(-p_conf)
        p_xyxy, p_conf, p_cls = p_xyxy[order], p_conf[order], p_cls[order]

        ious = iou_matrix(p_xyxy, gt_xyxy)
        gt_taken = np.zeros(len(gt_xyxy), dtype=bool)
        for i in range(len(p_xyxy)):
            tp = 0
            if len(gt_xyxy) > 0:
                cand = np.where((~gt_taken) & (gt_cls == p_cls[i]) &
                                (ious[i] >= args.iou_match))[0]
                if len(cand) > 0:
                    j = cand[np.argmax(ious[i, cand])]
                    gt_taken[j] = True
                    tp = 1
            confs.append(p_conf[i])
            corrects.append(tp)

        # counting at standard conf
        pred_count = int((p_conf >= args.count_conf).sum())
        cnt_abs_err.append(abs(pred_count - len(gts)))
        if len(gts) > 0:
            cnt_ape.append(abs(pred_count - len(gts)) / len(gts))
        n_pred_tp += int(gt_taken.sum())
        n_imgs += 1

    return {
        "ECE": ece(confs, corrects),
        "n_pred_boxes": int(len(confs)),
        "mean_conf": float(np.mean(confs)) if confs else None,
        "precision_pool": float(np.mean(corrects)) if corrects else None,
        "counting_MAE": float(np.mean(cnt_abs_err)) if cnt_abs_err else None,
        "counting_MAPE": float(np.mean(cnt_ape)) if cnt_ape else None,
        "n_images": n_imgs,
    }


def main():
    args = parse_args()
    code_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        import evidential_detect  # noqa: F401
    except Exception as e:
        print(f"[eval_uq] evidential_detect import skipped ({e})")
    from ultralytics import YOLO

    model = YOLO(args.weights)
    if args.evidential:
        from evidential_detect import swap_detect_to_evidential
        swap_detect_to_evidential(model.model)
        print("== head re-classed -> EvidentialDetect (alpha/S decode)")

    out = {"weights": str(args.weights), "evidential": bool(args.evidential)}
    for tag, yml in (("in", args.data_in), ("cross", args.data_cross)):
        imgs = load_images(yml)
        if args.max_images > 0:
            imgs = imgs[: args.max_images]
        print(f"== [{tag}] {len(imgs)} images from {yml}")
        out[tag] = eval_split(model, imgs, args)
        print(f"== [{tag}] {json.dumps(out[tag], ensure_ascii=False)}")

    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"== Saved -> {op}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
