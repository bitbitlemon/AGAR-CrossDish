"""Cross-domain evaluation for Stage 1+ (R0 pre-declared 6 main metrics).

Evaluates YOLOv8 weights on:
  - in-domain test (3 bg subset, 785 dishes)
  - cross-domain test (lower-resolution holdout, 4424 dishes, D9)
Reports: mAP@.5, mAP@[.5:.95], Counting MAE, Counting MAPE, ECE.

Per-species mAP@.5 (5 rows) also reported per R0 chi-square shift requirement.
"""
import argparse
import json
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="best.pt path")
    p.add_argument("--data-in", default="data/agar_yolo_full/data.yaml")
    p.add_argument("--data-cross", default="data/agar_yolo_cross/data.yaml",
                   help="cross-domain holdout yolo data yaml (lower-resolution)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="results/eval_cross.json")
    p.add_argument("--evidential", action="store_true", help="re-class head to EvidentialDetect after load (Stage-2 ckpts)")
    return p.parse_args()


def ece(probs, correct, n_bins: int = 10) -> float:
    """Expected Calibration Error (Guo 2017)."""
    import numpy as np
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs > bins[i]) & (probs <= bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        conf = probs[mask].mean()
        ece_val += (mask.sum() / n) * abs(acc - conf)
    return float(ece_val)


def main():
    args = parse_args()
    # make evidential head class importable so YOLO() can unpickle Stage-2 ckpts
    import os
    code_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        import evidential_detect  # noqa: F401  (registers EvidentialDetect for unpickle)
        import dann_trainer  # noqa: F401  (registers DANNDetectionModel for unpickle)
    except Exception as _e:
        print(f"[eval_cross] note: evidential_detect import skipped ({_e})")
    from ultralytics import YOLO

    yolo = YOLO(args.weights)
    if args.evidential:
        from evidential_detect import swap_detect_to_evidential
        swap_detect_to_evidential(yolo.model)
        print("== [eval] head re-classed -> EvidentialDetect (alpha/S decode)")
    print(f"== Eval {args.weights}")

    out = {"weights": str(args.weights), "in": {}, "cross": {}}

    # in-domain
    r_in = yolo.val(data=args.data_in, imgsz=args.imgsz, batch=args.batch,
                    device=args.device, split="test", verbose=False)
    out["in"]["mAP50"] = float(r_in.box.map50)
    out["in"]["mAP5095"] = float(r_in.box.map)
    out["in"]["per_class_mAP50"] = {n: float(r_in.box.maps[i])
                                     for i, n in enumerate(r_in.names.values())}

    # cross-domain
    r_cr = yolo.val(data=args.data_cross, imgsz=args.imgsz, batch=args.batch,
                    device=args.device, split="test", verbose=False)
    out["cross"]["mAP50"] = float(r_cr.box.map50)
    out["cross"]["mAP5095"] = float(r_cr.box.map)
    out["cross"]["per_class_mAP50"] = {n: float(r_cr.box.maps[i])
                                        for i, n in enumerate(r_cr.names.values())}

    # TODO: Counting MAE/MAPE — needs per-image GT count vs predicted count
    # TODO: ECE — needs per-box confidence vs TP/FP; computed in custom hook
    out["in"]["counting_MAE"] = None
    out["in"]["counting_MAPE"] = None
    out["cross"]["counting_MAE"] = None
    out["cross"]["counting_MAPE"] = None
    out["cross"]["ECE"] = None

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"== Saved -> {out_path}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
