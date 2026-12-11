"""Active-learning acquisition: score target train-pool images by source-model
uncertainty (least-confidence sampling) using the AugOnly (source-only) detector.
Higher u = source model is least confident here = most informative to label.
Leakage-free: scores only the 2212 train-pool imgs, never the held-out cross_target_test."""
import os, json
from pathlib import Path
from ultralytics import YOLO

R = Path("data/agar_yolo_full")
split = (R / "inductive_split_seed42.txt").read_text().splitlines()
pool = [l.split("\t")[1] for l in split if l.startswith("train\t")]
img_dir = R / "images" / "cross_dom_test"
pairs = [(n, str(img_dir / n)) for n in pool if (img_dir / n).exists()]
names = [p[0] for p in pairs]; paths = [p[1] for p in pairs]
print("pool imgs:", len(paths), flush=True)

model = YOLO("runs/detect/runs/stage1/augonly_v1-2/weights/best.pt")
scores = {}
B = 64
for i in range(0, len(paths), B):
    res = model.predict(paths[i:i+B], conf=0.10, imgsz=640, device="0", verbose=False)
    for n, r in zip(names[i:i+B], res):
        confs = r.boxes.conf.cpu().tolist() if (r.boxes is not None and len(r.boxes) > 0) else []
        if not confs:
            u = 1.0  # no confident detection -> model fails here -> max uncertainty
        else:
            u = sum(1.0 - c for c in confs) / len(confs)  # mean least-confidence
        scores[n] = {"u": round(u, 5), "nbox": len(confs),
                     "mean_conf": round((sum(confs)/len(confs)) if confs else 0.0, 5)}
    print(f"{min(i+B,len(paths))}/{len(paths)}", flush=True)

ranked = [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1]["u"])]
os.makedirs("results", exist_ok=True)
json.dump({"ranked": ranked, "scores": scores}, open("results/pool_uncertainty.json", "w"))
print("wrote results/pool_uncertainty.json  top5:", ranked[:5], flush=True)
