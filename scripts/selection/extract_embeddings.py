"""Extract source-model backbone embeddings (512-d) for every target train-pool plate,
for diversity-aware acquisition. Leakage-free: pool only, never the held-out test."""
import numpy as np
from pathlib import Path
from ultralytics import YOLO
R = Path("data/agar_yolo_full")
split = (R / "inductive_split_seed42.txt").read_text().splitlines()
pool = [l.split("\t")[1] for l in split if l.startswith("train\t")]
img_dir = R / "images" / "cross_dom_test"
pairs = [(n, str(img_dir / n)) for n in pool if (img_dir / n).exists()]
names = [p[0] for p in pairs]; paths = [p[1] for p in pairs]
print("pool imgs:", len(paths), flush=True)
m = YOLO("runs/detect/runs/stage1/augonly_v1-2/weights/best.pt")
embs = []; B = 64
for i in range(0, len(paths), B):
    e = m.embed(paths[i:i+B], imgsz=640, device="0", verbose=False)
    embs.extend([t.cpu().numpy() for t in e])
    print(f"{min(i+B,len(paths))}/{len(paths)}", flush=True)
E = np.stack(embs).astype(np.float32)
np.savez("results/pool_embeddings.npz", names=np.array(names), emb=E)
print("saved results/pool_embeddings.npz", E.shape, flush=True)
