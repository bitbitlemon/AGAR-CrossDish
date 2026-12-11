"""Build active few-shot semi-sup set.
mode=uq      : top-K most-uncertain (naive uncertainty sampling)
mode=random  : K random (seed42) from same pool -> matched baseline
mode=uqdiv   : diversity-aware -> KMeans(K clusters) on source embeddings,
               pick the MAX-uncertainty plate per cluster (coverage x informativeness)
Mirrors build_fewshot.py label wiring (real for K + pseudo target_pl_tta for rest)."""
import sys, os, json, random
from pathlib import Path
K = int(sys.argv[1]); MODE = sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
SUF = f"_s{SEED}" if len(sys.argv) > 3 else ""
R = Path("data/agar_yolo_full")
split = (R / "inductive_split_seed42.txt").read_text().splitlines()
pool = [l.split("\t")[1] for l in split if l.startswith("train\t")]
real_lbl = R / "labels" / "cross_dom_test"
if MODE == "uq":
    sel = json.load(open("results/pool_uncertainty.json"))["ranked"][:K]
elif MODE == "random":
    sel = sorted(random.Random(SEED).sample(pool, K))
elif MODE == "uqdiv":
    import numpy as np
    from sklearn.cluster import KMeans
    z = np.load("results/pool_embeddings.npz", allow_pickle=True)
    enames = [str(x) for x in z["names"]]; E = z["emb"].astype("float64")
    unc = json.load(open("results/pool_uncertainty.json"))["scores"]
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    labels = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(En).labels_
    sel = []
    for c in range(K):
        idx = [i for i in range(len(enames)) if labels[i] == c]
        if not idx:
            continue
        best = max(idx, key=lambda i: unc.get(enames[i], {}).get("u", 0.0))
        sel.append(enames[best])
    sel = sorted(set(sel))
    print(f"uqdiv: {K} clusters -> {len(sel)} unique plates", flush=True)
else:
    raise SystemExit("mode must be uq|random|uqdiv")
fs_set = set(sel)
pl_imgs = sorted(p.name for p in (R / "images/target_pl_tta").glob("*.jpg"))
all_imgs = sorted(set(pl_imgs) | fs_set)
tag = f"active_{MODE}_{K}{SUF}"
di = R / "images" / f"target_semisup_{tag}"; dl = R / "labels" / f"target_semisup_{tag}"
for d in (di, dl):
    if d.exists():
        for f in d.iterdir(): f.unlink()
    d.mkdir(parents=True, exist_ok=True)
src_img = R / "images" / "cross_dom_test"
n_real = n_pseudo = 0
for n in all_imgs:
    stem = n.rsplit(".", 1)[0] + ".txt"
    (di / n).symlink_to(os.path.relpath(src_img / n, di))
    if n in fs_set:
        rl = real_lbl / stem
        if rl.exists():
            (dl / stem).symlink_to(os.path.relpath(rl, dl))
        else:
            (dl / stem).write_text("")
        n_real += 1
    else:
        (dl / stem).symlink_to(os.path.relpath(R / "labels" / "target_pl_tta" / stem, dl))
        n_pseudo += 1
print(f"built {tag}: imgs={len(all_imgs)} real={n_real} pseudo={n_pseudo}", flush=True)
yaml = R / f"data_{tag}.yaml"
yaml.write_text(
f"""path: {R.resolve()}
train:
  - images/train
  - images/target_semisup_{tag}
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
""")
print("wrote", yaml, flush=True)
