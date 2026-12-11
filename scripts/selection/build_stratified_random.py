#!/usr/bin/env python3
"""Build lightweight stratified random few-shot target datasets (strictly label-free stratification).

Addresses Reviewer #1 (R1-3): compares standard uniform random sampling against lightweight
stratified random selection baselines:
  1) 'appear': stratify unlabeled target pool (2,212 plates) into G=10 coarse appearance strata
               via KMeans on l2-normalized source-model embeddings (pool_embeddings.npz),
               allocate K plates proportionally (Hamilton method, min 1/stratum), and draw
               uniformly at random inside each stratum.
  2) 'density': stratify unlabeled target pool into G=5 equal-frequency quintiles by source-model
               predicted box count (nbox in pool_uncertainty.json; strictly unlabeled!), and draw
               K/5 plates uniformly at random inside each density stratum.

Usage:
  python3 build_stratified_random.py <K> <appear|density> <seed> [--yolo-root ...] [--results-dir ...]
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def hamilton_allocate(sizes, total_k):
    """Proportional allocation summing exactly to total_k, min 1 per non-empty stratum."""
    n_tot = sum(sizes)
    raw = [total_k * s / n_tot for s in sizes]
    alloc = [max(1, int(x)) if s > 0 else 0 for x, s in zip(raw, sizes)]
    # Adjust to exact sum = total_k
    while sum(alloc) > total_k:
        # decrement largest excess above raw
        idx = max(range(len(alloc)), key=lambda i: (alloc[i] - raw[i]) if alloc[i] > 1 else -1e9)
        alloc[idx] -= 1
    while sum(alloc) < total_k:
        idx = max(range(len(alloc)), key=lambda i: (raw[i] - alloc[i]) if alloc[i] < sizes[i] else -1e9)
        alloc[idx] += 1
    assert sum(alloc) == total_k
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("K", type=int)
    ap.add_argument("mode", choices=["appear", "density"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--yolo-root", default="/workspace/agar_data/agar_yolo_full")
    ap.add_argument("--results-dir", default=os.environ.get("AGAR_REV_ROOT", "./workspace_rev") + "/results")
    ap.add_argument("--n-strata", type=int, default=0, help="0=default (10 for appear, 5 for density)")
    args = ap.parse_args()

    R = Path(args.yolo_root)
    res_dir = Path(args.results_dir)
    manifest = (R / "inductive_split_seed42.txt").read_text().splitlines()
    train_pool = sorted(l.split("\t")[1] for l in manifest if l.startswith("train\t"))
    pool_set = set(train_pool)

    rng = random.Random(args.seed)
    strata = []
    if args.mode == "appear":
        G = args.n_strata or 10
        z = np.load(res_dir / "pool_embeddings.npz", allow_pickle=True)
        names = [str(x) for x in z["names"]]
        emb = z["emb"].astype(np.float32)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        km = KMeans(n_clusters=G, n_init=10, random_state=42).fit(emb)
        for c in range(G):
            members = sorted(names[i] for i in np.where(km.labels_ == c)[0] if names[i] in pool_set)
            strata.append(members)
        alloc = hamilton_allocate([len(s) for s in strata], args.K)
    else:
        G = args.n_strata or 5
        pu = json.load(open(res_dir / "pool_uncertainty.json"))
        scores = pu["scores"]
        # Sort deterministically by (predicted nbox, filename) -> equal-size quintiles
        ordered = sorted(train_pool, key=lambda fn: (scores[fn]["nbox"], fn))
        chunks = np.array_split(ordered, G)
        strata = [list(c) for c in chunks]
        alloc = hamilton_allocate([len(s) for s in strata], args.K)

    selected = []
    for st_members, k_i in zip(strata, alloc):
        selected.extend(rng.sample(st_members, k_i))
    selected = sorted(selected)
    assert len(selected) == args.K and len(set(selected)) == args.K

    # Count GT boxes & C.albicans share purely for reporting (NEVER used during selection!)
    real_lbl = R / "labels" / "cross_dom_test"
    tot_boxes = 0
    calb_boxes = 0
    for fn in selected:
        p = real_lbl / (fn.rsplit(".", 1)[0] + ".txt")
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    tot_boxes += 1
                    if line.split()[0] == "1":
                        calb_boxes += 1

    # Merge selected real labels + target_pl_tta for non-selected plates (identical to build_fewshot_active.py)
    pl_imgs = sorted(p.name for p in (R / "images/target_pl_tta").glob("*.jpg"))
    all_imgs = sorted(set(pl_imgs) | set(selected))
    sel_set = set(selected)

    tag = f"strat_{args.mode}_{args.K}_s{args.seed}"
    di = R / "images" / f"target_semisup_{tag}"
    dl = R / "labels" / f"target_semisup_{tag}"
    for d in (di, dl):
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    src_img = R / "images" / "cross_dom_test"
    n_real = 0
    n_pseudo = 0
    for fn in all_imgs:
        stem = fn.rsplit(".", 1)[0] + ".txt"
        (di / fn).symlink_to(os.path.relpath(src_img / fn, di))
        if fn in sel_set:
            (dl / stem).symlink_to(os.path.relpath(real_lbl / stem, dl))
            n_real += 1
        else:
            (dl / stem).symlink_to(os.path.relpath(R / "labels" / "target_pl_tta" / stem, dl))
            n_pseudo += 1

    yaml_p = R / f"data_{tag}.yaml"
    yaml_p.write_text(
        f"""path: {R.resolve()}
train:
  - images/train
  - images/target_semisup_{tag}
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
"""
    )

    meta = {
        "tag": tag,
        "mode": args.mode,
        "K": args.K,
        "seed": args.seed,
        "n_strata": len(strata),
        "strata_sizes": [len(s) for s in strata],
        "strata_alloc": alloc,
        "selected": selected,
        "total_real_boxes": tot_boxes,
        "calb_real_boxes": calb_boxes,
        "n_total_target_imgs": len(all_imgs),
        "n_real": n_real,
        "n_pseudo": n_pseudo,
    }
    meta_p = res_dir / f"{tag}_selection.json"
    meta_p.write_text(json.dumps(meta, indent=2))
    print(
        f"[built {tag}] strata={len(strata)} alloc={alloc} imgs={len(all_imgs)} "
        f"real={n_real} pseudo={n_pseudo} real_boxes={tot_boxes} (C.alb={calb_boxes})",
        flush=True,
    )


if __name__ == "__main__":
    main()
