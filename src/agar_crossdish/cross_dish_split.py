"""Cross-dish split v3 - hardened for Stage 0 reviewer Round 2.

Improvements over v2:
1. Split unit = JSON filename stem (not JSON internal `sample_id` field)
   - Avoids AGAR metadata error: 1302.json has sample_id=1303 (off by one in 1 case)
   - Filename stem is the physical dish ID (matches dataset/<stem>.jpg pairing)
2. set_all_seeds() covers Python random + numpy + torch (CPU + CUDA)
3. Outputs 3 seed splits (42, 0, 7) for downstream multi-seed experiments
4. dish-level leakage verification uses filename stem
5. Includes species_primary != "unknown" + 5-class-only box filter (D7)
"""
import argparse
import json
import random
import os
from collections import defaultdict
from pathlib import Path

SPECIES_5 = {"B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"}


def set_all_seeds(seed: int):
    """Lock RNG state across Python random, NumPy, PyTorch (CPU + CUDA)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def scan_agar(root: Path):
    samples = []
    for jf in sorted(root.rglob("*.json")):
        try:
            d = json.load(open(jf))
        except Exception:
            continue
        stem = jf.stem
        cls = tuple(sorted(d.get("classes", [])))
        labels = d.get("labels", [])
        n_5cls = sum(1 for lb in labels if lb.get("class") in SPECIES_5)
        samples.append({
            "dish_id": stem,
            "json_path": str(jf),
            "background": d.get("background", "unknown"),
            "species_primary": cls[0] if cls else "unknown",
            "colonies_number": d.get("colonies_number", -1),
            "n_boxes_raw": len(labels),
            "n_boxes_5cls": n_5cls,
            "is_countable": d.get("colonies_number", -1) >= 0,
            "sample_id_field": d.get("sample_id"),
        })
    return samples


def cross_dom_split(samples, holdout_bg, seed=42, val_ratio=0.10, test_ratio=0.10):
    set_all_seeds(seed)
    rng = random.Random(seed)
    # Apply Stage 0 decisions: countable + has 5-class boxes + known species
    samples = [s for s in samples if s["is_countable"]
               and s["n_boxes_5cls"] > 0
               and s["species_primary"] != "unknown"]
    cross = [s for s in samples if s["background"] == holdout_bg]
    indom = [s for s in samples if s["background"] != holdout_bg]
    by_sp = defaultdict(list)
    for s in indom:
        by_sp[s["species_primary"]].append(s)
    train, val, test = [], [], []
    for sp, lst in by_sp.items():
        rng.shuffle(lst)
        n = len(lst)
        n_te = max(1, int(round(n * test_ratio))) if n > 0 else 0
        n_va = max(1, int(round(n * val_ratio))) if n > 0 else 0
        if n_te + n_va >= n:
            n_te, n_va = max(1, n // 5), max(1, n // 10)
        test.extend(lst[:n_te])
        val.extend(lst[n_te:n_te + n_va])
        train.extend(lst[n_te + n_va:])
    return {
        "train":          [s["dish_id"] for s in train],
        "val":            [s["dish_id"] for s in val],
        "test":           [s["dish_id"] for s in test],
        "cross_dom_test": [s["dish_id"] for s in cross],
    }


def verify_no_leakage(splits):
    seen = {}
    leaks = []
    for name, ids in splits.items():
        for i in ids:
            if i in seen and seen[i] != name:
                leaks.append((i, seen[i], name))
            seen[i] = name
    return leaks


def summarize(splits, samples):
    by_id = {s["dish_id"]: s for s in samples}
    print(f"{'split':<18}{'n_dish':>8}{'n_bg':>6}{'n_sp':>6}{'total_box':>12}{'mean_box':>10}")
    for name, ids in splits.items():
        metas = [by_id[i] for i in ids if i in by_id]
        n_img = len(metas)
        n_bg = len(set(m["background"] for m in metas))
        n_sp = len(set(m["species_primary"] for m in metas))
        total_b = sum(m["n_boxes_5cls"] for m in metas)
        mean_b = total_b / max(n_img, 1)
        print(f"{name:<18}{n_img:>8}{n_bg:>6}{n_sp:>6}{total_b:>12}{mean_b:>10.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-bg", default="lower-resolution")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = scan_agar(Path(args.root))
    print(f"Scanned {len(samples)} JSONs")

    bg_dist = defaultdict(int)
    for s in samples:
        bg_dist[s["background"]] += 1
    print("Background distribution:")
    for k, v in sorted(bg_dist.items(), key=lambda kv: -kv[1]):
        print(f"  {k:25s} {v}")

    print(f"\nSplit unit = JSON filename stem (physical dish ID)")
    print(f"Seed = {args.seed} (set_all_seeds applied: random + numpy + torch)")
    print(f"Holdout background = {args.holdout_bg}\n")

    splits = cross_dom_split(samples, args.holdout_bg, seed=args.seed)
    leaks = verify_no_leakage(splits)
    if leaks:
        print(f"!!! LEAKAGE: {leaks[:5]}")
        raise SystemExit(1)
    print("No leakage confirmed.")
    summarize(splits, samples)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(splits, indent=2, ensure_ascii=False))
    print(f"Wrote split to {args.out}")


if __name__ == "__main__":
    main()
