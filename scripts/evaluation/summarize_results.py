#!/usr/bin/env python3
"""Aggregate all Stage 1-5 revision experiment JSONs into publication-ready tables."""
import argparse
import json
import os
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--res-dir", default="/workspace/agar_out/results_rev")
ap.add_argument("--orig-dir", default="/workspace/agar_out")
_args, _ = ap.parse_known_args()
RES = Path(_args.res_dir)
ORIG = Path(_args.orig_dir)


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fmt_ms(vals, d=4):
    if not vals:
        return "N/A"
    if len(vals) == 1:
        return f"{vals[0]:.{d}f}"
    return f"{st.mean(vals):.{d}f} ± {st.stdev(vals):.{d}f} (ddof0: {st.pstdev(vals):.{d}f})"


def main():
    print("=================================================================")
    print("0. DATASET VERIFICATION (augonly_v1-2 vs original 0.3070 / 0.1699)")
    print("=================================================================")
    v = load(ORIG / "verify_augonly_indeval.json")
    if v:
        print(f"  in50={v['in']['mAP50']:.4f} in95={v['in']['mAP5095']:.4f} | "
              f"cross50={v['cross']['mAP50']:.4f} cross95={v['cross']['mAP5095']:.4f} "
              f"C.alb={v['cross']['per_class_mAP50']['C.albicans']:.4f}")

    print("\n=================================================================")
    print("1. R1-1 & R3-1: COUNTING & PATHOGEN FN METRICS (@conf=0.25)")
    print("=================================================================")
    hdr = f"{'Method':24s} | {'MAE':>6s} | {'Bias':>7s} | {'MAPE%':>6s} | {'r':>6s} | {'R2':>7s} | {'Rec':>6s} | {'FNR':>6s} | {'CalbMAE':>7s} | {'CalbFNR':>7s} | {'PltFNR':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for fn in sorted(RES.glob("count_*.json")):
        d = load(fn)
        t = d["thresholds"].get("0.25") or next(iter(d["thresholds"].values()))
        oc = t["overall_count"]
        ob = t["overall_box"]
        ca = t["per_species"]["C.albicans"]
        ca_mae = ca["present_plates_count"]["MAE"] if ca["present_plates_count"] else float("nan")
        tag = fn.stem.replace("count_", "").replace("_cross", "")
        print(
            f"{tag:24s} | {oc['MAE']:6.2f} | {oc['Bias']:+7.2f} | {oc['MAPE_pct']:6.1f} | "
            f"{oc['Pearson_r']:6.4f} | {oc['R2_score']:7.4f} | {ob['Recall']:6.4f} | {ob['FNR']:6.4f} | "
            f"{ca_mae:7.2f} | {ca['box_FNR']:7.4f} | {ca['plate_FNR']:6.4f}"
        )

    # 3-seed aggregation for K=50 counting
    print("\n--- 3-Seed K=50 Counting Aggregates (@conf=0.25) ---")
    for grp, tags in [
        ("Random-50", ["random50_s42", "random50_s0", "random50_s1"]),
        ("Naïve-UQ-50", ["uq50_s42", "uq50_s0", "uq50_s1"]),
        ("Diversity-UQ-50", ["uqdiv50_s42", "uqdiv50_s0", "uqdiv50_s1"]),
        ("Strat-Appear-50", ["strat_appear_50_s42", "strat_appear_50_s0", "strat_appear_50_s1"]),
        ("Strat-Density-50", ["strat_density_50_s42", "strat_density_50_s0", "strat_density_50_s1"]),
    ]:
        recs = [load(RES / f"count_{t}_cross.json") for t in tags]
        recs = [r for r in recs if r]
        if not recs:
            continue
        maes = [r["thresholds"]["0.25"]["overall_count"]["MAE"] for r in recs]
        rs = [r["thresholds"]["0.25"]["overall_count"]["Pearson_r"] for r in recs]
        r2s = [r["thresholds"]["0.25"]["overall_count"]["R2_score"] for r in recs]
        fnrs = [r["thresholds"]["0.25"]["overall_box"]["FNR"] for r in recs]
        cfnrs = [r["thresholds"]["0.25"]["per_species"]["C.albicans"]["box_FNR"] for r in recs]
        print(f"  {grp:18s} (n={len(recs)}): MAE={fmt_ms(maes,2)} | r={fmt_ms(rs,4)} | R2={fmt_ms(r2s,4)} | FNR={fmt_ms(fnrs,4)} | C.alb_FNR={fmt_ms(cfnrs,4)}")

    print("\n=================================================================")
    print("2. R1-2: SAHI TILED INFERENCE & SMALL-OBJECT / CLASS-BALANCED ABLATIONS")
    print("=================================================================")
    for fn in sorted(RES.glob("sahi_*.json")):
        d = load(fn)
        det = d["detection"]
        oc = d["counting_025"]["overall_count"]
        ca = d["counting_025"]["per_species"]["C.albicans"]
        print(
            f"  {fn.stem:26s} | mAP50={det['mAP50']:.4f} mAP5095={det['mAP5095']:.4f} "
            f"C.alb_5095={det['per_class_mAP5095']['C.albicans']:.4f} | "
            f"MAE={oc['MAE']:.2f} r={oc['Pearson_r']:.4f} C.alb_FNR={ca['box_FNR']:.4f}"
        )
    for tag in ["cb_src_calb3x", "highres_src_1024", "cb_rand50_calb3x"]:
        d = load(RES / f"{tag}_indeval.json")
        if d:
            c = d["cross"]
            print(
                f"  {tag:26s} | in50={d['in']['mAP50']:.4f} cross50={c['mAP50']:.4f} "
                f"cross95={c['mAP5095']:.4f} C.alb={c['per_class_mAP50']['C.albicans']:.4f}"
            )

    print("\n=================================================================")
    print("3. R1-3: STRATIFIED RANDOM SELECTION (3 SEEDS: 42, 0, 1)")
    print("=================================================================")
    for mode in ["appear", "density"]:
        m50, m95, ca, boxes = [], [], [], []
        for s in [42, 0, 1]:
            d = load(RES / f"strat_{mode}_50_s{s}_indeval.json")
            sel = load(ORIG / f"strat_{mode}_50_s{s}_selection.json")
            if d:
                m50.append(d["cross"]["mAP50"])
                m95.append(d["cross"]["mAP5095"])
                ca.append(d["cross"]["per_class_mAP50"]["C.albicans"])
            if sel:
                boxes.append(sel["total_real_boxes"])
        print(f"  Strat-{mode:7s} K=50 (n={len(m50)}): mAP50={fmt_ms(m50,4)} | mAP95={fmt_ms(m95,4)} | C.alb={fmt_ms(ca,4)} | boxes={boxes}")

    print("\n=================================================================")
    print("4. R3-6 FIX: CLEAN 3-SEED FIXED EDL (v3 soft_kl, seeds 42/0/1)")
    print("=================================================================")
    in50, m50, m95 = [], [], []
    for s in [42, 0, 1]:
        d = load(RES / f"edl_clean_softkl_s{s}_indeval.json")
        if d:
            in50.append(d["in"]["mAP50"])
            m50.append(d["cross"]["mAP50"])
            m95.append(d["cross"]["mAP5095"])
    print(f"  Clean EDL (n={len(m50)}): in50={fmt_ms(in50,4)} | cross50={fmt_ms(m50,4)} | cross95={fmt_ms(m95,4)} | raw={[round(x,4) for x in m50]}")

    print("\n=================================================================")
    print("5. R1-4: RT-DETR-L CROSS-FAMILY TRANSFER")
    print("=================================================================")
    for tag in ["rtdetr_source_only", "rtdetr_st_vanilla", "rtdetr_random_50"]:
        d = load(RES / f"{tag}_indeval.json")
        if d:
            c = d["cross"]
            print(
                f"  {tag:24s} | in50={d['in']['mAP50']:.4f} cross50={c['mAP50']:.4f} "
                f"cross95={c['mAP5095']:.4f} C.alb={c['per_class_mAP50']['C.albicans']:.4f}"
            )


if __name__ == "__main__":
    main()
