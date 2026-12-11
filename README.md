# AGAR-CrossDish

**Official Open-Source Benchmarking Suite for:**
> *Label-Efficient Cross-Dish Adaptation for Microbial Colony Detection: Self-Training and Random Few-Shot Annotation as Strong Baselines*  
> Hanqing Liang, Qining Luo, Xunyi Nong, Jie Shen, Yi Lin, and Zhenkai Qin\*

---

## Overview

**AGAR-CrossDish** is a standardized, strictly leakage-free benchmarking suite for evaluating cross-laboratory / cross-dish domain adaptation in automated microbial colony detection and enumeration on the public [AGAR dataset](https://agar.neurosys.com/) (5 species: *B. subtilis*, *C. albicans*, *E. coli*, *P. aeruginosa*, and *S. aureus*).

Key components included in this repository:
1. **Fixed Plate-Level Inductive Split Manifest** ([`splits/inductive_split_seed42.txt`](splits/inductive_split_seed42.txt)) separating 4,424 lower-resolution target plates cleanly into 2,212 unlabeled adaptation-pool plates and 2,212 strictly held-out test plates (zero transductive leakage).
2. **Unified Detection + Microbiology Counting/FNR Evaluator** ([`scripts/evaluation/eval_counting_fnr.py`](scripts/evaluation/eval_counting_fnr.py)) computing mAP@50, mAP@[50:95], plate-level MAE, RMSE, MAPE, Bias, Pearson *r*, *R*², per-species positive-plate counting errors, box-level False Negative Rate (FNR), and plate-level presence sensitivity/FPR across operating confidence thresholds.
3. **Full Adaptation, Selection, Small-Object & Cross-Architecture Implementations**:
   - Label-free adaptation: Plain Self-Training, 6-view TTA Consistency Filtering, Evidential Deep Learning (EDL `soft_kl`), Domain-Adversarial Training (DANN), and Fourier Domain Adaptation (FDA / FDA-mix).
   - Few-shot, active & stratified selection (*K* ∈ {10, 25, 50}): Uniform Random, Naïve-UQ, Diversity-UQ, Density-Stratified (5 quintiles), and Appearance-Stratified (10 clusters).
   - Small-object & synthetic interventions: SAHI tiled inference, native 1024×1024 training, 3× class-balanced *C. albicans* oversampling, and Feathered Failure-Class Copy-Paste (FCCP).
   - Cross-capacity & cross-family validation: **YOLOv8s**, **YOLOv8m**, and Transformer-based **RT-DETR-L**.

---

## Headline Benchmark Results (Strictly Held-Out Target Test Set: 2,212 Plates, 42,500 Colonies)

| Method / Architecture | Target Labels (*K*) | Cross mAP@50 | Cross mAP@[50:95] | *C. albicans* @[50:95] | Calibrated MAE (*τ*) | *R*² |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s Source-only | 0 | 0.307 | 0.170 | 0.008 | 5.66 (0.12) / 6.54 (0.25) | 0.753 / 0.618 |
| YOLOv8s Clean EDL (3 seeds) | 0 | 0.203 ± 0.038 | 0.106 | 0.000 | 15.70 (0.25) | −0.444 |
| YOLOv8s FDA / DANN | 0 | 0.264 / 0.382 | 0.135 / 0.214 | 0.025 / 0.000 | 6.95 / 7.70 (0.25) | 0.609 / 0.492 |
| YOLOv8s Plain Self-Training (3s) | 0 | 0.384 ± 0.005 | 0.212 | 0.000 | 4.14 (0.04) | 0.845 |
| YOLOv8s Appearance-Stratified (3s) | 50 | 0.501 ± 0.018 | 0.266 | 0.177 | 4.10 (0.04) | 0.835 |
| YOLOv8s Density-Stratified (3s) | 50 | 0.537 ± 0.021 | 0.289 | 0.287 | 3.82 (0.04) | 0.867 |
| **YOLOv8s Uniform Random-50 (3s)** | **50** | **0.551 ± 0.009** | **0.296** | **0.349** | **3.49 (0.04) / 3.19 (0.02)** | **0.885 / 0.928** |
| **YOLOv8s Random-50 + Target CB 3×** | **50** | **0.549** | **0.313** | **0.391** | **3.14 (0.04, Bias +0.05)** | **0.915** |
| YOLOv8m Source → ST → Random-50 | 0 → 50 | 0.319 → 0.378 → **0.547** | — | — | — | — |
| **RT-DETR-L Source → ST → Random-50** | **0 → 50** | **0.423 → 0.489 → 0.540** | **0.244 → 0.302 → 0.336** | **0.247 → 0.374 → 0.400** | **4.47 (0.75) / 4.70 (0.65)** | **0.820 / 0.800** |

*All multi-seed dispersions report population standard deviation (`ddof=0`) over seeds `42, 0, 1`. Full verified results are archived in [`results/benchmark_summary.txt`](results/benchmark_summary.txt).*

---

## Repository Structure

```text
AGAR-CrossDish/
├── configs/
│   ├── agar_crossdish.yaml          # Ultralytics dataset YAML template
│   └── reproducibility_spec.yaml    # Complete hyperparameter, NMS, TTA & seed specification
├── splits/
│   ├── inductive_split_seed42.txt   # Fixed 2,212 train / 2,212 test target manifest
│   └── README.md                    # AGAR download and split instructions
├── src/agar_crossdish/              # DANN, GRL, EDL head/loss & split modules
├── scripts/
│   ├── data/                        # AGAR-to-YOLO conversion & inductive split builder
│   ├── adaptation/                  # Source-only, Self-Training, TTA, DANN, EDL, FDA, FCCP, CB 3x, RT-DETR-L
│   ├── selection/                   # Uniform random, Naïve-UQ, Diversity-UQ, Density & Appearance stratification
│   └── evaluation/                  # Cross-domain mAP, counting/FNR calibration sweep, SAHI tiled evaluation
├── results/
│   └── benchmark_summary.txt        # Reference summary metrics for reproducing paper tables
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n agar-crossdish python=3.12 -y
conda activate agar-crossdish
pip install -r requirements.txt
```

### 2. Prepare AGAR-CrossDish Splits
Download the public AGAR dataset from https://agar.neurosys.com/, set your workspace root, and apply the fixed leakage-free split:
```bash
export AGAR_ROOT=/path/to/workspace
export PYTHONPATH=$PWD/src:$PYTHONPATH

python scripts/data/agar_to_yolo.py
python scripts/data/make_inductive_split.py
```

### 3. Run the Recommended 3-Stage Recipe (Self-Training + 50 Random Plates + Counting Evaluation)
```bash
# Stage 1: Source-only detector
python scripts/adaptation/train_source_only.py

# Stage 2: Label-free pseudo-label generation & self-training
python scripts/adaptation/gen_pseudolabels.py
python scripts/adaptation/gen_pseudolabels_tta.py

# Stage 3: Few-shot random selection (K=50) & optional 3x target class-balanced training
python scripts/selection/build_fewshot_random.py
python scripts/adaptation/train_smallobj_cb.py

# Cross-architecture Transformer validation (RT-DETR-L)
python scripts/adaptation/train_rtdetr_transfer.py

# Unified detection + colony counting + per-species FNR + threshold calibration evaluation
python scripts/evaluation/eval_counting_fnr.py --help
```

---

## Citation

If you use **AGAR-CrossDish** or our findings in your research, please cite:
```bibtex
@article{liang2026agarcrossdish,
  title   = {Label-Efficient Cross-Dish Adaptation for Microbial Colony Detection: Self-Training and Random Few-Shot Annotation as Strong Baselines},
  author  = {Liang, Hanqing and Luo, Qining and Nong, Xunyi and Shen, Jie and Lin, Yi and Qin, Zhenkai},
  journal = {Journal of Food Measurement and Characterization},
  year    = {2026}
}
```
