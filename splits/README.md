# AGAR-CrossDish Split Manifest

## Raw Dataset Acquisition
The underlying culture-plate images and annotations come from the public **AGAR (Annotated Germs for Automated Recognition)** dataset:
- Majchrowska et al. (2021), *AGAR a Microbial Colony Dataset for Deep Learning Detection*, arXiv:2108.01234.
- Official dataset portal: https://agar.neurosys.com/

Please download AGAR directly from the official portal and run `scripts/data/agar_to_yolo.py` followed by `scripts/data/make_inductive_split.py`.

## Leakage-Free Inductive Protocol (`inductive_split_seed42.txt`)
- **Source domain (higher-resolution bright/dark/vague subsets):** 7,847 plates (6,277 train / 785 val / 785 test; 250,397 colony boxes)
- **Target domain (lower-resolution subset):** 4,424 plates (86,045 colony boxes), partitioned 50/50 at the plate level with `random.Random(42)`:
  - `train` (`cross_target_train`): **2,212 unlabeled target adaptation pool plates** (43,545 boxes; median 13 boxes/plate, IQR 4–32)
  - `test` (`cross_target_test`): **2,212 strictly held-out target evaluation plates** (42,500 boxes), never touched during pseudo-labeling, feature alignment, few-shot selection, or checkpoint selection.
