"""Build semi-supervised target set for few-shot DA.
target_semisup_K = pseudo-labels (target_pl_tta) for non-fewshot imgs
                 + REAL labels (cross_dom_test) for K few-shot imgs (C.albicans-coverage).
K few-shot imgs sampled seed42 from the 393 C.albicans-containing train-pool imgs.
Eval set (cross_target_test) untouched -> leakage-free.
"""
import sys, os, random, glob
from pathlib import Path
K = int(sys.argv[1])
R = Path("data/agar_yolo_full")
SEED = 42
manifest = (R/"inductive_split_seed42.txt").read_text().splitlines()
train_pool = [l.split("\t")[1] for l in manifest if l.startswith("train\t")]
real_lbl = R/"labels"/"cross_dom_test"
# C.albicans-containing imgs in train pool
calb_imgs = []
for n in train_pool:
    stem = n.rsplit(".",1)[0]+".txt"
    p = real_lbl/stem
    if p.exists() and any(line.split() and line.split()[0]=="1" for line in p.read_text().splitlines()):
        calb_imgs.append(n)
calb_imgs.sort()
fewshot = sorted(random.Random(SEED).sample(calb_imgs, K))
print(f"K={K}  C.albicans-pool={len(calb_imgs)}  fewshot={fewshot}")

pl_imgs = sorted(p.name for p in (R/"images/target_pl_tta").glob("*.jpg"))
all_imgs = sorted(set(pl_imgs) | set(fewshot))
fs_set = set(fewshot)

di = R/"images"/f"target_semisup_{K}"
dl = R/"labels"/f"target_semisup_{K}"
for d in (di,dl):
    if d.exists():
        for f in d.iterdir(): f.unlink()
    d.mkdir(parents=True, exist_ok=True)
src_img = R/"images"/"cross_dom_test"
n_real=0; n_pseudo=0
for n in all_imgs:
    stem = n.rsplit(".",1)[0]+".txt"
    (di/n).symlink_to(os.path.relpath(src_img/n, di))
    if n in fs_set:
        (dl/stem).symlink_to(os.path.relpath(real_lbl/stem, dl)); n_real+=1
    else:
        (dl/stem).symlink_to(os.path.relpath(R/"labels"/"target_pl_tta"/stem, dl)); n_pseudo+=1
print(f"built target_semisup_{K}: imgs={len(all_imgs)} real_lbl={n_real} pseudo_lbl={n_pseudo}")

yaml = R/f"data_fewshot_{K}.yaml"
yaml.write_text(
f"""path: {R.resolve()}
train:
  - images/train
  - images/target_semisup_{K}
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
""")
print("wrote", yaml)
