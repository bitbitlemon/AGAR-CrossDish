"""Failure-Class Copy-Paste (FCCP) augmentation.
Inject source-domain C.albicans (the cross-domain failure species, identified by
source-model uncertainty) onto target-style plates, with brightness matching and
feathered circular blending, to teach the failure class WITHOUT target labels.

Usage: fccp_build.py <n_aug> <tag> [--fewshot K]
Builds images/labels target_fccp_<tag> (all pool imgs; n_aug of them get pasted
C.albicans clusters; rest symlink pseudo) + data_fccp_<tag>.yaml.
"""
import sys, os, json, random
from pathlib import Path
import numpy as np, cv2

N_AUG = int(sys.argv[1]); TAG = sys.argv[2]
FEWSHOT = 0
if "--fewshot" in sys.argv:
    FEWSHOT = int(sys.argv[sys.argv.index("--fewshot")+1])
SEED = 42
rng = random.Random(SEED); npr = np.random.RandomState(SEED)
R = Path("data/agar_yolo_full")
src_img = R/"images/train"; src_lbl = R/"labels/train"
tgt_img = R/"images/cross_dom_test"; real_lbl = R/"labels/cross_dom_test"
pseudo_lbl = R/"labels/target_pl_tta"
split = (R/"inductive_split_seed42.txt").read_text().splitlines()
pool = [l.split("\t")[1] for l in split if l.startswith("train\t")]
pseudo_imgs = sorted(p.name for p in (R/"images/target_pl_tta").glob("*.jpg"))

# ---- 1. build C.albicans crop bank from source (sample images) ----
calb_src = [p for p in src_lbl.glob("*.txt")
            if any(l.split() and l.split()[0]=="1" for l in p.read_text().splitlines())]
rng.shuffle(calb_src)
crops = []
for p in calb_src[:160]:
    im = cv2.imread(str(src_img/(p.stem+".jpg")))
    if im is None: continue
    H,W = im.shape[:2]
    for line in p.read_text().splitlines():
        t = line.split()
        if not t or t[0] != "1": continue
        cx,cy,w,h = [float(x) for x in t[1:5]]
        x1=int((cx-w/2)*W); y1=int((cy-h/2)*H); x2=int((cx+w/2)*W); y2=int((cy+h/2)*H)
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
        if x2-x1>=8 and y2-y1>=8:
            crops.append(im[y1:y2, x1:x2].copy())
    if len(crops) >= 6000: break
print(f"[FCCP] crop bank: {len(crops)} C.albicans instances from {min(160,len(calb_src))} source plates", flush=True)

def feather_mask(h,w):
    yy,xx = np.ogrid[:h,:w]
    cy,cx = (h-1)/2,(w-1)/2
    r = np.sqrt(((yy-cy)/(cy+1e-3))**2 + ((xx-cx)/(cx+1e-3))**2)
    m = np.clip(1.2-r, 0, 1)  # 1 in center, feather to 0 at ellipse edge
    return m[...,None]

def paste_cluster(im, exist_boxes, n):
    H,W = im.shape[:2]
    new=[]
    tgt_mean = im.reshape(-1,3).mean(0) + 1e-3
    for _ in range(n):
        cr = crops[npr.randint(len(crops))]
        ch,cw = cr.shape[:2]
        if ch<6 or cw<6 or cw>=W or ch>=H: continue
        # brightness/color match to target plate
        cm = cr.reshape(-1,3).mean(0)+1e-3
        scaled = np.clip(cr.astype(np.float32)*(tgt_mean/cm), 0,255)
        x = npr.randint(0, W-cw); y = npr.randint(0, H-ch)
        ncx,ncy = (x+cw/2)/W, (y+ch/2)/H
        nw,nh = cw/W, ch/H
        if any(abs(ncx-bx)<(nw+bw)/2*0.7 and abs(ncy-by)<(nh+bh)/2*0.7 for (bx,by,bw,bh) in exist_boxes):
            continue
        m = feather_mask(ch,cw)
        roi = im[y:y+ch, x:x+cw].astype(np.float32)
        im[y:y+ch, x:x+cw] = (scaled*m + roi*(1-m)).astype(np.uint8)
        new.append((ncx,ncy,nw,nh)); exist_boxes.append((ncx,ncy,nw,nh))
    return new

# ---- 2. choose images to augment & few-shot images ----
aug_set = set(rng.sample(pseudo_imgs, min(N_AUG, len(pseudo_imgs))))
fs_set = set()
if FEWSHOT>0:
    fs_set = set(sorted(rng.sample(pool, FEWSHOT)))

di = R/"images"/f"target_fccp_{TAG}"; dl = R/"labels"/f"target_fccp_{TAG}"
for d in (di,dl):
    if d.exists():
        for f in d.iterdir(): f.unlink()
    d.mkdir(parents=True, exist_ok=True)

all_imgs = sorted(set(pseudo_imgs)|fs_set)
n_aug_done=0; n_calb_boxes=0; n_real=0
# per-aug colony count sampled to mimic real C.albicans plate density (~15-45)
for n in all_imgs:
    stem = n.rsplit(".",1)[0]
    lblpath = dl/(stem+".txt")
    if n in fs_set:  # real label, no paste
        rl = real_lbl/(stem+".txt")
        (di/n).symlink_to(os.path.relpath(tgt_img/n, di))
        (dl/(stem+".txt")).symlink_to(os.path.relpath(rl, dl)) if rl.exists() else lblpath.write_text("")
        n_real+=1; continue
    if n in aug_set:
        im = cv2.imread(str(tgt_img/n))
        if im is None:
            (di/n).symlink_to(os.path.relpath(tgt_img/n, di))
            pl=pseudo_lbl/(stem+".txt"); (dl/(stem+".txt")).symlink_to(os.path.relpath(pl,dl))
            continue
        # existing pseudo boxes
        exist=[]
        pl=pseudo_lbl/(stem+".txt")
        lines=[]
        if pl.exists():
            for line in pl.read_text().splitlines():
                t=line.split()
                if len(t)>=5:
                    exist.append((float(t[1]),float(t[2]),float(t[3]),float(t[4]))); lines.append(line)
        ncolony = npr.randint(15,46)
        newb = paste_cluster(im, exist, ncolony)
        for (cx,cy,w,h) in newb:
            lines.append(f"1 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        cv2.imwrite(str(di/n), im)
        lblpath.write_text("\n".join(lines)+"\n")
        n_aug_done+=1; n_calb_boxes+=len(newb)
    else:  # plain pseudo
        (di/n).symlink_to(os.path.relpath(tgt_img/n, di))
        pl=pseudo_lbl/(stem+".txt")
        (dl/(stem+".txt")).symlink_to(os.path.relpath(pl,dl))

print(f"[FCCP] augmented {n_aug_done} plates, pasted {n_calb_boxes} C.albicans, fewshot_real={n_real}", flush=True)
yaml=R/f"data_fccp_{TAG}.yaml"
yaml.write_text(f"""path: {R.resolve()}
train:
  - images/train
  - images/target_fccp_{TAG}
val:   images/val
test:  images/cross_target_test
nc: 5
names: ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]
""")
print("wrote", yaml, flush=True)
