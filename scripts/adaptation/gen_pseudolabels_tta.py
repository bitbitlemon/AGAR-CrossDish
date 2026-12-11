import os
"""Step 2: Uncertainty-guided pseudo-labels via Test-Time-Augmentation consistency.
Same generator (AugOnly) as vanilla ST; only the FILTER changes -> isolates UQ contribution.
Views = {imgsz in 512/640/768} x {no-flip, h-flip}. Per target image:
  - run each view at low candidate conf -> map boxes back to original-image normalized coords
  - cluster boxes across views by (class, IoU>iou_thr)
  - keep cluster if #views_present >= agree AND mean_conf >= conf_keep
  - epistemic uncertainty u = 1 - #views_present/N  (low u = stable box)
Outputs YOLO labels + image symlinks + a stats json.
"""
import argparse, glob, os, json, statistics
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(os.environ.get("AGAR_ROOT", "./workspace") + "/data/agar_yolo_full")
NAMES = ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]

def iou_xywhn(a, b):
    # a,b: (cx,cy,w,h) normalized; same image
    ax1,ay1 = a[0]-a[2]/2, a[1]-a[3]/2; ax2,ay2 = a[0]+a[2]/2, a[1]+a[3]/2
    bx1,by1 = b[0]-b[2]/2, b[1]-b[3]/2; bx2,by2 = b[0]+b[2]/2, b[1]+b[3]/2
    ix1,iy1 = max(ax1,bx1), max(ay1,by1); ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    iw,ih = max(0.0,ix2-ix1), max(0.0,iy2-iy1); inter = iw*ih
    ua = a[2]*a[3] + b[2]*b[3] - inter
    return inter/ua if ua > 0 else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--src-imgs", default=str(ROOT / "images" / "cross_target_train"))
    ap.add_argument("--out", default="target_pl_tta")
    ap.add_argument("--cand-conf", type=float, default=0.25, help="low conf for candidate boxes per view")
    ap.add_argument("--conf-keep", type=float, default=0.40, help="min mean conf of a kept cluster")
    ap.add_argument("--agree", type=int, default=4, help="min #views a cluster must appear in")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--imgszs", default="512,640,768")
    ap.add_argument("--device", default="0")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    from ultralytics import YOLO
    imgszs = [int(s) for s in args.imgszs.split(",")]
    views = [(sz, fl) for sz in imgszs for fl in (False, True)]
    N = len(views)
    print(f"[tta] {N} views = {views}  agree>={args.agree} cand_conf={args.cand_conf} keep_conf={args.conf_keep}", flush=True)

    out_img = ROOT / "images" / args.out
    out_lbl = ROOT / "labels" / args.out
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.src_imgs, "*.jpg")))
    print(f"[tta] source imgs: {len(paths)}", flush=True)
    model = YOLO(args.weights)

    n_img_kept = n_box = 0
    per_cls = [0]*len(NAMES); confs = []; us = []
    stats = []

    def predict_view(img_bgr, sz, flip):
        im = img_bgr[:, ::-1] if flip else img_bgr
        r = model.predict(im, conf=args.cand_conf, imgsz=sz, device=args.device, verbose=False)[0]
        out = []
        b = r.boxes
        if b is None or len(b) == 0: return out
        xywhn = b.xywhn.cpu().numpy(); cls = b.cls.cpu().numpy().astype(int); cf = b.conf.cpu().numpy()
        for (cx,cy,w,h),c,cc in zip(xywhn,cls,cf):
            if flip: cx = 1.0 - cx
            out.append((int(c), float(cx),float(cy),float(w),float(h), float(cc)))
        return out

    for ci, src_path in enumerate(paths):
        img = cv2.imread(src_path)
        if img is None: continue
        # gather detections from all views, tagged by view index
        dets = []  # (view_idx, cls, cx,cy,w,h, conf)
        for vi,(sz,fl) in enumerate(views):
            for d in predict_view(img, sz, fl):
                dets.append((vi,)+d)
        # greedy cluster by (class, IoU)
        used = [False]*len(dets)
        clusters = []
        # sort by conf desc so seeds are strong boxes
        order = sorted(range(len(dets)), key=lambda k: -dets[k][6])
        for k in order:
            if used[k]: continue
            vi,c,cx,cy,w,h,cf = dets[k]
            members = [(vi,cx,cy,w,h,cf)]; used[k] = True
            for j in order:
                if used[j]: continue
                vj,cj,cxj,cyj,wj,hj,cfj = dets[j]
                if cj != c: continue
                if iou_xywhn((cx,cy,w,h),(cxj,cyj,wj,hj)) >= args.iou_thr:
                    members.append((vj,cxj,cyj,wj,hj,cfj)); used[j] = True
            views_present = len(set(m[0] for m in members))
            mean_conf = statistics.mean(m[5] for m in members)
            mcx = statistics.mean(m[1] for m in members); mcy = statistics.mean(m[2] for m in members)
            mw  = statistics.mean(m[3] for m in members); mh  = statistics.mean(m[4] for m in members)
            clusters.append(dict(cls=c, cx=mcx, cy=mcy, w=mw, h=mh, vp=views_present,
                                 mean_conf=mean_conf, u=1.0 - views_present/N))
        # keep filter
        kept = [cl for cl in clusters if cl["vp"] >= args.agree and cl["mean_conf"] >= args.conf_keep]
        if not kept: continue
        lines = []
        for cl in kept:
            lines.append(f"{cl['cls']} {cl['cx']:.6f} {cl['cy']:.6f} {cl['w']:.6f} {cl['h']:.6f}")
            per_cls[cl['cls']] += 1; n_box += 1; confs.append(cl['mean_conf']); us.append(cl['u'])
        stem = Path(src_path).stem
        (out_lbl/f"{stem}.txt").write_text("\n".join(lines)+"\n")
        link = out_img/f"{stem}.jpg"
        if link.exists() or link.is_symlink(): link.unlink()
        link.symlink_to(Path(src_path).resolve())
        n_img_kept += 1
        stats.append(dict(img=stem, n_clusters=len(clusters), n_kept=len(kept)))
        if (ci+1) % 200 == 0:
            print(f"[tta] ..{ci+1}/{len(paths)} kept_imgs={n_img_kept} boxes={n_box}", flush=True)

    print(f"[tta] images with >=1 box: {n_img_kept}/{len(paths)} ({100*n_img_kept/max(len(paths),1):.1f}%)", flush=True)
    print(f"[tta] total boxes: {n_box}  avg/img(kept): {n_box/max(n_img_kept,1):.1f}", flush=True)
    if confs: print(f"[tta] kept mean_conf={statistics.mean(confs):.3f}  mean_u={statistics.mean(us):.3f}", flush=True)
    print("[tta] per-class: "+", ".join(f"{NAMES[i]}={per_cls[i]}" for i in range(len(NAMES))), flush=True)
    summary = dict(views=views, agree=args.agree, cand_conf=args.cand_conf, conf_keep=args.conf_keep,
                   n_img_kept=n_img_kept, n_box=n_box, per_class=dict(zip(NAMES,per_cls)),
                   mean_conf=(statistics.mean(confs) if confs else None),
                   mean_u=(statistics.mean(us) if us else None))
    Path(os.environ.get("AGAR_ROOT", "./workspace") + "/results/pl_tta_stats.json").write_text(json.dumps(summary, indent=2))
    print("[tta] wrote results/pl_tta_stats.json", flush=True)

if __name__ == "__main__":
    main()
