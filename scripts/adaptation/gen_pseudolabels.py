import os
"""Generate YOLO-format pseudo-labels on unlabeled target-train images using a
source detector. Step 1 of uncertainty-guided self-training.
Chunked non-stream inference (stream=True crashed on full list)."""
import argparse, glob, os, statistics
from pathlib import Path

ROOT = Path(os.environ.get("AGAR_ROOT", "./workspace") + "/data/agar_yolo_full")
NAMES = ["B.subtilis", "C.albicans", "E.coli", "P.aeruginosa", "S.aureus"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--src-imgs", default=str(ROOT / "images" / "cross_target_train"))
    ap.add_argument("--out", default="target_pl_conf40")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    from ultralytics import YOLO
    out_img = ROOT / "images" / args.out
    out_lbl = ROOT / "labels" / args.out
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.src_imgs, "*.jpg")))
    print(f"[pl] source imgs: {len(paths)}  conf>={args.conf} chunk={args.chunk}", flush=True)
    model = YOLO(args.weights)

    n_img_kept = n_box = 0
    per_cls = [0]*len(NAMES); confs = []
    for ci in range(0, len(paths), args.chunk):
        chunk = paths[ci:ci+args.chunk]
        res = model.predict(chunk, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
        for src_path, r in zip(chunk, res):  # r.path is synthetic (imageN.jpg) in this ultralytics ver; use src_path
            b = r.boxes
            if b is None or len(b) == 0: continue
            xywhn = b.xywhn.cpu().numpy(); cls = b.cls.cpu().numpy().astype(int); cf = b.conf.cpu().numpy()
            stem = Path(src_path).stem; lines = []
            for (cx,cy,w,h),c,cc in zip(xywhn,cls,cf):
                lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                per_cls[c]+=1; n_box+=1; confs.append(float(cc))
            (out_lbl/f"{stem}.txt").write_text("\n".join(lines)+"\n")
            link = out_img/f"{stem}.jpg"
            if link.exists() or link.is_symlink(): link.unlink()
            link.symlink_to(Path(src_path).resolve())
            n_img_kept += 1
        print(f"[pl] ..{min(ci+args.chunk,len(paths))}/{len(paths)} kept_imgs={n_img_kept} boxes={n_box}", flush=True)

    print(f"[pl] images with >=1 box: {n_img_kept}/{len(paths)} ({100*n_img_kept/len(paths):.1f}%)", flush=True)
    print(f"[pl] total boxes: {n_box}  avg/img(kept): {n_box/max(n_img_kept,1):.1f}", flush=True)
    if confs: print(f"[pl] conf mean={statistics.mean(confs):.3f} med={statistics.median(confs):.3f}", flush=True)
    print("[pl] per-class: "+", ".join(f"{NAMES[i]}={per_cls[i]}" for i in range(len(NAMES))), flush=True)

if __name__ == "__main__":
    main()
