import os
"""FDA: Fourier Domain Adaptation (Yang & Soatto CVPR2020), parallel.
Restyle SOURCE -> TARGET appearance by low-freq amplitude swap, keep source phase+labels.
Labels normalized -> resize-safe. Source decoded at 1/4 (IMREAD_REDUCED). Multiprocessing.
"""
import argparse, glob, os, random, shutil
from pathlib import Path
from functools import partial
import multiprocessing as mp
import numpy as np, cv2

ROOT = Path(os.environ.get("AGAR_ROOT", "./workspace") + "/data/agar_yolo_full")

def resize_max(img, m):
    h, w = img.shape[:2]; s = m / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(round(w*s)), int(round(h*s))), interpolation=cv2.INTER_AREA)
    return img

def fda_swap(src, tgt, L):
    src = src.astype(np.float32); tgt = tgt.astype(np.float32)
    H, W, C = src.shape; b = int(np.floor(min(H, W) * L))
    out = np.empty_like(src); cy, cx = H // 2, W // 2
    for c in range(C):
        fs = np.fft.fft2(src[:, :, c]); ft = np.fft.fft2(tgt[:, :, c])
        amp_s = np.fft.fftshift(np.abs(fs)); pha_s = np.angle(fs)
        amp_t = np.fft.fftshift(np.abs(ft))
        if b > 0: amp_s[cy-b:cy+b+1, cx-b:cx+b+1] = amp_t[cy-b:cy+b+1, cx-b:cx+b+1]
        else: amp_s[cy, cx] = amp_t[cy, cx]
        fs_ = np.fft.ifftshift(amp_s) * np.exp(1j * pha_s)
        out[:, :, c] = np.real(np.fft.ifft2(fs_))
    return np.clip(out, 0, 255).astype(np.uint8)

def worker(sp, tgt_paths, L, max_side, out_img, out_lbl, src_lbl, seed):
    rnd = random.Random(hash(sp) ^ seed)
    s = cv2.imread(sp, cv2.IMREAD_REDUCED_COLOR_4)
    if s is None: return 0
    s = resize_max(s, max_side)
    t = cv2.imread(rnd.choice(tgt_paths), cv2.IMREAD_REDUCED_COLOR_2)
    if t is None: return 0
    t = cv2.resize(t, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_LINEAR)
    ada = fda_swap(s, t, L)
    stem = Path(sp).stem
    cv2.imwrite(str(Path(out_img) / f"{stem}.jpg"), ada, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lbl = Path(src_lbl) / f"{stem}.txt"
    if lbl.exists(): shutil.copy(str(lbl), str(Path(out_lbl) / f"{stem}.txt"))
    return 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-split", default="train")
    ap.add_argument("--tgt-imgs", default=str(ROOT / "images" / "cross_target_train"))
    ap.add_argument("--out", default="train_fda")
    ap.add_argument("--L", type=float, default=0.01)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src_dir = ROOT / "images" / args.src_split; src_lbl = ROOT / "labels" / args.src_split
    out_img = ROOT / "images" / args.out; out_lbl = ROOT / "labels" / args.out
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)

    tgt_paths = sorted(glob.glob(os.path.join(args.tgt_imgs, "*.jpg")))
    src_paths = sorted(glob.glob(str(src_dir / "*.jpg")))
    if args.limit: src_paths = src_paths[:args.limit]
    print(f"[fda] src={len(src_paths)} tgt_pool={len(tgt_paths)} L={args.L} workers={args.workers}", flush=True)

    fn = partial(worker, tgt_paths=tgt_paths, L=args.L, max_side=args.max_side,
                 out_img=str(out_img), out_lbl=str(out_lbl), src_lbl=str(src_lbl), seed=args.seed)
    n = 0
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, src_paths, chunksize=16)):
            n += r
            if (i+1) % 1000 == 0: print(f"[fda] ..{i+1}/{len(src_paths)} written={n}", flush=True)
    print(f"[fda] done: wrote {n} images to {out_img}", flush=True)

if __name__ == "__main__":
    main()
