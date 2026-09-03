#!/usr/bin/env python
"""
make_v2_before_after.py — VISUAL before/after evidence for the v2 crop fix.

Why this exists: the automated detector (crop_qc) scored AUROC 0.563 on apple — a coin flip —
and passed 90-100% of known-distorted crops, while the distortion was obvious to the eye. So the
fix must be judged by EYE, on real pairs, not by a second automated detector.

Builds side-by-side rows for the SAME sample_key:
  apple  : [v1 stored raw face] | [what v1 ACTUALLY embedded: Resize518+CenterCrop518 of it] | [v2 corrected]
  google : [v1 stored 518 crop (fov90 vortex)] | [v2 corrected fov90] | [v2 corrected fov72]

v1 pixels are resolved by the ONLY safe contract (repo memory reference_tar_pt_image_resolution):
manifest row -> embedding_file->tar + sample_key + image_type. NEVER by image_id row-index.

CPU-only, read-only against the live campaign's finalized tars. Output: outputs/qc/v2_visual/.
"""
import os, io, json, glob, tarfile, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = "/home/jubooz/landscape_signatures"
OUT = f"{REPO}/graph_pipeline/outputs/qc/v2_visual"
CROPS = f"{REPO}/v2_data/corrected_crops"
V1_TAR_DIRS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2", "/media/jubooz/Data_2/Shards",
               "/media/jubooz/EXTERNAL_3", "/media/jubooz/DISK_1/shards", "/media/jubooz/DISK_1"]
CELL = 430

def v1_tar_index():
    idx = {}
    for d in V1_TAR_DIRS:
        for t in glob.glob(f"{d}/*.tar"):
            idx.setdefault(os.path.basename(t), t)
    return idx

def label(img, text, sub=""):
    im = img.convert("RGB").copy()
    im.thumbnail((CELL, CELL), Image.LANCZOS)
    canvas = Image.new("RGB", (CELL, CELL + 34), (18, 18, 18))
    canvas.paste(im, ((CELL - im.width) // 2, 34 + (CELL - im.height) // 2))
    d = ImageDraw.Draw(canvas)
    d.text((6, 4), text, fill=(255, 255, 255))
    if sub:
        d.text((6, 19), sub, fill=(160, 160, 160))
    return canvas

def v1_embed_view(face):
    """Exactly what the v1 extractor fed DINOv3: Resize(shortest=518) + CenterCrop(518)."""
    w, h = face.size
    s = 518 / min(w, h)
    im = face.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    l, t = (im.width - 518) // 2, (im.height - 518) // 2
    return im.crop((l, t, l + 518, t + 518))

def read_member(tf, name):
    try:
        return Image.open(io.BytesIO(tf.extractfile(name).read())).convert("RGB")
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["apple", "google"], required=True)
    ap.add_argument("--rows", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    variant = "fov_capped" if args.source == "apple" else "fov90"
    tars = sorted(glob.glob(f"{CROPS}/{args.source}/{variant}/*.tar"))
    assert tars, f"no corrected tars for {args.source}"
    man = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/manifest.parquet",
                          columns=["source", "sample_key", "image_type", "embedding_file"])
    man = man[man.source == args.source]
    key2tar = dict(zip(man.sample_key, man.embedding_file))
    idx = v1_tar_index()
    print(f"[{args.source}] {len(tars)} corrected tars | {len(idx)} v1 tars visible")

    rows, used = [], 0
    with tarfile.open(tars[0]) as ct:
        names = [n for n in ct.getnames() if n.endswith(".img1.jpg")]
        for n in names:
            if used >= args.rows:
                break
            sk = n[: -len(".img1.jpg")]
            corr = read_member(ct, n)
            meta = json.loads(ct.extractfile(f"{sk}.meta.json").read())
            ef = key2tar.get(sk)
            if corr is None or ef is None:
                continue
            v1t = idx.get(ef.replace(".pt", ".tar"))
            if not v1t:
                continue
            with tarfile.open(v1t) as vt:
                try:
                    v1 = read_member(vt, f"{sk}.img1.jpg")
                except Exception:
                    v1 = None
            if v1 is None:
                continue
            res = meta.get("resolve", "?")
            if args.source == "apple":
                cells = [label(v1, "v1 STORED raw face", f"{v1.size[0]}x{v1.size[1]} — never reprojected"),
                         label(v1_embed_view(v1), "v1 AS EMBEDDED", "Resize518+CenterCrop518 of the raw face"),
                         label(corr, "v2 CORRECTED", f"rectilinear {meta.get('fov_deg','?')}deg | resolve={res}")]
            else:
                f72 = f"{CROPS}/google/fov72/{os.path.basename(tars[0])}"
                c72 = None
                if os.path.exists(f72):
                    with tarfile.open(f72) as t2:
                        c72 = read_member(t2, n)
                cells = [label(v1, "v1 STORED crop", "Equi2Pers fov90 on 2048-downscaled equirect"),
                         label(corr, "v2 CORRECTED fov90", "full-res equirect, same framing"),
                         label(c72 or corr, "v2 CORRECTED fov72", "full-res equirect, standardized FOV")]
            rows.append((cells, sk, res))
            used += 1

    if not rows:
        print("no pairs resolved"); return
    W = CELL * 3 + 8 * 4
    H = (CELL + 34) * len(rows) + 8 * (len(rows) + 1) + 30
    sheet = Image.new("RGB", (W, H), (10, 10, 10))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"v2 crop fix — {args.source.upper()} — BEFORE/AFTER, same sample_key "
                   f"(judge by eye; the detector reads AUROC 0.56 on apple)", fill=(255, 255, 0))
    for r, (cells, sk, res) in enumerate(rows):
        y = 30 + 8 + r * (CELL + 34 + 8)
        for c, cell in enumerate(cells):
            sheet.paste(cell, (8 + c * (CELL + 8), y))
    p = f"{OUT}/before_after_{args.source}.jpg"
    sheet.save(p, quality=92)
    print("wrote", p, f"({len(rows)} pairs)")

if __name__ == "__main__":
    main()
