#!/usr/bin/env python
"""
v2_visual_qc.py — RANDOM contact sheets of the v2 corrected crops, for review BY EYE.

Why this exists (2026-07-15): "no distorted or badly cropped images" is the program's core
requirement, and there is NO working automated detector for it.
  * crop_qc scores AUROC 0.563 on apple (a coin flip) and passes 90-100% of known-distorted crops.
  * line-bow (qc_archetype_images.bow_metrics) scores AUC 0.478 vs ground-truth camera_type —
    it ranks true fisheye BELOW true perspective — and misses injected barrel up to k1=0.30
    (bow_p90 0.171 undistorted vs 0.169 at severe barrel; scene content dominates ~5x).
  * black-pixel fraction flags dark forest scenes, not bad crops (verified by eye, 2026-07-15).
Every automated attempt to date has been blind. The eye caught the axis01 vortex, the eye caught
that the "51% black" crops were fine. So: sample randomly, render, and LOOK.

UNIFORM RANDOM over finalized tars (no cherry-picking, seeded + reproducible). Read-only against
the live campaign. Output: outputs/qc/v2_visual/contact_<source>_<variant>_<seed>.jpg
"""
import os, io, glob, random, tarfile, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw

REPO = "/home/jubooz/landscape_signatures"
OUT = f"{REPO}/graph_pipeline/outputs/qc/v2_visual"
CROPS = f"{REPO}/v2_data/corrected_crops"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--variant", default=None, help="fov90|fov72|fov_capped|native (default: first found)")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=int, default=250)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    base = f"{CROPS}/{a.source}"
    var = a.variant or next((os.path.basename(d) for d in sorted(glob.glob(f"{base}/*"))
                             if os.path.isdir(d) and os.path.basename(d) != "status"), None)
    tars = sorted(glob.glob(f"{base}/{var}/*.tar"))          # finalized only; .part excluded
    if not tars:
        print(f"no finalized tars for {a.source}/{var}"); return
    rng = random.Random(a.seed)
    # uniform over IMAGES, not over tars: build the member list first, then sample.
    members = []
    for t in tars:
        with tarfile.open(t) as tf:
            members += [(t, n) for n in tf.getnames() if n.endswith(".jpg")]
    print(f"{a.source}/{var}: {len(tars)} tars, {len(members):,} crops -> sampling {a.n} (seed {a.seed})")
    pick = rng.sample(members, min(a.n, len(members)))

    C = a.cell; cols = 6; rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*(C+6)+6, rows*(C+26)+6+22), (12, 12, 12))
    ImageDraw.Draw(sheet).text(
        (6, 5), f"v2 RANDOM VISUAL QC — {a.source}/{var} — n={len(pick)} seed={a.seed} — "
                f"look for: barrel/vortex/smear/black wedges/wrong framing", fill=(255, 255, 0))
    for i, (t, n) in enumerate(pick):
        with tarfile.open(t) as tf:
            try:
                im = Image.open(io.BytesIO(tf.extractfile(n).read())).convert("RGB")
            except Exception:
                continue
        g = np.asarray(im.convert("L"), np.float32)
        im.thumbnail((C, C), Image.LANCZOS)
        c = Image.new("RGB", (C, C+26), (20, 20, 20))
        c.paste(im, ((C-im.width)//2, 26+(C-im.height)//2))
        d = ImageDraw.Draw(c)
        d.text((3, 1), n.split(".")[0][-26:], fill=(200, 200, 200))
        d.text((3, 13), f"blk {float((g<10).mean()):.0%} std {float(g.std()):.0f}", fill=(130, 130, 130))
        sheet.paste(c, (6 + (i % cols)*(C+6), 22+6 + (i//cols)*(C+26)))
    p = f"{OUT}/contact_{a.source}_{var}_{a.seed}.jpg"
    sheet.save(p, quality=90)
    print("wrote", p)

if __name__ == "__main__":
    main()
