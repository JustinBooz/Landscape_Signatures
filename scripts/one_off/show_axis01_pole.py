#!/usr/bin/env python
"""
show_axis01_pole.py — look at the EXACT frames the v1 VLM named "rural wilderness" (axis01+),
which the user reports were all visibly distorted, and re-crop those same panos the v2 way.

Why: my "google was never geometrically distorted" claim rested on n=6 ARBITRARY panos and
measured r=0.954 vs v2-fov90. But the v1 diagnosis said google was "MIXED — horizon crops OK;
ground-heavy crops warp", and axis01+ is 398/400 google `90_270` GROUND-HEAVY crops — i.e. exactly
the subset a random sample would miss. This pulls the real pole frames instead of guessing.

Resolver contract (repo memory reference_tar_pt_image_resolution): manifest row ->
embedding_file->tar + sample_key + image_type. NEVER the image_id row-index.
"""
import os, io, glob, math, tarfile, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = "/home/jubooz/landscape_signatures"
OUT = f"{REPO}/graph_pipeline/outputs/qc/v2_visual"
V1_DIRS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2", "/media/jubooz/Data_2/Shards",
           "/media/jubooz/EXTERNAL_3", "/media/jubooz/DISK_1/shards", "/media/jubooz/DISK_1"]
CELL = 400

def tar_index():
    idx = {}
    for d in V1_DIRS:
        for t in glob.glob(f"{d}/*.tar"):
            idx.setdefault(os.path.basename(t), t)
    return idx

def cell(img, title, sub=""):
    im = img.convert("RGB").copy(); im.thumbnail((CELL, CELL), Image.LANCZOS)
    c = Image.new("RGB", (CELL, CELL + 32), (18, 18, 18))
    c.paste(im, ((CELL - im.width)//2, 32 + (CELL - im.height)//2))
    d = ImageDraw.Draw(c); d.text((5, 3), title, fill=(255,255,255))
    if sub: d.text((5, 18), sub, fill=(150,150,150))
    return c

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=8)
    args = ap.parse_args(); os.makedirs(OUT, exist_ok=True)

    s = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/archetype_samples.parquet")
    pole = s[(s.archetype_id == "axis01+") & (s.kind == "axis_pole")]
    man = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/manifest.parquet",
                          columns=["global_index","source","sample_key","image_type",
                                   "embedding_file","pano_id","suffix","lat","lon"])
    m = man.set_index("global_index").loc[pole.global_index.values].reset_index()
    print("axis01+ pole composition:", m.source.value_counts().to_dict())
    print("suffix:", m.suffix.value_counts().to_dict())

    idx = tar_index()
    rows = []
    for _, r in m[m.source == "google"].iterrows():
        if len(rows) >= args.rows: break
        t = idx.get(str(r.embedding_file).replace(".pt", ".tar"))
        if not t: continue
        try:
            with tarfile.open(t) as tf:
                v1 = Image.open(io.BytesIO(
                    tf.extractfile(f"{r.sample_key}.{r.image_type}.jpg").read())).convert("RGB")
        except Exception:
            continue
        rows.append((v1, r))
        print(f"  got {r.sample_key} {r.image_type} {v1.size}")

    if not rows:
        print("NO axis01+ google frames resolved"); return
    W = CELL + 16; H = (CELL+32)*len(rows) + 8*(len(rows)+1) + 28
    sheet = Image.new("RGB", (W, H), (10,10,10))
    ImageDraw.Draw(sheet).text((8,7), "axis01+ 'rural wilderness' — the frames the v1 VLM NAMED",
                               fill=(255,255,0))
    for i,(v1,r) in enumerate(rows):
        sheet.paste(cell(v1, f"v1 STORED  {r.suffix}", f"{r.sample_key[:34]}"),
                    (8, 28 + 8 + i*(CELL+32+8)))
    p = f"{OUT}/axis01_pole_v1.jpg"; sheet.save(p, quality=93)
    print("wrote", p, f"({len(rows)} frames)")
    m.to_parquet(f"{OUT}/axis01_pole_rows.parquet")

if __name__ == "__main__":
    main()
