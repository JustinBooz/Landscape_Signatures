#!/usr/bin/env python
"""sample_corpus_images.py — seeded stratified random sample of v2 corpus frames for
visual distortion QC (user request 2026-08-07). Draws N_PER per (source, image_type)
stratum from the attested manifest, resolves each row to its JPEG via the CORRECT
convention (embedding_file -> tar basename 1:1, member stem = sample_key + image_type;
NEVER the image_id row index), and writes labeled contact sheets to v2/qc_visual/.
"""
import glob
import io
import os
import random
import tarfile

import pandas as pd
from PIL import Image, ImageDraw

R = "/home/jubooz/landscape_signatures"
OUT = f"{R}/v2/qc_visual/random_sample_2026-08-07"
SEED = 42
N_PER = 3
TILE = 384
TAR_ROOTS = [
    f"{R}/v2_data/corrected_crops",
    f"{R}/v2_data/expansion_crops",
    "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected",
    "/media/jubooz/DISK_1/landscape_signatures_v2_offload/corrected_crops",
    "/media/jubooz/DISK_2/v2_offload/corrected_crops",
]


def build_tar_index():
    idx = {}
    for root in TAR_ROOTS:
        for p in glob.glob(os.path.join(root, "**", "*.tar"), recursive=True):
            idx.setdefault(os.path.basename(p), p)
    return idx


def tar_basename(embedding_file):
    b = os.path.basename(embedding_file)
    if "__" in b:                       # fov90__corrected-google-000000.pt
        b = b.split("__", 1)[1]
    return b[:-3] + ".tar" if b.endswith(".pt") else b


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_parquet(
        f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet",
        columns=["source", "image_type", "crop_version", "embedding_file",
                 "sample_key", "fov"])
    rng = random.Random(SEED)
    rows = []
    for (src, ityp), g in m.groupby(["source", "image_type"]):
        take = g.iloc[sorted(rng.sample(range(len(g)), min(N_PER, len(g))))]
        rows.append(take)
    sample = pd.concat(rows)
    idx = build_tar_index()

    tiles, missing = [], []
    for _, r in sample.iterrows():
        tb = tar_basename(r["embedding_file"])
        tp = idx.get(tb)
        if tp is None:
            missing.append((r["source"], tb, "tar not found"))
            continue
        stem = str(r["sample_key"])
        want = {f"{stem}.{r['image_type']}.jpg", f"{stem}.jpg", f"{stem}.img.jpg"}
        got = None
        with tarfile.open(tp) as tf:
            for mem in tf:
                if mem.name in want:
                    got = tf.extractfile(mem).read()
                    break
        if got is None:
            missing.append((r["source"], tb, f"member {stem} not in tar"))
            continue
        im = Image.open(io.BytesIO(got)).convert("RGB")
        w, h = im.size
        im.thumbnail((TILE, TILE))
        tile = Image.new("RGB", (TILE, TILE + 34), (16, 16, 16))
        tile.paste(im, ((TILE - im.width) // 2, 0))
        d = ImageDraw.Draw(tile)
        fov = r.get("fov")
        label = f"{r['source']}/{r['image_type']} cv={r['crop_version']}" \
                + (f" fov={fov}" if pd.notna(fov) else "") + f" {w}x{h}"
        d.text((4, TILE + 4), label, fill=(255, 255, 255))
        tiles.append(tile)

    cols = 6
    per_sheet = cols * 4
    for s in range(0, len(tiles), per_sheet):
        chunk = tiles[s:s + per_sheet]
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (TILE + 8), rows_n * (TILE + 42)), (16, 16, 16))
        for i, t in enumerate(chunk):
            sheet.paste(t, ((i % cols) * (TILE + 8), (i // cols) * (TILE + 42)))
        sheet.save(f"{OUT}/sheet_{s // per_sheet + 1}.jpg", quality=90)
    sample.to_csv(f"{OUT}/sample_manifest.csv", index=False)
    print(f"{len(tiles)} tiles -> {OUT} ({(len(tiles)+per_sheet-1)//per_sheet} sheets)")
    for s in missing:
        print("MISSING:", s)


if __name__ == "__main__":
    main()
