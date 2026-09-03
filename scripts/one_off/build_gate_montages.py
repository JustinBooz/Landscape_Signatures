#!/usr/bin/env python
"""Extract the corpus-wide gate's would-be-excluded candidates and compose
per-lane review montages (task #57 review step: the USER judges before any
threshold registers). Uses the PROVEN tar resolution convention
(embedding_file -> tar basename; member = {sample_key}.{image_type}.jpg;
strict exact-member only). CPU + tar reads."""
import os
import sys
import tarfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{R}/graph_pipeline")
OUT = f"{R}/v2_data/curation/corpuswide_gate"
IMG = f"{OUT}/imgs"
os.makedirs(IMG, exist_ok=True)

from interrogation import io as iio


def tar_basename(embedding_file):
    b = os.path.basename(embedding_file)
    if "__" in b:
        b = b.split("__", 1)[1]
    return b[:-3] + ".tar" if b.endswith(".pt") else b


def main():
    cand = pd.read_parquet(f"{OUT}/montage_candidates.parquet")
    man = iio.manifest_cols(("image_uid", "embedding_file", "sample_key",
                             "image_type"), "7b_v2")
    man = man[man.image_uid.isin(cand.row_key)]
    man = man.merge(cand.rename(columns={"row_key": "image_uid"}),
                    on="image_uid")
    print(f"resolving {len(man)} candidates", flush=True)
    # locate tars (Data_1 corrected archives)
    from s30_extract_images import TAR_ROOTS
    tar_index = {}
    for root in TAR_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".tar"):
                    fp = os.path.join(dirpath, f)
                    if os.path.exists(fp):  # skip dangling symlinks
                        tar_index.setdefault(f, fp)
    got = 0
    by_tar = {}
    for r in man.itertuples():
        tb = tar_basename(r.embedding_file)
        tp = tar_index.get(tb)
        if tp:
            by_tar.setdefault(tp, []).append(
                (r.image_uid, r.sample_key, r.image_type))
    for tp, wants in by_tar.items():
        want_map = {f"{s}.{t}.jpg": u for u, s, t in wants}
        try:
            with tarfile.open(tp) as tf:
                for mem in tf:
                    u = want_map.get(mem.name)
                    if u:
                        open(f"{IMG}/{u}.jpg", "wb").write(
                            tf.extractfile(mem).read())
                        got += 1
        except Exception as e:
            print(f"tar error {os.path.basename(tp)}: {e}", flush=True)
    print(f"extracted {got}", flush=True)
    # per-lane contact sheets, score-annotated
    for lane, grp in man.groupby("source"):
        grp = grp.sort_values("landscape_score")
        tiles = []
        for r in grp.itertuples():
            p = f"{IMG}/{r.image_uid}.jpg"
            if not os.path.exists(p):
                continue
            try:
                im = Image.open(p).convert("RGB").resize((256, 256))
            except Exception:
                continue
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 256, 18], fill=(0, 0, 0))
            d.text((4, 3), f"{r.landscape_score:.3f}", fill=(255, 80, 80))
            tiles.append(im)
            if len(tiles) >= 48:
                break
        if not tiles:
            continue
        cols = 8
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 256, rows * 256), (24, 24, 24))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % cols) * 256, (i // cols) * 256))
        sheet.save(f"{OUT}/montage_{lane}_n{len(tiles)}.jpg", quality=88)
        print(f"montage_{lane}_n{len(tiles)}.jpg", flush=True)


if __name__ == "__main__":
    main()
