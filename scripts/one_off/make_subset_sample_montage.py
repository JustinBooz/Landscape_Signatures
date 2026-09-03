#!/usr/bin/env python
"""make_subset_sample_montage.py — visual QC sheets for the Flickr/Commons core subsets.

Draws a RANDOM sample (seeded) of the selected ids straight from the downloaded pool tars, so
what you see is exactly what the corpus would get. Each cell is captioned with year / cell
coverage (existing corpus images in that H3 cell) / owner, because those are the three things
the gate is supposed to control.

Usage: make_subset_sample_montage.py --lane flickr|commons [--n 48] [--seed 0]
"""
import argparse
import glob
import io
import json
import os
import random
import tarfile

import pandas as pd
from PIL import Image, ImageDraw

REPO = "/home/jubooz/landscape_signatures"
LANES = {
    "flickr": dict(ids=f"{REPO}/v2_data/flickr/core_subset_ids_v5.parquet",
                   pool=f"{REPO}/v2_data/corrected_crops/flickr/native",
                   prefix="corrected-flickr-"),
    "commons": dict(ids=f"{REPO}/v2_data/commons/core_subset_ids_v5.parquet",
                    pool=f"{REPO}/v2_data/corrected_crops/commons/native",
                    prefix="corrected-commons-"),
}
OUT = f"{REPO}/v2_data/qc_montages"
CELL, COLS = 320, 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", choices=list(LANES), required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = LANES[a.lane]
    os.makedirs(OUT, exist_ok=True)

    df = pd.read_parquet(cfg["ids"])
    df["photo_id"] = df["photo_id"].astype(str)
    meta = df.set_index("photo_id").to_dict("index")
    want = set(df["photo_id"])
    rng = random.Random(a.seed)

    tars = sorted(glob.glob(f"{cfg['pool']}/{cfg['prefix']}*.tar"))
    rng.shuffle(tars)
    picked = []
    for t in tars:                      # walk shuffled tars until we have enough samples
        try:
            with tarfile.open(t) as tf:
                members = [m for m in tf.getmembers() if m.name.endswith(".img.jpg")
                           and m.name[:-len(".img.jpg")] in want]
                rng.shuffle(members)
                for m in members[:max(1, a.n // 8)]:
                    key = m.name[:-len(".img.jpg")]
                    picked.append((key, Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")))
                    if len(picked) >= a.n:
                        break
        except Exception:
            continue
        if len(picked) >= a.n:
            break
    if not picked:
        raise SystemExit(f"no {a.lane} subset images found in {cfg['pool']} "
                         f"(is the pool downloaded?)")

    rows = (len(picked) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL, rows * (CELL + 26)), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    for i, (key, im) in enumerate(picked):
        im.thumbnail((CELL, CELL))
        x, y = (i % COLS) * CELL, (i // COLS) * (CELL + 26)
        sheet.paste(im, (x + (CELL - im.width) // 2, y + (CELL - im.height) // 2))
        m = meta.get(key, {})
        yr = str(m.get("datetaken", ""))[:4]
        cap = f"{yr} | cov {int(m.get('road_count', 0))} | {str(m.get('ownername') or m.get('owner') or '')[:18]}"
        d.text((x + 4, y + CELL + 6), cap, fill=(210, 210, 210))
    path = f"{OUT}/{a.lane}_core_subset_sample_seed{a.seed}.jpg"
    sheet.save(path, quality=90)
    print(f"wrote {path} ({len(picked)} images)")
    yrs = [str(meta[k].get("datetaken", ""))[:4] for k, _ in picked if k in meta]
    print("years:", sorted(set(yrs)))
    print("cell coverage (existing corpus images) of sampled:",
          sorted({int(meta[k].get("road_count", 0)) for k, _ in picked if k in meta})[:12])


if __name__ == "__main__":
    main()
