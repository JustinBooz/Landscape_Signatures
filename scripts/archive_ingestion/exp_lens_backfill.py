#!/usr/bin/env python
"""
exp_lens_backfill.py — fetch camera_parameters for mapillary_expansion frames scraped BEFORE the
FIELDS patch (they have no camera_parameters in their meta). Frames scraped after the patch carry it
free and are skipped. Writes exp_lens_params.parquet keyed by image_id, consumed by
undistort_expansion.py. Reuses the concurrent, 429-aware, binary-split fetch from seq_lens_backfill.
"""
import argparse
import glob
import json
import os
import sys
import tarfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seq_lens_backfill as SB   # reuse _token + the concurrent fetch()

REPO = "/home/jubooz/landscape_signatures"
EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
OUT = f"{EXP}/exp_lens_params.parquet"
FIELDS = "id,camera_type,camera_parameters,make,model"


def collect_missing_ids(src):
    """image_ids of frames whose meta lacks camera_parameters (pre-patch)."""
    ids = []
    for t in sorted(glob.glob(f"{src}/*.tar")):
        with tarfile.open(t) as tf:
            for mn in [m for m in tf.getnames() if m.endswith(".meta.json")]:
                d = json.loads(tf.extractfile(mn).read())
                cp = d.get("camera_parameters")
                if not (cp and len(cp) == 3 and cp[0] is not None):
                    ids.append(str(d["image_id"]))
    return sorted(set(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rps", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--src", default=f"{EXP}/native")
    a = ap.parse_args()
    SB.FIELDS = FIELDS
    SB.RAW = f"{EXP}/exp_lens_params_raw.parquet"      # separate resume cache from the seq one
    tok = SB._token()
    ids = collect_missing_ids(a.src)
    print(f"[exp-backfill] {len(ids):,} frames missing camera_parameters (pre-patch)")
    if not ids:
        print("[exp-backfill] nothing to backfill (all frames carry params).")
        pd.DataFrame(columns=["image_id", "camera_type", "focal", "k1", "k2"]).to_parquet(OUT)
        return
    df = SB.fetch(ids, tok, a.rps, a.batch, workers=a.workers)
    # flatten camera_parameters -> focal/k1/k2 (SB.fetch already split them into columns)
    out = df[["image_id", "camera_type", "focal", "k1", "k2"]].copy()
    out.to_parquet(OUT)
    have = out.focal.notna().sum()
    print(f"[exp-backfill] wrote {OUT}: {len(out):,} rows, {have:,} with params "
          f"({100*have/max(len(out),1):.1f}%)")


if __name__ == "__main__":
    main()
