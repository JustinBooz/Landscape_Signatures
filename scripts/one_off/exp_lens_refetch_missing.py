#!/usr/bin/env python
"""exp_lens_refetch_missing.py — re-fetch `camera_parameters` for the expansion frames whose
per-frame params existed ONLY in the deleted tar metas (post-FIELDS-patch scrape rows).

Purpose: the D14-deleted expansion tars carried the identity payload; every manifest field is
reconstructable from disk EXCEPT crop_version for the ~3.99M frames not covered by
exp_lens_params.parquet (the pre-patch backfill). cv is a pure function of
(camera_type, [focal,k1,k2]) — the undistorter's own rule, QC-validated 5000/5000 — so
re-fetching the params closes the gap. The D14 premise ("re-downloadable by pinned id list")
is exactly this operation.

Also fetches a 20,000-id DRIFT-VALIDATION sample from the already-on-disk LENS set: if
Mapillary re-ran SfM since 2026-07-18, params may have shifted; the sample measures that
directly, and specifically whether any shift FLIPS the cv rule decision. Acceptance is
decided by the sidecar builder (aggregate totals must equal the undistorter's logged
5,796,551 cv3 + 850,116 cv0 EXACTLY); this script only fetches + reports.

Output: v2_data/expansion_crops/mapillary_expansion/exp_lens_refetch.parquet
        (+ _raw resume cache). Never touches exp_lens_params.parquet (provenance separation).
"""
import glob
import json
import os
import re
import sys

import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{REPO}/scripts/archive_ingestion")
import seq_lens_backfill as SB

EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
LENS = f"{EXP}/exp_lens_params.parquet"
OUT = f"{EXP}/exp_lens_refetch.parquet"
SB.RAW = f"{EXP}/exp_lens_refetch_raw.parquet"      # dedicated resume cache
DRIFT_N = 20_000


def _token():
    src = open(f"{REPO}/scripts/archive_ingestion/reconstruct_missing_shards.py").read()
    return re.search(r'MAPILLARY_TOKEN\s*=\s*"([^"]+)"', src).group(1)


def retained_ids():
    ids = []
    for p in sorted(glob.glob(f"{EXP}/status/status-*.parquet")):
        df = pd.read_parquet(p)                      # schemas vary; take the shared columns
        ids.append(df.loc[df["resolve"] == "native_verbatim", "image_id"].astype(str))
    s = pd.concat(ids, ignore_index=True)
    assert s.is_unique, "retained image_ids not unique"
    return s


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rps", type=float, default=25.0)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    retained = retained_ids()
    print(f"retained rows: {len(retained):,} (must be 6,646,667)")
    assert len(retained) == 6_646_667, "retained count mismatch vs attested reconcile"

    lens_ids = set(pd.read_parquet(LENS, columns=["image_id"]).image_id.astype(str))
    todo = sorted(set(retained) - lens_ids)
    # deterministic drift sample: every Nth of the sorted in-LENS retained ids (no RNG — resumable)
    in_lens = sorted(set(retained) & lens_ids)
    step = max(1, len(in_lens) // DRIFT_N)
    drift = in_lens[::step][:DRIFT_N]
    print(f"to fetch: {len(todo):,} undecidable + {len(drift):,} drift-validation ids")

    df = SB.fetch(todo + drift, _token(), a.rps, a.batch, workers=a.workers)
    df["image_id"] = df["image_id"].astype(str)
    df.to_parquet(OUT)
    print(f"wrote {OUT}: {len(df):,} rows")

    # drift report (informational here; the sidecar builder holds the hard gate)
    old = pd.read_parquet(LENS)
    old["image_id"] = old["image_id"].astype(str)
    m = old[old.image_id.isin(drift)].merge(df, on="image_id", suffixes=("_old", "_new"))
    def rule(ct, f, k1, k2):
        try:
            return (ct == "perspective" and pd.notna(f) and pd.notna(k1) and pd.notna(k2)
                    and not (float(k1) == 0.0 and float(k2) == 0.0) and 0.2 <= float(f) <= 1.5)
        except Exception:
            return False
    # camera_type comes from STATUS at sidecar time; for drift we compare the param triplet only
    same = ((m.focal_old.fillna(-9) - m.focal_new.fillna(-9)).abs() < 1e-9) & \
           ((m.k1_old.fillna(-9) - m.k1_new.fillna(-9)).abs() < 1e-9) & \
           ((m.k2_old.fillna(-9) - m.k2_new.fillna(-9)).abs() < 1e-9)
    flips = sum(rule("perspective", r.focal_old, r.k1_old, r.k2_old)
                != rule("perspective", r.focal_new, r.k1_new, r.k2_new)
                for r in m.itertuples())
    print(f"DRIFT: {len(m):,} compared | params bit-identical: {int(same.sum()):,} "
          f"({100*same.mean():.3f}%) | cv-rule FLIPS: {flips}")
    print("REFETCH_DONE")


if __name__ == "__main__":
    main()
