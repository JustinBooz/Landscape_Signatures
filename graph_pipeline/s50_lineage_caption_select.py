#!/usr/bin/env python
"""s50 — caption POWER FLOOR for the FD persistent lineages (Amendment 3, user 2026-09-12: "make sure we have them and that
sample sizes are robust and principled").

Rule: every lineage carries >= N_FLOOR captioned frames (the union caption set: stratified campaign + targeted stores). For a
lineage below the floor, draw the deficit from its selector frames: eligible as the campaign sampler (no zero / low-norm
vectors; flickr / commons only through the content gate), not already captioned, one frame per exact scene, <= SEQ_CAP per
capture day x camera, allocated across the lineage's cells in proportion to their frame counts (the draw follows the
lineage's own sampling, never one cell), seeded. Output = a separate targeted store `targeted/fd_lineages/` in the s40
schema (sample.parquet + frames.parquet) for `_run_targeted_captions.sh` (families molmo2 + gemma4, as the atom pass).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.environ.setdefault("LANDSCAPE_VARIANT", "7b_v2")     # the v2 manifest, never the default v1 outputs
import config  # noqa: E402
import s40_targeted_caption_select as S40  # noqa: E402

R = os.path.dirname(_HERE)
B7 = os.path.join(_HERE, "outputs_v2_7b")
MAIN = S40.MAIN
STORES = [MAIN, os.path.join(MAIN, "targeted", "regional_atoms")]
OUT = os.path.join(MAIN, "targeted", "fd_lineages")
N_FLOOR = 1000
SEQ_CAP = 10          # as the atom pass (s40)
SEED = 20260912


def log(m):
    print(f"[s50 {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--floor", type=int, default=N_FLOOR); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    fu = pd.read_parquet(os.path.join(B7, "regional_atoms_fd", "units", "frame_units.parquet"), columns=["row", "cell", "fd_region"])
    fu = fu[fu.fd_region >= 0].reset_index(drop=True)
    n_lin = int(fu.fd_region.max()) + 1
    cap = pd.concat([pd.read_parquet(os.path.join(s, "frames.parquet"), columns=["image_uid", "row"]) for s in STORES if os.path.exists(os.path.join(s, "frames.parquet"))])
    cap = cap.drop_duplicates("image_uid")
    cap_uids = set(cap.image_uid.astype(str))
    row2lin = fu.set_index("row").fd_region
    have = row2lin.reindex(cap.row).dropna().astype(int).value_counts().reindex(range(n_lin)).fillna(0).astype(int)
    deficit = (a.floor - have).clip(lower=0)
    log(f"{n_lin} lineages; captioned frames per lineage median {int(have.median())}, min {int(have.min())}; below the floor {int((deficit > 0).sum())}, total deficit {int(deficit.sum()):,}")
    need = fu[fu.fd_region.isin(deficit[deficit > 0].index)]
    # manifest join + eligibility (as s40 / the campaign sampler)
    import pyarrow.parquet as pq
    from interrogation import io as iio
    man_path = iio.manifest_path("7b_v2"); avail = set(pq.ParquetFile(man_path).schema_arrow.names)
    cols = ["image_uid", "sample_key", "embedding_file", "image_type", "source", "lv95_easting", "lv95_northing", "capture_date", "camera_make", "camera_model"] + \
        [c for c in ("is_zero_vector", "is_low_norm") if c in avail]
    uniq = np.unique(need.row.to_numpy()); man = pd.read_parquet(man_path, columns=cols)
    M = man.iloc[uniq].reset_index(drop=True); M["row"] = uniq; del man
    bad = np.zeros(len(M), bool)
    for c in ("is_zero_vector", "is_low_norm"):
        if c in M: bad |= M[c].to_numpy(bool)
    src = M.source.astype(str).to_numpy(); is_fc = np.isin(src, ("flickr", "commons"))
    if os.path.exists(S40.GATE):
        g = pd.read_parquet(S40.GATE); keep = set(g.loc[~g.gate_exclude.astype(bool), "row_key"].astype(str)); gated_ok = M.image_uid.astype(str).isin(keep).to_numpy()
    else:
        gated_ok = np.zeros(len(M), bool)
    M["eligible"] = ~bad & (~is_fc | gated_ok)
    M["captioned"] = M.image_uid.astype(str).isin(cap_uids)
    M["seq_key"] = S40.capture_key(M)
    M = M.merge(need[["row", "cell", "fd_region"]], on="row")
    C = M[M.eligible & ~M.captioned].copy()
    C = C.sample(frac=1.0, random_state=SEED).drop_duplicates(["fd_region", "lv95_easting", "lv95_northing"])   # one frame per exact scene
    C["seq_rank"] = C.groupby(["fd_region", "seq_key"]).cumcount(); C = C[C.seq_rank < SEQ_CAP]
    # allocation across cells in proportion to the lineage's frame counts (largest-remainder), then random within cell
    picks = []; per_lin = {}
    for L_, g in C.groupby("fd_region"):
        d = int(deficit[L_]); tot = fu[fu.fd_region == L_].groupby("cell").size(); w = tot.reindex(g.cell.unique()).fillna(0).astype(float)
        quota = (w / w.sum() * d); base = np.floor(quota).astype(int); rem = quota - base
        extra = int(d - base.sum()); base[rem.sort_values(ascending=False).index[:extra]] += 1
        got = 0
        for cell, q in base.items():
            gc = g[g.cell == cell]
            if q <= 0 or not len(gc): continue
            take = gc.sample(min(int(q), len(gc)), random_state=int(rng.integers(1 << 31))); picks.append(take); got += len(take)
        short = d - got
        if short > 0:                                                    # cells with fewer candidates than quota: top up randomly
            rest = g[~g.row.isin(pd.concat(picks).row)] if picks else g
            if len(rest): take = rest.sample(min(short, len(rest)), random_state=int(rng.integers(1 << 31))); picks.append(take); got += len(take)
        per_lin[int(L_)] = {"have": int(have[L_]), "deficit": d, "candidates": int(len(g)), "drawn": int(got), "cells": int(g.cell.nunique()), "seq_keys": int(g.seq_key.nunique())}
    S = pd.concat(picks).reset_index(drop=True) if picks else C.head(0)
    S["act_max"] = np.nan; S["atoms"] = [[] for _ in range(len(S))]; S["n_atoms"] = 0; S["badges"] = [[] for _ in range(len(S))]; S["any_multi_sequence"] = False
    S["lineage"] = S.fd_region.astype(int)
    F, cuts = S40.site_zones()
    from scipy.spatial import cKDTree
    d, six = cKDTree(F[["e", "n"]].to_numpy()).query(S[["lv95_easting", "lv95_northing"]].to_numpy())
    S["site_id"] = F.site_id.to_numpy()[six]; S["site_dist_m"] = d
    for k, lab in cuts.items(): S[f"zone_k{k}"] = lab[six]
    S.loc[d > S40.SITE_RADIUS_M, [f"zone_k{k}" for k in cuts]] = -1
    S["is_oversample"] = False; S["campaign"] = "fd_lineages"
    S = S.drop(columns=["eligible", "captioned", "seq_rank", "cell", "fd_region"])
    rep = {"amendment": "content_regionalization Amendment 3 (caption power floor per lineage)", "floor": a.floor, "seq_cap": SEQ_CAP, "seed": SEED,
           "n_lineages": n_lin, "below_floor": int((deficit > 0).sum()), "total_deficit": int(deficit.sum()), "n_frames": int(len(S)),
           "lane_mix": S.source.astype(str).value_counts().to_dict(), "per_lineage": per_lin, "have_per_lineage": {int(k): int(v) for k, v in have.items()},
           "seconds": round(time.time() - t0, 1)}
    log(f"drawn {len(S):,} frames for {len(per_lin)} lineages (deficit {int(deficit.sum()):,}); lane mix {rep['lane_mix']}")
    if a.dry:
        json.dump(rep, open(os.path.join(OUT, "select_report_dry.json"), "w"), indent=1); return 0
    S.to_parquet(os.path.join(OUT, "sample.parquet"), index=False)
    S[["image_uid", "zone_k193", "zone_k4", "zone_k10", "zone_k39", "site_id", "source", "is_oversample", "row", "campaign"]].to_parquet(os.path.join(OUT, "frames.parquet"), index=False)
    json.dump(rep, open(os.path.join(OUT, "select_report.json"), "w"), indent=1)
    log(f"wrote {OUT}/sample.parquet + frames.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
