#!/usr/bin/env python
"""Split-half sensitivity to the Google drive proxy (review 2026-09-17, parked → queued 13:05).

The registered capture-sequence key is source | day | camera; Google frames carry only a month, so they were split at
FRAME level (one Google drive can sit in both halves, which makes the split-half test easier to pass where Google
dominates). This re-runs the UNCHANGED s44 fields + regions on the FD frame with a PSEUDO-DRIVE key for undated frames
= source | month | camera | 10-km block, into a separate root (`content_regions_pseudodrive/`), and reports which
adopted lineages change their split-half verdict, plus a `google_share_of_draw` badge per lineage. The same wrapper
pattern as `regions_streetlevel_check.py` (s44 imported, its key and root replaced at runtime; module untouched).
"""
import os, sys, json, time, types, hashlib
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
import s44_content_regions as S44   # noqa: E402
from interrogation import io as iio  # noqa: E402
ROOT = os.path.join(iio.out_dir(S44.ANCHOR), "content_regions_pseudodrive")
N_NULL = int(os.environ.get("N_NULL", "50"))


def log(m):
    print(f"[pseudodrive {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _sequence_key_pseudo(rows):
    m = iio.manifest_cols(["source", "capture_date", "camera_make", "camera_model", "lv95_easting", "lv95_northing"], S44.ANCHOR).iloc[rows]
    day = S44._parse_day(m.capture_date)
    has = day.notna() & (day.astype(str) != "None") & (day.astype(str) != "NaT")
    cam = m.camera_make.fillna("?").astype(str) + "|" + m.camera_model.fillna("?").astype(str)
    month = m.capture_date.fillna("").astype(str).str.slice(0, 7)
    blk = (np.floor(m.lv95_easting.to_numpy() / 10000).astype(np.int64) * 10000 + np.floor(m.lv95_northing.to_numpy() / 10000).astype(np.int64)).astype(str)
    dated = (m.source.astype(str) + "|" + day.astype(str) + "|" + cam).to_numpy()
    pseudo = (m.source.astype(str) + "|" + month + "|" + cam + "|" + blk).to_numpy()
    key = np.where(has.to_numpy(), dated, pseudo)
    codes, uniq = pd.factorize(pd.Series(key))
    h = np.asarray([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) & 1 for u in uniq], np.int8)
    return codes, h[codes], int(has.sum())


S44._sequence_key = _sequence_key_pseudo
S44.out_root = lambda: (os.makedirs(ROOT, exist_ok=True) or ROOT)


def main():
    t0 = time.time(); a = types.SimpleNamespace(frame="FD", force=False, n_null=N_NULL, seed=0)
    S44.cmd_fields(a); log(f"fields done ({(time.time() - t0) / 60:.1f} min)")
    S44.cmd_regions(a); log(f"regions done ({(time.time() - t0) / 60:.1f} min)")
    base = os.path.join(iio.out_dir(S44.ANCHOR), "content_regions")
    adopted = pd.read_parquet(os.path.join(base, "persistence", "FD", "cells_persistent.parquet"))
    r0 = pd.read_parquet(os.path.join(base, "FD", "regions.parquet")); r1 = pd.read_parquet(os.path.join(ROOT, "FD", "regions.parquet"))
    c0 = pd.read_parquet(os.path.join(base, "FD", "cells.parquet")); c1 = pd.read_parquet(os.path.join(ROOT, "FD", "cells.parquet"))
    # per adopted lineage: split-half verdict of its representative (K, region) in the adopted run vs the best-matching region of the pseudo-drive run at the same K
    src = iio.manifest_cols(["source"], S44.ANCHOR).source.to_numpy()
    fu = pd.read_parquet(os.path.join(iio.out_dir(S44.ANCHOR), "regional_atoms", "units", "frame_units.parquet"), columns=["row", "cell"])
    gshare = pd.Series(src[fu.row.to_numpy()] == "google").groupby(fu.cell.to_numpy()).mean()
    rows = []
    adopted = adopted[adopted.lineage >= 0]                                             # -1 = cell in no admitted lineage (K_assigned 0)
    rep = adopted.groupby("lineage").K_assigned.agg(lambda s: int(s.mode().iloc[0]))
    st1 = c1.set_index("cell"); st0 = c0.set_index("cell")
    for L, K in rep.items():
        cells_L = adopted.cell[adopted.lineage == L]
        r_adopted = int(st0.loc[cells_L, f"region_k{K}"].mode().iloc[0])
        lab1 = st1.reindex(cells_L)[f"region_k{K}"].dropna().astype(int)
        r_pseudo = int(lab1.mode().iloc[0]) if len(lab1) else -1
        v0 = r0[(r0.K == K) & (r0.region == r_adopted)]; v1 = r1[(r1.K == K) & (r1.region == r_pseudo)]
        rows.append({"lineage": int(L), "K": int(K), "google_share_of_draw": float(gshare.reindex(cells_L).mean()),
                     "split_half_ok_adopted": bool(v0.split_half_ok.iloc[0]) if len(v0) else None,
                     "split_half_ok_pseudodrive": bool(v1.split_half_ok.iloc[0]) if len(v1) else None,
                     "jaccard_halves_adopted": float(min(v0.jaccard_half_A.iloc[0], v0.jaccard_half_B.iloc[0])) if len(v0) else np.nan,
                     "jaccard_halves_pseudodrive": float(min(v1.jaccard_half_A.iloc[0], v1.jaccard_half_B.iloc[0])) if len(v1) else np.nan,
                     "valid_adopted": bool(v0.valid.iloc[0]) if len(v0) else None, "valid_pseudodrive": bool(v1.valid.iloc[0]) if len(v1) else None})
    df = pd.DataFrame(rows); df.to_parquet(os.path.join(ROOT, "lineage_split_half_sensitivity.parquet"), index=False)
    chg = df[df.split_half_ok_adopted != df.split_half_ok_pseudodrive]
    lines = [f"# Split-half sensitivity to the Google pseudo-drive key ({time.strftime('%F %H:%M')}; GRF null {N_NULL} draws)", "",
             f"Undated frames keyed by source | month | camera | 10-km block instead of frame level. Lineages whose split-half verdict changes: **{len(chg)} of {len(df)}**.", "",
             "| lineage | K | Google share of draw | split-half ok (adopted → pseudo-drive) | min half-Jaccard (adopted → pseudo-drive) | valid (adopted → pseudo-drive) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.lineage} | {r.K} | {r.google_share_of_draw:.1%} | {r.split_half_ok_adopted} → {r.split_half_ok_pseudodrive} | {r.jaccard_halves_adopted:.2f} → {r.jaccard_halves_pseudodrive:.2f} | {r.valid_adopted} → {r.valid_pseudodrive} |"
              for r in df.sort_values("google_share_of_draw", ascending=False).itertuples()]
    open(os.path.join(ROOT, "lineage_split_half_sensitivity.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE: {len(chg)} of {len(df)} lineages change their split-half verdict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
