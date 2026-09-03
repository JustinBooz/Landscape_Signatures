#!/usr/bin/env python
"""project_geodata_v2_partners.py — give AIM and V-JEPA2 their geodata sidecar.

WHY (found by the 2026-08-10 geometry audit): geodata_enriched.parquet exists only for
7b_v2. s17_admin_units.py refuses without it, so the partner backbones have NO spatial
units, NO global frame, NO local-dimension field — every regional/dimension claim rests on
one representation. Tonight's attempt to run the chain failed exactly there (rc=1), and
s18 then "succeeded" on a uniform fallback sample that is NOT the same object as 7B's
(those bogus frames have been deleted).

HOW — the registered convention (CLAUDE.md): location-derived sidecars are PROJECTED from
the hub by EXACT KEY JOIN, never recomputed. geodata is positionally aligned to the 7B
manifest; the partner manifests hold the same 16,576,564 frames in a DIFFERENT row order
(a pure permutation). So: map each partner row to its 7B row via image_uid, reorder.

VERIFIED BEFORE WRITING: (1) every partner image_uid resolves in 7B (no partial join),
(2) uids are unique on both sides, (3) the projected rows' 7B coordinates equal the
partner's own coordinates (an independent check that the permutation is right, since
geodata itself carries no coordinates).
"""
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
HUB = f"{GP}/outputs_v2_7b"
PARTNERS = [("aim", f"{GP}/outputs_v2_aim"), ("vjepa2", f"{GP}/outputs_v2_vjepa2")]


def main():
    src = f"{HUB}/geodata_enriched.parquet"
    geo = pd.read_parquet(src)
    hub = pd.read_parquet(f"{HUB}/manifest.parquet",
                          columns=["image_uid", "lv95_easting", "lv95_northing"])
    n = len(hub)
    assert len(geo) == n, f"geodata {len(geo)} != hub manifest {n}"
    assert hub["image_uid"].is_unique, "hub image_uid not unique"
    pos_of = pd.Series(np.arange(n, dtype=np.int64), index=hub["image_uid"].to_numpy())
    print(f"[geoproj] hub rows={n:,} geodata cols={geo.shape[1]}", flush=True)

    for name, out_dir in PARTNERS:
        dst = f"{out_dir}/geodata_enriched.parquet"
        if os.path.exists(dst):
            print(f"[geoproj] {name}: exists, skipping"); continue
        man = pd.read_parquet(f"{out_dir}/manifest.parquet",
                              columns=["image_uid", "lv95_easting", "lv95_northing"])
        assert len(man) == n, f"{name} manifest {len(man)} != {n}"
        assert man["image_uid"].is_unique, f"{name} image_uid not unique"
        pos = pos_of.reindex(man["image_uid"].to_numpy())
        miss = int(pos.isna().sum())
        assert miss == 0, f"{name}: {miss:,} uids unresolved in hub — refusing partial join"
        pos = pos.to_numpy().astype(np.int64)

        # independent verification: hub coords at the mapped positions must equal
        # the partner's own coords (geodata carries no coords, so this checks the
        # permutation itself rather than trusting the key)
        s = np.random.default_rng(0).choice(n, 200_000, replace=False)
        de = np.abs(hub["lv95_easting"].to_numpy()[pos[s]] - man["lv95_easting"].to_numpy()[s])
        dn = np.abs(hub["lv95_northing"].to_numpy()[pos[s]] - man["lv95_northing"].to_numpy()[s])
        assert de.max() < 0.01 and dn.max() < 0.01, \
            f"{name}: coord mismatch after projection (max {de.max():.4f}/{dn.max():.4f} m)"

        out = geo.iloc[pos].reset_index(drop=True)
        if "global_index" in out.columns:
            out["global_index"] = np.arange(n, dtype=np.int64)   # positional contract
        out.to_parquet(dst, index=False)
        print(f"[geoproj] {name}: wrote {dst} ({len(out):,} rows, {out.shape[1]} cols; "
              f"coord check max {max(de.max(), dn.max()):.5f} m)", flush=True)


if __name__ == "__main__":
    main()
