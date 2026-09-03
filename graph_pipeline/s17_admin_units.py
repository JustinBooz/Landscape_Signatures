"""
Step 17: Spatial-Unit Assignment for WS1  (standalone, NOT in run_pipeline.STEPS)
==================================================================================
Per-image unit memberships for the WS1 geometry/nesting probe
(`embedding_structure_experiment.md` §4): the admin pilot levels that exist on
disk today (canton + municipality names from the variant's geodata sidecar —
swissBOUNDARIES3D/BFS-Nr/Bezirk is NOT present in geodata/, so the Bezirk level
is deferred) plus the resolution-free H3 ladder (res 4–7) from LV95→WGS84, and
the reference Leiden community (for the per-community geometry of §3.5).

Output: ws1_units.parquet — one row per image, positional (global_index order):
    canton (cat), municipality (cat), h3_r4..h3_r7 (uint64), leiden_ref (int32)
Checkpointed; honors variant dirs; CPU-only; ~minutes.

Run: LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
       conda run -n baukultur_vpr python s17_admin_units.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import interp_common  # noqa: E402

logger = config.setup_logging("s17_admin_units")

H3_RES = (4, 5, 6, 7)


def run(args):
    out = os.path.join(config.OUTPUT_DIR, "ws1_units.parquet")
    rep = os.path.join(config.OUTPUT_DIR, "ws1_units_report.json")
    if os.path.exists(out) and not args.force:
        logger.info(f"[CHECKPOINT] {out} exists — skip (--force to rebuild)")
        return
    # generation-scoped data-integrity gate (B19)
    interp_common.alignment_marker_gate()

    t0 = time.time()
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    n = len(man)
    df = pd.DataFrame(index=pd.RangeIndex(n))
    report = {"variant": config.VARIANT, "n": n, "levels": []}

    # admin names from the variant's geodata sidecar (canton + municipality only;
    # Bezirk/BFS-Nr deferred — swissBOUNDARIES3D not on disk)
    gp = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
    if os.path.exists(gp):
        geo = pd.read_parquet(gp, columns=["canton", "municipality_name"])
        assert len(geo) == n, f"geodata rows {len(geo)} != manifest {n}"
        df["canton"] = geo["canton"].astype("category").values
        df["municipality"] = geo["municipality_name"].astype("category").values
        report["levels"] += ["canton", "municipality"]
        logger.info(f"admin levels from geodata: {df.canton.nunique()} cantons, "
                    f"{df.municipality.nunique()} municipalities")
    else:
        if interp_common.is_v2():
            # under v2 a silent skip would drop two PRE-REGISTERED WS1 levels
            # (canton + municipality) — that is a hard error (WSF §2 WS1 major)
            raise SystemExit(
                f"{gp} missing — geodata enrichment must run BEFORE s17 under "
                f"*_v2 (canton/municipality are pre-registered WS1 levels; "
                f"silently dropping them is not permitted)")
        logger.warning("geodata_enriched.parquet absent — admin levels skipped "
                       "(H3 ladder only)")

    # H3 ladder (LV95 -> WGS84 -> cell, stored as uint64)
    import h3
    from pyproj import Transformer
    tr = Transformer.from_crs("epsg:2056", "epsg:4326", always_xy=True)
    lon, lat = tr.transform(man.lv95_easting.to_numpy(),
                            man.lv95_northing.to_numpy())
    for res in H3_RES:
        t1 = time.time()
        cells = np.fromiter(
            (h3.str_to_int(h3.latlng_to_cell(lat[i], lon[i], res))
             for i in range(n)),
            dtype=np.uint64, count=n)
        df[f"h3_r{res}"] = cells
        report["levels"].append(f"h3_r{res}")
        logger.info(f"h3_r{res}: {len(np.unique(cells)):,} cells "
                    f"({time.time()-t1:.0f}s)")

    # reference Leiden community (per-community geometry, §3.5)
    tag = config.active_reduction_tag()
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if os.path.exists(lp):
        lab = np.load(lp)
        if len(lab) == n:
            df["leiden_ref"] = lab.astype(np.int32)
            report["levels"].append("leiden_ref")
            logger.info(f"leiden_ref: {df.leiden_ref.nunique()} communities")

    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(rep, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {out} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
