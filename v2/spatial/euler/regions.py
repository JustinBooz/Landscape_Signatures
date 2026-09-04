"""Region grid for the Euler preprocessing jobs and the local streaming pass (plan §5b).

Tiles = every 1-km LV95 tile that holds a corpus frame (from the frozen manifest) plus the 3x3
neighbourhood each window needs. Regions = REGION_KM x REGION_KM blocks (default 10 km) that contain
at least one scene tile; a tile belongs to exactly one region by its own coordinates, neighbourhood
tiles ride along with the region that needs them (a neighbour of two regions appears in both lists —
that is the intended overlap for window cuts at region edges).

Outputs (v2/spatial/euler/out/): tiles.parquet (tx, ty, n_frames, is_scene_tile, region_id),
regions.parquet (region_id, x0, y0, x1, y1 [m, LV95], n_scene_tiles, n_tiles_needed, n_frames,
tiles_needed [list "tx-ty"]). Deterministic; commit-sized (a few MB).

Usage:  python regions.py [--region-km 10]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = "/home/jubooz/landscape_signatures"
MANIFEST = f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet"
OUT = f"{R}/v2/spatial/euler/out"


def main(region_km=10):
    t = pq.read_table(MANIFEST, columns=["lv95_easting", "lv95_northing"])
    x = t.column(0).to_numpy(zero_copy_only=False).astype(float)
    y = t.column(1).to_numpy(zero_copy_only=False).astype(float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 2.4e6) & (x < 2.9e6) & (y > 1.0e6) & (y < 1.4e6)
    tx = (x[ok] // 1000).astype(np.int64); ty = (y[ok] // 1000).astype(np.int64)
    key = tx * 10000 + ty
    uk, cnt = np.unique(key, return_counts=True)
    scene = pd.DataFrame({"tx": uk // 10000, "ty": uk % 10000, "n_frames": cnt, "is_scene_tile": True})
    # 3x3 neighbourhood
    nb = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for a, b in zip(scene.tx + dx, scene.ty + dy):
                nb[(int(a), int(b))] = 1
    allt = pd.DataFrame(sorted(nb), columns=["tx", "ty"]).merge(scene, on=["tx", "ty"], how="left")
    allt["n_frames"] = allt.n_frames.fillna(0).astype(int)
    allt["is_scene_tile"] = allt.is_scene_tile.fillna(False).astype(bool)
    rk = region_km
    allt["rx"] = (allt.tx // rk).astype(int); allt["ry"] = (allt.ty // rk).astype(int)
    allt["region_id"] = allt.rx.astype(str) + "-" + allt.ry.astype(str)
    # regions = blocks holding >= 1 scene tile; each region's needed tiles = its scene tiles' 3x3
    st = allt[allt.is_scene_tile]
    regs = []
    for rid, g in st.groupby("region_id"):
        need = set()
        for a, b in zip(g.tx, g.ty):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    need.add((int(a + dx), int(b + dy)))
        rx, ry = int(g.rx.iloc[0]), int(g.ry.iloc[0])
        regs.append(dict(region_id=rid, x0=rx * rk * 1000, y0=ry * rk * 1000,
                         x1=(rx + 1) * rk * 1000, y1=(ry + 1) * rk * 1000,
                         n_scene_tiles=int(len(g)), n_tiles_needed=len(need), n_frames=int(g.n_frames.sum()),
                         tiles_needed=json.dumps(sorted(f"{a}-{b}" for a, b in need))))
    regs = pd.DataFrame(regs).sort_values("region_id").reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    allt.drop(columns=["rx", "ry"]).to_parquet(f"{OUT}/tiles.parquet", index=False)
    regs.to_parquet(f"{OUT}/regions.parquet", index=False)
    print(f"frames {int(ok.sum()):,} | scene tiles {len(scene):,} | tiles incl. 3x3 {len(allt):,} | "
          f"regions ({rk} km) {len(regs):,} | tiles-needed sum (with overlap) {int(regs.n_tiles_needed.sum()):,} | "
          f"largest region {int(regs.n_tiles_needed.max())} tiles / {int(regs.n_frames.max()):,} frames")
    return allt, regs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--region-km", type=int, default=10)
    a = ap.parse_args(); main(a.region_km)
