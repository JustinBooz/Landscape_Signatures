"""National 2 m DSM — Euler block builder (spatial contract 2026-09-04; reference implementation and
assembler: `pilot/fetch_dsm2_national.py`, whose aggregate()/encoding/constants are IMPORTED here so the
blocks are byte-compatible). One task = one 10 x 10 km region keyed `<rx>-<ry>` with rx = floor(tx/10)*10:
stream the latest-survey 0.5 m swissSURFACE3D raster tiles of the region (STAC), aggregate each to 2 m
(MEAN and MAX of the valid 4x4 cells; uint16 decimetres with offset -500, 0 = nodata), write them into a
region-local grid (x0 = rx*1000, y_top = (ry+10)*1000, 5000 x 5000), delete the 0.5 m tiles, and persist
meta.json {x0, y_top, res, n_x, n_y, dtype, scale, offset, nodata, tiles: {tile: year}, ...}. Assemble
locally with `fetch_dsm2_national.py --from-blocks <root>`. Idempotent: an existing meta.json skips.

Usage: python build_dsm2_region.py --region 2550-1140 [--root out/dsm2_blocks] [--workers 8] [--tiles-parquet out/tiles.parquet]
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
_argv = sys.argv; sys.argv = sys.argv[:1]
import fetch_dsm2_national as D  # noqa: E402
sys.argv = _argv
REGION_KM = 10


def region_tiles(region, tiles_parquet):
    rx, ry = map(int, region.split("-"))
    t = pd.read_parquet(tiles_parquet)
    sel = t[(t.tx >= rx) & (t.tx < rx + REGION_KM) & (t.ty >= ry) & (t.ty < ry + REGION_KM)]
    return {(int(a), int(b)) for a, b in zip(sel.tx, sel.ty)}, rx, ry


def build(region, root, workers, tiles_parquet, keep_cache=False):
    out = Path(root) / region
    if (out / "meta.json").exists():
        print(f"[dsm2] {region}: exists — skip"); return
    wanted, rx, ry = region_tiles(region, tiles_parquet)
    if not wanted:
        print(f"[dsm2] {region}: no corpus tiles"); return
    out.mkdir(parents=True, exist_ok=True); cache = out / "_cache05"; cache.mkdir(exist_ok=True)
    n = int(REGION_KM * 1000 / D.RES); x0 = rx * 1000; y_top = (ry + REGION_KM) * 1000
    mean = np.zeros((n, n), np.uint16); mx = np.zeros((n, n), np.uint16)
    items = D.stac_items(D.wgs_bbox(rx * 1000, (rx + REGION_KM) * 1000, ry * 1000, (ry + REGION_KM) * 1000))
    assets = D.latest_assets(items, wanted); t0 = time.time(); years = {}; failed = []

    def job(t):
        yr, href = assets[t]; f = D.download(href, cache / Path(href).name)
        if f is None:
            return t, None, None, None, None, yr
        m, x, tx0, ty0 = D.aggregate(f)
        if not keep_cache:
            try: f.unlink()
            except OSError: pass
        return t, m, x, tx0, ty0, yr

    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(job, t) for t in assets]):
            t, m, x, tx0, ty0, yr = fut.result()
            if m is None:
                failed.append(f"{t[0]}-{t[1]}"); continue
            c0 = int(round((tx0 - x0) / D.RES)); r0 = int(round((y_top - ty0) / D.RES)); h, w = m.shape
            if c0 < 0 or r0 < 0 or c0 + w > n or r0 + h > n:
                failed.append(f"{t[0]}-{t[1]}:outside"); continue
            mean[r0:r0 + h, c0:c0 + w] = m; mx[r0:r0 + h, c0:c0 + w] = x; years[f"{t[0]}-{t[1]}"] = int(yr)
    np.save(out / "dsm2_mean_u16.npy", mean); np.save(out / "dsm2_max_u16.npy", mx)
    meta = dict(region=region, x0=x0, y_top=y_top, res=D.RES, n_x=n, n_y=n, dtype="uint16", scale=D.SCALE, offset=D.OFFSET, nodata=D.NODATA,
                tiles=years, n_tiles_wanted=len(wanted), n_tiles_in_stac=len(assets), n_tiles_written=len(years), failed=failed,
                source="swissSURFACE3D raster 0.5 m, latest survey per km tile, 4x4 mean/max (pilot/fetch_dsm2_national.aggregate)",
                vertical_datum="LN02 as delivered", nodata_frac=float((mean == 0).mean()), seconds=round(time.time() - t0, 1), built=time.strftime("%FT%T"))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    if not keep_cache:
        shutil.rmtree(cache, ignore_errors=True)
    print(f"[dsm2] {region}: {len(years)}/{len(wanted)} tiles ({len(assets)} in STAC), nodata {meta['nodata_frac']:.3f}, {meta['seconds']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True); ap.add_argument("--root", default=os.path.join(HERE, "out", "dsm2_blocks"))
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tiles-parquet", default=os.path.join(HERE, "out", "tiles.parquet"))
    ap.add_argument("--keep-cache", action="store_true")
    a = ap.parse_args(); build(a.region, a.root, a.workers, a.tiles_parquet, a.keep_cache)
