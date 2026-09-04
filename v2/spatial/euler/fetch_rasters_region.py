"""Regional DSM/DTM mosaics for the far ladder — Euler CPU job (plan §1, revised 2026-09-04).

One region (from out/regions.parquet) -> out/rasters_region/<region_id>/{dsm05.npy, alti2.npy,
rasters_meta.json}. Conventions are the local pilot's (`pilot/prep_rasters.py`): float32, NaN nodata,
row 0 = north, axis [row(y desc), col(x asc)], origin (x0, y_top), `res`; rectangular arrays carry
n_x/n_y (the local `Rasters.sample` reads `n_x`/`n_y` when present). Buffers follow the ladder:
dsm05 serves voxels <= 2 m (levels to ~300 m) -> 3 km buffer; alti2 serves <= 30 m (to ~1.2 km) ->
17 km buffer — the same half-widths the pilot used per tile. Latest survey year per (tx, ty).
Idempotent: a region whose meta exists is skipped. Downloads are transient (deleted after mosaicking)
unless --keep. Provenance: tiles_used per level, years, STAC item ids, sha1 of each source tif.

Usage: python fetch_rasters_region.py --region 255-114 [--root out] [--dsm-buffer 3] [--alti-buffer 17]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
_argv = sys.argv; sys.argv = sys.argv[:1]   # fetch_pilot_data parses argv at import
from fetch_pilot_data import stac_items, download, wgs_bbox_km, tile_of  # noqa: E402
sys.argv = _argv


COLS = {"dsm05": ("ch.swisstopo.swisssurface3d-raster", "_0.5_2056_5728.tif", 0.5),
        "alti2": ("ch.swisstopo.swissalti3d", "_2_2056_5728.tif", 2.0)}


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def mosaic(files, res, x0, y_top, n_x, n_y):
    import rasterio
    arr = np.full((n_y, n_x), np.nan, np.float32)
    used = []
    for f in files:
        with rasterio.open(f) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            a[a < -1000] = np.nan
            tr = src.transform
            assert abs(tr.a - res) < 1e-6 and abs(-tr.e - res) < 1e-6, (f, tr)
            c0 = int(round((tr.c - x0) / res)); r0 = int(round((y_top - tr.f) / res))
        h, w = a.shape
        rs, re_ = max(r0, 0), min(r0 + h, n_y); cs, ce = max(c0, 0), min(c0 + w, n_x)
        if rs >= re_ or cs >= ce:
            continue
        arr[rs:re_, cs:ce] = a[rs - r0:re_ - r0, cs - c0:ce - c0]
        used.append(os.path.basename(f))
    return arr, used


def build(region_id, root, dsm_buffer=3, alti_buffer=17, keep=False, workers=8):
    regs = pd.read_parquet(os.path.join(HERE, "out", "regions.parquet")).set_index("region_id")
    r = regs.loc[region_id]
    out = os.path.join(root, "rasters_region", region_id)
    if os.path.exists(os.path.join(out, "rasters_meta.json")):
        print(f"[rasters] {region_id}: exists — skip"); return
    os.makedirs(out, exist_ok=True)
    raw = os.path.join(root, "raw_rasters", region_id); os.makedirs(raw, exist_ok=True)
    meta = {"region_id": region_id, "bbox_lv95": [int(r.x0), int(r.y0), int(r.x1), int(r.y1)], "built": time.strftime("%FT%T")}
    tx0, tx1 = int(r.x0) // 1000, int(r.x1) // 1000 - 1
    ty0, ty1 = int(r.y0) // 1000, int(r.y1) // 1000 - 1
    for name, (col, suffix, res) in COLS.items():
        B = dsm_buffer if name == "dsm05" else alti_buffer
        kx0, kx1, ky0, ky1 = tx0 - B, tx1 + B, ty0 - B, ty1 + B
        items = stac_items(col, wgs_bbox_km(kx0, kx1, ky0, ky1))
        latest = {}
        for it in items:
            try:
                y, tx, ty = tile_of(it["id"])
            except Exception:
                continue
            if not (kx0 <= tx <= kx1 and ky0 <= ty <= ky1):
                continue
            for k, a in it["assets"].items():
                if k.endswith(suffix):
                    if (tx, ty) not in latest or y > latest[(tx, ty)][0]:
                        latest[(tx, ty)] = (y, a["href"], it["id"])
        jobs = [(href, os.path.join(raw, os.path.basename(href))) for (_, href, _) in latest.values()]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda j: download(j[0], __import__("pathlib").Path(j[1])), jobs))
        ok = [j[1] for j, res_ in zip(jobs, results) if res_["status"] in ("have", "downloaded")]
        x0 = kx0 * 1000; y_top = (ky1 + 1) * 1000
        n_x = int((kx1 - kx0 + 1) * 1000 / res); n_y = int((ky1 - ky0 + 1) * 1000 / res)
        arr, used = mosaic(ok, res, x0, y_top, n_x, n_y)
        np.save(os.path.join(out, f"{name}.npy"), arr)
        meta[name] = dict(x0=x0, y_top=y_top, res=res, n_x=n_x, n_y=n_y, nodata=None,
                          tiles_expected=len(latest), tiles_found=len(ok), tiles_used=len(used),
                          nan_frac=float(np.isnan(arr).mean()), years={f"{k[0]}-{k[1]}": v[0] for k, v in latest.items()},
                          stac_items=[v[2] for v in latest.values()],
                          source_sha1={os.path.basename(p): sha1(p) for p in ok}, seconds=round(time.time() - t0, 1))
        print(f"[rasters] {region_id} {name}: {len(ok)}/{len(latest)} tiles, {n_y}x{n_x} @ {res} m, nan {meta[name]['nan_frac']:.3f}, {meta[name]['seconds']} s")
    json.dump(meta, open(os.path.join(out, "rasters_meta.json"), "w"), indent=1)
    if not keep:
        shutil.rmtree(raw, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True); ap.add_argument("--root", default=os.path.join(HERE, "out"))
    ap.add_argument("--dsm-buffer", type=int, default=3); ap.add_argument("--alti-buffer", type=int, default=17)
    ap.add_argument("--keep", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); build(a.region, a.root, a.dsm_buffer, a.alti_buffer, a.keep, a.workers)
