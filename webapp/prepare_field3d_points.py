#!/usr/bin/env python3
"""Point-cloud payload for the 3D signature-field view (field3d.html).

Each point IS a datum: one observed ~300 m block of street-level capture, carrying
  - position: block center (km, LV95-consistent local frame) + local intrinsic
    dimension (sampled from the kriged h3-r7 rank90@n1000 grid of prepare_field3d.py)
  - color: a REAL 3-component PaCMAP embedding of the block's smoothed 32-axis
    signature vector, mapped into Oklab exactly as the proto2_pacmap_Lab prototype
    (component 1 -> L, 2/3 -> hue plane, rank-equalized, gamut-shrunk; PaCMAP fit
    with random_state=0 on all observed blocks, so colors match the prototype)
  - profile: all 32 per-axis robust z-scores (median/MAD across CH blocks), int8
    at 1/32 sigma steps -- drives the hover top-3 card and the click full profile.

Writes webapp/data/field3d_points.bin:
  magic 'F3P1', u32 n, then x_km f32[n], y_km f32[n], dim f32[n],
  rgb u8[3n], profile i8[32n]
and updates field3d_meta.json (points block; texture keys removed).
"""
import json
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.stats import rankdata

from prepare_data import DATA_DIR, OUT_DIR, ROOT

CLON, CLAT = 0.004, 0.00275     # the prototype's block grid (~300 m)
SIG = 4.0                       # pre-reduction smoothing, blocks (~1.2 km)
ZQ = 32                         # int8 z-score quantization: 1/32 sigma


def oklab_to_srgb(L, a, b):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)


def srgb_encode(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


def equalize(v):
    r = rankdata(v, method="average")
    return (r - 1) / (len(v) - 1) * 2 - 1


def main() -> None:
    meta = json.load((DATA_DIR / "field3d_meta.json").open())
    lon0, lat0, lon1, lat1 = meta["bounds"]
    nx = int(np.ceil((lon1 - lon0) / CLON)); ny = int(np.ceil((lat1 - lat0) / CLAT))
    ncell = nx * ny

    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float); lon = np.asarray(mf.column(1), float)
    n = lat.shape[0]
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & \
        (lat >= lat0) & (lat < lat1)
    ix = np.clip(((lon - lon0) / CLON).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / CLAT).astype(np.int64), 0, ny - 1)
    cell = iy * nx + ix

    t = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet")
    acols = [c for c in t.schema.names if c.startswith("axis_")]
    gi = np.asarray(t.column("global_index_7b"), np.int64)
    ok_gi = (gi >= 0) & (gi < n)
    A = len(acols)
    V = np.full((n, A), np.nan, np.float32)
    for j, c in enumerate(acols):
        V[gi[ok_gi], j] = np.asarray(t.column(c), np.float32)[ok_gi]
    del t
    m_all = inb & np.isfinite(V).all(axis=1)

    cnt = np.bincount(cell[m_all], minlength=ncell).astype(np.float64)
    obs = cnt > 0
    nobs = int(obs.sum())
    print(f"observed blocks: {nobs:,}  (axes: {A})")

    wf = gaussian_filter(cnt.reshape(ny, nx), SIG)
    good2 = wf > 1e-6
    Msm = np.empty((nobs, A), np.float32)
    for j in range(A):
        s = np.bincount(cell[m_all], weights=V[m_all, j].astype(np.float64), minlength=ncell)
        sf = gaussian_filter(s.reshape(ny, nx), SIG)
        fld = np.full((ny, nx), np.nan)
        fld[good2] = sf[good2] / wf[good2]
        Msm[:, j] = fld.ravel()[obs]
    del V
    Z = (Msm - Msm.mean(0)) / (Msm.std(0) + 1e-9)

    import pacmap
    pm = pacmap.PaCMAP(n_components=3, random_state=0, verbose=False)
    E = pm.fit_transform(Z.astype(np.float32)).astype(np.float64)
    print("pacmap done")

    # proto2 'Lab' mode: c1 -> L, c2/c3 -> hue plane, rank-equalized, gamut-shrunk
    c = np.stack([equalize(E[:, k]) for k in range(3)], 1)
    L = 0.60 + 0.20 * c[:, 0]; a = 0.20 * c[:, 1]; b = 0.20 * c[:, 2]
    for _ in range(10):
        r, g, b2 = oklab_to_srgb(L, a, b)
        bad = (r < 0) | (r > 1) | (g < 0) | (g > 1) | (b2 < 0) | (b2 > 1)
        if not bad.any():
            break
        a[bad] *= 0.88; b[bad] *= 0.88
    rgb = np.stack([np.clip(srgb_encode(np.clip(ch, 0, 1)), 0, 1) * 255
                    for ch in oklab_to_srgb(L, a, b)], 1).astype(np.uint8)

    # block centers; keep CH only (border contract)
    oc = np.flatnonzero(obs)
    lon_c = lon0 + (oc % nx + 0.5) * CLON
    lat_c = lat0 + (oc // nx + 0.5) * CLAT
    import geopandas as gpd
    import shapely
    geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    shapely.prepare(geom)
    keep = shapely.contains_xy(geom, lon_c, lat_c)
    nk = int(keep.sum())
    print(f"inside CH: {nk:,} / {nobs:,}")

    # local dimension: bilinear sample of the kriged grid (NaN-filled by nearest first)
    W, S, E_, N = meta["bounds"]
    gnx, gny = meta["nx"], meta["ny"]
    grid = np.frombuffer((DATA_DIR / "field3d_height.bin").read_bytes(),
                         np.float32).reshape(gny, gnx)
    bad = ~np.isfinite(grid)
    _, (fy, fx) = distance_transform_edt(bad, return_indices=True)
    gfill = grid[fy, fx]
    sx = (lon_c[keep] - W) / (E_ - W) * gnx - 0.5
    sy = (N - lat_c[keep]) / (N - S) * gny - 0.5
    dim = map_coordinates(gfill, [sy, sx], order=1, mode="nearest").astype(np.float32)

    # robust per-axis z over CH blocks (the hover/profile statistic, plate-consistent)
    Zk = Z[keep]
    med = np.median(Zk, 0)
    mad = np.median(np.abs(Zk - med), 0) * 1.4826 + 1e-9
    prof = np.clip(np.round((Zk - med) / mad * ZQ), -127, 127).astype(np.int8)

    x_km = ((lon_c[keep] - W) * 111.320 * np.cos(np.radians(46.8))).astype(np.float32)
    y_km = ((lat_c[keep] - S) * 110.540).astype(np.float32)

    out = DATA_DIR / "field3d_points.bin"
    with out.open("wb") as f:
        f.write(b"F3P1")
        f.write(np.uint32(nk).tobytes())
        f.write(x_km.tobytes()); f.write(y_km.tobytes()); f.write(dim.tobytes())
        f.write(rgb[keep].tobytes()); f.write(prof.tobytes())
    print(f"wrote {out.name}  ({out.stat().st_size/1e6:.2f} MB)")

    for k in ("texture", "color", "color_note"):
        meta.pop(k, None)
    meta["points"] = {
        "n": nk, "block_deg": [CLON, CLAT], "zq": ZQ,
        "color": "3-comp PaCMAP (random_state 0, fit on all observed blocks) -> Oklab, "
                 "proto2_pacmap_Lab mapping",
        "profile": "per-axis robust z (median/MAD over CH blocks) of the smoothed "
                   "standardized 32-axis block field, int8 at 1/32 sigma",
        "dim": "bilinear sample of the kriged rank90@n1000 grid",
    }
    (DATA_DIR / "field3d_meta.json").write_text(json.dumps(meta))
    print("dim sampled range:", float(np.nanmin(dim)), "-", float(np.nanmax(dim)))


if __name__ == "__main__":
    main()
