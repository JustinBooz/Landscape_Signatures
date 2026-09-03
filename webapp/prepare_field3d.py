#!/usr/bin/env python3
"""Local-dimension height grid for the 3D signature-field view (field3d.html).

Height = local intrinsic dimension (matched-n rank-90 @ n=1000 from the h3-r7
unit-geometry battery, r6 fallback where r7 is sparse), kriged onto a ~0.5 km grid
with the same ordinary-kriging routine as the 2D plate and masked to CH via the
plate's own alpha (border contract). Emits into webapp/data/:
    field3d_height.bin    float32 ny*nx, row 0 = north, NaN outside CH
    field3d_meta.json     grid dims, km extents, robust value range, provenance notes
The point-cloud payload consumes this grid: run prepare_field3d_points.py after.
"""
import json
import struct
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from prepare_data import DATA_DIR, OUT_DIR, _krige_fill, _lonlat_to_m

NX = 720
METRIC = "rank90_n1000"

Image.MAX_IMAGE_PIXELS = None


def hex_centers(units) -> np.ndarray:
    def to_cell(u):  # unit keys may be h3 hex strings OR decimal uint64 (as str/int)
        if isinstance(u, str) and not u.isdigit():
            return u
        return h3.int_to_str(int(u))
    lat, lon = zip(*(h3.cell_to_latlng(to_cell(u)) for u in units))
    return np.asarray(lon, float), np.asarray(lat, float)


def main() -> None:
    rng = np.random.default_rng(0)
    W, S, E, N = json.load((DATA_DIR / "raster_meta.json").open())["bounds"]
    x_km = (E - W) * 111.320 * np.cos(np.radians(46.8))
    y_km = (N - S) * 110.540
    ny = int(round(NX * y_km / x_km))
    print(f"grid {NX} x {ny}  ({x_km:.0f} x {y_km:.0f} km, {x_km/NX*1000:.0f} m/cell)")

    # support: r7 hexes + r6 fallback where no r7 within 3 km (mirrors the 2D plate)
    t7 = pd.read_parquet(OUT_DIR / "ws1_unit_geometry_r7.parquet")
    t7 = t7[(t7.level == "h3_r7") & t7[METRIC].notna()]
    lon7, lat7 = hex_centers(t7.unit)
    xy7, v7 = _lonlat_to_m(lon7, lat7), t7[METRIC].to_numpy(float)
    gg = pd.read_parquet(OUT_DIR / "ws1_unit_geometry.parquet")
    gg = gg[(gg.level == "h3_r6") & gg.get(METRIC, pd.Series(dtype=float)).notna()]
    if len(gg):
        lon6, lat6 = hex_centers(gg.unit)
        xy6, v6 = _lonlat_to_m(lon6, lat6), gg[METRIC].to_numpy(float)
        far = cKDTree(xy7).query(xy6, k=1)[0] > 3000.0
        sup_xy, sup_v = np.vstack([xy7, xy6[far]]), np.concatenate([v7, v6[far]])
        print(f"support: r7 x{len(v7)} + r6 fallback x{int(far.sum())}")
    else:
        sup_xy, sup_v = xy7, v7
        print(f"support: r7 x{len(v7)} (no r6 {METRIC})")

    # CH mask: downsample the 2D plate's alpha channel (the border contract as shipped)
    alpha = np.asarray(Image.open(DATA_DIR / "hr_localid.png").split()[-1], float)
    mask = np.asarray(Image.fromarray(alpha).resize((NX, ny), Image.BILINEAR)) > 127

    jj, ii = np.meshgrid(np.arange(NX), np.arange(ny))
    lon = W + (jj + 0.5) * (E - W) / NX
    lat = N - (ii + 0.5) * (N - S) / ny          # row 0 = north
    pred_xy = _lonlat_to_m(lon[mask], lat[mask])
    val = np.full((ny, NX), np.nan, np.float32)
    val[mask] = _krige_fill(pred_xy, sup_xy, sup_v, rng, k=24, label=":field3d")

    fin = np.isfinite(val)
    sm = gaussian_filter(np.where(fin, val, 0.0), 1.2) / \
        np.maximum(gaussian_filter(fin.astype(float), 1.2), 1e-9)
    val = np.where(fin, sm, np.nan).astype(np.float32)

    (DATA_DIR / "field3d_height.bin").write_bytes(val.tobytes())
    inside = val[np.isfinite(val)]
    vmin, vmax = np.percentile(inside, [2, 98])

    meta = {
        "nx": NX, "ny": ny, "bounds": [W, S, E, N],
        "x_km": round(x_km, 2), "y_km": round(y_km, 2),
        "vmin": round(float(vmin), 2), "vmax": round(float(vmax), 2),
        "vmed": round(float(np.median(inside)), 2),
        "metric": METRIC,
        "support": f"h3-r7 x{len(v7)} + r6 fallback @ {METRIC} (matched-n)",
        "height_note": ("local intrinsic dimension: components to reach 90% variance "
                        "at a matched sample of 1,000 frames per hex"),
    }
    (DATA_DIR / "field3d_meta.json").write_text(json.dumps(meta))
    for f in ("field3d_height.bin", "field3d_meta.json"):
        print(f"wrote {f}  ({(DATA_DIR / f).stat().st_size/1e6:.2f} MB)")
    print(f"height range (p2-p98): {vmin:.1f} - {vmax:.1f}  median {np.median(inside):.1f}")
    print("NOTE: rerun prepare_field3d_points.py after this (it consumes the grid + meta)")


if __name__ == "__main__":
    main()
