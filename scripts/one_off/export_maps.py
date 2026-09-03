#!/usr/bin/env python3
"""Consolidate every atlas map layer onto ONE common georeferenced grid -> maps/.

Target grid (the finest raster family, hr): 5600 x 3584 px, WGS84 (EPSG:4326),
cell 0.0008 x 0.00055 deg, row 0 = north, extent
    [5.96917, 45.82058, 5.96917 + 5600*0.0008, 45.82058 + 3584*0.00055].

Sources honor their OWN build extents (three conventions, from the producer code):
  fine-ceil  3734x2464  export_rasters      extent [W, S, W+3734*0.0012, S+2464*0.0008]
  rm-exact   3734x2464  export_archetypes / build_webapp_subspace_mosaics
                                            extent [W, S, E, N] (raster_meta bounds)
  hr-ceil    5600x3584  export_hr_fields    == target grid (passthrough)
Rasters are resampled NEAREST (color-exact, categorical-safe). Point layers are
rasterized directly from webapp/data/points.bin (v3); the Swiss Manifold blocks are
filled as their true ~300 m cells from webapp/data/field3d_points.bin.
Each PNG gets a .pgw world file + .prj so GIS loads everything registered.
"""
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "webapp" / "data"
OUT = ROOT / "maps"
Image.MAX_IMAGE_PIXELS = None

rm = json.load((DATA / "raster_meta.json").open())
W, S, E, N = rm["bounds"]
TCLON, TCLAT = 0.0008, 0.00055
TW, TH = 5600, 3584
TE, TN = W + TW * TCLON, S + TH * TCLAT           # target extent (== hr grid)

FINE_CEIL = (W, S, W + 3734 * 0.0012, S + 2464 * 0.0008)
RM_EXACT = (W, S, E, N)

RASTERS = [  # out name, source png, source extent
    ("rate_of_change.png", "grad_edges.png", FINE_CEIL),
    ("local_dimension.png", "hr_localid.png", None),          # passthrough
    ("community_mosaic.png", "grad_community_distinct.png", FINE_CEIL),
    ("communities_by_gradient.png", "grad_community.png", FINE_CEIL),
    ("archetype_mosaic.png", "grad_archetype.png", RM_EXACT),
    ("architectural_style.png", "arch_style.png", RM_EXACT),
    ("vegetation_field.png", "veg_field.png", RM_EXACT),
] + [(f"axes/axis_{i:02d}.png", f"grad_axis_{i:02d}.png", FINE_CEIL) for i in range(1, 33)] \
  + [(f"ica/ica_{i:02d}.png", f"grad_ica_{i:02d}.png", FINE_CEIL) for i in range(1, 33)]

WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
       'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')


def sidecars(png: Path) -> None:
    png.with_suffix(".pgw").write_text(
        f"{TCLON:.10f}\n0.0\n0.0\n{-TCLAT:.10f}\n"
        f"{W + TCLON/2:.10f}\n{TN - TCLAT/2:.10f}\n")
    png.with_suffix(".prj").write_text(WKT)


def save(name: str, arr: np.ndarray) -> None:
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGBA").save(p, optimize=True)
    sidecars(p)
    print(f"  {name}  ({p.stat().st_size/1e6:.1f} MB)")


def resample(src: np.ndarray, ext) -> np.ndarray:
    sW, sS, sE, sN = ext
    sh, sw = src.shape[:2]
    sclon, sclat = (sE - sW) / sw, (sN - sS) / sh
    lon = W + (np.arange(TW) + 0.5) * TCLON
    lat = TN - (np.arange(TH) + 0.5) * TCLAT
    jx = np.clip(((lon - sW) / sclon).astype(np.int64), 0, sw - 1)
    iy = np.clip(((sN - lat) / sclat).astype(np.int64), 0, sh - 1)
    return src[np.ix_(iy, jx)]


def px_of(lon, lat):
    x = ((lon - W) / TCLON).astype(np.int64)
    y = ((TN - lat) / TCLAT).astype(np.int64)
    ok = (x >= 0) & (x < TW) & (y >= 0) & (y < TH)
    return x[ok], y[ok], ok


def palette_rgb(K: int) -> np.ndarray:
    import colorsys
    out = np.zeros((K, 3), np.uint8)
    for i in range(K):
        h = (((i * 47) + 17) % 360) / 360.0
        l = 0.62 if i % 2 else 0.55
        r, g, b = colorsys.hls_to_rgb(h, l, 0.7)
        out[i] = [int(r * 255), int(g * 255), int(b * 255)]
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)

    print("[rasters]")
    for name, src_png, ext in RASTERS:
        src = np.asarray(Image.open(DATA / src_png).convert("RGBA"))
        save(name, src if ext is None else resample(src, ext))

    print("[points]")
    raw = (DATA / "points.bin").read_bytes()
    assert raw[:4] == b"PTS1"
    ver, n, use16 = struct.unpack("<III", raw[4:16])
    o = 16
    lat = np.frombuffer(raw, np.float32, n, o); o += 4 * n
    lon = np.frombuffer(raw, np.float32, n, o); o += 4 * n
    cid = np.frombuffer(raw, np.uint16 if use16 else np.uint8, n, o); o += (2 if use16 else 1) * n
    arch = np.frombuffer(raw, np.uint8, n, o); o += n
    locq = np.frombuffer(raw, np.uint8, n, o)
    x, y, ok = px_of(np.asarray(lon, float), np.asarray(lat, float))
    pal = palette_rgb(256)

    img = np.zeros((TH, TW, 4), np.uint8)
    img[y, x] = [255, 255, 255, 235]
    save("sampling_locations.png", img)

    from matplotlib import cm
    lut = (np.asarray(cm.viridis(np.linspace(0, 1, 255))) * 255).astype(np.uint8)
    img = np.zeros((TH, TW, 4), np.uint8)
    lq = locq[ok]
    m = lq > 0
    img[y[m], x[m], :3] = lut[lq[m] - 1, :3]
    img[y[m], x[m], 3] = 170
    save("localizability.png", img)

    img = np.zeros((TH, TW, 4), np.uint8)
    img[y, x, :3] = pal[np.asarray(cid[ok], int) % 256]
    img[y, x, 3] = 220
    save("community_points.png", img)

    img = np.zeros((TH, TW, 4), np.uint8)
    img[y, x, :3] = pal[np.asarray(arch[ok], int) % 256]
    img[y, x, 3] = 220
    save("archetype_points.png", img)

    print("[manifold blocks]")
    raw = (DATA / "field3d_points.bin").read_bytes()
    assert raw[:4] == b"F3P1"
    nb = struct.unpack("<I", raw[4:8])[0]
    o = 8
    xs = np.frombuffer(raw, np.float32, nb, o); o += 4 * nb
    ys = np.frombuffer(raw, np.float32, nb, o); o += 4 * nb
    o += 4 * nb
    rgb = np.frombuffer(raw, np.uint8, 3 * nb, o).reshape(nb, 3)
    kx = 111.320 * np.cos(np.radians(46.8)); ky = 110.540
    blon = W + xs / kx; blat = S + ys / ky                     # block centers
    BCLON, BCLAT = 0.004, 0.00275                              # block cell size
    x0 = np.round((blon - BCLON / 2 - W) / TCLON).astype(np.int64)
    y0 = np.round((TN - (blat + BCLAT / 2)) / TCLAT).astype(np.int64)
    pw, phh = int(round(BCLON / TCLON)), int(round(BCLAT / TCLAT))
    img = np.zeros((TH, TW, 4), np.uint8)
    for dy in range(phh):
        yy = np.clip(y0 + dy, 0, TH - 1)
        for dx in range(pw):
            xx = np.clip(x0 + dx, 0, TW - 1)
            img[yy, xx, :3] = rgb
            img[yy, xx, 3] = 255
    save("manifold_2d.png", img)

    print("[border]")
    import geopandas as gpd
    import shapely
    geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    bnd = shapely.segmentize(shapely.boundary(geom), 0.0002)
    img = np.zeros((TH, TW, 4), np.uint8)
    geoms = getattr(bnd, "geoms", [bnd])
    for line in geoms:
        c = np.asarray(line.coords)
        x, y, _ = px_of(c[:, 0], c[:, 1])
        for ddx in (0, 1):
            for ddy in (0, 1):
                img[np.clip(y + ddy, 0, TH - 1), np.clip(x + ddx, 0, TW - 1)] = [255, 255, 255, 230]
    save("border_ch.png", img)

    reg = {
        "crs": "EPSG:4326", "size_px": [TW, TH], "cell_deg": [TCLON, TCLAT],
        "extent_wsen": [W, S, TE, TN], "row0": "north",
        "note": ("all layers share this exact grid; sources were resampled nearest "
                 "honoring their own build extents (fine-ceil / rm-exact / hr)"),
        "excluded": ["hr_signature.png (kriged signature plate, retired from the atlas)",
                      "grad_loc.png (legacy raster; localizability ships per-point)"],
    }
    (OUT / "registration.json").write_text(json.dumps(reg, indent=1))
    print("wrote registration.json")


if __name__ == "__main__":
    main()
