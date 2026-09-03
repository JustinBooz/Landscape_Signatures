#!/usr/bin/env python3
"""Add the architecture-style and vegetation subspace fields to the webapp as
categorical mosaic layers (dominant cluster / fine cell), matching the existing
community & archetype mosaics (webapp/prepare_data.export_rasters). Writes two
PNGs into webapp/data/ and patches raster_meta.json['layers']. The app.js
STRUCT_LAYERS entries are added separately.

CPU-only, read-only pipeline inputs; the only writes are under webapp/data/.
"""
import json
import os

import numpy as np

from . import data as _data

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = f"{ROOT}/webapp/data"


def _palette_rgb(K):
    import colorsys
    out = np.zeros((K, 3), np.uint8)
    for i in range(K):
        h = (((i * 47) + 17) % 360) / 360.0
        l = 0.62 if i % 2 else 0.55
        r, g, b = colorsys.hls_to_rgb(h, l, 0.7)
        out[i] = [int(r * 255), int(g * 255), int(b * 255)]
    return out


def _labels(basis_file, k, cache, sample_n=300000, chunk=200000, seed=0):
    if os.path.exists(cache):
        return np.load(cache)
    from sklearn.cluster import MiniBatchKMeans
    B = np.load(f"{SUB}/{basis_file}").astype(np.float32)
    zmean = np.load(f"{SUB}/z_mean.npy").astype(np.float32)
    mm = _data.open_embedding_memmap(); N = mm.shape[0]
    samp = np.sort(np.random.default_rng(seed).choice(N, sample_n, replace=False))
    zs = np.ascontiguousarray(mm[samp]).astype(np.float32)
    zs /= np.clip(np.linalg.norm(zs, axis=1, keepdims=True), 1e-8, None)
    km = MiniBatchKMeans(k, random_state=seed, n_init=10, batch_size=4096).fit((zs - zmean) @ B)
    lab = np.empty(N, np.int16)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        z = np.ascontiguousarray(mm[s:e]).astype(np.float32)
        z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-8, None)
        lab[s:e] = km.predict((z - zmean) @ B).astype(np.int16)
    np.save(cache, lab)
    return lab


def main():
    import pyarrow.parquet as pq
    from PIL import Image

    rm = json.load(open(f"{WEB}/raster_meta.json"))
    lon0, lat0, lon1, lat1 = rm["bounds"]
    nx, ny = rm["nx"], rm["ny"]
    clon, clat = (lon1 - lon0) / nx, (lat1 - lat0) / ny

    mf = pq.read_table(f"{GP}/manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column("lat"), float); lon = np.asarray(mf.column("lon"), float)
    ix = np.clip(((lon - lon0) / clon).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / clat).astype(np.int64), 0, ny - 1)
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    cell = iy * nx + ix

    # official CH border mask (same as export_rasters)
    import shapely, geopandas as gpd
    geom = gpd.read_file(f"{ROOT}/geodata/switzerland.geojson").union_all()
    shapely.prepare(geom)
    XX, YY = np.meshgrid(lon0 + (np.arange(nx) + 0.5) * clon, lat0 + (np.arange(ny) + 0.5) * clat)
    chmask = shapely.contains_xy(geom, XX.ravel(), YY.ravel()).reshape(ny, nx)

    fields = [("arch_style", "B_arch_perp.npy", 12, f"{SUB}/arch_style_labels_k12.npy", "arch_style.png"),
              ("vegetation", "B_veg.npy", 8, f"{SUB}/veg_style_labels_k8.npy", "veg_field.png")]
    for key, basis, k, cache, png in fields:
        lab = _labels(basis, k, cache)
        counts = np.zeros((nx * ny, k), np.int32)
        np.add.at(counts, (cell[inb], lab[inb].astype(np.int64)), 1)
        total = counts.sum(1)
        maj = np.where(total > 0, counts.argmax(1), -1).reshape(ny, nx)
        fin = maj >= 0
        pal = _palette_rgb(k)
        rgba = np.zeros((ny, nx, 4), np.uint8)
        rgba[..., :3] = pal[np.clip(maj, 0, k - 1)]
        rgba[..., 3] = np.where(fin & chmask, 230, 0).astype(np.uint8)
        Image.fromarray(rgba[::-1], "RGBA").save(f"{WEB}/{png}")
        rm["layers"][key] = png
        print(f"[webmap] wrote {WEB}/{png} (k={k}, {int((fin & chmask).sum()):,} cells)", flush=True)

    json.dump(rm, open(f"{WEB}/raster_meta.json", "w"))
    print(f"[webmap] patched raster_meta.json layers: +arch_style +vegetation", flush=True)


if __name__ == "__main__":
    main()
