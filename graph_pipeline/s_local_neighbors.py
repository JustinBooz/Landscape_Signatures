"""s_local_neighbors.py — "nearest visual neighbors" per place (7B native4096).

The finest-grained, fully-continuum view: describe a place not by a pole or a bin
but by the ACTUAL images most visually similar to it (the s04 raw-embedding kNN),
and how geographically near/far those neighbors are. Directly answers "how does
this place differ from its neighbours" — the structure global axes wash out.

Reads the existing per-image kNN (neighbors_k{K}_native4096.npy from s04); resolves
neighbor rows -> coords + image_id from the manifest. Anchors default to the 116
community medoids (+ optional spatial sample). Light (no embedding compute, no GPU).
`--smoke` runs a handful of anchors. Output -> outputs/local_neighbors.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MANIFEST = OUT / "manifest.parquet"
SUMMARY = OUT / "cluster_signatures_summary.parquet"
LEIDEN = OUT / "leiden_native4096_k100_snn_jaccard_res100_seed0.npy"
N_ROWS = 7_215_142


def log(m):
    print(f"[local_nn] {m}", flush=True)


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1); dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=100, help="which s04 kNN to read (50/100/200)")
    ap.add_argument("--n-neighbors", type=int, default=14, help="neighbors to keep per anchor")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    knn_path = OUT / f"neighbors_k{a.k}_native4096.npy"
    if not (knn_path.exists() and MANIFEST.exists()):
        log(f"missing inputs ({knn_path.name} / manifest) — skip"); return

    import pyarrow.parquet as pq
    mt = pq.read_table(MANIFEST, columns=["lat", "lon", "image_id"])
    lat = np.asarray(mt.column(0), float)
    lon = np.asarray(mt.column(1), float)
    image_id = mt.column(2).to_pylist()

    # anchors = community medoids
    anchors = []
    if SUMMARY.exists():
        s = pq.read_table(SUMMARY, columns=["cluster_id", "medoid_global_index"]).to_pandas()
        s = s.dropna(subset=["medoid_global_index"])
        anchors = [(int(r.cluster_id), int(r.medoid_global_index)) for r in s.itertuples()]
    if a.smoke:
        anchors = anchors[:5]
    log(f"reading kNN (mmap) for {len(anchors)} anchors ...")

    knn = np.load(knn_path, mmap_mode="r")  # (N, k) neighbor global indices
    log(f"kNN shape {knn.shape} dtype {knn.dtype}")

    out = []
    for cid, gid in anchors:
        if gid < 0 or gid >= knn.shape[0]:
            continue
        neigh = np.asarray(knn[gid][: a.n_neighbors], dtype=np.int64)
        neigh = neigh[(neigh >= 0) & (neigh < N_ROWS) & (neigh != gid)]
        rows = []
        for nb in neigh:
            dkm = float(_haversine_km(lat[gid], lon[gid], lat[nb], lon[nb])) if np.isfinite(lat[gid]) and np.isfinite(lat[nb]) else None
            rows.append({"gid": int(nb), "image_id": image_id[nb],
                         "lat": round(float(lat[nb]), 5) if np.isfinite(lat[nb]) else None,
                         "lon": round(float(lon[nb]), 5) if np.isfinite(lon[nb]) else None,
                         "geo_km": round(dkm, 2) if dkm is not None else None})
        geo = [r["geo_km"] for r in rows if r["geo_km"] is not None]
        out.append({
            "cluster_id": cid, "anchor_gid": gid, "anchor_image_id": image_id[gid],
            "anchor_lat": round(float(lat[gid]), 5) if np.isfinite(lat[gid]) else None,
            "anchor_lon": round(float(lon[gid]), 5) if np.isfinite(lon[gid]) else None,
            "neighbor_geo_spread_km": round(float(np.median(geo)), 2) if geo else None,
            "neighbors": rows,
        })

    payload = {"k": a.k, "n_anchors": len(out), "n_neighbors": a.n_neighbors,
               "note": "Per-place nearest VISUAL neighbors (raw native4096 kNN); "
                       "tight geo spread = locally distinctive, wide = visually generic.",
               "anchors": out}
    op = OUT / "local_neighbors.json"
    json.dump(payload, op.open("w"))
    log(f"wrote {op.name}: {len(out)} anchors, {a.n_neighbors} neighbors each "
        f"({op.stat().st_size/1024:.0f} kB)")


if __name__ == "__main__":
    main()
