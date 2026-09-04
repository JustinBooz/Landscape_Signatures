"""Neuchâtel SITN LiDAR 2022 (best-density source, 120–135 pts/m²) — Euler CPU job (user ruling
2026-09-04: use Euler wherever it raises spatial data quality).

Source: static STAC `https://sitn.ne.ch/services/stac/ne/lidar2022/pointcloud/collection.json` —
3,221 items, one COPC LAZ per 500 m tile named `lidar2022_<E>_<N>.copc.laz` (LV95 lower-left corner,
metres), ~106 MB each (~340 GB), EPSG:2056, item properties carry pc:count / pc:density / datetime.
Licence: SITN conditions d'utilisation (registry: open) — attribution to be confirmed by the user.

Per 1-km corpus tile (out/tiles.parquet, region filter): download the four 500 m COPC tiles that
cover it into <root>/cantonal/ne_lidar2022/<tx>-<ty>/, resumable; write provenance.json (source id,
year, item ids, pc:count, pc:density, datetime, sha1, class histogram + point format from a
1 M-point header sample). No thinning here — the spatial contract thins at read time or in the
pre-cut step, never in the raw asset. Idempotent per tile.

Usage: python fetch_ne.py --region 252-119 [--root out] [--tiles 2523-1197,...]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
_argv = sys.argv; sys.argv = sys.argv[:1]
from fetch_pilot_data import download  # noqa: E402
sys.argv = _argv

COLL = "https://sitn.ne.ch/services/stac/ne/lidar2022/pointcloud/collection.json"
SRC_ID = "ne_lidar2022"


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def catalog(cache):
    """{(E, N) lower-left metres: item json href} from the static collection."""
    if os.path.exists(cache):
        return {tuple(map(int, k.split("_"))): v for k, v in json.load(open(cache)).items()}
    d = requests.get(COLL, timeout=60).json()
    out = {}
    for l in d["links"]:
        if l.get("rel") != "item":
            continue
        name = os.path.basename(l["href"])          # lidar2022_2523000_1197000.copc.laz.json
        m = re.search(r"_(\d{7})_(\d{7})", name)
        if not m:
            continue
        out[(int(m.group(1)), int(m.group(2)))] = l["href"]
    json.dump({f"{k[0]}_{k[1]}": v for k, v in out.items()}, open(cache, "w"))
    return out


def class_hist(path, n=1_000_000):
    import laspy
    with laspy.open(path) as f:
        pts = next(f.chunk_iterator(n))
        cls = np.asarray(pts.classification)
        h = np.bincount(cls.astype(np.int64), minlength=64)[:64]
        return dict(point_format=int(f.header.point_format.id), n_points=int(f.header.point_count),
                    sample=int(cls.size), class_hist={int(i): int(c) for i, c in enumerate(h) if c})


def fetch_tile(tx, ty, cat, root):
    out = os.path.join(root, "cantonal", SRC_ID, f"{tx}-{ty}")
    prov = os.path.join(out, "provenance.json")
    if os.path.exists(prov):
        return "skip"
    os.makedirs(out, exist_ok=True)
    recs = []
    for e in (tx * 1000, tx * 1000 + 500):
        for n in (ty * 1000, ty * 1000 + 500):
            href = cat.get((e, n))
            if href is None:
                recs.append(dict(e=e, n=n, status="absent")); continue
            it = requests.get(href, timeout=60).json()
            a = next(v for k, v in it["assets"].items() if k.endswith(".copc.laz"))
            dest = Path(out) / os.path.basename(a["href"])
            r = download(a["href"], dest)
            rec = dict(e=e, n=n, item=it["id"], href=a["href"], file=dest.name, status=r["status"],
                       bytes=a.get("file:size"), pc_count=it["properties"].get("pc:count"),
                       pc_density=it["properties"].get("pc:density"), datetime=it["properties"].get("datetime"))
            if r["status"] in ("have", "downloaded"):
                rec["sha1"] = sha1(dest); rec.update(class_hist(str(dest)))
            recs.append(rec)
    json.dump(dict(source_id=SRC_ID, provider="SITN Neuchâtel", year=2022, tile=f"{tx}-{ty}", crs="EPSG:2056",
                   licence="SITN conditions d'utilisation (open per registry; attribution to confirm)",
                   thinning="none", noise_classes_removed=False, parts=recs, built=time.strftime("%FT%T")),
              open(prov, "w"), indent=1)
    return "ok" if all(r["status"] in ("have", "downloaded", "absent") for r in recs) else "partial"


def main(a):
    tiles = pd.read_parquet(os.path.join(HERE, "out", "tiles.parquet"))
    if a.tiles:
        want = [tuple(map(int, t.split("-"))) for t in a.tiles.split(",")]
    else:
        want = [(int(t.tx), int(t.ty)) for t in tiles[tiles.region_id == a.region].itertuples()]
    cat = catalog(os.path.join(a.root, "cantonal", f"{SRC_ID}_catalog.json"))
    want = [t for t in want if any((t[0] * 1000 + de, t[1] * 1000 + dn) in cat for de in (0, 500) for dn in (0, 500))]
    print(f"[ne] {len(want)} corpus tiles covered by {SRC_ID} in {a.region or a.tiles}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(lambda t: fetch_tile(t[0], t[1], cat, a.root), want))
    print(f"[ne] {dict(zip(*np.unique(res, return_counts=True))) if res else {}} in {round(time.time() - t0)} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=None); ap.add_argument("--tiles", default=None)
    ap.add_argument("--root", default=os.path.join(HERE, "out")); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); os.makedirs(os.path.join(a.root, "cantonal"), exist_ok=True); main(a)
