#!/usr/bin/env python
"""Mapillary Graph API camera_type/make/model probe.

WHY: two "clean" claims in the v2 plan were never measured.
  1. `mapillary_sequence` (21% of v1, re-extracted wholesale by D6) is justified as
     "native perspective frames, already clean" — never audited. Mapillary sequences
     are USER-CONTRIBUTED (GoPro / action-cam / fisheye / phone).
  2. The WS-C expansion (~6.84M, >50% of v2) is gated on O9's device-stratified
     fisheye audit, which is NOT EXECUTABLE because `mapillary_census.py` never
     captured camera_type/make/model (audit V2-18).

Both are answered by the SAME endpoint: the Graph API exposes `camera_type`
(perspective|fisheye|equirectangular|spherical) + make/model per image id.

KEY ENABLER (verified 2026-07-15): for v1 `mapillary_sequence` rows the manifest
`pano_id` is literally `{img1_image_id}_{img2_image_id}` — BOTH halves are live
Mapillary image ids, and partA's Graph geometry matches the manifest lat/lon
exactly. So v1 seq frames carry ground-truth camera metadata; we do not have to
infer device from pixels.

POLITENESS: the v2 campaign is hitting Mapillary RIGHT NOW on the pano lane. This
probe uses the BATCH endpoint (`/images?image_ids=...`, up to --batch ids per
request) and a hard global rate cap (default 2 req/s), so a 20k-id sample costs
~200 requests / ~3 min of wall clock at 100 ids/s. Resumable: re-running skips ids
already in the cache parquet.

TOKEN: env MAPILLARY_TOKEN -> .env -> the literal embedded in
scripts/archive_ingestion/mapillary_census.py (the same resolution order
reproject_fix.py uses). NEVER printed or written to any artifact.

Usage:
  python mapillary_camera_probe.py --pool expansion --n 20000
  python mapillary_camera_probe.py --pool v1seq     --n 20000
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = "/home/jubooz/landscape_signatures"
QC_DIR = os.path.join(ROOT, "graph_pipeline", "outputs", "qc")
MANIFEST = os.path.join(ROOT, "graph_pipeline", "outputs", "manifest.parquet")
CENSUS = os.path.join(ROOT, "graph_pipeline", "outputs",
                      "mapillary_offroad_census", "census_images.parquet")
SEED = 0
FIELDS = "id,camera_type,make,model,captured_at,is_pano,height,width"


def log(m):
    print(f"[camera_probe] {m}", flush=True)


def _token():
    """env -> .env -> repo literal. Returns the token; never log it."""
    t = os.environ.get("MAPILLARY_TOKEN")
    if t:
        return t.strip()
    envf = os.path.join(ROOT, ".env")
    if os.path.exists(envf):
        for line in open(envf):
            if line.startswith("MAPILLARY_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    src = os.path.join(ROOT, "scripts", "archive_ingestion", "mapillary_census.py")
    m = re.search(r'MAPILLARY_TOKEN\s*=\s*"([^"]+)"', open(src).read())
    if m:
        return m.group(1)
    sys.exit("no MAPILLARY_TOKEN in env, .env, or mapillary_census.py")


# ------------------------------- pools -------------------------------------- #
def pool_v1seq(n, rng):
    """v1 mapillary_sequence frames -> (image_id, stratifier) sample.

    One id per manifest ROW: image_type img1 -> pano_id partA, img2 -> partB
    (verified: partA geometry == manifest lat/lon)."""
    m = pd.read_parquet(MANIFEST, columns=["source", "pano_id", "image_type",
                                           "capture_date", "is_ugc",
                                           "global_index"])
    s = m[m.source == "mapillary_sequence"]
    log(f"v1seq population: {len(s):,} rows")
    idx = rng.choice(len(s), size=min(n, len(s)), replace=False)
    s = s.iloc[np.sort(idx)].copy()
    parts = s.pano_id.str.split("_", n=1, expand=True)
    s["image_id"] = np.where(s.image_type.to_numpy() == "img1",
                             parts[0].to_numpy(), parts[1].to_numpy())
    # capture_date is epoch millis (string) in the manifest
    cd = pd.to_numeric(s.capture_date, errors="coerce")
    s["era"] = pd.to_datetime(cd, unit="ms", errors="coerce").dt.year
    return s[["image_id", "global_index", "era", "is_ugc"]].reset_index(drop=True)


def pool_expansion(n, rng):
    """WS-C expansion pool: census inside-CH, is_pano EXCLUDED (the D7 policy,
    ~6.84M). We also carry a small is_pano=True sample for contrast."""
    c = pd.read_parquet(CENSUS, columns=["id", "is_pano", "inside_ch",
                                         "captured_at", "quality_score",
                                         "foot", "creator_id",
                                         "organization_id", "sequence_id"])
    c = c[c.inside_ch]
    pool = c[~c.is_pano]
    log(f"expansion pool (inside_ch & ~is_pano): {len(pool):,} "
        f"(excluded panos: {int(c.is_pano.sum()):,})")
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    s = pool.iloc[np.sort(idx)].copy()
    s["image_id"] = s.id.astype(str)
    s["era"] = pd.to_datetime(s.captured_at, unit="ms", errors="coerce").dt.year
    return s[["image_id", "era", "quality_score", "foot", "creator_id",
              "organization_id", "sequence_id"]].reset_index(drop=True)


# ------------------------------ fetching ------------------------------------ #
def fetch_batch(ids, tok, timeout=30, retries=3):
    url = "https://graph.mapillary.com/images?" + urllib.parse.urlencode(
        {"image_ids": ",".join(ids), "fields": FIELDS, "access_token": tok})
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r).get("data", [])
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and a < retries - 1:
                time.sleep(2 ** a * 3)
                continue
            return [{"__error__": f"HTTP {e.code}"}]
        except Exception as e:
            if a < retries - 1:
                time.sleep(2 ** a * 2)
                continue
            return [{"__error__": str(e)[:120]}]
    return [{"__error__": "retries exhausted"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["v1seq", "expansion"], required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rps", type=float, default=2.0,
                    help="max requests/s (the live campaign shares this API)")
    a = ap.parse_args()

    os.makedirs(QC_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tok = _token()
    log("token resolved (value withheld)")

    sample = (pool_v1seq if a.pool == "v1seq" else pool_expansion)(a.n, rng)
    out_p = os.path.join(QC_DIR, f"camera_probe_{a.pool}.parquet")
    have = pd.read_parquet(out_p) if os.path.exists(out_p) else None
    done = set(have.image_id.astype(str)) if have is not None else set()
    todo = [i for i in sample.image_id.astype(str) if i not in done]
    log(f"{a.pool}: {len(sample):,} sampled · {len(done):,} cached · "
        f"{len(todo):,} to fetch · batch {a.batch} @ <={a.rps} req/s")

    rows, min_gap, t_last, n_err = [], 1.0 / a.rps, 0.0, 0
    for bi in range(0, len(todo), a.batch):
        chunk = todo[bi:bi + a.batch]
        dt = time.time() - t_last
        if dt < min_gap:
            time.sleep(min_gap - dt)
        t_last = time.time()
        data = fetch_batch(chunk, tok)
        if data and "__error__" in data[0]:
            n_err += 1
            log(f"  batch {bi // a.batch}: {data[0]['__error__']}")
            continue
        rows.extend(data)
        if (bi // a.batch) % 20 == 0:
            log(f"  {bi + len(chunk):,}/{len(todo):,} ids · {len(rows):,} returned")

    new = pd.DataFrame(rows)
    if not new.empty:
        new["image_id"] = new["id"].astype(str)
        new = new.drop(columns=["id"])
        out = pd.concat([have, new], ignore_index=True) if have is not None else new
        out = out.drop_duplicates("image_id")
        out.to_parquet(out_p + ".tmp", index=False)
        os.replace(out_p + ".tmp", out_p)
        log(f"{len(out):,} rows -> {out_p} (errors: {n_err} batches)")
    else:
        out = have
        log(f"nothing new fetched (errors: {n_err} batches)")

    if out is None or out.empty:
        return
    # merge stratifiers back for the report
    merged = sample.merge(out, on="image_id", how="inner")
    merged.to_parquet(os.path.join(QC_DIR, f"camera_probe_{a.pool}_merged.parquet"),
                      index=False)
    ct = merged.camera_type.fillna("<null>").value_counts()
    log(f"--- {a.pool}: camera_type mix (n={len(merged):,}, "
        f"resolved {len(merged) / max(len(sample), 1):.1%}) ---")
    for k, v in ct.items():
        log(f"  {k:20s} {v:8,d}  {v / len(merged):7.2%}")


if __name__ == "__main__":
    main()
