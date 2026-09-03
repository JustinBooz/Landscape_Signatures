#!/usr/bin/env python
"""
Mapillary off-major-road census (metadata only — no image downloads).

Enumerates every Mapillary image in Switzerland via the mly1_public vector
tiles (z14 `image` layer), computes each image's distance to three candidate
"major road network" class cuts from swissTLM3D (`tlm_strassen_strasse`,
`objektart`), anti-joins against the Mapillary image ids already in the
canonical manifest (`pano_id`), and writes a counts-matrix report:

    {cut A/B/C} x {distance threshold} x {all | not-already-ingested}
                x {every-frame | thinned (>=1 frame per 10 m per sequence)}

Outputs -> graph_pipeline/outputs/mapillary_offroad_census/
Stages are idempotent and resumable:

    conda run -n baukultur_vpr python scripts/archive_ingestion/mapillary_census.py \
        --stage all            # tiles -> fetch -> consolidate -> roaddist -> diff -> report

Long unattended runs go through the repo systemd pattern:
    systemd-run --user --unit=mly-census -p ManagedOOMPreference=avoid \
        --working-directory=/home/jubooz/landscape_signatures \
        /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
        scripts/archive_ingestion/mapillary_census.py --stage all
"""

import os

# Thread caps BEFORE numpy/shapely imports (repo convention: BLAS oversubscription
# segfaults under concurrent lanes).
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import asyncio
import glob
import json
import logging
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
OUT_DIR = os.path.join(REPO, "graph_pipeline/outputs/mapillary_offroad_census")
CHUNK_DIR = os.path.join(OUT_DIR, "census_chunks")
CH_GEOJSON = os.path.join(REPO, "geodata/switzerland.geojson")
TLM_GPKG = os.path.join(REPO, "geodata/SWISSTLM3D_2026_LV95_LN02.gpkg")
MANIFEST = os.path.join(REPO, "graph_pipeline/outputs/manifest.parquet")
GEODATA_ENRICHED = os.path.join(REPO, "graph_pipeline/outputs/geodata_enriched.parquet")

# Same client token the original scrape used (reconstruct_missing_shards.py:66).
MAPILLARY_TOKEN = os.environ["MAPILLARY_TOKEN"]  # from the gitignored .env — never hardcode (redacted 2026-09-03)|26306008275704753|47fb4220752c5a7685acd8a8e57020d7"
TILE_URL = ("https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{x}/{y}"
            f"?access_token={MAPILLARY_TOKEN}")
GRAPH_URL = "https://graph.mapillary.com"
Z = 14
FLUSH_TILES = 500          # tiles per parquet chunk / checkpoint
FETCH_CONCURRENCY = 12
REQUIRED_PROPS = {"id", "sequence_id", "captured_at", "is_pano"}

# swissTLM3D objektart class cuts (domain enumerated 2026-07-10; counts in the
# census plan). "Never excluded": 2m/1m Weg, Wegfragmente, Markierte Spur,
# Platz, Klettersteig, Faehre — those are the off-network capture targets.
CUT_A = {"Autobahn", "Autostrasse", "Ausfahrt", "Einfahrt", "Raststaette", "Autozug"}
CUT_B = CUT_A | {"10m Strasse", "8m Strasse", "6m Strasse"}
CUT_C = CUT_B | {"4m Strasse", "3m Strasse", "Verbindung", "Zufahrt", "Dienstzufahrt"}
CUTS = [("motorway", CUT_A), ("major", CUT_B), ("carroad", CUT_C)]
THRESHOLDS_M = [0, 10, 25, 50, 100]
THIN_SPACING_M = 10.0

log = logging.getLogger("mapillary_census")


def _setup_logging():
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    fh = logging.FileHandler(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "mapillary_census.log"))
    fh.setFormatter(fmt)
    log.addHandler(fh)


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.rename(tmp, path)


def _atomic_np_save(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.rename(tmp, path)


def _load_ch_geom():
    from shapely.geometry import shape
    with open(CH_GEOJSON) as f:
        gj = json.load(f)
    return shape(gj["features"][0]["geometry"])


# ---------------------------------------------------------------------------
# Stage 1: tiles — z14 tiles intersecting the CH polygon
# ---------------------------------------------------------------------------
def stage_tiles(force=False):
    out = os.path.join(OUT_DIR, "tiles.json")
    if os.path.exists(out) and not force:
        log.info("[tiles] %s exists — skip", out)
        return
    import mercantile
    from shapely.geometry import box
    from shapely.prepared import prep

    geom = _load_ch_geom()
    w, s, e, n = geom.bounds
    p = prep(geom)
    tiles = [(t.x, t.y) for t in mercantile.tiles(w, s, e, n, Z)
             if p.intersects(box(*mercantile.bounds(t)))]
    _atomic_json(out, tiles)
    log.info("[tiles] %d z%d tiles intersect CH", len(tiles), Z)


# ---------------------------------------------------------------------------
# Stage 2: fetch — download + decode vector tiles (checkpointed, resumable)
# ---------------------------------------------------------------------------
REC_COLUMNS = ["id", "lon", "lat", "captured_at", "sequence_id", "is_pano",
               "foot", "compass_angle", "creator_id", "organization_id",
               "quality_score", "tile_x", "tile_y"]


def _decode_tile(args):
    """Worker: decode one MVT body -> records. Runs in a ProcessPoolExecutor."""
    x, y, body = args
    import mapbox_vector_tile
    import mercantile
    out = {"x": x, "y": y, "error": None, "records": [], "props_seen": []}
    if not body:
        return out
    try:
        tile = mapbox_vector_tile.decode(body)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"decode: {exc}"
        return out
    layer = tile.get("image")
    if not layer:
        return out
    extent = layer.get("extent", 4096)
    b = mercantile.xy_bounds(mercantile.Tile(x, y, Z))
    R = 6378137.0
    props_seen = set()
    recs = []
    for feat in layer.get("features", []):
        props = feat.get("properties", {})
        if "id" not in props and feat.get("id") is not None:
            props = {**props, "id": feat["id"]}
        props_seen.update(props.keys())
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        if gtype == "Point":
            pts = [geom["coordinates"]]
        elif gtype == "MultiPoint":
            pts = geom["coordinates"]
        else:
            continue
        for coord in pts:
            px, py = float(coord[0]), float(coord[1])
            # mapbox_vector_tile decodes y-up (origin bottom-left) by default.
            mx = b.left + (px / extent) * (b.right - b.left)
            my = b.bottom + (py / extent) * (b.top - b.bottom)
            lon = math.degrees(mx / R)
            lat = math.degrees(2.0 * math.atan(math.exp(my / R)) - math.pi / 2.0)
            qs = props.get("quality_score")
            ca = props.get("compass_angle")
            recs.append((
                int(props.get("id", 0)),
                lon, lat,
                int(props.get("captured_at") or 0),
                str(props.get("sequence_id") or ""),
                bool(props.get("is_pano") or False),
                bool(props.get("foot") or False),
                float(ca) if ca is not None else float("nan"),
                int(props.get("creator_id") or -1),
                int(props.get("organization_id") or -1),
                float(qs) if qs is not None else float("nan"),
                x, y,
            ))
    out["records"] = recs
    out["props_seen"] = sorted(props_seen)
    return out


def _flush_chunk(buffer_records, chunk_idx):
    df = pd.DataFrame(buffer_records, columns=REC_COLUMNS)
    df = df.astype({
        "id": "int64", "lon": "float64", "lat": "float64",
        "captured_at": "int64", "sequence_id": "string", "is_pano": "bool",
        "foot": "bool", "compass_angle": "float32", "creator_id": "int64",
        "organization_id": "int64", "quality_score": "float32",
        "tile_x": "int32", "tile_y": "int32",
    })
    path = os.path.join(CHUNK_DIR, f"chunk_{chunk_idx:04d}.parquet")
    df.to_parquet(path + ".tmp", index=False)
    os.rename(path + ".tmp", path)
    return len(df)


async def _fetch_all(pending, done_set, limit=None):
    import aiohttp

    if limit is not None:
        pending = pending[:limit]
    sem = asyncio.Semaphore(FETCH_CONCURRENCY)
    pool = ProcessPoolExecutor(4)
    loop = asyncio.get_running_loop()
    failures = []
    prop_checked = 0
    buffer_records = []
    tiles_in_buffer = []
    chunk_idx = len(glob.glob(os.path.join(CHUNK_DIR, "chunk_*.parquet")))
    n_done = 0
    n_rows_total = 0
    t0 = time.time()

    async def fetch_one(session, x, y):
        async with sem:
            for attempt in range(4):
                try:
                    async with session.get(TILE_URL.format(x=x, y=y)) as r:
                        if r.status == 200:
                            return x, y, await r.read()
                        if r.status == 404:
                            return x, y, b""
                        if r.status in (401, 403):
                            raise RuntimeError(
                                f"Mapillary auth failure HTTP {r.status} — token invalid/expired")
                        if r.status in (429, 500, 502, 503, 504):
                            await asyncio.sleep((2 ** attempt) * (5 if r.status == 429 else 1))
                            continue
                        raise RuntimeError(f"HTTP {r.status}")
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    if attempt == 3:
                        raise RuntimeError(f"network: {exc}") from exc
                    await asyncio.sleep(2 ** attempt)
            raise RuntimeError("retries exhausted")

    def flush(force=False):
        nonlocal buffer_records, tiles_in_buffer, chunk_idx, n_rows_total
        if not tiles_in_buffer:
            return
        if not force and len(tiles_in_buffer) < FLUSH_TILES:
            return
        if buffer_records:
            n_rows_total += _flush_chunk(buffer_records, chunk_idx)
            chunk_idx += 1
        done_set.update(tiles_in_buffer)
        _atomic_json(os.path.join(OUT_DIR, "tiles_done.json"), sorted(done_set))
        buffer_records = []
        tiles_in_buffer = []

    timeout = aiohttp.ClientTimeout(total=90)
    conn = aiohttp.TCPConnector(limit=FETCH_CONCURRENCY)
    WINDOW = 1000  # bounded task windows: don't retain all tile bodies in memory
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
      for wstart in range(0, len(pending), WINDOW):
        tasks = [asyncio.ensure_future(fetch_one(session, x, y))
                 for x, y in pending[wstart:wstart + WINDOW]]
        for fut in asyncio.as_completed(tasks):
            try:
                x, y, body = await fut
            except RuntimeError as exc:
                if "auth failure" in str(exc):
                    for t in tasks:
                        t.cancel()
                    raise
                failures.append(str(exc))
                continue
            res = await loop.run_in_executor(pool, _decode_tile, (x, y, body))
            body = None
            if res["error"]:
                failures.append(f"tile {x}/{y}: {res['error']}")
                continue
            if res["records"]:
                if prop_checked < 100:
                    missing = REQUIRED_PROPS - set(res["props_seen"])
                    if missing:
                        raise RuntimeError(
                            f"tile {x}/{y} image layer lacks required properties {missing}; "
                            f"saw {res['props_seen']} — vector-tile schema changed, abort")
                    prop_checked += 1
                buffer_records.extend(res["records"])
            tiles_in_buffer.append((x, y))
            n_done += 1
            if n_done % FLUSH_TILES == 0:
                flush(force=False)
                rate = n_done / (time.time() - t0)
                log.info("[fetch] %d/%d tiles (%.1f/s), %d rows flushed, %d failures",
                         n_done, len(pending), rate, n_rows_total, len(failures))
      flush(force=True)
    pool.shutdown()
    log.info("[fetch] complete: %d tiles this run, %d rows, %d failures",
             n_done, n_rows_total, len(failures))
    return failures


def stage_fetch(limit=None):
    import fcntl
    lock_f = open(os.path.join(OUT_DIR, ".fetch.lock"), "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("[fetch] another fetch instance holds the lock — abort")
    with open(os.path.join(OUT_DIR, "tiles.json")) as f:
        tiles = [tuple(t) for t in json.load(f)]
    done_path = os.path.join(OUT_DIR, "tiles_done.json")
    done_set = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            done_set = {tuple(t) for t in json.load(f)}
    pending = [t for t in tiles if t not in done_set]
    log.info("[fetch] %d tiles total, %d done, %d pending%s",
             len(tiles), len(done_set), len(pending),
             f" (limit {limit})" if limit else "")
    if not pending:
        return
    failures = asyncio.run(_fetch_all(pending, done_set, limit=limit))
    if failures:
        _atomic_json(os.path.join(OUT_DIR, "failed_tiles.json"), failures)
        raise SystemExit(
            f"[fetch] {len(failures)} tiles failed after retries — rerun --stage fetch "
            f"to retry them (details: failed_tiles.json)")


# ---------------------------------------------------------------------------
# Stage 3: consolidate — dedupe, LV95, inside_ch
# ---------------------------------------------------------------------------
def stage_consolidate(force=False, allow_partial=False):
    out = os.path.join(OUT_DIR, "census_images.parquet")
    if os.path.exists(out) and not force:
        log.info("[consolidate] %s exists — skip", out)
        return
    with open(os.path.join(OUT_DIR, "tiles.json")) as f:
        n_tiles = len(json.load(f))
    done_path = os.path.join(OUT_DIR, "tiles_done.json")
    n_done = len(json.load(open(done_path))) if os.path.exists(done_path) else 0
    if n_done < n_tiles and not allow_partial:
        raise SystemExit(f"[consolidate] only {n_done}/{n_tiles} tiles fetched — "
                         "finish --stage fetch first (or pass --allow-partial)")

    chunks = sorted(glob.glob(os.path.join(CHUNK_DIR, "chunk_*.parquet")))
    log.info("[consolidate] reading %d chunks", len(chunks))
    df = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    n_raw = len(df)
    df = df.drop_duplicates("id", keep="first").reset_index(drop=True)
    log.info("[consolidate] %d rows raw -> %d after id-dedupe (%.2f%% dupes; "
             "MVT border buffers)", n_raw, len(df), 100 * (1 - len(df) / max(n_raw, 1)))

    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    e, n = tr.transform(df["lon"].values, df["lat"].values)
    df["lv95_e"] = e.astype("float64")
    df["lv95_n"] = n.astype("float64")

    import shapely
    geom = _load_ch_geom()
    shapely.prepare(geom)
    pts = shapely.points(df["lon"].values, df["lat"].values)
    df["inside_ch"] = shapely.contains(geom, pts)
    del pts  # ~12 GB of GEOS points at census scale — release before parquet write
    log.info("[consolidate] inside_ch: %d/%d (%.1f%%)",
             int(df.inside_ch.sum()), len(df), 100 * df.inside_ch.mean())

    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    log.info("[consolidate] wrote %s", out)


# ---------------------------------------------------------------------------
# Stage 4: roaddist — distance to class-filtered road subsets
# ---------------------------------------------------------------------------
def stage_roaddist(force=False):
    out = os.path.join(OUT_DIR, "census_enriched.parquet")
    if os.path.exists(out) and not force:
        log.info("[roaddist] %s exists — skip", out)
        return
    df = pd.read_parquet(os.path.join(OUT_DIR, "census_images.parquet"))
    pts = np.column_stack([df["lv95_e"].values, df["lv95_n"].values])

    # Checkpoints are only valid for the exact census_images.parquet they were
    # computed on — fingerprint on row count + id sample, wipe stale ones.
    ids = df["id"].values
    fp = {"n_rows": int(len(df)),
          "ids_hash": int(np.bitwise_xor.reduce(
              np.concatenate([ids[:1000], ids[-1000:]]).astype(np.int64)))}
    fp_path = os.path.join(OUT_DIR, "_roaddist_fingerprint.json")
    if os.path.exists(fp_path):
        with open(fp_path) as f:
            if json.load(f) != fp:
                log.warning("[roaddist] fingerprint mismatch — census_images.parquet "
                            "changed since checkpoints were written; wiping them")
                for stale in (glob.glob(os.path.join(OUT_DIR, "_roaddist_*.npy"))
                              + glob.glob(os.path.join(OUT_DIR, "_anyroad_class_idx.npy"))):
                    os.remove(stale)
    _atomic_json(fp_path, fp)

    sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
    from geodata_enrich_v2 import _nearest_from_geom_fast  # noqa: E402

    import pyogrio
    log.info("[roaddist] loading tlm_strassen_strasse ...")
    t0 = time.time()
    roads = pyogrio.read_dataframe(TLM_GPKG, layer="tlm_strassen_strasse",
                                   columns=["objektart"])
    log.info("[roaddist] %d road features (%.0fs)", len(roads), time.time() - t0)
    seen = set(roads["objektart"].unique())
    unknown = seen - (CUT_C | {"2m Weg", "1m Weg", "1m Wegfragment", "2m Wegfragment",
                               "Markierte Spur", "Platz", "Klettersteig", "Faehre"})
    if unknown:
        log.warning("[roaddist] objektart values outside the known domain "
                    "(treated as non-road, excluded from all cuts): %s", unknown)

    passes = [(name, roads[roads["objektart"].isin(cut)]) for name, cut in CUTS]
    passes.append(("anyroad", roads))
    class_of_nearest = None
    for name, sub in passes:
        cp = os.path.join(OUT_DIR, f"_roaddist_{name}.npy")
        idx_cp = os.path.join(OUT_DIR, "_anyroad_class_idx.npy")
        cp_usable = (os.path.exists(cp)
                     and (name != "anyroad" or os.path.exists(idx_cp)))
        if cp_usable and not force:
            log.info("[roaddist] %s checkpoint exists — skip compute", name)
            d = np.load(cp)
            assert len(d) == len(df), f"checkpoint {name} rows {len(d)} != df {len(df)}"
            df[f"dist_{name}_m"] = d
            if name == "anyroad":
                class_of_nearest = np.load(idx_cp)
                assert len(class_of_nearest) == len(df)
                df["anyroad_class"] = sub["objektart"].values[class_of_nearest]
            continue
        log.info("[roaddist] %s: %d features, STRtree over %d points ...",
                 name, len(sub), len(pts))
        t0 = time.time()
        d, idx = _nearest_from_geom_fast(pts, sub.geometry.values)
        log.info("[roaddist] %s done (%.0fs)", name, time.time() - t0)
        if name == "anyroad":
            # idx BEFORE dist: the dist npy is the resume key, so its existence
            # must imply the idx file exists too.
            _atomic_np_save(idx_cp, idx)
            df["anyroad_class"] = sub["objektart"].values[idx]
        _atomic_np_save(cp, d)
        df[f"dist_{name}_m"] = d
    del roads
    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    log.info("[roaddist] wrote %s", out)


# ---------------------------------------------------------------------------
# Stage 5: diff — anti-join against manifest Mapillary ids
# ---------------------------------------------------------------------------
def _existing_mapillary_ids():
    """Distinct Mapillary ids in the manifest -> (all_ids, inside_ch_ids).

    The scrape kept a cross-border margin (~21% of Mapillary rows lie outside
    the CH polygon); a CH-tile census can never contain those ids, so recall
    must be judged on the inside-CH subset only.
    """
    import shapely
    m = pd.read_parquet(MANIFEST, columns=["source", "pano_id", "lat", "lon"])
    m = m[m["source"].isin(["mapillary_sequence", "mapillary_pano"])]
    geom = _load_ch_geom()
    shapely.prepare(geom)
    inside = shapely.contains(geom, shapely.points(m["lon"].values, m["lat"].values))
    parts = m.assign(pid=m["pano_id"].astype(str).str.split("_"),
                     _in=inside).explode("pid")
    # digits-only + int64-safe length: no float64 round-trip (ids can be 15-16
    # digits; a float path would corrupt anything above 2**53)
    parts = parts[parts["pid"].str.fullmatch(r"\d{1,18}")]
    parts["pid"] = parts["pid"].astype("int64")
    per_id = parts.groupby("pid")["_in"].max()
    ids = per_id.index.values
    return ids, ids[per_id.values.astype(bool)]


def stage_diff(force=False):
    path = os.path.join(OUT_DIR, "census_enriched.parquet")
    df = pd.read_parquet(path)
    if "already_ingested" in df.columns and not force:
        log.info("[diff] already_ingested present — skip")
        return
    existing, existing_ch = _existing_mapillary_ids()
    log.info("[diff] %d distinct Mapillary ids in manifest (%d inside CH)",
             len(existing), len(existing_ch))
    census_ids = df["id"].values
    df["already_ingested"] = np.isin(census_ids, existing)
    reverse_recall = float(np.isin(existing, census_ids).mean())
    reverse_recall_ch = float(np.isin(existing_ch, census_ids).mean())
    ch = df["inside_ch"].values
    ing = df["already_ingested"].values
    stats = {
        "n_existing_manifest_ids": int(len(existing)),
        "n_census_images": int(len(df)),
        "n_census_inside_ch": int(ch.sum()),
        "n_census_outside_ch": int((~ch).sum()),
        # CH-scoped: the quotable numbers (border tiles include foreign strips)
        "n_already_ingested_ch": int((ing & ch).sum()),
        "n_new_ch": int((~ing & ch).sum()),
        # full-census, for completeness only
        "n_already_ingested_full": int(ing.sum()),
        "n_new_full": int((~ing).sum()),
        "n_manifest_ids_inside_ch": int(len(existing_ch)),
        "reverse_recall_all_manifest_ids": reverse_recall,
        # the meaningful deletion measure: outside-CH margin ids are
        # unreachable from CH tiles by construction
        "reverse_recall_inside_ch_manifest_ids": reverse_recall_ch,
    }
    _atomic_json(os.path.join(OUT_DIR, "diff_stats.json"), stats)
    log.info("[diff] %s", json.dumps(stats, indent=2))
    if reverse_recall_ch < 0.95:
        log.warning("[diff] inside-CH reverse recall %.3f < 0.95 — more manifest "
                    "images missing from the census than plain deletions would "
                    "suggest; investigate before trusting the 'new' counts",
                    reverse_recall_ch)
    df.to_parquet(path + ".tmp", index=False)
    os.rename(path + ".tmp", path)


# ---------------------------------------------------------------------------
# Stage 6: report — counts matrix + characterization + volume estimate
# ---------------------------------------------------------------------------
def _greedy_thin_py(e, n, seq_codes, mask, min_d):
    kept = np.zeros(e.shape[0], dtype=np.bool_)
    min_d2 = min_d * min_d
    cur = -1
    have = False
    last_e = 0.0
    last_n = 0.0
    for i in range(e.shape[0]):
        if not mask[i]:
            continue
        s = seq_codes[i]
        if s != cur:
            cur = s
            have = False
        if not have:
            kept[i] = True
            last_e = e[i]
            last_n = n[i]
            have = True
        else:
            dx = e[i] - last_e
            dy = n[i] - last_n
            if dx * dx + dy * dy >= min_d2:
                kept[i] = True
                last_e = e[i]
                last_n = n[i]
    return kept


try:
    from numba import njit
    _greedy_thin = njit(cache=True)(_greedy_thin_py)
except Exception:  # noqa: BLE001
    log.warning("numba unavailable — pure-python thinning (slow)")
    _greedy_thin = _greedy_thin_py


def _run_lengths(mask, seq_codes):
    """Lengths of runs of consecutive True within each sequence."""
    if mask.sum() == 0:
        return np.array([], dtype=np.int64)
    m = mask.astype(np.int8)
    new_run = np.ones(len(m), dtype=bool)
    new_run[1:] = (seq_codes[1:] != seq_codes[:-1]) | (m[1:] > m[:-1])
    run_id = np.cumsum(new_run & mask)
    return np.bincount(run_id[mask])[1:]


def _sample_thumb_bytes(ids, field):
    """Median thumb size (bytes) for a sample of image ids via batched entity calls.

    A single deleted/invalid id 400s an entire ?ids= batch (verified live), so
    failed batches fall back to per-id lookups; ids deleted since the census
    are simply skipped.
    """
    import httpx
    sizes = []
    urls = []
    n_batch_fallback = 0
    with httpx.Client(timeout=60) as client:
        def entity(url, params):
            for attempt in range(3):
                try:
                    r = client.get(url, params=params)
                    if r.status_code == 429:
                        time.sleep(5 * (attempt + 1))
                        continue
                    return r
                except httpx.HTTPError:
                    time.sleep(2 ** attempt)
            return None

        for i in range(0, len(ids), 50):
            batch = ids[i:i + 50]
            r = entity(f"{GRAPH_URL}/",
                       {"ids": ",".join(str(x) for x in batch),
                        "fields": f"id,{field}", "access_token": MAPILLARY_TOKEN})
            if r is not None and r.status_code == 200:
                for ent in r.json().values():
                    if isinstance(ent, dict) and ent.get(field):
                        urls.append(ent[field])
                continue
            n_batch_fallback += 1
            for iid in batch:  # per-id fallback isolates the poisoned id(s)
                r1 = entity(f"{GRAPH_URL}/{iid}",
                            {"fields": f"id,{field}", "access_token": MAPILLARY_TOKEN})
                if r1 is not None and r1.status_code == 200 and r1.json().get(field):
                    urls.append(r1.json()[field])
        for u in urls:
            try:
                r = client.get(u)
                if r.status_code == 200:
                    sizes.append(len(r.content))
            except httpx.HTTPError:
                continue
    if n_batch_fallback:
        log.warning("[report] %d entity batches fell back to per-id lookups "
                    "(deleted ids)", n_batch_fallback)
    if ids and not sizes:
        log.warning("[report] thumb sampling for %s yielded ZERO sizes — "
                    "GB estimates will be n/a", field)
    return (float(np.median(sizes)) if sizes else float("nan")), len(sizes)


def stage_report():
    df = pd.read_parquet(os.path.join(OUT_DIR, "census_enriched.parquet"))
    with open(os.path.join(OUT_DIR, "diff_stats.json")) as f:
        diff_stats = json.load(f)
    df = df[df.inside_ch].reset_index(drop=True)
    log.info("[report] %d inside-CH images", len(df))

    # Global sequence ordering for thinning / spacing / run-lengths.
    seq_codes, _ = pd.factorize(df["sequence_id"])
    order = np.lexsort((df["captured_at"].values, seq_codes))
    e = df["lv95_e"].values[order]
    n = df["lv95_n"].values[order]
    sc = seq_codes[order].astype(np.int64)
    new_o = (~df["already_ingested"].values)[order]
    pano_o = df["is_pano"].values[order]
    foot_o = df["foot"].values[order]

    # Intra-sequence consecutive spacing (m).
    same = sc[1:] == sc[:-1]
    step = np.hypot(e[1:] - e[:-1], n[1:] - n[:-1])[same]
    spacing_med = float(np.median(step)) if len(step) else float("nan")

    # Counts matrix.
    rows = []
    loc_key = ((np.round(e / 10).astype(np.int64) << 32)
               + np.round(n / 10).astype(np.int64))
    for cut_name, _ in CUTS:
        dist_o = df[f"dist_{cut_name}_m"].values[order]
        for thr in THRESHOLDS_M:
            base = dist_o > thr
            for pop_name, pop_mask in [("all", base), ("new", base & new_o)]:
                thinned = _greedy_thin(e, n, sc, pop_mask, THIN_SPACING_M)
                rows.append({
                    "cut": cut_name, "threshold_m": thr, "population": pop_name,
                    "frames": int(pop_mask.sum()),
                    "thinned_frames": int(thinned.sum()),
                    "pano_frames": int((pop_mask & pano_o).sum()),
                    "foot_frames": int((pop_mask & foot_o).sum()),
                    "distinct_loc10m": int(len(np.unique(loc_key[pop_mask]))),
                    "n_sequences": int(len(np.unique(sc[pop_mask]))),
                })
    matrix = pd.DataFrame(rows)
    matrix.to_csv(os.path.join(OUT_DIR, "counts_matrix.csv"), index=False)

    # Monotonicity sanity.
    for cut_name, _ in CUTS:
        for pop in ("all", "new"):
            sub = matrix[(matrix.cut == cut_name) & (matrix.population == pop)]
            fr = sub.sort_values("threshold_m")["frames"].values
            assert (np.diff(fr) <= 0).all(), f"non-monotone counts {cut_name}/{pop}"

    # Run-length distribution of consecutive off-road frames (CUT_B > 25 m, new).
    rl = _run_lengths((df["dist_major_m"].values[order] > 25) & new_o, sc)
    rl_hist = {"1": int((rl == 1).sum()), "2": int((rl == 2).sum()),
               "3-5": int(((rl >= 3) & (rl <= 5)).sum()),
               "6-10": int(((rl >= 6) & (rl <= 10)).sum()),
               "11+": int((rl >= 11).sum())}

    # Any-road marginals (corpus baseline: 81.02% of existing frames < 10 m).
    anyroad = df["dist_anyroad_m"].values
    marginals = {f"<= {t} m": float((anyroad <= t).mean())
                 for t in (10, 25, 50, 100)}

    # Capture-year histogram (new off-road population, CUT_B > 25).
    # captured_at==0 / tiny values are missing-timestamp sentinels (15k+ rows
    # observed) — exclude from the histogram, report the count.
    sel = (df["dist_major_m"].values > 25) & (~df["already_ingested"].values)
    cap = df.loc[sel, "captured_at"]
    ts_floor = 946_684_800_000  # 2000-01-01 in epoch ms
    n_bad_ts = int((cap < ts_floor).sum())
    years = pd.to_datetime(cap[cap >= ts_floor], unit="ms").dt.year
    year_hist = years.value_counts().sort_index().to_dict()

    # Geodata cross-check: census dist_anyroad vs manifest nearest_road_distance_m.
    xcheck = _geodata_crosscheck(df)

    # Download-volume estimate from measured thumb sizes.
    pool = df[sel]
    flat_ids = pool.loc[~pool.is_pano, "id"].sample(
        min(250, int((~pool.is_pano).sum())), random_state=0).tolist()
    pano_ids = pool.loc[pool.is_pano, "id"].sample(
        min(60, int(pool.is_pano.sum())), random_state=0).tolist()
    log.info("[report] sampling thumb sizes (%d flat, %d pano) ...",
             len(flat_ids), len(pano_ids))
    flat_med, flat_n = _sample_thumb_bytes(flat_ids, "thumb_1024_url")
    pano_med, pano_n = _sample_thumb_bytes(pano_ids, "thumb_2048_url")
    log.info("[report] median thumb bytes: flat %.0f (n=%d), pano %.0f (n=%d)",
             flat_med, flat_n, pano_med, pano_n)

    def row_pano_thinned(row):
        # pano share of the cell applied to the thinned count
        share = row.pano_frames / row.frames if row.frames else 0.0
        return row.thinned_frames * share

    def cell_gb(row):
        # never let a NaN median poison cells whose corresponding count is 0
        pano_thinned = row_pano_thinned(row)
        flat_thinned = row.thinned_frames - pano_thinned
        gb = 0.0
        for count, med in ((flat_thinned, flat_med), (pano_thinned, pano_med)):
            if count > 0:
                if math.isnan(med):
                    return float("nan")
                gb += count * med
        return gb / 1e9

    matrix["est_gb_thinned"] = [cell_gb(r) for r in matrix.itertuples()]
    matrix.to_csv(os.path.join(OUT_DIR, "counts_matrix.csv"), index=False)

    _write_report_md(matrix, diff_stats, marginals, spacing_med, rl_hist,
                     year_hist, n_bad_ts, xcheck, flat_med, pano_med, len(df))
    log.info("[report] wrote %s", os.path.join(OUT_DIR, "census_report.md"))


def _geodata_crosscheck(df_ch, n_sample=1000):
    try:
        ing = df_ch[df_ch.already_ingested]
        samp = ing.sample(min(n_sample, len(ing)), random_state=0)[["id", "dist_anyroad_m"]]
        m = pd.read_parquet(MANIFEST, columns=["global_index", "source", "pano_id"])
        m = m[m["source"].isin(["mapillary_sequence", "mapillary_pano"])]
        parts = m.assign(pid=m["pano_id"].astype(str).str.split("_")).explode("pid")
        parts = parts[parts["pid"].str.fullmatch(r"\d{1,18}")]
        parts["pid"] = parts["pid"].astype("int64")
        parts = parts.drop_duplicates("pid")[["pid", "global_index"]]
        j = samp.merge(parts, left_on="id", right_on="pid", how="inner")
        g = pd.read_parquet(GEODATA_ENRICHED,
                            columns=["global_index", "nearest_road_distance_m"])
        j = j.merge(g, on="global_index", how="inner")
        delta = (j["dist_anyroad_m"] - j["nearest_road_distance_m"]).abs()
        return {"n": int(len(j)), "median_abs_delta_m": float(delta.median()),
                "p90_abs_delta_m": float(delta.quantile(0.9))}
    except Exception as exc:  # noqa: BLE001
        log.warning("[report] geodata cross-check failed: %s", exc)
        return {"n": 0, "error": str(exc)}


def _write_report_md(matrix, diff_stats, marginals, spacing_med, rl_hist,
                     year_hist, n_bad_ts, xcheck, flat_med, pano_med, n_ch):
    lines = []
    a = lines.append
    a("# Mapillary off-major-road census — report")
    a("")
    a(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/archive_ingestion/"
      "mapillary_census.py`. Metadata-only census of the `mly1_public` z14 vector "
      "tiles over the CH polygon; road distances vs swissTLM3D "
      "`tlm_strassen_strasse` (2D LV95 meters, same convention as "
      "`geodata_enriched.parquet`).")
    a("")
    a("## Headline populations (inside-CH only)")
    a("")
    a(f"- CH Mapillary images in census: **{n_ch:,}**")
    a(f"- Already in the corpus (manifest anti-join): "
      f"**{diff_stats['n_already_ingested_ch']:,}**")
    a(f"- Not in the corpus: **{diff_stats['n_new_ch']:,}**")
    a(f"- Border tiles also contained {diff_stats['n_census_outside_ch']:,} "
      "out-of-CH images — excluded from every number in this report.")
    a(f"- Reverse recall of inside-CH manifest Mapillary ids: "
      f"**{diff_stats['reverse_recall_inside_ch_manifest_ids']:.3f}** "
      "(shortfall ≈ images deleted from Mapillary since the ~Aug-2025 scrape). "
      f"Blended recall over all manifest ids is "
      f"{diff_stats['reverse_recall_all_manifest_ids']:.3f} — the difference is "
      "the corpus's cross-border scrape-margin frames, unreachable from CH "
      "tiles by construction.")
    a("")
    a("## Counts matrix")
    a("")
    a("Class cuts — CUT_A `motorway`: Autobahn/Autostrasse (+ramps/Raststaette/"
      "Autozug); CUT_B `major`: A + 10m/8m/6m Strasse; CUT_C `carroad`: B + 4m/3m "
      "Strasse/Verbindung/Zufahrt/Dienstzufahrt. `thinned` = ≥1 frame per "
      f"{THIN_SPACING_M:.0f} m of travel per sequence (the intended download "
      "regime — headline numbers). `new` = not already ingested.")
    a("")
    a("| cut | > m | population | frames | thinned | distinct 10m locs | sequences | est. GB (thinned) |")
    a("|---|---|---|---|---|---|---|---|")
    for r in matrix.itertuples():
        gb = ("n/a" if (isinstance(r.est_gb_thinned, float) and math.isnan(r.est_gb_thinned))
              else f"{r.est_gb_thinned:,.1f}")
        a(f"| {r.cut} | {r.threshold_m} | {r.population} | {r.frames:,} | "
          f"{r.thinned_frames:,} | {r.distinct_loc10m:,} | {r.n_sequences:,} | "
          f"{gb} |")
    a("")
    a("## Characterization")
    a("")
    a(f"- Census any-road marginals (all CH images): "
      + ", ".join(f"{k}: {v * 100:.1f}%" for k, v in marginals.items())
      + " — corpus baseline: 81.0% of existing frames ≤ 10 m of a road.")
    a(f"- Median intra-sequence frame spacing: {spacing_med:.1f} m")
    b25 = matrix[(matrix.cut == "major") & (matrix.threshold_m == 25)
                 & (matrix.population == "new")]
    if len(b25) and int(b25.frames.iloc[0]):
        a(f"- Foot-captured share of new off-road frames (CUT_B > 25 m): "
          f"{100 * int(b25.foot_frames.iloc[0]) / int(b25.frames.iloc[0]):.1f}% "
          "(`foot` is the vector-tile capture-mode flag)")
    a(f"- Run lengths of consecutive off-road frames (CUT_B > 25 m, new): {rl_hist} "
      "(singleton runs are likely GPS noise; they inform the future pairing policy)")
    a(f"- Capture-year histogram (CUT_B > 25 m, new): "
      + ", ".join(f"{k}: {v:,}" for k, v in sorted(year_hist.items()))
      + f" ({n_bad_ts:,} frames with missing/garbage timestamps excluded)")
    a(f"- Measured median thumb bytes — flat@1024: {flat_med:,.0f}, "
      f"pano@2048: {pano_med:,.0f}")
    a("")
    a("## Verification")
    a("")
    a(f"- Geodata cross-check (census `dist_anyroad_m` vs manifest "
      f"`nearest_road_distance_m`, {xcheck.get('n', 0)} already-ingested points): "
      f"median |Δ| = {xcheck.get('median_abs_delta_m', float('nan')):.1f} m, "
      f"p90 |Δ| = {xcheck.get('p90_abs_delta_m', float('nan')):.1f} m "
      "(pair-partner offset + GPS accounts for a few m)")
    a("- Matrix monotonicity asserted in-code (counts decrease with threshold).")
    a("")
    a("Full matrix: `counts_matrix.csv`. Point data: `census_enriched.parquet`.")
    with open(os.path.join(OUT_DIR, "census_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all",
                    choices=["all", "tiles", "fetch", "consolidate", "roaddist",
                             "diff", "report"])
    ap.add_argument("--limit", type=int, default=None,
                    help="fetch: only process the first N pending tiles (smoke test)")
    ap.add_argument("--force", action="store_true",
                    help="recompute stages whose outputs already exist")
    ap.add_argument("--allow-partial", action="store_true",
                    help="consolidate even if not all tiles are fetched")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    _setup_logging()
    log.info("=== mapillary_census --stage %s ===", args.stage)

    stages = {
        "tiles": lambda: stage_tiles(force=args.force),
        "fetch": lambda: stage_fetch(limit=args.limit),
        "consolidate": lambda: stage_consolidate(force=args.force,
                                                 allow_partial=args.allow_partial),
        "roaddist": lambda: stage_roaddist(force=args.force),
        "diff": lambda: stage_diff(force=args.force),
        "report": stage_report,
    }
    order = (["tiles", "fetch", "consolidate", "roaddist", "diff", "report"]
             if args.stage == "all" else [args.stage])
    for s in order:
        t0 = time.time()
        stages[s]()
        log.info("=== stage %s done in %.0fs ===", s, time.time() - t0)


if __name__ == "__main__":
    main()
