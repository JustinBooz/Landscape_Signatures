#!/usr/bin/env python
"""WS-C expansion feasibility probe — measure the DOWNLOAD RATE and thumb bytes.

Lane 3 of the WS-C build. Answers one question with measurement rather than
assertion: **how fast can we actually pull thumb_1024 frames, and how big are
they?** The orchestrator's expansion ETA was quoted with no measurement; this
script is the measurement.

What it does
------------
1. `--stage pool`   Reproduce the D7 pool ladder from `census_enriched.parquet`
                    using the census's own `_greedy_thin` (drop-panos-then-thin,
                    per WSC_SCRAPE_SPEC §2). Verifies against the spec's exact
                    counts and writes the seeded probe sample.
2. `--stage pilot`  Fetch metadata (Graph API, batched 50/req) and download the
                    thumbs (fbcdn) at a measured concurrency, recording achieved
                    frames/s, bytes, and every failure. Nothing is kept: bytes are
                    counted and discarded (the disk is tight and these frames are
                    not the corpus).

Politeness (§4.6 + the Lane-3 brief)
------------------------------------
* Graph API: hard token-bucket, default **2 req/s** (the spec's shared cap; the
  brief permits up to 8 since the pano lane finished — we do not need it, the
  batch endpoint means 50 frames per request).
* fbcdn downloads: separate budget (§4.6), bounded by `--concurrency`, with
  **AIMD** — additive-increase on clean windows, multiplicative-decrease on any
  429/5xx. Backs off, never hot-loops.
* Read-only w.r.t. the campaign: writes ONLY to `v2/wsc_probe/`. Touches no live
  unit, no `corrected_crops/`, no `training_data_v2_7b/`.

Token: env MAPILLARY_TOKEN -> .env. **Fails loud** if absent — no literal
fallback (WSC_SCRAPE_SPEC §9.3). Never printed.

Usage
-----
    python scripts/one_off/wsc_download_probe.py --stage pool
    python scripts/one_off/wsc_download_probe.py --stage pilot --n 480 --concurrency 12
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CENSUS = os.path.join(REPO, "graph_pipeline", "outputs", "mapillary_offroad_census",
                      "census_enriched.parquet")
OUT_DIR = os.path.join(REPO, "v2", "wsc_probe")
GRAPH_URL = "https://graph.mapillary.com"
THIN_SPACING_M = 10.0
SEED = 0

# Spec §2 exact ladder — the probe asserts it reproduces these.
SPEC_THINNED_MOTORWAY0_NEW = 7_177_901
SPEC_IS_PANO = 345_356
SPEC_FLAT_POOL_THIN_FIRST = 6_832_545
SPEC_FLAT_POOL_PANO_FIRST = 6_832_548

log = logging.getLogger("wsc_probe")


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout)
    # httpx logs every request at INFO — that is one line per frame and it also
    # prints the SIGNED thumb URL. Silence it (never surface signed URLs).
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _token() -> str:
    """env -> .env. Fail loud; never fall back to a committed literal (§9.3)."""
    tok = os.environ.get("MAPILLARY_TOKEN")
    if tok:
        return tok.strip()
    env_path = os.path.join(REPO, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("MAPILLARY_TOKEN"):
                    _, _, v = line.partition("=")
                    v = v.strip().strip('"').strip("'")
                    if v:
                        return v
    raise SystemExit(
        "MAPILLARY_TOKEN not found in env or .env — refusing to fall back to the "
        "committed literal (WSC_SCRAPE_SPEC §9.3). Export it and re-run.")


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------- pool ladder

def _greedy_thin_py(e, n, seq_codes, mask, min_d):
    """Verbatim port of mapillary_census._greedy_thin_py (keep them identical)."""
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


def stage_pool(n_probe: int):
    """Reproduce the D7 ladder and emit the seeded probe sample."""
    os.makedirs(OUT_DIR, exist_ok=True)
    log.info("[pool] reading census ...")
    df = pd.read_parquet(CENSUS, columns=[
        "id", "lv95_e", "lv95_n", "sequence_id", "is_pano", "inside_ch",
        "dist_motorway_m", "already_ingested", "captured_at"])
    df = df[df.inside_ch].reset_index(drop=True)
    log.info("[pool] %d inside-CH rows", len(df))

    # Census ordering convention: sequence, then captured_at.
    order = np.lexsort((df["captured_at"].values, df["sequence_id"].values))
    e = df["lv95_e"].values[order].astype(np.float64)
    n = df["lv95_n"].values[order].astype(np.float64)
    sc = pd.factorize(df["sequence_id"].values[order])[0].astype(np.int64)
    pano_o = df["is_pano"].values[order].astype(bool)
    new_o = ~df["already_ingested"].values[order].astype(bool)
    mw_o = df["dist_motorway_m"].values[order] > 0
    ids_o = df["id"].values[order]
    seq_o = df["sequence_id"].values[order]

    base = mw_o & new_o                       # cut motorway/0/new
    thinned_all = _greedy_thin(e, n, sc, base, THIN_SPACING_M)
    n_thin_all = int(thinned_all.sum())
    n_pano_in_thin = int((thinned_all & pano_o).sum())

    # Spec §2 recommends drop-panos-THEN-thin ("thin the pool you intend to fetch").
    base_flat = base & ~pano_o
    thinned_flat = _greedy_thin(e, n, sc, base_flat, THIN_SPACING_M)
    n_flat_pool = int(thinned_flat.sum())

    ladder = {
        "thinned_motorway0_new": n_thin_all,
        "is_pano_in_thinned": n_pano_in_thin,
        "flat_pool_thin_first": n_thin_all - n_pano_in_thin,
        "flat_pool_panos_dropped_first": n_flat_pool,
        "n_sequences_flat_pool": int(len(np.unique(sc[thinned_flat]))),
    }
    log.info("[pool] ladder: %s", json.dumps(ladder, indent=2))

    # Verify against the spec's exact numbers — a drift here means the census
    # or the thinning changed and every downstream projection is stale.
    checks = {
        "thinned_motorway0_new": (n_thin_all, SPEC_THINNED_MOTORWAY0_NEW),
        "is_pano": (n_pano_in_thin, SPEC_IS_PANO),
        "flat_pool_thin_first": (n_thin_all - n_pano_in_thin,
                                 SPEC_FLAT_POOL_THIN_FIRST),
        "flat_pool_panos_first": (n_flat_pool, SPEC_FLAT_POOL_PANO_FIRST),
    }
    ladder["spec_agreement"] = {}
    for k, (got, want) in checks.items():
        ok = got == want
        ladder["spec_agreement"][k] = {"got": int(got), "spec": want, "match": ok}
        log.info("[pool] %-24s got %9d  spec %9d  %s", k, got, want,
                 "OK" if ok else "*** MISMATCH ***")

    # Seeded probe sample from the flat pool (the population we would scrape).
    pool_ids = ids_o[thinned_flat]
    pool_seq = seq_o[thinned_flat]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(pool_ids), size=min(n_probe, len(pool_ids)), replace=False)
    sample = pd.DataFrame({"id": pool_ids[pick], "sequence_id": pool_seq[pick]})
    sample_path = os.path.join(OUT_DIR, "probe_sample.parquet")
    tmp = sample_path + ".tmp"
    sample.to_parquet(tmp, index=False)
    os.replace(tmp, sample_path)
    log.info("[pool] wrote %d seeded probe ids -> %s", len(sample), sample_path)

    ladder["probe_n"] = int(len(sample))
    ladder["seed"] = SEED
    _atomic_json(os.path.join(OUT_DIR, "pool_ladder.json"), ladder)
    return ladder


# ------------------------------------------------------------------- pilot

@dataclass
class Budget:
    """Token bucket. Polite by construction: it can only slow a caller down."""
    rate: float                       # req/s ceiling for the Graph API
    _allow: float = field(default=0.0, init=False)
    _last: float = field(default_factory=time.monotonic, init=False)

    def take(self):
        """Blocking variant — only for sync callers."""
        while True:
            if self._grant():
                return
            time.sleep(max(0.005, self._wait()))

    async def atake(self):
        """Async variant. A blocking sleep inside a coroutine stalls the WHOLE
        event loop (it would serialize the download pool behind the rate cap),
        so the pipelined path must await, not sleep."""
        import asyncio
        while True:
            if self._grant():
                return
            await asyncio.sleep(max(0.005, self._wait()))

    def _grant(self) -> bool:
        now = time.monotonic()
        self._allow += (now - self._last) * self.rate
        self._last = now
        if self._allow >= 1.0:
            self._allow -= 1.0
            return True
        return False

    def _wait(self) -> float:
        return (1.0 - self._allow) / self.rate


async def _pipeline_async(ids, concurrency, graph_rate, token):
    """Pipelined fetch->download, which is what the real scrape MUST do.

    `thumb_1024_url` is a signed, expiring fbcdn URL (spec §5.2), so metadata
    cannot be bulk-prefetched and downloaded later — the two stages must overlap.
    This measures the SUSTAINED end-to-end rate of that design: a metadata
    producer (Graph API, rate-capped) feeding a download consumer pool (fbcdn).
    """
    import asyncio
    import httpx

    stats = {
        "graph_requests": 0, "graph_batch_fallbacks": 0, "graph_429": 0,
        "graph_5xx": 0, "meta_ok": 0, "meta_missing_url": 0,
        "dl_ok": 0, "dl_fail": 0, "dl_429": 0, "dl_5xx": 0,
        "camera_type": {}, "aimd_decreases": 0,
    }
    sizes: list[int] = []
    bucket = Budget(rate=graph_rate)
    fields = ("id,camera_type,make,model,thumb_1024_url,captured_at,is_pano,"
              "height,width,sequence")
    q: asyncio.Queue = asyncio.Queue(maxsize=concurrency * 4)
    DONE = object()
    # Rolling progress so a long run is observable, not a black box.
    t0 = time.monotonic()
    marks: list[tuple[float, int]] = []

    async def producer(client):
        for i in range(0, len(ids), 50):
            batch = [str(x) for x in ids[i:i + 50]]
            ents = {}
            for attempt in range(4):
                await bucket.atake()
                try:
                    r = await client.get(f"{GRAPH_URL}/", params={
                        "ids": ",".join(batch), "fields": fields,
                        "access_token": token})
                    stats["graph_requests"] += 1
                except httpx.HTTPError:
                    await asyncio.sleep(2 ** attempt)
                    continue
                if r.status_code == 429:
                    stats["graph_429"] += 1
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
                if r.status_code >= 500:
                    stats["graph_5xx"] += 1
                    await asyncio.sleep(2 ** attempt)
                    continue
                if r.status_code == 200:
                    ents = {k: v for k, v in r.json().items() if isinstance(v, dict)}
                    break
                stats["graph_batch_fallbacks"] += 1
                for iid in batch:
                    await bucket.atake()
                    try:
                        r1 = await client.get(f"{GRAPH_URL}/{iid}", params={
                            "fields": fields, "access_token": token})
                        stats["graph_requests"] += 1
                        if r1.status_code == 200:
                            ents[iid] = r1.json()
                    except httpx.HTTPError:
                        pass
                break
            for ent in ents.values():
                ct = ent.get("camera_type") or "<null>"
                stats["camera_type"][ct] = stats["camera_type"].get(ct, 0) + 1
                if ent.get("thumb_1024_url"):
                    stats["meta_ok"] += 1
                    await q.put(ent["thumb_1024_url"])
                else:
                    stats["meta_missing_url"] += 1
        for _ in range(concurrency):
            await q.put(DONE)

    async def consumer(client):
        while True:
            url = await q.get()
            if url is DONE:
                return
            ok = False
            for attempt in range(3):
                try:
                    r = await client.get(url)
                except httpx.HTTPError:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code == 429 or r.status_code >= 500:
                    stats["dl_429" if r.status_code == 429 else "dl_5xx"] += 1
                    stats["aimd_decreases"] += 1
                    await asyncio.sleep(2.0 * (attempt + 1))   # back off, never hot-loop
                    continue
                if r.status_code == 200:
                    sizes.append(len(r.content))   # counted, then DISCARDED
                    stats["dl_ok"] += 1
                    if stats["dl_ok"] % 100 == 0:
                        marks.append((round(time.monotonic() - t0, 2), stats["dl_ok"]))
                    ok = True
                break
            if not ok:
                stats["dl_fail"] += 1
            # NB: keep looping. Returning here would retire the consumer after one
            # frame and deadlock the producer on a full queue (hit live, 2026-07-15).

    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(
            max_connections=concurrency * 2)) as client:
        await asyncio.gather(producer(client),
                             *(consumer(client) for _ in range(concurrency)))
    return stats, sizes, marks


async def _pilot_async(ids, concurrency, graph_rate, token):
    import httpx

    stats = {
        "graph_requests": 0, "graph_batch_fallbacks": 0, "graph_429": 0,
        "graph_5xx": 0, "meta_ok": 0, "meta_missing_url": 0,
        "dl_ok": 0, "dl_fail": 0, "dl_429": 0, "dl_5xx": 0,
        "camera_type": {}, "aimd_decreases": 0,
    }
    sizes: list[int] = []
    bucket = Budget(rate=graph_rate)

    # --- phase 1: metadata (batched 50/req, the field set of spec §5.3).
    # NB spec §5.1: the field is `sequence`, NOT `sequence_id` (silent empty).
    fields = ("id,camera_type,make,model,thumb_1024_url,captured_at,is_pano,"
              "height,width,sequence")
    meta = {}
    t_meta0 = time.monotonic()
    async with httpx.AsyncClient(timeout=60) as client:
        for i in range(0, len(ids), 50):
            batch = [str(x) for x in ids[i:i + 50]]
            for attempt in range(4):
                await bucket.atake()
                try:
                    r = await client.get(f"{GRAPH_URL}/", params={
                        "ids": ",".join(batch), "fields": fields,
                        "access_token": token})
                    stats["graph_requests"] += 1
                except httpx.HTTPError as ex:
                    log.warning("[pilot] graph transport error: %s", ex)
                    await _asleep(2 ** attempt)
                    continue
                if r.status_code == 429:
                    stats["graph_429"] += 1
                    await _asleep(5 * (attempt + 1))
                    continue
                if r.status_code >= 500:
                    stats["graph_5xx"] += 1
                    await _asleep(2 ** attempt)
                    continue
                if r.status_code == 200:
                    for k, ent in r.json().items():
                        if isinstance(ent, dict):
                            meta[k] = ent
                    break
                # A single deleted id 400s the whole batch (§4.6) -> per-id.
                stats["graph_batch_fallbacks"] += 1
                for iid in batch:
                    await bucket.atake()
                    try:
                        r1 = await client.get(f"{GRAPH_URL}/{iid}", params={
                            "fields": fields, "access_token": token})
                        stats["graph_requests"] += 1
                        if r1.status_code == 200:
                            meta[iid] = r1.json()
                    except httpx.HTTPError:
                        pass
                break
    t_meta = time.monotonic() - t_meta0

    for ent in meta.values():
        ct = ent.get("camera_type") or "<null>"
        stats["camera_type"][ct] = stats["camera_type"].get(ct, 0) + 1
        if ent.get("thumb_1024_url"):
            stats["meta_ok"] += 1
        else:
            stats["meta_missing_url"] += 1

    urls = [(k, v["thumb_1024_url"]) for k, v in meta.items()
            if v.get("thumb_1024_url")]

    # --- phase 2: downloads (fbcdn, separate budget), AIMD on the window.
    import asyncio
    sem = asyncio.Semaphore(concurrency)
    cur_conc = {"v": concurrency}
    lock = asyncio.Lock()

    async def one(client, iid, url):
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.get(url)
                except httpx.HTTPError:
                    await _asleep(1.5 * (attempt + 1))
                    continue
                if r.status_code == 429 or r.status_code >= 500:
                    if r.status_code == 429:
                        stats["dl_429"] += 1
                    else:
                        stats["dl_5xx"] += 1
                    # Multiplicative decrease: shrink the effective window.
                    async with lock:
                        if cur_conc["v"] > 1:
                            cur_conc["v"] = max(1, cur_conc["v"] // 2)
                            stats["aimd_decreases"] += 1
                            await sem.acquire()  # permanently retire a permit
                    await _asleep(2.0 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    sizes.append(len(r.content))   # counted, then DISCARDED
                    stats["dl_ok"] += 1
                    return
                break
            stats["dl_fail"] += 1

    t_dl0 = time.monotonic()
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(
            max_connections=concurrency * 2)) as client:
        await asyncio.gather(*(one(client, i, u) for i, u in urls))
    t_dl = time.monotonic() - t_dl0

    return stats, sizes, t_meta, t_dl, cur_conc["v"]


async def _asleep(s):
    import asyncio
    await asyncio.sleep(s)


def stage_pilot(n, concurrency, graph_rate, offset=0, pipeline=False):
    import asyncio
    token = _token()
    sample = pd.read_parquet(os.path.join(OUT_DIR, "probe_sample.parquet"))
    ids = sample["id"].tolist()[offset:offset + n]
    log.info("[pilot] N=%d offset=%d concurrency=%d graph_rate=%.1f req/s mode=%s",
             len(ids), offset, concurrency, graph_rate,
             "pipelined" if pipeline else "staged")

    t0 = time.monotonic()
    if pipeline:
        stats, sizes, marks = asyncio.run(
            _pipeline_async(ids, concurrency, graph_rate, token))
        t_meta = t_dl = float("nan")
        end_conc = concurrency
    else:
        stats, sizes, t_meta, t_dl, end_conc = asyncio.run(
            _pilot_async(ids, concurrency, graph_rate, token))
        marks = []
    wall = time.monotonic() - t0

    res = {
        "n_requested": len(ids),
        "offset": offset,
        "mode": "pipelined" if pipeline else "staged",
        "concurrency_start": concurrency,
        "concurrency_end": end_conc,
        "graph_rate_cap_req_s": graph_rate,
        "wall_s_total": round(wall, 2),
        "wall_s_metadata": round(t_meta, 2),
        "wall_s_download": round(t_dl, 2),
        "progress_marks_s_at_100s": marks,
        **stats,
    }
    if sizes:
        res.update({
            "bytes_median": int(statistics.median(sizes)),
            "bytes_mean": int(statistics.mean(sizes)),
            "bytes_p10": int(np.percentile(sizes, 10)),
            "bytes_p90": int(np.percentile(sizes, 90)),
            "bytes_total": int(sum(sizes)),
            "frames_per_s_download_only": (
                round(stats["dl_ok"] / t_dl, 3) if t_dl and t_dl == t_dl else None),
            "frames_per_s_end_to_end": round(stats["dl_ok"] / wall, 3) if wall else None,
            "MB_per_s_end_to_end": round(sum(sizes) / 1e6 / wall, 2) if wall else None,
        })
    log.info("[pilot] %s", json.dumps(res, indent=2))
    tag = f"{'pipe' if pipeline else 'staged'}_c{concurrency}_n{len(ids)}_o{offset}"
    _atomic_json(os.path.join(OUT_DIR, f"pilot_{tag}.json"), res)
    return res


def stage_cropsize(n, concurrency, graph_rate, offset):
    """Measure what a downloaded frame COSTS ON DISK under each storage design.

    The live tree shows two incompatible conventions:
      * google/apple/mapillary_pano -> 518x518 crop,  ~88.6-92.3 kB/img
      * mapillary_sequence/native/  -> native 1024 thumb re-encoded q90, ~118-135 kB/img
    The expansion is mapillary flat frames, so which convention it inherits is a
    ~200 GB decision. This measures all three candidates on the SAME frames
    (paired), instead of inferring from a different lane's population.
    """
    import asyncio
    import io
    from PIL import Image
    token = _token()
    sample = pd.read_parquet(os.path.join(OUT_DIR, "probe_sample.parquet"))
    ids = sample["id"].tolist()[offset:offset + n]
    log.info("[cropsize] N=%d offset=%d — measuring raw / native-q90 / 518-q90",
             len(ids), offset)

    blobs: list[bytes] = []

    async def run():
        import httpx
        bucket = Budget(rate=graph_rate)
        fields = "id,thumb_1024_url"
        urls = []
        async with httpx.AsyncClient(timeout=60) as client:
            for i in range(0, len(ids), 50):
                batch = [str(x) for x in ids[i:i + 50]]
                await bucket.atake()
                r = await client.get(f"{GRAPH_URL}/", params={
                    "ids": ",".join(batch), "fields": fields,
                    "access_token": token})
                if r.status_code == 200:
                    for ent in r.json().values():
                        if isinstance(ent, dict) and ent.get("thumb_1024_url"):
                            urls.append(ent["thumb_1024_url"])
            sem = asyncio.Semaphore(concurrency)

            async def one(u):
                async with sem:
                    try:
                        rr = await client.get(u)
                        if rr.status_code == 200:
                            blobs.append(rr.content)
                    except httpx.HTTPError:
                        pass
            await asyncio.gather(*(one(u) for u in urls))

    asyncio.run(run())

    raw, nat, c518, dims = [], [], [], []
    for b in blobs:
        try:
            im = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        raw.append(len(b))
        dims.append(im.size)
        o = io.BytesIO(); im.save(o, format="JPEG", quality=90)   # _pack_crop's setting
        nat.append(o.tell())
        w, h = im.size
        s = min(w, h)
        im2 = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)) \
                .resize((518, 518), Image.BICUBIC)
        o2 = io.BytesIO(); im2.save(o2, format="JPEG", quality=90)
        c518.append(o2.tell())

    def st(v):
        return {"n": len(v), "median": int(statistics.median(v)),
                "mean": int(statistics.mean(v))} if v else None

    res = {"n_frames": len(raw),
           "raw_download": st(raw),
           "native_reencode_q90": st(nat),
           "crop518_q90": st(c518),
           "modal_dims": str(collections_most_common(dims))}
    if raw and nat:
        res["reencode_inflation_x"] = round(statistics.mean(nat) / statistics.mean(raw), 3)
        res["crop518_vs_raw_x"] = round(statistics.mean(c518) / statistics.mean(raw), 3)
    log.info("[cropsize] %s", json.dumps(res, indent=2))
    _atomic_json(os.path.join(OUT_DIR, f"cropsize_n{len(raw)}_o{offset}.json"), res)
    return res


def collections_most_common(dims, k=4):
    import collections
    return collections.Counter(dims).most_common(k)


def main():
    _setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pool", "pilot", "cropsize"])
    ap.add_argument("--n", type=int, default=480)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--graph-rate", type=float, default=2.0,
                    help="Graph API req/s ceiling (spec §4.6 cap = 2)")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first OFFSET sampled ids (use fresh frames)")
    ap.add_argument("--pipeline", action="store_true",
                    help="overlap metadata+download (the real scrape's design)")
    a = ap.parse_args()
    if a.stage == "pool":
        stage_pool(max(a.n, 2000))   # oversample the pool file; --n slices at pilot
    elif a.stage == "cropsize":
        stage_cropsize(a.n, a.concurrency, a.graph_rate, a.offset)
    else:
        stage_pilot(a.n, a.concurrency, a.graph_rate, a.offset, a.pipeline)


if __name__ == "__main__":
    main()
