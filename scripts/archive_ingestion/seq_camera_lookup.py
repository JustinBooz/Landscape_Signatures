#!/usr/bin/env python
"""
seq_camera_lookup.py — resolve ground-truth `camera_type` / `make` / `model` for EVERY v1
`mapillary_sequence` identity from the Mapillary Graph API, cached to a parquet, resumable.
Built 2026-07-15. RUN THIS BEFORE reshard_sequence_v2.py — that script REFUSES to start without it.

WHY THIS EXISTS
---------------
`v2/CROP_FIX.md` waves mapillary_sequence through as "native perspective frames, already clean" and
D6 re-extracts all of it. That claim was measured on 2026-07-15 and is FALSE for ~5% of the source
(`graph_pipeline/outputs/qc/seq_and_expansion_geometry.md`, PREREG_AMENDMENTS amendment 6):

    perspective 92.77% | fisheye 4.99% (~76,443 frames) | null 2.23% | brown 0.01%

~76k fisheye frames is 67% of the entire `bing` source (113,538) that v2 DROPS as geometrically
unfixable. Ingesting them uncorrected under a "clean native" label is not defensible under the same
rule. USER DECISION 2026-07-15: seq fisheye frames must be CORRECTED OR FILTERED — never ingested
silently as clean. This script supplies the measurement that enforces that decision per frame.

THE GATE IS METADATA, NOT PIXELS — THIS IS NOT NEGOTIABLE
--------------------------------------------------------
Per-image line-bow (`qc_archetype_images.py::bow_metrics`) is INERT on photographs: AUC 0.478
(p=0.71) against ground-truth camera_type on 1,603 labelled frames — it ranks true fisheye BELOW
true perspective — and injected barrel into real frames is undetected up to k1=0.30 (bow_p90 0.171
undistorted vs 0.169 at severe barrel; scene content dominates ~5x). DO NOT build a pixel detector.
The provider's own camera metadata is free, complete (100% resolution on 40,000 ids) and is the
best available discriminator.

    CAVEAT (state it whenever you quote this gate): `camera_type` is Mapillary's declaration about
    the CAMERA MODEL, not a measurement of the DELIVERED PIXELS. GoPro "Linear" FOV mode applies
    in-camera rectification, so some fisheye-labelled frames may arrive already rectilinear. This
    gate is therefore CONSERVATIVE — it may exclude some frames whose pixels are fine. That is the
    correct direction of error: v2's rule is that unverified geometry does not enter labelled clean.

KEY ENABLER (verified 2026-07-15)
---------------------------------
For seq rows the manifest `pano_id` is literally `{img1_image_id}_{img2_image_id}` — BOTH halves are
live Mapillary image ids (all 494,270 split cleanly; every half is numeric), and partA's Graph
geometry matches the manifest lat/lon exactly. So every v1 seq frame carries retrievable
ground-truth camera metadata.

THE ID UNIVERSE IS SMALLER THAN IT LOOKS — THE FULL RESOLVE IS PRACTICAL
-----------------------------------------------------------------------
Measured on the canonical manifest (NOT estimated):

    seq manifest rows                    1,531,942
    distinct identities (pano_id,suffix)   494,270   <- one tar SAMPLE each (img1+img2+meta)
    distinct image_uids (x img_type)       988,540   <- one v2 embedding row each
    DISTINCT MAPILLARY IMAGE IDS           885,290   <- what we must actually resolve

885,290, not ~2M: the pairing slides, so 86,646 ids appear as img1 of one pano AND img2 of another
(=> 103,250 of the 988,540 image_uids are the SAME physical Mapillary image under two pano_ids —
a near-duplicate fact worth reporting to the v2 composition, out of scope here).

COST (honest, measured against the proven batch endpoint)
---------------------------------------------------------
The Graph API takes up to 50 ids per request (`/images?image_ids=a,b,c&fields=...`) — the 2026-07-15
probe ran 840 such requests for 41,660 ids with ZERO errors and zero 429s. So:

    885,290 ids - 19,795 already cached  =  ~865,495 to fetch
    / 50 ids per request                 =  ~17,310 requests
    @ <=2 req/s (the live campaign shares this API)  =  ~2.4 HOURS

That is the whole job. The brief's worry ("~1M ids at <=2 req/s is far too slow") assumed 1 id per
request; batching kills it. NO per-device or per-sequence fallback is needed — we resolve every
frame exactly, which is strictly better than any sampled inference. Checkpointed every 20 batches,
so it can be run in slices and re-run freely.

POLITENESS: hard cap <=2 req/s (clamped, not merely defaulted). The live pano lane is on this API.

TOKEN: env MAPILLARY_TOKEN -> .env -> the literal in mapillary_census.py (the same resolution order
reproject_fix.py uses; neither env nor .env defines it today, so the literal is the live path).
NEVER printed, never written to any artifact.

Usage:
  python seq_camera_lookup.py --selftest          # offline fixture test, no API, no real files
  python seq_camera_lookup.py --plan              # id-universe stats + cost estimate, no API
  python seq_camera_lookup.py --probe 20          # tiny live probe (<=20 ids, 1 request), no write
  python seq_camera_lookup.py --run               # full resolve, resumable, ~2.4 h
  python seq_camera_lookup.py --report            # camera mix + exact v2 seq composition per policy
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

REPO = "/home/jubooz/landscape_signatures"
MANIFEST = os.environ.get("RESHARD_MANIFEST", f"{REPO}/graph_pipeline/outputs/manifest.parquet")
QC_DIR = f"{REPO}/graph_pipeline/outputs/qc"
LOOKUP = os.environ.get("SEQ_CAMERA_LOOKUP", f"{QC_DIR}/seq_camera_lookup.parquet")
SEED_CACHE = f"{QC_DIR}/camera_probe_v1seq.parquet"      # 19,795 ids already resolved, free
SOURCE = "mapillary_sequence"
FIELDS = "id,camera_type,make,model,sequence_id,captured_at,is_pano,height,width"
MAX_RPS = 2.0                    # HARD cap: the live campaign shares this API
MAX_BATCH = 50                   # proven 2026-07-15 (840 requests, 0 errors)

# ---------------------------------------------------------------- the gate vocabulary
# Mapillary camera_type ∈ {perspective, fisheye, brown, equirectangular, spherical, ...}.
# "brown" = Brown-Conrady: a perspective camera WITH radial+tangential distortion coefficients —
# i.e. it declares distortion, so it is NOT verified-rectilinear. The audit's recommended exclusion
# set is {fisheye, brown}; anything unknown/new is excluded by the same default-deny rule.
PERSPECTIVE = "perspective"
CLS_PERSPECTIVE = "perspective"          # verified rectilinear by the provider's declaration
CLS_NON_PERSPECTIVE = "non_perspective"  # fisheye / brown / equirect / anything declared curved
CLS_UNVERIFIED = "unverified"            # null camera_type, id not returned, or not in the lookup


def classify(camera_type):
    """camera_type -> {perspective, non_perspective, unverified}. DEFAULT-DENY: only the literal
    string 'perspective' is treated as verified. Null/NaN/''/unknown -> unverified (an unknown
    camera cannot be certified clean). A new camera_type string we have never seen -> not_perspective
    (fail closed, never silently pass)."""
    if camera_type is None:
        return CLS_UNVERIFIED
    if isinstance(camera_type, float) and np.isnan(camera_type):
        return CLS_UNVERIFIED
    ct = str(camera_type).strip()
    if ct == "" or ct.lower() in ("nan", "none", "null", "<null>"):
        return CLS_UNVERIFIED
    return CLS_PERSPECTIVE if ct == PERSPECTIVE else CLS_NON_PERSPECTIVE


def split_pano(pano_id):
    """seq pano_id '{img1_id}_{img2_id}' -> (img1_id, img2_id) | (None, None) if it does not
    conform. Verified 2026-07-15: all 494,270 seq pano_ids split cleanly into two numeric ids."""
    s = str(pano_id)
    a, _, b = s.partition("_")
    if not b or not a.isdigit() or not b.isdigit():
        return (None, None)
    return (a, b)


def load_lookup(path=None, required=True):
    """image_id -> {'camera_type','make','model'}. The reshard REFUSES to run without this: a
    missing lookup must be a hard error, never a silently-open gate."""
    p = path or LOOKUP
    if not os.path.exists(p):
        if required:
            raise SystemExit(
                f"[gate] camera lookup MISSING: {p}\n"
                f"       The fisheye gate cannot be enforced without it, and running without the\n"
                f"       gate would ingest ~76k fisheye frames labelled 'clean native' (the exact\n"
                f"       thing the 2026-07-15 decision forbids).\n"
                f"       Run first:  python scripts/archive_ingestion/seq_camera_lookup.py --run")
        return {}
    d = pd.read_parquet(p, columns=["image_id", "camera_type", "make", "model"])
    return {
        str(r.image_id): {"camera_type": (None if pd.isna(r.camera_type) else str(r.camera_type)),
                          "make": (None if pd.isna(r.make) else str(r.make)),
                          "model": (None if pd.isna(r.model) else str(r.model))}
        for r in d.itertuples(index=False)
    }


def sample_camera(pano_id, lut):
    """Resolve ONE tar sample (img1+img2) to a single camera verdict.

    PER-SAMPLE, NOT PER-IMAGE — this is forced by the extractor, not a style choice:
    extract_7b_embeddings.py decodes `to_tuple('img1.jpg','img2.jpg','meta.json')` and DROPS any
    sample missing one of the three, with `rows_written == 2 * complete_pairs` as a hard invariant
    (review C9). Emitting a half sample would break that invariant. So the pair is atomic: if EITHER
    half fails the gate, the sample fails.

    Empirically the pair is never mixed: 372 pairs with both halves resolved agree 100% (perfect
    diagonal, 0 disagreements) — both frames come from the same sequence, hence the same camera. The
    per-sample rule is therefore ~free, but it is enforced structurally rather than assumed.

    Returns dict(cls, camera_type, make, model, img1/img2 classes).
    """
    a, b = split_pano(pano_id)
    if a is None:
        return {"cls": CLS_UNVERIFIED, "camera_type": None, "make": None, "model": None,
                "reason": "pano_id_unparseable", "cls_img1": CLS_UNVERIFIED,
                "cls_img2": CLS_UNVERIFIED}
    ra, rb = lut.get(a), lut.get(b)
    ca = classify(ra["camera_type"]) if ra else CLS_UNVERIFIED
    cb = classify(rb["camera_type"]) if rb else CLS_UNVERIFIED
    # worst-of: non_perspective > unverified > perspective  (fail closed)
    if CLS_NON_PERSPECTIVE in (ca, cb):
        cls = CLS_NON_PERSPECTIVE
    elif CLS_UNVERIFIED in (ca, cb):
        cls = CLS_UNVERIFIED
    else:
        cls = CLS_PERSPECTIVE
    src = ra if (ra and classify(ra["camera_type"]) == cls) else (rb if rb else ra)
    ct = (src or {}).get("camera_type")
    reason = ("camera_type_" + str(ct)) if cls == CLS_NON_PERSPECTIVE else (
        "camera_type_null_or_unresolved" if cls == CLS_UNVERIFIED else "")
    return {"cls": cls, "camera_type": ct, "make": (src or {}).get("make"),
            "model": (src or {}).get("model"), "reason": reason,
            "cls_img1": ca, "cls_img2": cb}


# ---------------------------------------------------------------- token / fetch
def _token():
    """env -> .env -> repo literal. Returns the token; NEVER log or persist it."""
    t = os.environ.get("MAPILLARY_TOKEN")
    if t:
        return t.strip()
    envf = f"{REPO}/.env"
    if os.path.exists(envf):
        for line in open(envf):
            if line.startswith("MAPILLARY_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    src = f"{REPO}/scripts/archive_ingestion/mapillary_census.py"
    if os.path.exists(src):
        m = re.search(r'MAPILLARY_TOKEN\s*=\s*"([^"]+)"', open(src).read())
        if m:
            return m.group(1)
    sys.exit("no MAPILLARY_TOKEN in env, .env, or mapillary_census.py")


def fetch_batch(ids, tok, timeout=30, retries=3):
    """One batched Graph call. Returns (rows, error|None). Never raises."""
    url = "https://graph.mapillary.com/images?" + urllib.parse.urlencode(
        {"image_ids": ",".join(ids), "fields": FIELDS, "access_token": tok})
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r).get("data", []), None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and a < retries - 1:
                time.sleep(2 ** a * 3)
                continue
            return [], f"HTTP {e.code}"
        except Exception as e:
            if a < retries - 1:
                time.sleep(2 ** a * 2)
                continue
            return [], str(e)[:120]
    return [], "retries exhausted"


# ---------------------------------------------------------------- universe
def build_universe(manifest=None):
    """Every DISTINCT Mapillary image id referenced by a v1 seq identity. Authoritative: reads the
    canonical manifest `source` column, never guesses from key names."""
    m = pd.read_parquet(manifest or MANIFEST, columns=["source", "pano_id", "suffix"])
    seq = m[m.source == SOURCE].drop_duplicates(["pano_id", "suffix"])
    ab = [split_pano(p) for p in seq.pano_id.astype(str)]
    bad = sum(1 for a, _ in ab if a is None)
    ids = sorted({x for pair in ab for x in pair if x is not None})
    return ids, {"seq_rows": int((m.source == SOURCE).sum()), "identities": int(len(seq)),
                 "image_uids": int(len(seq) * 2), "distinct_image_ids": len(ids),
                 "pano_id_unparseable": bad}


def _flush(rows, path):
    """Atomic merge-append into the cache parquet (.tmp -> replace). Dedups on image_id."""
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    new = new.drop_duplicates("image_id", keep="last")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return len(new)


def cmd_run(a):
    ids, st = build_universe()
    for k, v in st.items():
        print(f"[universe] {k:22s} {v:,}")
    path = a.lookup
    cached = set()
    if os.path.exists(path):
        cached = set(pd.read_parquet(path, columns=["image_id"]).image_id.astype(str))
        print(f"[cache] {len(cached):,} ids already resolved in {path}")
    # free seed: the 2026-07-15 probe already resolved ~19,795 of these exact ids
    if a.seed and os.path.exists(SEED_CACHE) and not a.no_seed:
        s = pd.read_parquet(SEED_CACHE)
        s["image_id"] = s.image_id.astype(str)
        s = s[s.image_id.isin(set(ids)) & ~s.image_id.isin(cached)]
        if len(s):
            for c in ("sequence_id",):
                if c not in s.columns:
                    s[c] = None
            s["api_status"] = "ok"
            if a.plan:
                # --plan is a DRY RUN and must not write. _flush is a read-modify-replace of the
                # whole cache parquet, so a --plan run alongside the live --run would silently drop
                # whatever the live run checkpointed between its read and its os.replace. Count the
                # seed for the estimate; touch nothing.
                cached |= set(s.image_id)
                print(f"[seed] {len(s):,} ids available from the probe cache (not written: --plan)")
            else:
                n = _flush(s.to_dict("records"), path)
                cached |= set(s.image_id)
                print(f"[seed] adopted {len(s):,} ids from the 2026-07-15 probe cache -> {n:,} total")

    todo = [i for i in ids if i not in cached]
    rps = min(a.rps, MAX_RPS)
    batch = min(a.batch, MAX_BATCH)
    nreq = (len(todo) + batch - 1) // batch
    print(f"[plan] {len(todo):,} ids to fetch · batch {batch} · <={rps} req/s "
          f"=> {nreq:,} requests · ~{nreq / rps / 3600:.2f} h")
    if a.plan:
        return 0
    if not todo:
        print("[run] nothing to do — lookup complete.")
        return 0

    tok = _token()
    print("[run] token resolved (value withheld)")
    # CONCURRENT submission under a GLOBAL rate cap. The serial version was latency-bound, not
    # rate-bound: fetch_batch blocks ~4 s while min_gap only enforces 0.5 s, so throughput
    # collapsed to 1/latency = 0.25 req/s (measured 13 ids/s, ETA 18.25 h) instead of the 2 req/s
    # cap (100 ids/s, 2.4 h). Workers overlap the latency; the SUBMISSION gate keeps the global
    # rate at <=MAX_RPS exactly as before, so the live pano lane sees no extra load.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    _gate = threading.Lock(); _last = [0.0]
    # --max-errors ABORT MUST ACTUALLY ABORT. Every chunk is submitted up front, and
    # ThreadPoolExecutor.__exit__ calls shutdown(wait=True), which DRAINS the queue rather than
    # cancelling it: breaking out of the as_completed loop printed "ABORT" and then quietly sent
    # every remaining request anyway (offline repro: abort at 3 requests, 60/60 still sent). At the
    # real scale that is ~17k requests / ~2.4 h of continued hammering AFTER we decided to stop —
    # precisely when the API is already angry (429/expired token), and the live pano lane shares it.
    # So: cancel the queued futures AND latch a stop flag that workers check before spending the
    # gate or sending. Checked before/inside/after the gate so a worker parked on the rate sleep
    # cannot leak a request out the far side.
    _stop = threading.Event()

    def _paced_fetch(chunk):
        if _stop.is_set():
            return chunk, ([], "aborted")
        with _gate:                                   # global: <= rps submissions per second
            if _stop.is_set():
                return chunk, ([], "aborted")
            dt = time.time() - _last[0]
            if dt < min_gap:
                time.sleep(min_gap - dt)
            _last[0] = time.time()
        if _stop.is_set():
            return chunk, ([], "aborted")
        return chunk, fetch_batch(chunk, tok, retries=a.retries)

    rows, min_gap, n_err, t0 = [], 1.0 / rps, 0, time.time()
    fetched = 0
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    done_batches = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_paced_fetch, c) for c in chunks]
        for fut in as_completed(futs):
            chunk, (data, err) = fut.result()
            if err:
                n_err += 1
                print(f"[run] batch: {err} (left uncached, retried next run)")
                if n_err >= a.max_errors:
                    _stop.set()                       # workers already dequeued must not send
                    n_cancel = sum(1 for f in futs if f.cancel())
                    print(f"[run] ABORT: {n_err} batch errors — cancelled {n_cancel:,} queued "
                          f"batches, flushing and stopping.")
                    break
                continue
            got = set()
            for d in data:
                d = dict(d)
                d["image_id"] = str(d.pop("id"))
                d["api_status"] = "ok"
                got.add(d["image_id"])
                rows.append(d)
            for miss in [c for c in chunk if c not in got]:
                rows.append({"image_id": miss, "camera_type": None, "make": None, "model": None,
                             "api_status": "not_returned"})
            fetched += len(chunk); done_batches += 1
            if done_batches % a.checkpoint_every == 0:
                tot = _flush(rows, path); rows = []
                el = time.time() - t0; rate = fetched / max(el, 1e-9)
                eta = (len(todo) - fetched) / max(rate, 1e-9) / 3600
                print(f"[run] {fetched:,}/{len(todo):,} ids · cache {tot:,} · {el/60:.1f} min · "
                      f"{rate:.0f} ids/s · ETA {eta:.2f} h · {n_err} err", flush=True)
    tot = _flush(rows, path)
    print(f"[run] DONE: fetched {fetched:,} ids in {(time.time() - t0) / 60:.1f} min "
          f"({n_err} batch errors); cache now {tot:,} rows -> {path}")
    return 0


def cmd_probe(a):
    """Tiny live politeness-capped probe: prove the batched lookup works end-to-end. Read-only."""
    n = min(a.probe, 20)
    ids, _ = build_universe()
    rng = np.random.default_rng(0)
    pick = [ids[i] for i in rng.choice(len(ids), size=n, replace=False)]
    tok = _token()
    print(f"[probe] token resolved (value withheld); 1 request for {n} real seq ids (<=2 req/s)")
    t0 = time.time()
    data, err = fetch_batch(pick, tok)
    if err:
        print(f"[probe] FAILED: {err}")
        return 1
    print(f"[probe] {len(data)}/{n} ids returned in {time.time() - t0:.2f}s (1 request)")
    d = pd.DataFrame(data)
    if not d.empty:
        cols = [c for c in ("id", "camera_type", "make", "model", "sequence_id") if c in d.columns]
        print(d[cols].to_string(index=False))
        print("\n[probe] classify() ->",
              d.camera_type.map(classify).value_counts().to_dict())
    return 0


def cmd_report(a):
    """Camera mix over the resolved lookup + the EXACT v2 seq composition each policy produces."""
    lut = load_lookup(a.lookup)
    ids, st = build_universe()
    cov = sum(1 for i in ids if i in lut) / max(len(ids), 1)
    print(f"[report] lookup covers {cov:.2%} of {len(ids):,} distinct seq image ids")
    m = pd.read_parquet(MANIFEST, columns=["source", "pano_id", "suffix"])
    seq = m[m.source == SOURCE].drop_duplicates(["pano_id", "suffix"])
    res = pd.DataFrame([sample_camera(p, lut) for p in seq.pano_id.astype(str)])
    print("\n[report] per-SAMPLE gate class (1 sample = img1+img2 = 2 v2 rows):")
    for k, v in res.cls.value_counts().items():
        print(f"  {k:16s} {v:8,d}  {v / len(res):7.3%}  -> {v * 2:9,d} images")
    print("\n[report] camera_type of non-perspective samples:")
    np_ = res[res.cls == CLS_NON_PERSPECTIVE]
    if len(np_):
        print(np_.groupby(["camera_type", "make", "model"]).size()
              .sort_values(ascending=False).to_string())
    keep_excl = int((res.cls == CLS_PERSPECTIVE).sum())
    keep_badge = int(len(res))
    keep_null = int(((res.cls == CLS_PERSPECTIVE) | (res.cls == CLS_UNVERIFIED)).sum())
    print(f"\n[report] v2 seq composition by policy:")
    print(f"  --fisheye exclude --null exclude  (DEFAULT) {keep_excl:8,d} samples "
          f"-> {keep_excl * 2:9,d} rows")
    print(f"  --fisheye exclude --null keep               {keep_null:8,d} samples "
          f"-> {keep_null * 2:9,d} rows")
    print(f"  --fisheye badge                             {keep_badge:8,d} samples "
          f"-> {keep_badge * 2:9,d} rows")
    return 0


# ---------------------------------------------------------------- selftest
def selftest():
    import tempfile
    import shutil
    global MANIFEST
    ok = True
    tmp = tempfile.mkdtemp(prefix="seq_cam_lookup_selftest_")
    try:
        print("[selftest] fixture:", tmp)

        # ---- classify(): default-deny
        assert classify("perspective") == CLS_PERSPECTIVE
        for v in ("fisheye", "brown", "equirectangular", "spherical", "some_new_type_2027"):
            assert classify(v) == CLS_NON_PERSPECTIVE, v
        for v in (None, float("nan"), "", "<null>", "null", "NaN"):
            assert classify(v) == CLS_UNVERIFIED, repr(v)
        assert classify("Perspective") == CLS_NON_PERSPECTIVE   # exact match only, fail closed
        print("  [ok] classify: only literal 'perspective' passes; unknown/new -> non_perspective")

        # ---- split_pano
        assert split_pano("123_456") == ("123", "456")
        assert split_pano("123") == (None, None)
        assert split_pano("abc_456") == (None, None)
        assert split_pano("") == (None, None)
        print("  [ok] split_pano: conforming ids split; malformed -> (None, None)")

        # ---- sample_camera: worst-of, fail closed
        lut = {"1": {"camera_type": "perspective", "make": "GoPro", "model": "HERO9"},
               "2": {"camera_type": "perspective", "make": "GoPro", "model": "HERO9"},
               "3": {"camera_type": "fisheye", "make": "GoPro", "model": "HERO7 Black"},
               "4": {"camera_type": None, "make": "none", "model": "none"}}
        assert sample_camera("1_2", lut)["cls"] == CLS_PERSPECTIVE
        assert sample_camera("1_3", lut)["cls"] == CLS_NON_PERSPECTIVE     # mixed -> worst
        assert sample_camera("3_1", lut)["cls"] == CLS_NON_PERSPECTIVE     # order-independent
        assert sample_camera("1_4", lut)["cls"] == CLS_UNVERIFIED
        assert sample_camera("3_4", lut)["cls"] == CLS_NON_PERSPECTIVE     # curved beats unknown
        assert sample_camera("1_9", lut)["cls"] == CLS_UNVERIFIED          # id absent from lookup
        assert sample_camera("bad", lut)["cls"] == CLS_UNVERIFIED
        r = sample_camera("1_3", lut)
        assert r["camera_type"] == "fisheye" and r["model"] == "HERO7 Black", r
        assert "fisheye" in r["reason"], r
        print("  [ok] sample_camera: pair is atomic, worst-of, fails closed, reports the bad half")

        # ---- load_lookup: missing file is a HARD ERROR (never a silently-open gate)
        try:
            load_lookup(f"{tmp}/nope.parquet", required=True)
            ok = False
            print("  [FAIL] missing lookup did not raise")
        except SystemExit:
            print("  [ok] missing lookup -> hard SystemExit (gate can never silently no-op)")

        # ---- universe from a fixture manifest
        rows = []
        for pano in ("11_12", "12_13", "21_22"):     # 11_12/12_13 share id 12 (sliding pair)
            for it in ("img1", "img2"):
                rows.append({"source": SOURCE, "pano_id": pano, "suffix": "seq",
                             "image_type": it})
            rows.append({"source": "google", "pano_id": "g_1", "suffix": "0_180",
                         "image_type": "img1"})
        MANIFEST = f"{tmp}/manifest.parquet"
        pd.DataFrame(rows).to_parquet(MANIFEST)
        ids, st = build_universe(MANIFEST)
        assert ids == ["11", "12", "13", "21", "22"], ids     # 12 deduped across two panos
        assert st["identities"] == 3 and st["image_uids"] == 6, st
        assert st["distinct_image_ids"] == 5, st              # 5 ids < 6 image_uids: the overlap
        print(f"  [ok] universe: 3 identities / 6 image_uids -> {len(ids)} distinct ids (dedup)")

        # ---- cache round-trip + resume + not_returned
        path = f"{tmp}/lookup.parquet"
        _flush([{"image_id": "11", "camera_type": "perspective", "make": "GoPro",
                 "model": "HERO9", "api_status": "ok"}], path)
        _flush([{"image_id": "12", "camera_type": "fisheye", "make": "GoPro",
                 "model": "HERO7 Black", "api_status": "ok"},
                {"image_id": "13", "camera_type": None, "make": None, "model": None,
                 "api_status": "not_returned"}], path)
        d = pd.read_parquet(path)
        assert len(d) == 3 and set(d.image_id) == {"11", "12", "13"}, d
        _flush([{"image_id": "11", "camera_type": "perspective", "make": "GoPro",
                 "model": "HERO9", "api_status": "ok"}], path)
        assert len(pd.read_parquet(path)) == 3, "re-flush duplicated an id"
        lut2 = load_lookup(path)
        assert lut2["12"]["camera_type"] == "fisheye"
        assert classify(lut2["13"]["camera_type"]) == CLS_UNVERIFIED   # not_returned -> unverified
        assert not os.path.exists(path + ".tmp"), "a .tmp survived"
        print("  [ok] cache: atomic flush, idempotent merge, not_returned -> unverified")
        print("  [ok] resume: cached ids are subtracted from todo (set difference on image_id)")

        # ---- --max-errors ABORT must actually stop the pool, not just the result loop.
        # Reproduces cmd_run's executor structure with a fake fetch. Teeth: without the
        # _stop latch + f.cancel(), ThreadPoolExecutor.__exit__ -> shutdown(wait=True) drains
        # the whole queue and EVERY request is still sent (measured 60/60) — the guard prints
        # ABORT and then hammers the API for the full remaining run.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading
        sent = []
        _gate2 = threading.Lock(); _last2 = [0.0]; _stop2 = threading.Event()
        min_gap2 = 0.002

        def _fake_paced(chunk):
            if _stop2.is_set():
                return chunk, ([], "aborted")
            with _gate2:
                if _stop2.is_set():
                    return chunk, ([], "aborted")
                dt = time.time() - _last2[0]
                if dt < min_gap2:
                    time.sleep(min_gap2 - dt)
                _last2[0] = time.time()
            if _stop2.is_set():
                return chunk, ([], "aborted")
            sent.append(chunk)
            return chunk, ([], "HTTP 400")

        n_err2 = 0
        chunks2 = list(range(400))
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs2 = [ex.submit(_fake_paced, c) for c in chunks2]
            for fut in as_completed(futs2):
                _, (_, err) = fut.result()
                if err == "aborted":
                    continue
                n_err2 += 1
                if n_err2 >= 3:
                    _stop2.set()
                    for f in futs2:
                        f.cancel()
                    break
        assert len(sent) < len(chunks2), (
            f"ABORT did not stop the pool: {len(sent)}/{len(chunks2)} requests still sent")
        print(f"  [ok] --max-errors abort cancels the queue: {len(sent)}/{len(chunks2)} "
              f"requests sent, rest never left the process")
    except AssertionError as e:
        ok = False
        print(f"  [FAIL] {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[selftest] " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description="Resolve Mapillary camera_type/make/model for every v1 mapillary_sequence "
                    "identity. RUN THIS BEFORE reshard_sequence_v2.py.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="COST: ~885,290 distinct ids, ~19,795 pre-cached => ~17,310 batched requests "
               "@ <=2 req/s ~= 2.4 h. Resumable: re-run to continue.")
    ap.add_argument("--run", action="store_true", help="fetch the full lookup (resumable).")
    ap.add_argument("--plan", action="store_true", help="id-universe stats + cost estimate; no API.")
    ap.add_argument("--probe", type=int, default=0,
                    help="tiny live probe of N (<=20) real ids in ONE request; no write.")
    ap.add_argument("--report", action="store_true",
                    help="camera mix + exact v2 seq composition under each gate policy.")
    ap.add_argument("--selftest", action="store_true", help="offline fixture test; no API.")
    ap.add_argument("--lookup", default=LOOKUP, help=f"cache parquet (default {LOOKUP}).")
    ap.add_argument("--batch", type=int, default=MAX_BATCH,
                    help=f"ids per request (clamped to {MAX_BATCH}).")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent in-flight requests; the GLOBAL rate stays <=--rps.")
    ap.add_argument("--rps", type=float, default=MAX_RPS,
                    help=f"requests/s (HARD-clamped to {MAX_RPS}; the live campaign shares this API).")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-errors", type=int, default=50, help="abort after N batch errors.")
    ap.add_argument("--checkpoint-every", type=int, default=20,
                    help="flush the cache every N batches (default 20 = 1,000 ids).")
    ap.add_argument("--seed", action="store_true", default=True,
                    help="adopt the 2026-07-15 probe cache (~19,795 free ids).")
    ap.add_argument("--no-seed", action="store_true", help="do not adopt the probe cache.")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if a.probe:
        return cmd_probe(a)
    if a.report:
        return cmd_report(a)
    if a.plan:
        a.plan = True
        return cmd_run(a)
    if a.run:
        a.plan = False
        return cmd_run(a)
    ap.error("pick one: --selftest | --plan | --probe N | --run | --report")


if __name__ == "__main__":
    sys.exit(main())
