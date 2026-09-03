#!/usr/bin/env python
"""
mapillary_expansion_scrape.py — download the WS-C expansion frames into WebDataset tars the v2
extractors can read. Built 2026-07-15. Implements `v2/WSC_SCRAPE_SPEC.md` (the spec settles the
hard questions; this script does not re-derive them) + D7 (scrape contract), D11 (seeded global
random order), D16 (crop_version ∈ {0,2}).

WHAT THIS EMITS
---------------
Native `thumb_1024` frames, copied VERBATIM into tars. Nothing is cropped or reprojected, so —
mirroring `reshard_sequence_v2.py`'s rationale (D16 amendment #8) — they are `crop_version=0`,
NOT 2 (2 would falsely claim a correction that never happened) and NOT 1 (1 is the v1 DISTORTED
generation):

    crop_version = 0      "no crop logic was ever applied; pixels are the source camera frame"
    clean_native = true   reprojection = "none"    fov_variant = "native"

`crop_version` participates in `image_uid`, so expansion rows can never collide with a v1 or a
corrected row. Samples are SINGLE-FRAME (`<sample_key>.img.jpg` + `<sample_key>.meta.json`) — there
is no img1/img2 pair. The 7B extractor currently hard-errors on such a tar by design
(`extract_7b_embeddings.py:318-325`); teaching it the single-frame path is a separate lane.

THE GATE IS METADATA, NOT PIXELS — AND IT RUNS AT SEQUENCE LEVEL
---------------------------------------------------------------
A frame enters iff its Mapillary `camera_type` resolves to `perspective`, resolved BEFORE download.
Per-image line-bow is INERT on photographs (AUC 0.478, p=0.71; injected barrel undetected to
k1=0.30) — do NOT build a pixel detector for this (spec §1).

`camera_type` is exactly a SEQUENCE property: 3,941/3,941 multi-frame sequences homogeneous,
ICC = 1.000 (spec §3). So the gate resolves ~1,178 requests / ~10 min instead of 136,651 / ~19 h
(116×). One frame per sequence (lowest id — deterministic, so resume is stable) classifies ~116.

DEFAULT-DENY, and a missing gate is a HARD ERROR. `classify()` is imported from
`seq_camera_lookup.py` (never re-implemented): only the literal string "perspective" passes;
null/unknown/new -> not verified. The device set was 4, then 6, then 7 families — an allow-list
leaks, so anything not literally "perspective" is excluded.

    CAVEAT (quote it whenever you quote this gate): `camera_type` is the provider's declaration
    about the CAMERA MODEL, not a measurement of the DELIVERED PIXELS. GoPro "Linear" rectifies
    in-camera, so some fisheye-labelled frames may arrive already rectilinear. The gate is
    CONSERVATIVE — it may exclude usable frames. That is the correct direction of error, and it is
    the same rule that dropped `bing` (113,538) for geometric unfixability. 215,313 fisheye frames
    is 1.9x the entire dropped bing source.

Sequence pre-pass is not the only check: per-frame `camera_type` rides along FREE in the metadata
call the scrape must make anyway (the thumb URL is signed+expiring, so fetch and download are
paired). Every frame's own camera_type is asserted against its sequence verdict — a mismatch would
falsify ICC = 1.000, so it is a LOUD failure (frame excluded + counted; the run aborts past
--max-gate-violations), never a silent skip.

POLICY B (spec §7, recommended + implemented as the default)
------------------------------------------------------------
Exclude fisheye, KEEP the `<null>` stratum imputed + badged. The nulls are NOT a hidden device
population: 929/929 sibling-resolvable nulls resolve to `perspective`, ZERO to fisheye; they are
per-frame metadata gaps (ICC 0.767), not a camera. Choosing Policy A over B costs 0.40 GPU-days
and 379,519 frames to buy nothing. `--policy a` is available and excludes the unverified stratum.

Every frame carries `gate_verdict` ∈ {perspective, null_imputed, null_unverified} and
`camera_type_source` ∈ {frame, sequence_imputed} — contract, not convenience: the 2026-07-15 user
decision is that a frame's geometric status is NEVER silent.

ORDER IS LOAD-BEARING (D11)
---------------------------
    pool = census[inside_ch & ~is_pano & dist_motorway_m > 0 & ~already_ingested]
    pool = greedy_thin(pool, 10 m)                      # per sequence, by captured_at
    pool = pool[sequence_id not in non_perspective]     # GATE FIRST
    worklist = pool.sample(frac=1, random_state=SHUFFLE_SEED)   # THEN shuffle

Gate before shuffle: D11 only requires truncation be composition-unbiased, but gating first also
makes every prefix fisheye-free and makes the committed corpus size known UP FRONT. The shuffled
worklist is written ONCE (`wsc_worklist.parquet`, carrying shuffle_seed + census_fingerprint +
gate fingerprint) and re-read on resume — never re-derived, since a pandas/numpy bump could
re-order it.

RATE LIMITING — THE BUG THAT BIT TWICE ON 2026-07-15
----------------------------------------------------
1. A min-gap limiter with SERIAL requests is LATENCY-bound, not rate-bound: the seq lookup ran
   13 ids/s against a cap that allowed 100 (fetch blocks ~4 s while the gap enforces 0.5 s =>
   1/latency = 0.25 req/s, not 2). Workers must OVERLAP the latency. `Throttle` here RESERVES a
   slot under the lock and sleeps OUTSIDE it, so N workers overlap while the GLOBAL initiation
   rate stays <= the cap exactly.
2. AIMD halving per RESPONSE collapsed google 281 -> 0.5 rps in seconds (12 halvings): with N
   concurrent workers one rate-limit episode returns N near-simultaneous 429s. ONE halving per
   EPISODE (PENALTY_COOLDOWN_S), floor as a FRACTION of the ceiling, never absolute.

Two SEPARATE budgets: the Graph API (`--rps`, HARD-clamped to 2.0 — the live pano lane shares it;
if they run concurrently, split it explicitly) and fbcdn image downloads (`--dl-rps`, its own
budget, not counted against the Graph cap).

RC CONTRACT (a run that leaves work requeued MUST exit nonzero)
--------------------------------------------------------------
A requeued frame has no image, no done line and no status row — it exists only as an attempts.json
bump, and the contract is that a LATER RUN retries it. Exiting 0 would make a driver doing
`cmd && echo COMPLETE` silently lose it (~24k images nearly lost on 2026-07-15). So: rc=2 when
anything is left requeued. --pilot/--limit keep rc=0 (they are not expected to drain the worklist).

TOKEN: env MAPILLARY_TOKEN -> .env -> HARD FAIL. Deliberately NOT falling back to the literal
committed in `mapillary_census.py:57` (spec §9.3: VERIFIED 2026-07-16: NOT in git history (census.py is untracked; git log --all -S finds nothing) — kept strict anyway: an env/.env token is the right contract;
this scrape must read env/.env and fail loud). NEVER printed, never written to any artifact.

DISK: the expansion is ~730 GB of native frames on top of a growing corrected-crop tree. --plan-only
prints the real projection against real free space, and the writer ABORTS at --min-free-gb rather
than filling the disk.

Usage:
  python mapillary_expansion_scrape.py --selftest        # offline fixtures + stubbed API
  python mapillary_expansion_scrape.py --plan-only       # true worklist size + disk projection
  python mapillary_expansion_scrape.py --gate            # sequence camera_type pre-pass (~10 min)
  python mapillary_expansion_scrape.py --probe 20        # tiny live smoke (<=20 ids), no write
  python mapillary_expansion_scrape.py --pilot 2000 --pilot-seed 0
  python mapillary_expansion_scrape.py --run             # the scrape (resumable)
"""
import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Single source of truth for identity + license + QC — NEVER re-implemented here. The image_uid
# hash string must never drift from reproject_fix (identity is the only v2 join key);
# _selftest_image_uid pins it. classify() is the gate vocabulary, imported so the default-deny
# rule can never fork between the seq lane and this one.
from reproject_fix import image_uid, LICENSE, crop_qc_flags          # noqa: E402
from seq_camera_lookup import classify, CLS_PERSPECTIVE, CLS_NON_PERSPECTIVE, CLS_UNVERIFIED  # noqa: E402

# ---------------------------------------------------------------- config
REPO = "/home/jubooz/landscape_signatures"
CENSUS_DIR = os.environ.get("WSC_CENSUS_DIR",
                            f"{REPO}/graph_pipeline/outputs/mapillary_offroad_census")
CENSUS = os.path.join(CENSUS_DIR, "census_enriched.parquet")
# NOT v2_data/corrected_crops — that tree is LIVE (google/apple re-crop units are writing to it).
OUT_ROOT = os.environ.get("WSC_OUT_ROOT", f"{REPO}/v2_data/expansion_crops/mapillary_expansion")
WORK_DIR = os.environ.get("WSC_WORK_DIR", f"{REPO}/v2_data/expansion_crops/_wsc_work")
POOL_PATH = os.path.join(WORK_DIR, "wsc_pool.parquet")
GATE_PATH = os.path.join(WORK_DIR, "wsc_sequence_camera.parquet")
WORKLIST_PATH = os.path.join(WORK_DIR, "wsc_worklist.parquet")

PROVIDER = "mapillary_expansion"
SUFFIX = "expansion"            # single-frame lane: no yaw/face split to name
IMAGE_TYPE = "img"              # member is <sample_key>.img.jpg (no img1/img2 pair)
VARIANT = "native"              # fov_variant: nothing was reframed
CROP_VERSION = 0                # D16 amendment #8 — verbatim native, no crop logic applied
EXPANSION_LICENSE = "CC-BY-SA-4.0"   # Mapillary is redistributable (cross-checked in selftest)

# D11 registered shuffle seed. REGISTERED HERE, NEVER CHANGED — changing it re-orders the corpus
# and destroys the composition-unbiasedness of every prefix already downloaded.
SHUFFLE_SEED = 0

THIN_SPACING_M = 10.0           # census THIN_SPACING_M (the intended download regime)
CUT_COL = "dist_motorway_m"     # D7 take-all cut: motorway / 0 / new
CUT_THRESHOLD_M = 0.0

GRAPH_URL = "https://graph.mapillary.com/images"
THUMB_FIELD = "thumb_1024_url"  # D7. NOT thumb_2048 (the pano lane's), NOT thumb_original.
# `sequence` — NOT `sequence_id`: the latter is not a valid field name and FAILS SILENTLY
# (0/20 populated, no error, key simply absent). Verified live 2026-07-15 (spec §5.1).
FIELDS = f"id,camera_type,camera_parameters,make,model,sequence,captured_at,is_pano,height,width,{THUMB_FIELD}"
GATE_FIELDS = "id,camera_type,make,model,sequence"

# 2026-08-04: raised 2.0 -> 20.0. The 2.0 cap existed to SHARE the Graph budget with the live
# pano_ch campaign, which has finished — nothing else calls the Graph API now. At batch=50 the
# old cap put a HARD 100 img/s ceiling on the whole run (measured 85 img/s; +128 dl workers and
# connection pooling each moved it <5% because metadata, not bandwidth, was the constraint).
# 20 rps is still ~50x under Mapillary's documented 60k/min entity budget, and --rps is only a
# CEILING: AIMD halves on any 429 down to 5% and recovers, so the provider sets the real rate.
MAX_RPS = 20.0                  # HARD cap on the Graph API
MAX_BATCH = 50                  # proven 2026-07-15 (840 requests, 0 errors)
PENALTY_COOLDOWN_S = 2.0        # one AIMD halving per rate-limit EPISODE
RATE_FLOOR_FRAC = 0.05          # never fall below 5% of the configured ceiling
SHARD_SIZE = 5000               # frames per output tar (~555 MB at the 111 kB census median)
BREAKER_LIMIT = 50              # consecutive batch failures -> abort (rate-limit episode)
MEDIAN_FRAME_BYTES = 92_102     # MEASURED mean on THIS pool (n=1,450 fresh, WSC_FEASIBILITY §3.2).
                                # NOT the census's 110,935 median: that sampled a DIFFERENT
                                # population (unthinned, dist>25 m) and overstates by ~20%.

# gate_verdict vocabulary (spec §4.1) — a frame's geometric status is never silent.
V_PERSPECTIVE = "perspective"          # the frame's own camera_type resolved perspective
V_NULL_IMPUTED = "null_imputed"        # frame camera_type null; its sequence resolved perspective
V_NULL_UNVERIFIED = "null_unverified"  # sequence unresolvable; Policy B keeps + badges it
V_FISHEYE_EXCLUDED = "fisheye_excluded"  # never downloaded (gated at worklist build)
SRC_FRAME = "frame"
SRC_SEQ = "sequence_imputed"


class Transient(Exception):
    """Retryable failure: NEVER produces a done entry — requeued via attempts.json."""


def _assert_out_root():
    """OUT_ROOT is env-overridable, so refuse the trees this lane must never write into:
    `corrected_crops` (LIVE — the google/apple re-crop units are writing there right now),
    `training_data_v2_7b` (LIVE — the 7B extraction stream), and the canonical output dirs (D12).
    A typo'd WSC_OUT_ROOT must fail here, not halfway through 730 GB."""
    rp = os.path.realpath(OUT_ROOT)
    for bad in ("/corrected_crops", "/training_data_v2_7b", "/graph_pipeline/outputs"):
        if bad in rp + "/":
            raise SystemExit(
                f"[out] OUT_ROOT {rp} resolves under {bad} — REFUSING.\n"
                f"      That tree is live (or canonical); the expansion writes to "
                f"v2_data/expansion_crops/. Unset/fix WSC_OUT_ROOT.")


# ---------------------------------------------------------------- token
def _token():
    """env -> .env -> HARD FAIL. Returns the token; NEVER log or persist it.

    Deliberately does NOT fall back to the literal in mapillary_census.py:57 (spec §9.3): that
    token is committed in plaintext and is in git history. A scrape that silently uses it makes
    rotating it break the campaign quietly. Fail loud; the operator adds one line to .env."""
    t = os.environ.get("MAPILLARY_TOKEN")
    if t and t.strip():
        return t.strip()
    envf = f"{REPO}/.env"
    if os.path.exists(envf):
        for line in open(envf):
            line = line.strip()
            if line.startswith("MAPILLARY_TOKEN="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    raise SystemExit(
        "[token] MAPILLARY_TOKEN not found in env or .env — refusing to run.\n"
        "        This scrape does NOT fall back to the literal committed in mapillary_census.py\n"
        "        (WSC_SCRAPE_SPEC §9.3: VERIFIED 2026-07-16: NOT in git history (census.py is untracked; git log --all -S finds nothing) — kept strict anyway: an env/.env token is the right contract).\n"
        "        Fix:  echo 'MAPILLARY_TOKEN=MLY|...' >> .env      (or export it)")


# ---------------------------------------------------------------- rate limiting
class Throttle:
    """Thread-safe global rate cap + AIMD, modelled on reproject_fix.Throttle.

    RATE-bound, not latency-bound: wait() RESERVES the next slot under the lock and sleeps
    OUTSIDE it, so N workers overlap their in-flight requests while the global INITIATION rate
    stays <= self.rate exactly. (The serial min-gap version measured 13 ids/s against a cap that
    allowed 100 — it enforced a gap between request *completions*, i.e. 1/latency.)

    penalize() halves the rate ONCE per PENALTY_COOLDOWN_S episode down to a FRACTION of the
    ceiling; ok() recovers +10% per 50 clean requests. --rps is a CEILING; the provider's live
    behavior sets the operating rate."""

    def __init__(self, rps, name="throttle"):
        self.max_rate = max(float(rps), 0.01)
        self.rate = self.max_rate
        self.name = name
        self._next = 0.0
        self._lock = threading.Lock()
        self._ok_run = 0
        self._last_penalty = -1e9

    def wait(self):
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + (1.0 / self.rate)
        if delay > 0:
            time.sleep(delay)

    def penalize(self, why=""):
        now = time.monotonic()
        with self._lock:
            if now - self._last_penalty < PENALTY_COOLDOWN_S:
                return                      # same episode: N workers -> N 429s -> ONE halving
            self._last_penalty = now
            old = self.rate
            self.rate = max(self.max_rate * RATE_FLOOR_FRAC, self.rate / 2.0)
            self._ok_run = 0
        if self.rate < old:
            print(f"[{self.name}] BACKOFF {old:.2f}->{self.rate:.2f} rps ({why})", flush=True)

    def ok(self):
        with self._lock:
            self._ok_run += 1
            if self._ok_run < 50 or self.rate >= self.max_rate:
                return
            self._ok_run = 0
            self.rate = min(self.max_rate, self.rate * 1.10)
            r = self.rate
        print(f"[{self.name}] recover -> {r:.2f} rps", flush=True)


class Breaker:
    """Consecutive network-stage failure counter: rate-limit-episode protection."""

    def __init__(self, limit=BREAKER_LIMIT):
        self.limit = limit
        self.consec = 0
        self.tripped = False
        self._lock = threading.Lock()

    def ok(self):
        with self._lock:
            self.consec = 0

    def fail(self):
        with self._lock:
            self.consec += 1
            trip = self.consec > self.limit and not self.tripped
            if trip:
                self.tripped = True
        if trip:
            print(f"[breaker] >{self.limit} consecutive batch failures — rate-limit episode? "
                  f"aborting run (worklist preserved; rerun to resume)", flush=True)


# ---------------------------------------------------------------- API
def _graph_get(params, tok, throttle, timeout=30, retries=3):
    """One paced Graph call -> (rows_by_id, error|None). Never raises."""
    url = GRAPH_URL + "?" + urllib.parse.urlencode(dict(params, access_token=tok))
    for a in range(retries):
        throttle.wait()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                throttle.ok()
                return json.load(r).get("data", []), None
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                throttle.penalize(f"http{e.code}")
                if a < retries - 1:
                    time.sleep((2 ** a) * 3)
                    continue
            return [], f"HTTP {e.code}"
        except Exception as e:                                    # noqa: BLE001
            if a < retries - 1:
                time.sleep(2 ** a)
                continue
            return [], type(e).__name__ + ":" + str(e)[:80]
    return [], "retries exhausted"


def fetch_batch(ids, tok, throttle, fields=FIELDS, retries=3):
    """Batched image lookup with per-id fallback.

    A SINGLE deleted/invalid id 400s the ENTIRE batch (verified live by the census). On a genuine
    400 the batch is re-issued per id to isolate the poisoned one(s); ids deleted since the census
    simply do not come back. Returns ({id: row}, error|None) — error is batch-level (transient) only.

    DATA-LOSS BUG, fixed 2026-07-16 — do not "simplify" this back:
      The test used to be `if not err.startswith("HTTP 4")`. But "HTTP 429".startswith("HTTP 4") is
      TRUE, so a pure RATE LIMIT skipped the transient guard and fell into per-id isolation. There
      every call 429'd too, `if e1 is None and d1` silently discarded each error, and the function
      returned `out, None` — ERASING the fact that anything failed. process_batch then saw err=None,
      called breaker.ok() (so the Breaker whose trip message literally reads "rate-limit episode?"
      could never fire on this path), found each id absent from `got`, and wrote it off as
      `dropped_not_returned` = "PERMANENT, not transient". Net effect: a throttle episode DELETED
      LIVE FRAMES from the corpus, exited rc=0 CAMPAIGN_COMPLETE, and reported our own throttling as
      measured provider attrition (D13). Mapillary throttles this lane routinely (6 backoff episodes
      and a collapse to 0.14 rps on 2026-07-16 alone).
    The fix is two-part: (1) ONLY a genuine HTTP 400 may enter isolation — 429/401/403/5xx/network
    all requeue at batch level; (2) if ANY id fails transiently DURING isolation, requeue the whole
    batch rather than let the caller read its absence as a deletion. (2) costs a re-fetch of the
    ids that did succeed, which is nothing: isolation only runs on a real 400, which is rare."""
    data, err = _graph_get({"image_ids": ",".join(ids), "fields": fields}, tok, throttle,
                           retries=retries)
    if err is None:
        return {str(d["id"]): d for d in data if "id" in d}, None
    if not err.startswith("HTTP 400"):
        return {}, err            # 429 / 401 / 403 / 5xx / network: batch-level transient, requeue
    out, transient = {}, 0
    for iid in ids:                          # isolate the poisoned id(s) — genuine 400 only
        d1, e1 = _graph_get({"image_ids": iid, "fields": fields}, tok, throttle, retries=retries)
        if e1 is None:
            if d1:
                out[str(d1[0]["id"])] = d1[0]
            # e1 is None and not d1 -> genuinely absent (deleted since the census): the caller's
            # `dropped_not_returned` is CORRECT for this id, and only for this id.
        elif not e1.startswith("HTTP 400"):
            transient += 1       # throttled/5xx WHILE isolating: absence here proves nothing
    if transient:
        return {}, f"HTTP transient during isolation ({transient}/{len(ids)} ids) — batch requeued"
    return out, None


# CONNECTION-POOLED session (2026-08-04). urllib.request.urlopen opens a FRESH TCP+TLS
# connection per image: measured ~3.2 s/request at 256 workers (81 img/s), and raising
# concurrency 128->256 gained 1.6% because the cost is handshake, not bandwidth. A shared
# pooled session with keep-alive amortises that across thousands of fetches on the same host.
_SESSION = None
_SESSION_LOCK = threading.Lock()
_N502 = [0]


def _bump502():
    """Count transient fbcdn 502s. They are retried, not penalized -- but if the count ever
    grows super-linearly with throughput, 502 IS a load signal and penalize should come back."""
    with _SESSION_LOCK:
        _N502[0] += 1
        n = _N502[0]
    if n % 2000 == 0:
        print(f"[fbcdn] {n:,} transient 502s retried (not rate-penalized)", flush=True)


def _session(pool=512):
    global _SESSION
    if _SESSION is None:
        with _SESSION_LOCK:
            if _SESSION is None:
                import requests
                from requests.adapters import HTTPAdapter
                s = requests.Session()
                s.headers.update({"User-Agent": "landscape-signatures/2.0"})
                ad = HTTPAdapter(pool_connections=64, pool_maxsize=pool, max_retries=0)
                s.mount("https://", ad)
                s.mount("http://", ad)
                _SESSION = s
    return _SESSION


def download(url, throttle, breaker, timeout=60, tries=3):
    """fbcdn thumb GET -> bytes. Its own budget (NOT the Graph API's 2 rps). Raises Transient."""
    last = "?"
    for a in range(tries):
        throttle.wait()
        try:
            r = _session().get(url, timeout=timeout)
            if r.status_code == 200:
                b = r.content
                if b:
                    throttle.ok()
                    breaker.ok()
                    return b
                last = "empty"
            else:
                last = f"http{r.status_code}"
                # 403/404 = the SIGNED url expired -> a fresh fetch mints a new one: transient.
                # 502 is EXCLUDED from penalize (2026-08-04): fbcdn emits it as a transient
                # upstream error at a roughly constant per-request rate, NOT as a rate signal
                # (429 is that). Under the old `>=500` rule each one halved the download rate,
                # and halvings arrived faster than the +10%-per-50-clean recovery -> throughput
                # decayed 115 -> 87 img/s within 4 min. Retried, they cost only the retry.
                if r.status_code == 502:
                    _bump502()
                elif r.status_code == 429 or r.status_code >= 500:
                    throttle.penalize(last)
        except urllib.error.HTTPError as e:                       # kept: other call sites
            last = f"http{e.code}"
            if e.code == 429 or e.code >= 500:
                throttle.penalize(last)
        except Exception as e:                                    # noqa: BLE001
            last = type(e).__name__
        time.sleep(2 ** a)
    raise Transient(f"download: {last}")


# ---------------------------------------------------------------- pool (deterministic, no API)
def _census_fingerprint(path=None):
    p = path or CENSUS
    st = os.stat(p)
    return hashlib.sha1(f"{os.path.basename(p)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def build_pool(census=None, force=False, cache=True):
    """The thinned, pano-free, cut-filtered, not-yet-ingested pool — BEFORE the gate and BEFORE
    the shuffle. Deterministic from the census (no API), so it is cached and fingerprinted.

    Order (spec §2): drop panos FIRST, then thin. Measured to matter by 3 frames out of 6.8M
    (panos and flats effectively never share a sequence), but it is the honest reading of "thin
    the pool you intend to download"."""
    cpath = census or CENSUS
    fp = _census_fingerprint(cpath)
    if cache and not force and os.path.exists(POOL_PATH):
        if _read_meta(POOL_PATH).get("census_fingerprint") == fp:
            return pd.read_parquet(POOL_PATH)
        print("[pool] census fingerprint changed — rebuilding", flush=True)

    cols = ["id", "lon", "lat", "captured_at", "sequence_id", "is_pano", "foot", "compass_angle",
            "creator_id", "organization_id", "quality_score", "lv95_e", "lv95_n", "inside_ch",
            CUT_COL, "already_ingested"]
    df = pd.read_parquet(cpath, columns=cols)
    n0 = len(df)
    df = df[df.inside_ch & (df[CUT_COL] > CUT_THRESHOLD_M) & (~df.already_ingested)]
    n_cut = len(df)
    n_pano = int(df.is_pano.sum())
    df = df[~df.is_pano].reset_index(drop=True)          # D7: panos enter only via the pano lane
    n_flat = len(df)

    # Thin exactly as the census does: per sequence, in captured_at order, 10 m of travel.
    from mapillary_census import _greedy_thin
    seq_codes, _ = pd.factorize(df["sequence_id"])
    order = np.lexsort((df["captured_at"].values, seq_codes))
    e = np.ascontiguousarray(df["lv95_e"].values[order])
    n = np.ascontiguousarray(df["lv95_n"].values[order])
    sc = np.ascontiguousarray(seq_codes[order].astype(np.int64))
    keep_o = _greedy_thin(e, n, sc, np.ones(len(df), dtype=np.bool_), THIN_SPACING_M)
    keep = np.zeros(len(df), dtype=bool)
    keep[order] = keep_o
    pool = df[keep].reset_index(drop=True)
    pool["image_id"] = pool["id"].astype(str)
    pool["sequence_id"] = pool["sequence_id"].astype(str)

    # ⚠️ n_pano here is the UNTHINNED pano count (the census's own `pano_frames` column, 816,261).
    # It is NOT "the pano count of the expansion" — the spec's 345,356 is the pano count of the
    # THINNED pool, 2.4x smaller. Anyone quoting this line's pano number as the latter is wrong.
    print(f"[pool] census {n0:,} -> inside_ch & {CUT_COL}>{CUT_THRESHOLD_M:g} & new {n_cut:,} "
          f"-> −is_pano {n_pano:,} (UNTHINNED count; not the spec's 345,356 thinned figure) "
          f"= flat {n_flat:,} -> thinned {len(pool):,} "
          f"({pool.sequence_id.nunique():,} sequences)", flush=True)
    if cache:
        _write_parquet(pool, POOL_PATH, {"census_fingerprint": fp,
                                         "thin_spacing_m": str(THIN_SPACING_M),
                                         "cut": f"{CUT_COL}>{CUT_THRESHOLD_M:g}"})
    return pool


def _write_parquet(df, path, meta):
    """Atomic .tmp -> rename with parquet key-value metadata (a half-written parquet must never
    be readable — the census convention)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(t.schema.metadata or {})
    md.update({k.encode(): str(v).encode() for k, v in meta.items()})
    t = t.replace_schema_metadata(md)
    pq.write_table(t, path + ".tmp")
    os.replace(path + ".tmp", path)


def _read_meta(path):
    import pyarrow.parquet as pq
    md = pq.read_schema(path).metadata or {}
    return {k.decode(): v.decode() for k, v in md.items() if not k.startswith(b"pandas")}


# ---------------------------------------------------------------- sequence gate
def _seq_probe_ids(pool, exclude_ids=frozenset()):
    """One frame id per sequence: the LOWEST id not already tried. Deterministic, so resume and
    null-escalation are stable (spec §3: 'sample one frame per sequence deterministically, not
    randomly — resumability depends on it'). Escalation = call again with the tried ids excluded,
    which yields each sequence's next-lowest frame."""
    d = pool[["sequence_id", "image_id"]]
    if exclude_ids:
        d = d[~d.image_id.isin(exclude_ids)]
    # numeric sort: Mapillary ids are numeric strings, and "1000" < "999" lexically
    d = d.assign(_k=d.image_id.astype("int64")).sort_values(["sequence_id", "_k"])
    return d.groupby("sequence_id")["image_id"].first()


def load_gate(path=None, required=True):
    """sequence_id -> verdict. Missing = HARD ERROR: running without the gate would ingest
    ~215k fisheye frames labelled 'clean native' — the exact thing the 2026-07-15 decision
    forbids. A gate lookup is NEVER silently open."""
    p = path or GATE_PATH
    if not os.path.exists(p):
        if required:
            raise SystemExit(
                f"[gate] sequence camera lookup MISSING: {p}\n"
                f"       The fisheye gate cannot be enforced without it, and an un-gated scrape\n"
                f"       ingests ~215,313 fisheye frames as 'clean native'.\n"
                f"       Run first:  python {os.path.basename(__file__)} --gate   (~10 min)")
        return {}
    d = pd.read_parquet(p)
    return {str(r.sequence_id): {"cls": r.cls,
                                 "camera_type": None if pd.isna(r.camera_type) else str(r.camera_type),
                                 "make": None if pd.isna(r.make) else str(r.make),
                                 "model": None if pd.isna(r.model) else str(r.model)}
            for r in d.itertuples(index=False)}


def cmd_gate(a):
    """Resolve camera_type per SEQUENCE (~1,178 requests / ~10 min). Resumable + atomic.

    Nulls escalate to sibling frames (spec §6): a sequence is unresolvable only if EVERY sampled
    frame lacks the field. Each round batches only the still-unresolved sequences, so the cost
    of escalation is a rounding error (~5.55% null -> ~66 requests/round)."""
    pool = build_pool(force=a.force_pool)
    seqs = sorted(pool.sequence_id.unique())
    cached = {}
    if os.path.exists(a.gate):
        d = pd.read_parquet(a.gate)
        cached = {str(r.sequence_id): r for r in d.itertuples(index=False)}
        print(f"[gate] {len(cached):,} sequences already resolved in {a.gate}")
    todo = [s for s in seqs if s not in cached or cached[s].cls == CLS_UNVERIFIED]
    nreq = (len(todo) + a.batch - 1) // a.batch
    rps = min(a.rps, MAX_RPS)
    print(f"[gate] {len(seqs):,} sequences · {len(todo):,} to resolve · batch {a.batch} · "
          f"<={rps} req/s => ~{nreq:,} requests · ~{nreq / rps / 60:.1f} min")
    if a.plan_only:
        return 0
    if not todo:
        print("[gate] nothing to do — gate complete.")
        return 0

    tok = _token()
    print("[gate] token resolved (value withheld)", flush=True)
    thr = Throttle(rps, "graph")
    rows = dict((s, dict(sequence_id=s, cls=CLS_UNVERIFIED, camera_type=None, make=None,
                         model=None, probe_image_id=None, api_status="pending", probe_round=-1))
                for s in todo)
    for s, r in cached.items():
        if s in rows and r.cls != CLS_UNVERIFIED:
            rows[s] = r._asdict()

    tried = set()
    for rnd in range(a.gate_rounds):
        pending = [s for s in todo if rows[s]["cls"] == CLS_UNVERIFIED]
        if not pending:
            break
        sub = pool[pool.sequence_id.isin(set(pending))]
        probe = _seq_probe_ids(sub, exclude_ids=tried)
        probe = probe.dropna()
        if probe.empty:
            break
        id2seq = {str(v): str(k) for k, v in probe.items()}
        ids = list(id2seq)
        tried |= set(ids)
        chunks = [ids[i:i + a.batch] for i in range(0, len(ids), a.batch)]
        print(f"[gate] round {rnd}: {len(pending):,} unresolved sequences · {len(chunks):,} "
              f"requests", flush=True)
        n_err = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(fetch_batch, c, tok, thr, GATE_FIELDS, a.retries) for c in chunks]
            for i, fut in enumerate(as_completed(futs)):
                got, err = fut.result()
                if err:
                    n_err += 1
                    print(f"[gate] batch: {err}", flush=True)
                    continue
                for iid, d in got.items():
                    s = id2seq.get(iid) or str(d.get("sequence", ""))
                    if s not in rows:
                        continue
                    ct = d.get("camera_type")
                    rows[s].update(cls=classify(ct), camera_type=ct, make=d.get("make"),
                                   model=d.get("model"), probe_image_id=iid,
                                   api_status="ok", probe_round=rnd)
                if (i + 1) % 50 == 0:
                    _flush_gate(rows, a.gate)
                    print(f"[gate] {i + 1:,}/{len(chunks):,} requests", flush=True)
        _flush_gate(rows, a.gate)
        if n_err:
            print(f"[gate] round {rnd}: {n_err} batch errors (retried next run)")

    n = _flush_gate(rows, a.gate)
    d = pd.read_parquet(a.gate)
    print(f"[gate] DONE: {n:,} sequences cached -> {a.gate}")
    print(d.cls.value_counts().to_string())
    ng = d[d.cls == CLS_NON_PERSPECTIVE]
    if len(ng):
        print("\n[gate] excluded devices:")
        print(ng.groupby(["camera_type", "make", "model"]).size()
              .sort_values(ascending=False).to_string())
    return 0


def _flush_gate(rows, path):
    d = pd.DataFrame(list(rows.values()))
    if os.path.exists(path):
        d = pd.concat([pd.read_parquet(path), d], ignore_index=True)
        # keep the RESOLVED row when a sequence appears twice (a later round resolved it)
        d["_rank"] = (d.cls == CLS_UNVERIFIED).astype(int)
        d = d.sort_values("_rank").drop_duplicates("sequence_id", keep="first").drop(columns="_rank")
    _write_parquet(d.reset_index(drop=True), path, {"gate_field": "camera_type"})
    return len(d)


# ---------------------------------------------------------------- worklist (gate -> shuffle)
def build_worklist(a, pool=None, gate=None):
    """GATE FIRST, THEN SHUFFLE (spec §4.4). Written ONCE and re-read on resume — never
    re-derived, since a pandas/numpy bump could re-order it."""
    pool = build_pool() if pool is None else pool
    gate = load_gate(a.gate) if gate is None else gate

    cls = pool.sequence_id.map(lambda s: (gate.get(s) or {}).get("cls", CLS_UNVERIFIED))
    n_seq_missing = int(sum(1 for s in pool.sequence_id.unique() if s not in gate))
    if n_seq_missing:
        # DEFAULT-DENY, loudly: an un-resolved sequence is not silently perspective.
        raise SystemExit(
            f"[gate] {n_seq_missing:,} of {pool.sequence_id.nunique():,} pool sequences are ABSENT "
            f"from {a.gate}.\n"
            f"       Refusing to build a worklist against a partial gate (an absent sequence would\n"
            f"       have to be guessed, and guessing is how fisheye enters labelled clean).\n"
            f"       Run:  python {os.path.basename(__file__)} --gate")

    keep_fisheye = cls != CLS_NON_PERSPECTIVE
    n_fish = int((~keep_fisheye).sum())
    wl = pool[keep_fisheye].copy()
    wl["seq_cls"] = cls[keep_fisheye].values
    wl["seq_camera_type"] = wl.sequence_id.map(lambda s: (gate.get(s) or {}).get("camera_type"))

    n_unver = int((wl.seq_cls == CLS_UNVERIFIED).sum())
    if a.policy == "a":                       # strict: verified perspective only
        wl = wl[wl.seq_cls == CLS_PERSPECTIVE].copy()
    wl["gate_verdict_seq"] = np.where(wl.seq_cls == CLS_PERSPECTIVE, V_PERSPECTIVE,
                                      V_NULL_UNVERIFIED)

    # D11: THEN shuffle. Seeded, registered, never re-derived.
    wl = wl.sample(frac=1, random_state=SHUFFLE_SEED).reset_index(drop=True)
    wl["wl_pos"] = np.arange(len(wl), dtype=np.int64)

    print(f"[worklist] thinned pool {len(pool):,} − fisheye sequences {n_fish:,} "
          f"= {len(pool) - n_fish:,}")
    print(f"[worklist] unverified (null) stratum {n_unver:,} — policy {a.policy.upper()}: "
          f"{'EXCLUDED' if a.policy == 'a' else 'KEPT (imputed + badged)'}")
    print(f"[worklist] FINAL {len(wl):,} frames · shuffled with seed {SHUFFLE_SEED}")
    return wl


def load_or_build_worklist(a):
    fp = _census_fingerprint()
    if os.path.exists(a.worklist) and not a.rebuild_worklist:
        m = _read_meta(a.worklist)
        # VERBATIM path (2026-08-04, D14 re-download): the census fingerprint is
        # sha1(basename|size|MTIME_NS), so touching/copying the census file breaks it even when
        # the content is byte-identical. D11's guarantee is about never RE-DERIVING (which would
        # re-order); loading the pinned worklist VERBATIM preserves the order exactly, which is
        # the thing the check protects. The override is explicit, verified against the pinned
        # id ledger, and recorded — never silent.
        if a.use_worklist_verbatim and m.get("census_fingerprint") != fp:
            wl = pd.read_parquet(a.worklist)
            ledger = os.path.join(os.path.dirname(a.worklist), "..", "mapillary_expansion",
                                  "done_ids.txt")
            n_led = sum(1 for _ in open(ledger)) if os.path.exists(ledger) else None
            if n_led is not None and n_led != len(wl):
                raise SystemExit(f"[worklist] VERBATIM refused: worklist {len(wl):,} rows != "
                                 f"pinned ledger {n_led:,} — not the same corpus.")
            print(f"[worklist] VERBATIM: {len(wl):,} frames loaded UNCHANGED from {a.worklist}\n"
                  f"       census fingerprint mismatch ACKNOWLEDGED (on disk {fp}, worklist "
                  f"{m.get('census_fingerprint')}) — order preserved because nothing is "
                  f"re-derived; ledger cross-check {'OK' if n_led else 'skipped'}.")
            return wl
        if m.get("census_fingerprint") != fp:
            raise SystemExit(
                f"[worklist] {a.worklist} was built from a DIFFERENT census "
                f"({m.get('census_fingerprint')} != {fp}).\n"
                f"       Re-deriving it would re-order the corpus and break D11's guarantee that\n"
                f"       every downloaded prefix is composition-unbiased. Pass --rebuild-worklist\n"
                f"       ONLY if you intend to start the expansion over.")
        if m.get("shuffle_seed") != str(SHUFFLE_SEED):
            raise SystemExit(f"[worklist] seed drift: on disk {m.get('shuffle_seed')} != "
                             f"{SHUFFLE_SEED}")
        if m.get("policy") != a.policy:
            raise SystemExit(f"[worklist] policy drift: on disk {m.get('policy')} != {a.policy}; "
                             f"pass --policy {m.get('policy')} or --rebuild-worklist")
        wl = pd.read_parquet(a.worklist)
        print(f"[worklist] loaded {len(wl):,} frames from {a.worklist} (seed {SHUFFLE_SEED}, "
              f"policy {m.get('policy', '?').upper()})")
        return wl
    wl = build_worklist(a)
    _write_parquet(wl, a.worklist, {"census_fingerprint": fp, "shuffle_seed": str(SHUFFLE_SEED),
                                    "policy": a.policy, "thin_spacing_m": str(THIN_SPACING_M),
                                    "cut": f"{CUT_COL}>{CUT_THRESHOLD_M:g}",
                                    "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[worklist] wrote {a.worklist} (written ONCE; re-read on resume)")
    return wl


# ---------------------------------------------------------------- ledger
class ExpansionLedger:
    """Owns done_ids.txt (append-only), status/status-*.parquet and status/attempts.json.

    Invariants (mirroring reproject_fix.SourceLedger): errors NEVER enter done; a frame enters
    done only after (a) the shard tar containing it is finalized, or (b) it is permanently
    dropped. Status rows are written BEFORE done lines."""

    def __init__(self, out_root=None, max_attempts=3):
        if out_root is None:
            _assert_out_root()
        self.dir = out_root or OUT_ROOT
        os.makedirs(f"{self.dir}/status", exist_ok=True)
        self.done_path = f"{self.dir}/done_ids.txt"
        self.attempts_path = f"{self.dir}/status/attempts.json"
        self.max_attempts = max_attempts
        self.attempts = {}
        if os.path.exists(self.attempts_path):
            with open(self.attempts_path) as f:
                self.attempts = json.load(f)
        # Prune attempts entries for frames that are ALREADY DONE: entries orphaned by an
        # interrupted run persist forever and make a finished source look like it has pending
        # work (observed 2026-07-15 on mapillary_pano: 445 stale entries survived a
        # CAMPAIGN_COMPLETE and cost real diagnosis time). done is the authority on what is
        # finished; attempts is only a retry counter for UN-done work.
        if self.attempts and os.path.exists(self.done_path):
            done = self.load_done()
            stale = [k for k in self.attempts if k in done]
            for k in stale:
                self.attempts.pop(k, None)
            if stale:
                print(f"[ledger] pruned {len(stale):,} stale attempts entries (already done)",
                      flush=True)
        self.buf = []
        self.done_buf = []
        # Frames this run left UN-DONE: no image, no done line, no status row — they exist ONLY as
        # an attempts bump, and the contract is that a LATER RUN retries them. main() exits
        # nonzero when this is >0 so a driver doing `cmd && echo COMPLETE` cannot lose them.
        self.requeued = 0
        self._lock = threading.Lock()
        ex = glob.glob(f"{self.dir}/status/status-*.parquet")
        self.chunk = 1 + max([int(os.path.basename(p).split("-")[1].split(".")[0]) for p in ex],
                             default=-1)
        self._err_since_save = 0

    def load_done(self):
        if not os.path.exists(self.done_path):
            return set()
        with open(self.done_path) as f:
            return {ln.strip() for ln in f if ln.strip()}

    def expect(self, records):
        """Stage status rows for frames written into the OPEN shard. They become done only when
        that shard is finalized (flushed) — a crash mid-shard re-downloads them."""
        with self._lock:
            self._pending = getattr(self, "_pending", [])
            self._pending.extend(records)

    def frames_flushed(self, ids):
        with self._lock:
            pend = getattr(self, "_pending", [])
            keep, mine = [], []
            # str() BOTH sides: image_id is an int64 in the census/meta but a str everywhere in
            # the ledger, and an int-vs-str mismatch here silently sends every status row to
            # `keep` — the frame lands in done_ids with NO status row (breaking the spec §4.5
            # invariant "done = crop on disk AND row in the progress parquet") while _pending
            # grows to the size of the corpus. Caught by _selftest; do not "simplify" this.
            idset = {str(i) for i in ids}
            for r in pend:
                (mine if str(r["image_id"]) in idset else keep).append(r)
            self._pending = keep
            self.buf.extend(mine)
            self.done_buf.extend(idset)
            for i in idset:
                self.attempts.pop(str(i), None)
        self._write()

    def record_drop(self, image_id, record):
        """Permanent drop: status row AND a done entry (never reattempted)."""
        with self._lock:
            self.buf.append(record)
            self.done_buf.append(str(image_id))
            self.attempts.pop(str(image_id), None)
            n = len(self.done_buf)
        if n >= 500:
            self._write()

    def record_error(self, image_id, why=None):
        """Transient failure: bump attempts, NO done entry -> requeued next run. Permanent drop
        once attempts >= max_attempts. Returns 'transient' | 'permanent'."""
        k = str(image_id)
        with self._lock:
            n = self.attempts.get(k, 0) + 1
            self.attempts[k] = n
            self._err_since_save += 1
            save = self._err_since_save >= 25
        if save:
            self._save_attempts()
        if n >= self.max_attempts:
            self.record_drop(image_id, {"image_id": k, "provider": PROVIDER,
                                        "resolve": "dropped_error_permanent", "attempts": n,
                                        "last_error": str(why)[:200] if why else None})
            return "permanent"
        with self._lock:
            self.requeued += 1
        return "transient"

    def _write(self):
        with self._lock:
            buf, self.buf = self.buf, []
            done, self.done_buf = self.done_buf, []
            chunk = self.chunk
            if buf:
                self.chunk += 1
        if buf:
            pd.DataFrame(buf).to_parquet(f"{self.dir}/status/status-{chunk:06d}.parquet.tmp")
            os.replace(f"{self.dir}/status/status-{chunk:06d}.parquet.tmp",
                       f"{self.dir}/status/status-{chunk:06d}.parquet")
        if done:                                  # done LAST, after the status rows exist
            with open(self.done_path, "a") as f:
                for i in done:
                    f.write(f"{i}\n")
                f.flush()
                os.fsync(f.fileno())

    def _save_attempts(self):
        with self._lock:
            snap = dict(self.attempts)
        tmp = self.attempts_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snap, f)
        os.replace(tmp, self.attempts_path)
        self._err_since_save = 0

    def close(self):
        self._write()
        self._save_attempts()


# ---------------------------------------------------------------- writer
class ShardWriter:
    """Tar writer for the expansion lane. NOT concurrency-safe: every add() must come from the
    single writer thread (the main loop). A frame is done ONLY when its shard tar is finalized,
    so a crash mid-shard re-downloads the .part shard's frames instead of skipping them."""

    def __init__(self, ledger, out_root=None, shard_size=SHARD_SIZE, min_free_gb=0.0):
        if out_root is None:
            _assert_out_root()
        self.dir = out_root or f"{OUT_ROOT}/native"
        os.makedirs(self.dir, exist_ok=True)
        self.ledger = ledger
        self.shard_size = shard_size
        self.min_free_gb = min_free_gb
        self.shard_idx = self._resume_shard_idx()
        self.count = 0
        self.tf = None
        self._fobj = None
        self.ids = []
        self.qc_imgs = 0
        self.qc_flagged = 0

    def _resume_shard_idx(self):
        ex = sorted(glob.glob(f"{self.dir}/expansion-{PROVIDER}-*.tar"))
        return (int(os.path.basename(ex[-1]).split("-")[-1].split(".")[0]) + 1) if ex else 0

    def _check_disk(self):
        if self.min_free_gb <= 0:
            return
        free = shutil.disk_usage(self.dir).free / 1e9
        if free < self.min_free_gb:
            raise SystemExit(
                f"[disk] {free:.0f} GB free < --min-free-gb {self.min_free_gb:.0f} — stopping "
                f"BEFORE opening a new shard.\n"
                f"       Work is preserved: finalized tars + done_ids are intact, the rest "
                f"requeues on the next run.")

    def _open(self):
        self._check_disk()
        self._path = f"{self.dir}/expansion-{PROVIDER}-{self.shard_idx:06d}.tar.part"
        self._fobj = open(self._path, "wb")          # external fileobj -> we own fsync+close
        self.tf = tarfile.open(fileobj=self._fobj, mode="w")

    def add(self, sample_key, jpeg, meta):
        if self.tf is None:
            self._open()
        ti = tarfile.TarInfo(f"{sample_key}.{IMAGE_TYPE}.jpg")
        ti.size = len(jpeg)
        self.tf.addfile(ti, io.BytesIO(jpeg))
        mb = json.dumps(meta).encode()
        ti = tarfile.TarInfo(f"{sample_key}.meta.json")
        ti.size = len(mb)
        self.tf.addfile(ti, io.BytesIO(mb))
        self.qc_imgs += 1
        if meta.get("qc_flags"):
            self.qc_flagged += 1
        self.ids.append(str(meta["image_id"]))
        self.count += 1
        if self.count >= self.shard_size:
            self.flush()

    def flush(self):
        if self.tf is None:
            return
        self.tf.close()                               # tar terminator (ext fileobj stays open)
        self._fobj.flush()
        os.fsync(self._fobj.fileno())                 # durability BEFORE finalize
        self._fobj.close()
        os.rename(self._path, self._path[:-5])        # atomic .tar.part -> .tar
        dfd = os.open(self.dir, os.O_DIRECTORY)       # persist the rename itself
        os.fsync(dfd)
        os.close(dfd)
        ids, self.ids = self.ids, []
        self.tf = None
        self._fobj = None
        self.shard_idx += 1
        self.count = 0
        self.ledger.frames_flushed(ids)               # status THEN done
        return ids

    def close(self):
        self.flush()

    def qc_report(self):
        rate = (self.qc_flagged / self.qc_imgs) if self.qc_imgs else 0.0
        print(f"[qc] {self.qc_flagged:,}/{self.qc_imgs:,} frames badged ({rate:.3%})", flush=True)


# ---------------------------------------------------------------- meta
def build_meta(row, api, camera_type, ct_source, gate_verdict, jpeg, qc_flags):
    """One frame's meta.json. Everything the census has + the three fields it never captured
    (camera_type/make/model — audit V2-18, what made the fisheye audit unexecutable), + the
    generation pinned (crop_version=0 / fov=native) and the verbatim-copy provenance recorded.

    `gate_verdict` + `camera_type_source` are CONTRACT, not convenience: the whole point of the
    2026-07-15 decision is that a frame's geometric status is never silent, and an imputed value
    must never look measured.

    image_uid is imported from reproject_fix; the hash string is NEVER re-implemented here."""
    sk = str(row.image_id)
    return {
        # identity
        "pano_id": sk,                    # one frame = one identity in this lane
        "provider": PROVIDER,
        "suffix": SUFFIX,
        "image_id": int(row.image_id),
        "sample_key": sk,
        "image_uid": image_uid(PROVIDER, sk, SUFFIX, IMAGE_TYPE, VARIANT,
                               crop_version=CROP_VERSION),
        "members": [f"{sk}.{IMAGE_TYPE}.jpg"],
        # generation — nothing was cropped or reprojected (D16 amendment #8)
        "crop_version": CROP_VERSION,
        "clean_native": True,
        "reprojection": "none",
        "fov_variant": VARIANT,
        "resolve": "native_verbatim",
        "thumb_field": THUMB_FIELD,
        "sha1": hashlib.sha1(jpeg).hexdigest(),   # byte-identity of the delivered frame (D16)
        "license": EXPANSION_LICENSE,
        # the gate
        "camera_type": camera_type,
        "camera_type_source": ct_source,
        "gate_verdict": gate_verdict,
        "make": api.get("make"),
        "model": api.get("model"),
        # OpenSfM lens model [focal,k1,k2] for barrel undistortion (2026-07-16): camera_type is the
        # PROJECTION model, not lens quality — barreled action-cams pass the fisheye gate, so we carry
        # the intrinsics to correct them. Absent for frames fetched before this field was requested;
        # those are backfilled per-image. Never re-implements the hash; identity is unchanged.
        "camera_parameters": api.get("camera_parameters"),
        # geo / capture
        "lat": float(row.lat),
        "lon": float(row.lon),
        "sequence_id": str(row.sequence_id),
        "captured_at": int(row.captured_at) if pd.notna(row.captured_at) else None,
        "compass_angle": float(row.compass_angle) if pd.notna(row.compass_angle) else None,
        "foot": bool(row.foot) if pd.notna(row.foot) else None,
        "is_pano": False,
        # contributor / nuisance (the 62.6% single-creator concentration is a v2 composition issue)
        "creator_id": int(row.creator_id) if pd.notna(row.creator_id) else None,
        "organization_id": int(row.organization_id) if pd.notna(row.organization_id) else None,
        "quality_score": float(row.quality_score) if pd.notna(row.quality_score) else None,
        # source resolution
        "height": api.get("height"),
        "width": api.get("width"),
        **({"qc_flags": qc_flags} if qc_flags else {}),
    }


# ---------------------------------------------------------------- batch processing
def _decode_qc(jpeg):
    """QC on the delivered frame. reproject_fix.crop_qc_flags semantics, unchanged:
    frac_black/near_uniform/border_black = BADGE ONLY (verified 2026-07-15 by eye — the '51%
    black' crops are dark forest scenes in deep shade: they measure DARKNESS, not damage, and
    must never gate ingestion); magenta_glitch = DROP (the F10 corrupt-SOURCE class that
    contaminated v1's axis08 — re-downloading cannot repair a corrupt source)."""
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg))
    im.load()
    arr = np.array(im.convert("RGB"))
    return crop_qc_flags(arr)


def process_batch(rows, tok, graph_thr, dl_thr, breaker, gate, dl_pool=None):
    """Fetch metadata for <=50 frames, gate-confirm, download, QC. Returns [(kind, ...)].

    Fetch and download are PAIRED because thumb_1024_url is a signed, expiring fbcdn URL —
    metadata cannot be bulk-prefetched and downloaded later (spec §5.2).

    Downloads go to a SHARED dl_pool, not serially in this thread: 50 serial downloads at ~0.3 s
    each = 15 s/batch, so 8 batch workers would deliver ~26 img/s against a metadata ceiling of
    100 img/s (2 req/s x 50 ids) — latency-bound again, one level down. The pools are distinct, so
    blocking on the inner futures cannot deadlock."""
    ids = [str(r.image_id) for r in rows]
    got, err = fetch_batch(ids, tok, graph_thr)
    if err:
        breaker.fail()
        return [("error", r, f"meta:{err}") for r in rows]
    breaker.ok()

    out = []
    dl_jobs = []
    for r in rows:
        iid = str(r.image_id)
        api = got.get(iid)
        if api is None:
            # The batch SUCCEEDED but this id is absent => deleted since the census (~0.1%
            # attrition, reverse recall 0.999). PERMANENT, not transient: retrying it forever
            # would keep the run requeued and the driver would never complete.
            out.append(("drop", r, {"image_id": iid, "provider": PROVIDER,
                                    "resolve": "dropped_not_returned"}))
            continue
        # ---- is_pano re-assert (spec §4.3): census tile snapshot may be stale.
        if bool(api.get("is_pano")):
            out.append(("drop", r, {"image_id": iid, "provider": PROVIDER,
                                    "resolve": "dropped_is_pano_api",
                                    "note": "API is_pano=true, census said false (stale snapshot)"}))
            continue
        # ---- the gate, per frame (free — it rode along in the call we had to make anyway).
        seq_v = gate.get(str(r.sequence_id)) or {}
        seq_cls = seq_v.get("cls", CLS_UNVERIFIED)
        ct = api.get("camera_type")
        frame_cls = classify(ct)
        if frame_cls == CLS_NON_PERSPECTIVE:
            # Its sequence said perspective (or it would not be in the worklist) but the frame
            # itself declares curved => ICC=1.000 is falsified. LOUD, never a silent skip.
            out.append(("violation", r, {"image_id": iid, "provider": PROVIDER,
                                         "resolve": "dropped_gate_violation",
                                         "camera_type": ct, "seq_camera_type": seq_v.get("camera_type"),
                                         "sequence_id": str(r.sequence_id),
                                         "make": api.get("make"), "model": api.get("model")}))
            continue
        if frame_cls == CLS_PERSPECTIVE:
            camera_type, ct_source, verdict = ct, SRC_FRAME, V_PERSPECTIVE
        elif seq_cls == CLS_PERSPECTIVE:
            # frame's field is a per-frame metadata GAP; its sequence-mates measured the camera.
            camera_type, ct_source, verdict = seq_v.get("camera_type"), SRC_SEQ, V_NULL_IMPUTED
        else:
            camera_type, ct_source, verdict = None, SRC_SEQ, V_NULL_UNVERIFIED
        url = api.get(THUMB_FIELD)
        if not url:
            out.append(("error", r, "meta:no_thumb_url"))
            continue
        dl_jobs.append((r, api, url, camera_type, ct_source, verdict))

    if dl_pool is not None:
        futs = [dl_pool.submit(download, j[2], dl_thr, breaker) for j in dl_jobs]
    else:
        futs = None
    for k, (r, api, url, camera_type, ct_source, verdict) in enumerate(dl_jobs):
        iid = str(r.image_id)
        try:
            jpeg = futs[k].result() if futs else download(url, dl_thr, breaker)
        except Transient as e:
            out.append(("error", r, str(e)))
            continue
        try:
            flags = _decode_qc(jpeg)
        except Exception as e:                                    # noqa: BLE001
            out.append(("drop", r, {"image_id": iid, "provider": PROVIDER,
                                    "resolve": "dropped_undecodable",
                                    "last_error": type(e).__name__}))
            continue
        if "magenta_glitch" in flags:
            out.append(("drop", r, {"image_id": iid, "provider": PROVIDER,
                                    "resolve": "dropped_qc_magenta", "qc_flags": ",".join(flags)}))
            continue
        meta = build_meta(r, api, camera_type, ct_source, verdict, jpeg, flags)
        out.append(("ok", r, (iid, jpeg, meta)))
    return out


# ---------------------------------------------------------------- run
def cmd_plan(a):
    """Worklist size + the real disk/time projection. No API, no writes.

    Works in BOTH states: with the gate cached the number is EXACT; without it the pool ladder is
    exact and the gate's effect is the spec's measured rate, labelled ESTIMATE. It never guesses
    silently — an estimate is never printed as if it were the committed corpus size."""
    pool = build_pool(force=a.force_pool)
    gate = load_gate(a.gate, required=False)
    have_gate = bool(gate) and all(s in gate for s in pool.sequence_id.unique())
    if have_gate:
        wl = load_or_build_worklist(a) if os.path.exists(a.worklist) else build_worklist(
            a, pool=pool, gate=gate)
        n, exact = len(wl), True
    else:
        # spec §2.1, measured on the THINNED pool (the audit's raw-pool rates do NOT transfer —
        # thinning ENRICHES fisheye: it spares fast vehicle capture and decimates dense pedestrian
        # capture; retention fisheye 47.3% vs perspective 42.0% vs null 30.3%).
        n_fish = int(round(len(pool) * 0.0315))
        n_null = int(round(len(pool) * 0.0555))
        n = len(pool) - n_fish - (n_null if a.policy == "a" else 0)
        exact = False
        print(f"\n[plan] NO GATE CACHED -> the gate's effect is the spec's MEASURED rate, not a "
              f"count of this pool.")
        print(f"[plan]   thinned pool                     {len(pool):,}")
        print(f"[plan]   − fisheye   3.15% [2.74–3.63]    −{n_fish:,}   ESTIMATE")
        if a.policy == "a":
            print(f"[plan]   − null      5.55% [4.66–6.36]    −{n_null:,}   ESTIMATE (policy A)")
        else:
            print(f"[plan]   (null stratum ~{n_null:,} KEPT, imputed + badged — policy B)")
        print(f"[plan]   Run --gate (~10 min) for the EXACT committed size.")
    _print_projection(n, a, exact=exact)
    return 0


def cmd_run(a):
    wl = load_or_build_worklist(a)

    if a.pilot:
        # D13: seeded random SAMPLE of the worklist. Distinct from --limit (head-of-list). The
        # worklist is ALREADY seeded-shuffled, so head() is unbiased too — but --pilot is the
        # registered gate's instrument and stays a named, independently-seeded draw.
        wl = wl.sample(n=min(a.pilot, len(wl)), random_state=a.pilot_seed).reset_index(drop=True)
        print(f"[pilot] {len(wl):,} frames (seed {a.pilot_seed})")
    elif a.limit:
        wl = wl.head(a.limit)
        print(f"[limit] head {len(wl):,} frames of the shuffled worklist")

    ledger = ExpansionLedger(max_attempts=a.max_attempts)
    done = ledger.load_done()
    todo = wl[~wl.image_id.isin(done)] if done else wl
    print(f"[run] {len(todo):,} frames to fetch ({len(done):,} already done)")
    if not len(todo):
        print("[run] nothing to do.")
        return 0

    gate = load_gate(a.gate)
    tok = _token()
    print("[run] token resolved (value withheld)", flush=True)
    rps = min(a.rps, MAX_RPS)
    graph_thr = Throttle(rps, "graph")
    dl_thr = Throttle(a.dl_rps, "fbcdn")
    breaker = Breaker()
    writer = ShardWriter(ledger, shard_size=a.shard_size, min_free_gb=a.min_free_gb)

    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    # Rate-bound needs enough workers to cover the latency: at R req/s and L s/request you need
    # >= R*L in flight or you are latency-bound again (the 2026-07-15 bug).
    if a.workers < rps * 4:
        print(f"[run] NOTE: {a.workers} workers at {rps} req/s — a ~4 s batch latency needs "
              f">={int(np.ceil(rps * 4))} workers to actually reach the cap", flush=True)
    print(f"[run] {len(batches):,} batches · {a.workers} workers · graph <={rps} req/s · "
          f"fbcdn <={a.dl_rps} req/s · shard {a.shard_size:,}", flush=True)

    n_ok = n_drop = n_err = n_viol = 0
    t0 = time.time()
    stop = threading.Event()
    dl_pool = ThreadPoolExecutor(max_workers=a.dl_workers)
    # BOUNDED SUBMISSION WINDOW (2026-07-16 OOM fix). Submitting all len(batches) futures upfront and
    # draining with as_completed(futs) keeps every COMPLETED future reachable from `futs` for the
    # whole run — and a future holds its ._result, i.e. the batch's decoded JPEG bytes. Those bytes
    # are already in the tar and will never be read again, but they are never freed either: the run
    # died at 557k frames with a 60.3 GB cgroup peak (557,201 x ~92 kB tar bytes = 51 GB — an exact
    # match). Keep <= `window` batches alive and drop each future the instant it is consumed, so
    # steady-state memory is O(window) and independent of corpus size.
    window = max(a.workers * 3, 64)
    done_i = 0
    halt = False
    with dl_pool, ThreadPoolExecutor(max_workers=a.workers) as ex:
        bi = iter(batches)

        def _submit_one():
            b = next(bi, None)
            return None if b is None else ex.submit(_guarded, stop, process_batch, b, tok,
                                                    graph_thr, dl_thr, breaker, gate, dl_pool)

        def _refill(pend):
            while len(pend) < window:
                f = _submit_one()
                if f is None:
                    break
                pend.add(f)
            return pend

        pending = _refill(set())
        try:
            while pending and not halt:
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                while fin:
                    fut = fin.pop()          # pop -> the set stops referencing it
                    out = fut.result()
                    fut = None               # ...and so do we: its payload is now freeable
                    for kind, r, payload in out:
                        if kind == "ok":
                            iid, jpeg, meta = payload
                            ledger.expect([_status_row(meta)])
                            writer.add(iid, jpeg, meta)
                            n_ok += 1
                        elif kind == "drop":
                            ledger.record_drop(r.image_id, payload)
                            n_drop += 1
                        elif kind == "violation":
                            n_viol += 1
                            print(f"[GATE VIOLATION] image {payload['image_id']} declares "
                                  f"camera_type={payload['camera_type']!r} but its sequence "
                                  f"{payload['sequence_id']} resolved "
                                  f"{payload['seq_camera_type']!r} — frame EXCLUDED. This "
                                  f"falsifies ICC=1.000 (spec §3).", flush=True)
                            ledger.record_drop(r.image_id, payload)
                            if n_viol >= a.max_gate_violations:
                                print(f"[GATE VIOLATION] {n_viol} violations >= "
                                      f"--max-gate-violations: the sequence-level gate's premise "
                                      f"is falsified. ABORTING — do not scrape past a broken "
                                      f"gate.", flush=True)
                                halt = True
                        else:
                            if ledger.record_error(r.image_id, payload) == "permanent":
                                n_drop += 1
                            else:
                                n_err += 1
                    out = None
                    done_i += 1
                    if done_i % 50 == 0:
                        el = time.time() - t0
                        rate = n_ok / max(el, 1e-9)
                        eta = (len(rows) - n_ok) / max(rate, 1e-9) / 3600
                        print(f"[run] {done_i:,}/{len(batches):,} batches · {n_ok:,} ok · "
                              f"{n_drop:,} dropped · {n_err:,} requeued · {el / 60:.1f} min · "
                              f"{rate:.1f} img/s · ETA {eta:.1f} h", flush=True)
                if breaker.tripped:
                    halt = True
                if halt:
                    # Unlike the old code this really does stop the run: the gate-violation abort
                    # used to `break` only the payload loop and keep draining futures.
                    stop.set()
                    for f in pending:
                        f.cancel()
                    break
                pending = _refill(pending)
        finally:
            stop.set()
            writer.close()
            ledger.close()

    writer.qc_report()
    el = time.time() - t0
    print(f"[run] {n_ok:,} written · {n_drop:,} dropped · {n_err:,} requeued · "
          f"{n_viol:,} gate violations · {el / 60:.1f} min")

    rc = 0
    if ledger.requeued and not (a.pilot or a.limit):
        # A requeued frame has no image, no done line and no status row. Exiting 0 here would let
        # a driver doing `cmd && echo COMPLETE` silently lose it. Exploratory runs keep rc=0:
        # they are not expected to drain the worklist.
        print(f"[run] {ledger.requeued:,} frames left REQUEUED (transient failures, attempts "
              f"bumped) — RERUN to retry them. Exiting rc=2 so a driver does not call this "
              f"COMPLETE.", flush=True)
        rc = 2
    if n_viol >= a.max_gate_violations or breaker.tripped:
        rc = 3
    return rc


def _guarded(stop, fn, *args):
    if stop.is_set():
        return []
    return fn(*args)


def _read_status(root=None):
    """All status rows as one frame; EMPTY (not a raw pandas ValueError) when none were written —
    "no status files at all" is a real failure mode worth naming, not a confusing traceback."""
    ps = sorted(glob.glob(f"{root or OUT_ROOT}/status/status-*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True) if ps else pd.DataFrame(
        columns=["image_id", "resolve"])


def _status_row(meta):
    """The per-frame progress row (spec §4.1). image_id is normalized to str — it is the ledger's
    key everywhere (done_ids, attempts), and meta carries it as an int64."""
    r = {k: meta.get(k) for k in
         ("image_id", "provider", "sequence_id", "image_uid", "camera_type",
          "camera_type_source", "gate_verdict", "make", "model", "lat", "lon", "captured_at",
          "compass_angle", "creator_id", "organization_id", "quality_score", "height", "width",
          "crop_version", "sha1", "resolve")}
    r["image_id"] = str(r["image_id"])
    r["qc_flags"] = ",".join(meta.get("qc_flags") or []) or None
    return r


def _print_projection(n, a, exact=True):
    gb = n * MEDIAN_FRAME_BYTES / 1e9
    probe = OUT_ROOT
    while probe != "/" and not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free / 1e9
    nreq = (n + a.batch - 1) // a.batch
    rps = min(a.rps, MAX_RPS)
    tag = "EXACT (gated)" if exact else "ESTIMATE (gate not yet run)"
    print("\n" + "=" * 78)
    print(f"WORKLIST      {n:,} frames  ({tag}; policy {a.policy.upper()}, seed {SHUFFLE_SEED})")
    print(f"DOWNLOAD      {gb:,.0f} GB  @ {MEDIAN_FRAME_BYTES:,} B/frame (measured on this pool)")
    print(f"FREE NOW      {free:,.0f} GB on the target volume")
    print(f"HEADROOM      {free - gb:,.0f} GB after the expansion ALONE")
    print(f"              The corrected-crop tree is LIVE and still growing toward ~0.6 TB (D14).")
    print(f"              Budget BOTH before committing — --min-free-gb ({a.min_free_gb:.0f} GB) "
          f"stops the")
    print(f"              writer before a new shard rather than filling the disk.")
    print(f"GRAPH API     {nreq:,} requests @ <={rps}/s = {nreq / rps / 3600:,.1f} h floor "
          f"(shared with the live lanes)")
    print(f"FBCDN         {n:,} downloads @ <={a.dl_rps}/s = {n / a.dl_rps / 3600:,.1f} h floor")
    print(f"WALL          ~{max(nreq / rps, n / a.dl_rps) / 3600:,.1f} h (the slower budget binds)")
    print("=" * 78 + "\n")


def cmd_probe(a):
    """Tiny live smoke: <=20 ids, read-only, no write. Proves the field set + the gate ride-along."""
    n = min(a.probe, 20)
    pool = build_pool()
    ids = pool.image_id.sample(n=n, random_state=0).tolist()
    tok = _token()
    print(f"[probe] token resolved (value withheld); {n} real ids, <=2 req/s, read-only")
    thr = Throttle(min(a.rps, MAX_RPS), "graph")
    t0 = time.time()
    got, err = fetch_batch(ids, tok, thr)
    if err:
        print(f"[probe] FAILED: {err}")
        return 1
    print(f"[probe] {len(got)}/{n} ids returned in {time.time() - t0:.2f}s")
    d = pd.DataFrame(list(got.values()))
    for c in ("id", "camera_type", "make", "model", "sequence", "is_pano", "height", "width"):
        if c in d.columns:
            print(f"  {c:14s} {d[c].notna().sum()}/{len(d)} populated")
        else:
            print(f"  {c:14s} ABSENT")
    print(f"  {THUMB_FIELD:14s} "
          f"{d[THUMB_FIELD].notna().sum()}/{len(d)} populated"
          if THUMB_FIELD in d.columns else f"  {THUMB_FIELD} ABSENT")
    if "camera_type" in d.columns:
        print("[probe] classify() ->", d.camera_type.map(classify).value_counts().to_dict())
    return 0


# ---------------------------------------------------------------- selftest
def _selftest_fetch_batch_429():
    """A RATE LIMIT must never be read as a deletion.

    Regression test for the 2026-07-16 data-loss bug: `if not err.startswith("HTTP 4")` let HTTP 429
    into the per-id isolation path, which swallowed the errors and returned (out, None). The caller
    then wrote every absent id off as `dropped_not_returned` = PERMANENT — i.e. our own throttling
    silently deleted live frames and was reported as provider attrition.

    This exercises the REAL fetch_batch (the end-to-end selftest monkeypatches fetch_batch itself,
    so it can never catch this). It asserts the three semantics that matter:
      429  -> requeue the batch, and do NOT fan out per-id (which would multiply the throttle 50x)
      400  -> isolate; a genuinely absent id is absent (caller drops it), present ids come back
      400 + a throttle DURING isolation -> requeue everything; absence proves nothing while throttled
    """
    calls = {"n": 0, "batched": 0}

    def graph(mode, present=()):
        def _g(params, tok, throttle, retries=3):
            calls["n"] += 1
            if "," in params.get("image_ids", ""):
                calls["batched"] += 1
            iid = params["image_ids"]
            if mode == "429":
                return None, "HTTP 429"
            if "," in iid:
                return None, "HTTP 400"                      # a poisoned id 400s the whole batch
            if mode == "400_transient" and iid == "b":
                return None, "HTTP 503"                      # throttled mid-isolation
            return ([{"id": iid}], None) if iid in present else ([], None)
        return _g

    real = globals()["_graph_get"]
    try:
        # 1. a pure rate limit: batch-level transient, NO per-id fan-out
        globals()["_graph_get"] = graph("429")
        calls.update(n=0, batched=0)
        got, err = fetch_batch(["a", "b", "c"], "tok", Throttle(100, "t"))
        assert got == {} and err and "429" in err, f"429 must requeue the batch, got {got!r},{err!r}"
        assert calls["n"] == 1, (f"429 fanned out to {calls['n']} per-id calls — that multiplies a "
                                 f"throttle episode by the batch size and re-enters the bug")
        # 2. a genuine 400: isolate. 'b' is deleted -> absent from `out`, err None -> caller drops b.
        globals()["_graph_get"] = graph("400", present=("a", "c"))
        got, err = fetch_batch(["a", "b", "c"], "tok", Throttle(100, "t"))
        assert err is None, f"a genuine 400 must isolate, not requeue: {err!r}"
        assert set(got) == {"a", "c"}, f"isolation lost a live id: {sorted(got)}"
        assert "b" not in got, "the deleted id must stay absent so the caller drops it"
        # 3. a 400 batch whose isolation gets throttled: absence proves NOTHING -> requeue all
        globals()["_graph_get"] = graph("400_transient", present=("a", "c"))
        got, err = fetch_batch(["a", "b", "c"], "tok", Throttle(100, "t"))
        assert got == {} and err and "isolation" in err, \
            f"a throttle during isolation must requeue, not drop: {got!r},{err!r}"
    finally:
        globals()["_graph_get"] = real
    print("  [ok] fetch_batch: 429 requeues (no fan-out); 400 isolates; throttled isolation requeues")


def _selftest_image_uid():
    """The image_uid hash string must NEVER drift from reproject_fix (identity is the only v2
    join key) and crop_version must participate."""
    got = image_uid(PROVIDER, "123", SUFFIX, IMAGE_TYPE, VARIANT, crop_version=CROP_VERSION)
    exp = hashlib.sha1(f"{PROVIDER}|123|{SUFFIX}|{IMAGE_TYPE}"
                       f"|crop_version=0|fov={VARIANT}".encode()).hexdigest()
    assert got == exp, f"image_uid DRIFTED: {got} != {exp}"
    assert image_uid(PROVIDER, "123", SUFFIX, IMAGE_TYPE, VARIANT, crop_version=2) != got, \
        "crop_version must participate in image_uid"
    assert image_uid("mapillary_sequence", "123", SUFFIX, IMAGE_TYPE, VARIANT,
                     crop_version=0) != got, "provider must participate in image_uid"
    assert EXPANSION_LICENSE == LICENSE["mapillary_pano"] == LICENSE["mapillary_sequence"], \
        "expansion license drifted from the shared mapillary license"
    print(f"  [ok] image_uid pinned ({got[:12]}…), crop_version+provider participate, "
          f"license agrees with reproject_fix")


def _fake_census(path, rng):
    """Synthetic census: 3 sequences x N frames + panos + a fisheye sequence + a null sequence."""
    rows = []
    specs = [("seqP", 6, False), ("seqF", 4, False), ("seqN", 4, False), ("seqPano", 3, True)]
    iid = 1000
    for sid, n, pano in specs:
        for j in range(n):
            iid += 1
            rows.append(dict(id=iid, lon=8.5 + j * 1e-4, lat=47.0 + j * 1e-4,
                             captured_at=1_600_000_000 + j, sequence_id=sid, is_pano=pano,
                             foot=False, compass_angle=90.0, creator_id=7, organization_id=0,
                             quality_score=1.0,
                             lv95_e=2_600_000.0 + j * 100.0,     # 100 m apart: thinning keeps all
                             lv95_n=1_200_000.0, inside_ch=True, dist_motorway_m=500.0,
                             already_ingested=False))
    # rows that must be filtered out by the cut / inside_ch / already_ingested
    for k, over in enumerate([dict(inside_ch=False), dict(dist_motorway_m=0.0),
                              dict(already_ingested=True)]):
        iid += 1
        base = dict(id=iid, lon=8.5, lat=47.0, captured_at=1_600_000_000, sequence_id="seqX",
                    is_pano=False, foot=False, compass_angle=0.0, creator_id=7,
                    organization_id=0, quality_score=1.0, lv95_e=2_700_000.0 + k * 1000,
                    lv95_n=1_300_000.0, inside_ch=True, dist_motorway_m=500.0,
                    already_ingested=False)
        base.update(over)
        rows.append(base)
    # two frames 1 m apart inside seqP: thinning must drop the second
    iid += 1
    rows.append(dict(id=iid, lon=8.5, lat=47.0, captured_at=1_600_000_100, sequence_id="seqP",
                     is_pano=False, foot=False, compass_angle=90.0, creator_id=7,
                     organization_id=0, quality_score=1.0, lv95_e=2_600_000.0 + 5 * 100.0 + 1.0,
                     lv95_n=1_200_000.0, inside_ch=True, dist_motorway_m=500.0,
                     already_ingested=False))
    d = pd.DataFrame(rows)
    d.to_parquet(path, index=False)
    return d


def _jpeg(size=(64, 64), seed=0):
    """A plausible 'photograph': a green-grey scene with texture. Deliberately NOT a synthetic
    rainbow — the first fixture attempt used per-pixel (x*3, y*5, (x+y)*2) ramps, which made
    R-G>40 AND B-G>40 over most of the frame and tripped magenta_glitch on EVERY frame. The
    detector was right and the fixture was wrong; keep test frames photographic."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    base = np.array([90, 110, 80], dtype=np.float32)          # R<G, B<G -> nowhere near magenta
    arr = base[None, None, :] + rng.normal(0, 25, (size[1], size[0], 3))
    arr[: size[1] // 3] += 60                                  # a brighter "sky" band: structure
    b = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=90)
    return b.getvalue()


def selftest():                                                   # noqa: C901
    import tempfile
    global CENSUS, POOL_PATH, GATE_PATH, WORKLIST_PATH, OUT_ROOT
    ok = True
    tmp = tempfile.mkdtemp(prefix="wsc_scrape_selftest_")
    try:
        print("[selftest] fixture:", tmp)
        CENSUS = f"{tmp}/census.parquet"
        POOL_PATH = f"{tmp}/pool.parquet"
        GATE_PATH = f"{tmp}/gate.parquet"
        WORKLIST_PATH = f"{tmp}/worklist.parquet"
        OUT_ROOT = f"{tmp}/out"
        rng = np.random.default_rng(0)
        _fake_census(CENSUS, rng)

        _selftest_image_uid()
        _selftest_fetch_batch_429()

        # ---- token: env -> .env -> HARD FAIL (never the committed literal)
        old = os.environ.pop("MAPILLARY_TOKEN", None)
        try:
            global REPO
            _repo = REPO
            REPO = tmp                                   # no .env here
            try:
                _token()
                ok = False
                print("  [FAIL] missing token did not raise")
            except SystemExit:
                print("  [ok] token: missing env/.env -> hard fail (no literal fallback)")
            open(f"{tmp}/.env", "w").write('MAPILLARY_TOKEN="MLY|fake|token"\n')
            assert _token() == "MLY|fake|token"
            os.environ["MAPILLARY_TOKEN"] = "env-wins"
            assert _token() == "env-wins"
            print("  [ok] token: env > .env resolution order")
            REPO = _repo
        finally:
            os.environ.pop("MAPILLARY_TOKEN", None)
            if old:
                os.environ["MAPILLARY_TOKEN"] = old

        # ---- pool: cut/inside_ch/already_ingested filtered, panos dropped, thinning applied
        pool = build_pool(cache=False)
        assert set(pool.sequence_id) == {"seqP", "seqF", "seqN"}, set(pool.sequence_id)
        assert not pool.is_pano.any(), "a pano survived the pool"
        assert "seqPano" not in set(pool.sequence_id), "pano sequence entered the pool"
        assert "seqX" not in set(pool.sequence_id), "cut/inside_ch/ingested rows entered the pool"
        assert len(pool) == 14, f"thinning wrong: {len(pool)}"   # 6+4+4 kept, the 1 m twin dropped
        print(f"  [ok] pool: is_pano EXCLUDED, cut+inside_ch+already_ingested filtered, "
              f"10 m thinning dropped the 1 m twin -> {len(pool)} frames")

        # ---- gate fixture: seqP perspective, seqF fisheye, seqN unresolved(null)
        pd.DataFrame([
            dict(sequence_id="seqP", cls=CLS_PERSPECTIVE, camera_type="perspective",
                 make="GoPro", model="HERO9", probe_image_id="1001", api_status="ok",
                 probe_round=0),
            dict(sequence_id="seqF", cls=CLS_NON_PERSPECTIVE, camera_type="fisheye",
                 make="GoPro", model="HERO7 Black", probe_image_id="1007", api_status="ok",
                 probe_round=0),
            dict(sequence_id="seqN", cls=CLS_UNVERIFIED, camera_type=None, make=None,
                 model=None, probe_image_id="1011", api_status="ok", probe_round=2),
        ]).to_parquet(GATE_PATH, index=False)

        # ---- missing gate = HARD ERROR (never a silently-open gate)
        try:
            load_gate(f"{tmp}/nope.parquet", required=True)
            ok = False
            print("  [FAIL] missing gate did not raise")
        except SystemExit:
            print("  [ok] gate: missing lookup -> hard SystemExit (gate can never silently no-op)")

        class A:
            gate = GATE_PATH
            worklist = WORKLIST_PATH
            policy = "b"
            rebuild_worklist = False
            batch = 50
            rps = 2.0
            dl_rps = 10.0
            workers = 2
            dl_workers = 4
            force_pool = False
            max_attempts = 3
            max_gate_violations = 100
            shard_size = 4
            min_free_gb = 0.0
            pilot = 0
            pilot_seed = 0
            limit = 0
            plan_only = False
        a = A()

        # ---- worklist: fisheye sequence excluded, nulls KEPT (policy B), seeded order stable
        wl = build_worklist(a, pool=pool, gate=load_gate(GATE_PATH))
        assert "seqF" not in set(wl.sequence_id), "FISHEYE SEQUENCE LEAKED INTO THE WORKLIST"
        assert "seqN" in set(wl.sequence_id), "policy B must KEEP the null stratum"
        assert set(wl[wl.sequence_id == "seqN"].gate_verdict_seq) == {V_NULL_UNVERIFIED}
        assert set(wl[wl.sequence_id == "seqP"].gate_verdict_seq) == {V_PERSPECTIVE}
        assert len(wl) == 10, len(wl)                      # 14 − 4 fisheye
        print(f"  [ok] worklist: fisheye sequence EXCLUDED (4 frames), null stratum KEPT + badged "
              f"null_unverified -> {len(wl)} frames")

        a.policy = "a"
        wl_a = build_worklist(a, pool=pool, gate=load_gate(GATE_PATH))
        assert set(wl_a.sequence_id) == {"seqP"} and len(wl_a) == 6, len(wl_a)
        print(f"  [ok] policy A: unverified stratum ALSO excluded -> {len(wl_a)} frames")
        a.policy = "b"

        # ---- seeded order is deterministic
        o1 = build_worklist(a, pool=pool, gate=load_gate(GATE_PATH)).image_id.tolist()
        o2 = build_worklist(a, pool=pool, gate=load_gate(GATE_PATH)).image_id.tolist()
        assert o1 == o2, "seeded shuffle is NOT deterministic"
        assert o1 != sorted(o1), "shuffle did not actually shuffle"
        # and a different seed gives a different order (the seed is doing something)
        _s = SHUFFLE_SEED
        globals()["SHUFFLE_SEED"] = 99
        o3 = build_worklist(a, pool=pool, gate=load_gate(GATE_PATH)).image_id.tolist()
        globals()["SHUFFLE_SEED"] = _s
        assert o3 != o1, "seed had no effect on the order"
        print(f"  [ok] D11 order: seed {SHUFFLE_SEED} deterministic across rebuilds, "
              f"actually shuffled, seed-sensitive")

        # ---- gate BEFORE shuffle: every prefix is fisheye-free (the D11 point)
        for k in range(1, len(wl) + 1):
            assert "seqF" not in set(wl.head(k).sequence_id), f"prefix {k} contained fisheye"
        print("  [ok] gate-before-shuffle: EVERY worklist prefix is fisheye-free")

        # ---- worklist metadata guards (census fingerprint / seed / policy drift)
        _write_parquet(wl, WORKLIST_PATH, {"census_fingerprint": "deadbeef",
                                           "shuffle_seed": str(SHUFFLE_SEED), "policy": "b"})
        try:
            load_or_build_worklist(a)
            ok = False
            print("  [FAIL] census fingerprint drift was not caught")
        except SystemExit:
            print("  [ok] worklist: census-fingerprint drift -> hard fail (order never "
                  "silently re-derived)")
        os.remove(WORKLIST_PATH)

        # ---- stubbed API + end-to-end run
        api_rows = {}
        for r in pool.itertuples(index=False):
            ct = {"seqP": "perspective", "seqF": "fisheye", "seqN": None}[r.sequence_id]
            api_rows[str(r.image_id)] = {"id": str(r.image_id), "camera_type": ct,
                                         "make": "GoPro", "model": "HERO9",
                                         "sequence": r.sequence_id, "is_pano": False,
                                         "height": 2160, "width": 3840,
                                         THUMB_FIELD: f"https://fake/{r.image_id}.jpg"}
        # one frame in seqN resolves perspective at the frame level (imputation exercise)
        state = {"fail_once": set(), "n_meta": 0, "n_dl": 0}

        def fake_fetch(ids, tok, thr, fields=FIELDS, retries=3):
            state["n_meta"] += 1
            thr.wait()
            return ({i: api_rows[i] for i in ids if i in api_rows and i != "deleted"}, None)

        def fake_download(url, thr, breaker, timeout=60, tries=3):
            state["n_dl"] += 1
            thr.wait()
            iid = url.rsplit("/", 1)[1].split(".")[0]
            if iid in state["fail_once"]:
                state["fail_once"].discard(iid)
                raise Transient("download: http503")
            if iid == "1002":
                return _jpeg()  # normal
            return _jpeg()

        g_fetch, g_dl = globals()["fetch_batch"], globals()["download"]
        globals()["fetch_batch"] = fake_fetch
        globals()["download"] = fake_download
        try:
            os.environ["MAPILLARY_TOKEN"] = "MLY|fake|token"
            a.plan_only = False
            _write_parquet(wl, WORKLIST_PATH,
                           {"census_fingerprint": _census_fingerprint(CENSUS),
                            "shuffle_seed": str(SHUFFLE_SEED), "policy": "b"})
            rc = cmd_run(a)
            assert rc == 0, f"clean run rc={rc}"
            tars = sorted(glob.glob(f"{OUT_ROOT}/native/*.tar"))
            assert not glob.glob(f"{OUT_ROOT}/native/*.tar.part"), "a .part tar survived close()"
            names = []
            for t in tars:
                with tarfile.open(t) as tf:
                    names += tf.getnames()
            keys = {n.split(".")[0] for n in names}
            assert len(keys) == 10, f"{len(keys)} samples written, expected 10"
            assert all(f"{k}.img.jpg" in names and f"{k}.meta.json" in names for k in keys), \
                "single-frame sample must be <key>.img.jpg + <key>.meta.json"
            assert not any(".img1.jpg" in n for n in names), "emitted an img1/img2 pair"
            print(f"  [ok] tars: {len(tars)} finalized, {len(keys)} single-frame samples "
                  f"(<key>.img.jpg + <key>.meta.json), no .part left behind")

            # ---- meta correctness
            with tarfile.open(tars[0]) as tf:
                mn = [n for n in tf.getnames() if n.endswith(".meta.json")][0]
                m = json.loads(tf.extractfile(mn).read())
                jb = tf.extractfile(mn.replace(".meta.json", ".img.jpg")).read()
            assert m["provider"] == PROVIDER and m["license"] == "CC-BY-SA-4.0"
            assert m["crop_version"] == 0 and m["clean_native"] is True
            assert m["reprojection"] == "none" and m["fov_variant"] == "native"
            assert m["image_uid"] == image_uid(PROVIDER, str(m["image_id"]), SUFFIX, IMAGE_TYPE,
                                               VARIANT, crop_version=0)
            assert m["sha1"] == hashlib.sha1(jb).hexdigest(), "meta sha1 != member bytes"
            for k in ("image_id", "sequence_id", "lat", "lon", "captured_at", "camera_type",
                      "make", "model", "compass_angle", "creator_id", "camera_type_source",
                      "gate_verdict"):
                assert k in m, f"meta missing {k}"
            print(f"  [ok] meta: provider/license/crop_version=0/clean_native/native, image_uid "
                  f"matches reproject_fix, sha1 == member bytes, all contract fields present")

            # ---- gate verdicts recorded per frame; nulls imputed vs unverified
            verdicts = {}
            for t in tars:
                with tarfile.open(t) as tf:
                    for n in tf.getnames():
                        if n.endswith(".meta.json"):
                            mm = json.loads(tf.extractfile(n).read())
                            verdicts[str(mm["image_id"])] = (mm["gate_verdict"],
                                                             mm["camera_type_source"],
                                                             mm["sequence_id"])
            assert all(v[2] != "seqF" for v in verdicts.values()), "FISHEYE FRAME WAS DOWNLOADED"
            seqp = [v for v in verdicts.values() if v[2] == "seqP"]
            seqn = [v for v in verdicts.values() if v[2] == "seqN"]
            assert all(v[0] == V_PERSPECTIVE and v[1] == SRC_FRAME for v in seqp), seqp
            assert all(v[0] == V_NULL_UNVERIFIED and v[1] == SRC_SEQ for v in seqn), seqn
            print(f"  [ok] verdicts: seqP -> perspective/frame ({len(seqp)}), seqN -> "
                  f"null_unverified/sequence_imputed ({len(seqn)}), zero fisheye frames on disk")

            # ---- spec §4.5 invariant: done = crop on disk AND a row in the progress parquet.
            # (Regression: image_id is an int64 in meta but a str in the ledger; an unnormalized
            # compare sent every OK status row to `keep`, so frames entered done_ids with NO
            # status row while _pending grew to the size of the corpus. Reproduced offline before
            # the fix: 1 done id, 0 status files, 1 orphaned pending row.)
            st_ok = _read_status()
            done_ids = ExpansionLedger(max_attempts=3).load_done()
            assert len(st_ok), ("ZERO status rows were written while frames were marked done — "
                                "the done/status invariant is broken (spec §4.5)")
            assert len(done_ids) == 10, f"{len(done_ids)} done, expected 10"
            assert set(st_ok.image_id.astype(str)) == done_ids, (
                f"done/status mismatch: {len(st_ok)} status rows vs {len(done_ids)} done ids — "
                f"a frame is only done when its row is in the progress parquet (spec §4.5)")
            assert (st_ok.resolve == "native_verbatim").all()
            assert st_ok.image_uid.nunique() == 10 and st_ok.sha1.notna().all()
            print(f"  [ok] §4.5 invariant: all {len(done_ids)} done frames have a status row "
                  f"(image_id str-normalized both sides), image_uid+sha1 recorded")

            # ---- resume: a second run does nothing
            n_meta_before = state["n_meta"]
            rc2 = cmd_run(a)
            assert rc2 == 0 and state["n_meta"] == n_meta_before, \
                f"resume re-fetched: {state['n_meta'] - n_meta_before} extra requests"
            print("  [ok] resume: re-run fetches NOTHING (done_ids anti-join)")

            # ---- rc contract: leftover requeued work MUST exit nonzero
            shutil.rmtree(OUT_ROOT)

            def always_fail(url, thr, breaker, timeout=60, tries=3):
                raise Transient("download: http503")
            globals()["download"] = always_fail
            a.max_attempts = 99                     # keep them transient, never permanent
            rc3 = cmd_run(a)
            assert rc3 == 2, f"requeued work exited rc={rc3}, expected 2 — a driver doing " \
                             f"`cmd && echo COMPLETE` would silently lose it"
            assert not os.path.exists(f"{OUT_ROOT}/done_ids.txt") or \
                   not open(f"{OUT_ROOT}/done_ids.txt").read().strip(), \
                   "a failed frame entered done_ids"
            att = json.load(open(f"{OUT_ROOT}/status/attempts.json"))
            assert len(att) == 10, f"attempts not recorded for all frames: {len(att)}"
            print(f"  [ok] rc contract: 10 requeued frames -> rc=2, none in done_ids, "
                  f"{len(att)} attempts bumped")

            # ---- --limit keeps rc=0 even with requeued work (not expected to drain)
            a.limit = 2
            rc4 = cmd_run(a)
            assert rc4 == 0, f"--limit run exited rc={rc4}, expected 0"
            a.limit = 0
            print("  [ok] rc contract: --limit/--pilot runs keep rc=0 (not expected to drain)")

            # ---- max-attempts -> permanent drop, and the frame leaves the requeue
            a.max_attempts = 1
            rc5 = cmd_run(a)
            assert rc5 == 0, f"all-permanent run rc={rc5}"
            done = open(f"{OUT_ROOT}/done_ids.txt").read().split()
            assert len(done) == 10, f"{len(done)} permanent drops in done_ids, expected 10"
            st = _read_status()
            assert (st.resolve == "dropped_error_permanent").sum() == 10, st.resolve.value_counts()
            print("  [ok] max-attempts: transient -> permanent drop (status row + done line), "
                  "requeue drains")

            # ---- gate violation: a fisheye frame whose sequence said perspective
            shutil.rmtree(OUT_ROOT)
            globals()["download"] = fake_download
            a.max_attempts = 3
            api_rows[str(pool[pool.sequence_id == "seqP"].image_id.iloc[0])]["camera_type"] = \
                "fisheye"
            rc6 = cmd_run(a)
            st = _read_status()
            assert (st.resolve == "dropped_gate_violation").sum() == 1, st.resolve.value_counts()
            names = []
            for t in glob.glob(f"{OUT_ROOT}/native/*.tar"):
                with tarfile.open(t) as tf:
                    names += tf.getnames()
            leaked = f"{pool[pool.sequence_id == 'seqP'].image_id.iloc[0]}.img.jpg"
            assert leaked not in names, "GATE VIOLATION FRAME WAS WRITTEN TO A TAR"
            print("  [ok] fetch-time confirm: frame camera_type != sequence verdict -> LOUD, "
                  "excluded, status-rowed (never silently ingested)")

            # ---- is_pano re-assert at fetch time (stale census snapshot)
            shutil.rmtree(OUT_ROOT)
            api_rows[str(pool[pool.sequence_id == "seqP"].image_id.iloc[0])]["camera_type"] = \
                "perspective"
            pid2 = str(pool[pool.sequence_id == "seqP"].image_id.iloc[1])
            api_rows[pid2]["is_pano"] = True
            cmd_run(a)
            st = _read_status()
            assert (st.resolve == "dropped_is_pano_api").sum() == 1, st.resolve.value_counts()
            api_rows[pid2]["is_pano"] = False
            print("  [ok] is_pano re-asserted from the API: stale-census pano excluded + logged")

            # ---- deleted-since-census id -> PERMANENT drop (not an infinite requeue)
            shutil.rmtree(OUT_ROOT)
            gone = str(pool[pool.sequence_id == "seqP"].image_id.iloc[2])
            saved = api_rows.pop(gone)
            rc7 = cmd_run(a)
            st = _read_status()
            assert (st.resolve == "dropped_not_returned").sum() == 1, st.resolve.value_counts()
            assert rc7 == 0, f"deleted id made the run requeue forever (rc={rc7})"
            api_rows[gone] = saved
            print("  [ok] deleted-since-census id -> permanent drop, rc=0 (never an infinite "
                  "requeue that blocks the driver)")

            # ---- magenta glitch DROPPED, dark frame BADGED (never dropped)
            shutil.rmtree(OUT_ROOT)
            mag = str(pool[pool.sequence_id == "seqP"].image_id.iloc[3])
            dark = str(pool[pool.sequence_id == "seqP"].image_id.iloc[4])

            def qc_download(url, thr, breaker, timeout=60, tries=3):
                thr.wait()
                iid = url.rsplit("/", 1)[1].split(".")[0]
                if iid == mag:
                    from PIL import Image
                    b = io.BytesIO()
                    Image.new("RGB", (64, 64), (255, 0, 255)).save(b, "JPEG", quality=90)
                    return b.getvalue()
                if iid == dark:
                    from PIL import Image
                    b = io.BytesIO()
                    Image.new("RGB", (64, 64), (2, 2, 2)).save(b, "JPEG", quality=90)
                    return b.getvalue()
                return _jpeg()
            globals()["download"] = qc_download
            cmd_run(a)
            st = _read_status()
            assert (st.resolve == "dropped_qc_magenta").sum() == 1, st.resolve.value_counts()
            wrote = {}
            for t in glob.glob(f"{OUT_ROOT}/native/*.tar"):
                with tarfile.open(t) as tf:
                    for n in tf.getnames():
                        if n.endswith(".meta.json"):
                            mm = json.loads(tf.extractfile(n).read())
                            wrote[str(mm["image_id"])] = mm
            assert mag not in wrote, "magenta glitch was INGESTED"
            assert dark in wrote, "a dark frame was DROPPED — badge-only flags must never gate"
            assert wrote[dark].get("qc_flags"), "dark frame was not badged"
            print(f"  [ok] QC: magenta_glitch DROPPED (F10 corrupt-source class); dark frame "
                  f"BADGED {wrote[dark]['qc_flags']} and INGESTED (darkness != damage)")

            # ---- atomic tar: a crash mid-shard leaves .part, and those frames are NOT done
            shutil.rmtree(OUT_ROOT)
            globals()["download"] = fake_download
            led = ExpansionLedger(max_attempts=3)
            w = ShardWriter(led, shard_size=100)          # never reaches flush
            m = build_meta(next(pool.itertuples(index=False)), api_rows["1001"], "perspective",
                           SRC_FRAME, V_PERSPECTIVE, _jpeg(), [])
            led.expect([_status_row(m)])
            w.add("1001", _jpeg(), m)
            assert glob.glob(f"{OUT_ROOT}/native/*.tar.part"), "no .part while the shard is open"
            assert not glob.glob(f"{OUT_ROOT}/native/*.tar"), "unflushed shard visible as .tar"
            assert led.load_done() == set(), "a frame in an UNFLUSHED shard entered done"
            w.flush()
            assert glob.glob(f"{OUT_ROOT}/native/*.tar"), "flush did not finalize the tar"
            assert not glob.glob(f"{OUT_ROOT}/native/*.tar.part"), ".part survived flush"
            assert led.load_done() == {"1001"}, "flush did not mark the frame done"
            led.close()
            print("  [ok] atomic tar: open shard = .tar.part + NOT done; flush = fsync -> "
                  "rename -> status -> done (a crash re-downloads, never skips)")

            # ---- stale-attempts prune
            led2 = ExpansionLedger(max_attempts=3)
            led2.attempts["1001"] = 2                      # already done, orphaned entry
            led2._save_attempts()
            led3 = ExpansionLedger(max_attempts=3)
            assert "1001" not in led3.attempts, "stale attempts entry survived load"
            print("  [ok] ledger: stale attempts entries pruned at load (done is the authority)")
        finally:
            globals()["fetch_batch"] = g_fetch
            globals()["download"] = g_dl
            os.environ.pop("MAPILLARY_TOKEN", None)

        # ---- throttle is RATE-bound, not latency-bound (the 2026-07-15 bug)
        thr = Throttle(50.0, "t")
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            def slow():
                thr.wait()
                time.sleep(0.05)          # 50 ms "latency": serial min-gap would cap at 20/s
            list(ex.map(lambda _: slow(), range(40)))
        el = time.time() - t0
        assert el < 1.5, f"throttle is latency-bound: 40 reqs @50/s took {el:.2f}s"
        print(f"  [ok] throttle: 40 requests @50 rps with 50 ms latency in {el:.2f}s "
              f"(rate-bound; workers overlap the latency)")

        # ---- AIMD: ONE halving per episode, floor is a FRACTION of the ceiling
        t2 = Throttle(100.0, "t2")
        for _ in range(12):                                # one episode, 12 concurrent 429s
            t2.penalize("http429")
        assert t2.rate == 50.0, f"per-response halving collapsed the rate to {t2.rate}"
        t2._last_penalty = -1e9
        for _ in range(40):
            t2.penalize("http429")
            t2._last_penalty = -1e9                        # force distinct episodes
        assert t2.rate == 100.0 * RATE_FLOOR_FRAC, f"floor wrong: {t2.rate}"
        print(f"  [ok] AIMD: 12 concurrent 429s = ONE halving (100->50, not 100->0.02); "
              f"floor {t2.rate:.1f} = {RATE_FLOOR_FRAC:.0%} of the ceiling")
    except AssertionError as e:
        ok = False
        import traceback
        traceback.print_exc()
        print(f"  [FAIL] {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[selftest] " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(
        description="Download the WS-C expansion frames into WebDataset tars (v2). "
                    "Sequence-level fisheye gate; seeded global random order (D11); "
                    "crop_version=0 clean-native.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="ORDER: --gate (once, ~10 min) -> --plan-only -> --pilot N -> --run.\n"
               "Long runs: systemd-run --user --unit=v2scrape-wsc -p ManagedOOMPreference=avoid "
               "with the ABSOLUTE conda path.\n"
               "RC: 2 = work left requeued (RERUN); 3 = gate falsified / breaker tripped.")
    ap.add_argument("--run", action="store_true", help="the scrape (resumable).")
    ap.add_argument("--gate", nargs="?", const=True, default=False,
                    help="run the sequence camera_type pre-pass (~1,178 requests / ~10 min).")
    ap.add_argument("--plan-only", action="store_true",
                    help="worklist size + real disk/time projection; no API, no downloads "
                         "(caches the derived pool parquet only).")
    ap.add_argument("--probe", type=int, default=0,
                    help="tiny live smoke of N (<=20) real ids in ONE request; no write.")
    ap.add_argument("--selftest", action="store_true", help="offline fixture test; no API.")
    ap.add_argument("--policy", choices=("a", "b"), default="b",
                    help="b (default, RECOMMENDED) = exclude fisheye, KEEP the null stratum "
                         "imputed+badged; a = also exclude unverified (costs 379,519 frames + "
                         "0.40 GPU-days to buy nothing: 0/929 nulls are fisheye).")
    ap.add_argument("--pilot", type=int, default=0, help="seeded random SAMPLE of N frames (D13).")
    ap.add_argument("--pilot-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="head N of the shuffled worklist.")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent batches in flight; the GLOBAL rate stays <=--rps.")
    ap.add_argument("--rps", type=float, default=MAX_RPS,
                    help=f"Graph API req/s (HARD-clamped to {MAX_RPS}; the live campaign shares "
                         f"it — if a live lane is on the API, split the budget explicitly).")
    ap.add_argument("--dl-rps", type=float, default=100.0,
                    help="fbcdn image downloads/s (its OWN budget, NOT the Graph API's). Default "
                         "100 = the metadata ceiling exactly (2 req/s x 50 ids/req): the thumb "
                         "URLs are signed+expiring, so a frame cannot be downloaded before its "
                         "metadata is minted — going faster than 100/s buys nothing.")
    ap.add_argument("--dl-workers", type=int, default=48,
                    help="shared download threads. Needs >= dl_rps x latency to reach the cap "
                         "(~30 at 100/s and 0.3 s); the throttle still bounds the global rate.")
    ap.add_argument("--batch", type=int, default=MAX_BATCH,
                    help=f"ids per Graph request (clamped to {MAX_BATCH}).")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=3,
                    help="transient failures per frame before a permanent drop.")
    ap.add_argument("--max-gate-violations", type=int, default=100,
                    help="abort if this many frames contradict their sequence verdict (the "
                         "sequence gate's premise would be falsified).")
    ap.add_argument("--use-worklist-verbatim", action="store_true",
                    help="load an existing worklist UNCHANGED when the census fingerprint "
                         "mismatches (mtime-sensitive). Order is preserved because nothing is "
                         "re-derived; the override is verified against the pinned id ledger.")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="frames per output tar.")
    ap.add_argument("--min-free-gb", type=float, default=150.0,
                    help="stop before opening a new shard if free disk falls below this.")
    ap.add_argument("--gate-rounds", type=int, default=4,
                    help="null-escalation rounds in the pre-pass (spec §6 sequence imputation).")
    ap.add_argument("--gate-path", dest="gate_path", default=GATE_PATH)
    ap.add_argument("--worklist", default=WORKLIST_PATH)
    ap.add_argument("--rebuild-worklist", action="store_true",
                    help="DANGER: re-derives the seeded order (only to start the expansion over).")
    ap.add_argument("--force-pool", action="store_true", help="rebuild the cached thinned pool.")
    a = ap.parse_args()
    a.batch = min(a.batch, MAX_BATCH)
    gate_flag = a.gate is not False
    a.gate = a.gate_path if a.gate in (True, False) else a.gate

    if a.selftest:
        return selftest()
    if a.probe:
        return cmd_probe(a)
    if gate_flag:
        return cmd_gate(a)
    if a.plan_only:
        return cmd_plan(a)
    if a.run:
        return cmd_run(a)
    ap.error("pick one: --selftest | --plan-only | --gate | --probe N | --run")


if __name__ == "__main__":
    sys.exit(main())
