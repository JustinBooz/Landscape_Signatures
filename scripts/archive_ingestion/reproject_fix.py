#!/usr/bin/env python
"""
reproject_fix.py — produce geometrically-correct rectilinear crops (crop_version=2) for the
distorted panorama-derived corpus images. Resumable, throttled, checkpointed. 2026-07-15 fix pass:
retry/requeue, worker-pool concurrency, dual-FOV emission, apple hardening, write-time QC, fsync
(AUDIT V2-03/04/06/17/19/27; decisions D8/D9/D12/D13). Same-day adversarial-review fixes C0-C6:
historical-refetch rescue, per-variant image_uid, z17 tile cache, apple member attempts,
tile-level throttle, lossless pool boundary, variant-aware done ledger.

Sources:
  apple            : reproject stored FULL-RES raw faces in place (drive tars + coverage-tile
                     metadata; exact-id -> nearest tile pano <=15 m donor -> fallback constants).
                     Single coverage-capped variant under apple/fov_capped/ (achieved fov in meta;
                     ignores --fov-mode). A pano is done only when EVERY manifest suffix was
                     written or per-suffix dropped; an unmounted-tar suffix leaves it un-done
                     for full reprocessing when the drives return, while corrupt/missing tar
                     members are attempts-BOUNDED per suffix (C3, see Retry below).
                     Worklist is TAR-SEQUENTIAL (2026-07-15 pilot fix): the earlier z17-only
                     random order cost ~100+MB of tar header scanning per pano (getmember on
                     GB-scale USB tars). Panos are grouped by primary source tar, tars ordered
                     by (mount, name), panos z17-tile-sorted WITHIN each tar (keeps the
                     coverage-tile cache hot), and every group's face members are collected in
                     ONE front-to-back pass over its tar (bounded in-memory buffer, ~4 GiB
                     default, env REPROJECT_APPLE_BUF_CAP; sub-batch drain when exceeded).
                     Cross-tar suffixes (rare) fall back to LRU random access. Pilot sampling
                     happens FIRST (in main), so pilots are tar-grouped too.
  google           : re-download source equirect. STRICT id-match at stored coords (D9): no pano
                     at coords -> dropped_no_pano_at_coords; id absent from [current]+historical
                     -> dropped_id_not_in_historical. --allow-coord-fallback (OFF for M1) accepts
                     the nearest returned pano <=8 m as resolve=coord_default. Historical
                     id-matches refetch full metadata by id, falling back to re-resolving at the
                     candidate's OWN coords and id-matching there (by-id alone is unreliable in
                     this streetlevel); a refetch that still lacks full metadata is TRANSIENT
                     (error:historical_refetch, requeued via attempts, counted at the breaker)
                     -- NEVER a permanent drop (C0).
  bing             : re-download cube, rectilinear side-face crops (face size derived from the
                     cube image). Excluded from --source all (bing is dropped from v2).
  mapillary_pano   : re-download equirect via Graph API (thumb_original_url preferred, falls back
                     to thumb_2048_url; source_res + used field recorded in meta).
  mapillary_sequence: not processed here (v2 re-extracts it from the existing clean frames).

Dual-FOV emission (D8): --fov-mode {72,original,both} (default both) renders fov72 AND fov90
("original" v1 framing) from the SAME downloaded source in one pass. Layout:
OUT_ROOT/<source>/fov90/ and OUT_ROOT/<source>/fov72/ (corrected-<source>-NNNNNN.tar within
each); meta.json carries fov_deg + fov_variant. A pano is marked done only after ALL requested
variants for it sit in finalized tars. done_panos.txt records the finalized fov set per line
("<pid>|fov72+fov90"; "<pid>|*" = permanent drop, done for every variant); a pano done under a
NARROWER set than the current request is reprocessed for the missing variant (duplicate crops
for the already-done variant are acceptable -- the v2 bridge dedups on image_uid). Legacy bare
lines count as done-for-the-full-"both" set of the source, overridable via
status/done_meta.json {"legacy_fovset": [...]} when the operator knows the historical run's
fov-mode (C6).

Retry/requeue (V2-04): errors NEVER enter done_panos.txt. Every network op retries 4x with
exponential backoff (longer on 429/5xx). A pano whose run-level attempt still fails bumps
<source>/status/attempts.json and is REQUEUED on the next run, until --max-attempts (default 3),
then permanently dropped as resolve=dropped_error_permanent. >50 consecutive network-stage
failures trip a circuit breaker: loud nonzero exit, worklist preserved. Apple per-suffix
corrupt/missing tar members are attempts-tracked the same way ("<pid>|<suffix>" attempts keys;
max-attempts then a per-suffix dropped_error_permanent row) so a persistently bad member cannot
reprocess the pano forever (C3); only tar_unavailable (drive unmounted right now) waits
indefinitely with no attempts bump.

Concurrency: --workers pano coroutines (default 8) share ONE aiohttp session per provider
(TCPConnector limit 16, keepalive 45); sync streetlevel calls run in a thread pool; reprojection
runs in a module-level process pool; all tar/status/done writes are serialized through one
writer per variant. Pixel path across the pool boundary is LOSSLESS (C5): mapillary passes the
verbatim downloaded JPEG bytes; google/bing stitched sources pass raw uint8 arrays (no
intermediate re-encode -- the only lossy step in the whole path is the final q90 crop encode).
Rates (C4): --max-rps (default 8) is PANO-LEVEL -- it spaces the top-level provider ops
(metadata lookups, one whole-pano download acquisition per attempt), NOT each HTTP request;
--tile-rps (default 32) paces every individual tile GET issued inside streetlevel's pano
downloads (google equirect / bing cube tiles -- the dominant request class) via a throttled
session proxy.

Write-time QC (V2-19): each crop gets deterministic sanity flags (frac_black / near_uniform /
border_black on a 64x64 gray thumbnail) recorded per-image in meta.json ("qc_flags") and
aggregated per pano in the status parquet ("qc_fail_imgs"). Crops are badged, never filtered.

Pilot (D13): --pilot N --pilot-seed S runs a seeded random SAMPLE of the not-done worklist
(--limit stays head-of-list); the status parquets are the pilot's analysis artifact.

Output root: /home/jubooz/landscape_signatures/v2_data/corrected_crops (env REPROJECT_OUT
overrides; asserted NOT under graph_pipeline/outputs — D12). Members <sample_key>.img{1,2}.jpg +
.meta.json, matching the extractor convention. meta.json carries per-image
image_uid = sha1(provider|pano_id|suffix|image_type|crop_version=2|fov=<variant>) per
PROGRAM_SPEC §5 (C1). One work unit = one pano. Canonical 7,215,142-row v1 artifacts are
untouched.

Usage:
  python reproject_fix.py --source google --limit 200            # smoke test
  python reproject_fix.py --source google --pilot 2000           # D13 attrition pilot
  python reproject_fix.py --source all                           # full run (systemd-run recommended)
"""
import os, sys, io, math, json, glob, time, random, argparse, tarfile, asyncio, functools, fcntl, itertools
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
import numpy as np
import pandas as pd
import aiohttp
from PIL import Image
from equilib import Equi2Pers

# ---------------------------------------------------------------- config
REPO = "/home/jubooz/landscape_signatures"
MANIFEST = f"{REPO}/graph_pipeline/outputs/manifest.parquet"
OUT_ROOT = os.environ.get("REPROJECT_OUT", f"{REPO}/v2_data/corrected_crops")
CENSUS_PANO_CH = f"{REPO}/v2_data/pano_ch/pano_ch_worklist.parquet"   # mapillary_pano_ch worklist
# Per-provider license (industry-standard provenance). Mapillary is redistributable; the rest are not.
LICENSE = {"mapillary_sequence": "CC-BY-SA-4.0", "mapillary_pano": "CC-BY-SA-4.0",
           "mapillary_pano_ch": "CC-BY-SA-4.0",
           "google": "proprietary-restricted", "apple": "proprietary-restricted", "bing": "proprietary-restricted"}
def image_uid(provider, pano_id, suffix, image_type, fov_variant, crop_version=2):
    """Stable, content-independent identity of one emitted crop (PROGRAM_SPEC §5): the crop
    generation and framing variant are part of identity — v1/v2 and fov90/fov72 rows can never
    collide. The ONLY join key in v2."""
    import hashlib
    return hashlib.sha1(f"{provider}|{pano_id}|{suffix}|{image_type}"
                        f"|crop_version={crop_version}|fov={fov_variant}".encode()).hexdigest()
APPLE_TAR_DIRS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2", "/media/jubooz/Data_2/Shards",
                  "/media/jubooz/EXTERNAL_3", "/media/jubooz/EXTERNAL_3/Shards",
                  "/media/jubooz/DISK_1/shards", "/media/jubooz/DISK_1"]
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0 Safari/537.36", "Referer": "https://www.google.com/maps"}
OUT_SIZE = 518
SHARD_SIZE = 5000                   # panos per output tar
TILE_TIMEOUT_S = 25.0               # apple coverage-tile metadata: streetlevel has NO timeout
_TILE_TP = ThreadPoolExecutor(max_workers=4)   # so the call is abandoned, not waited on forever
PENALTY_COOLDOWN_S = 2.0            # one AIMD halving per rate-limit EPISODE (see Throttle.penalize)
RATE_FLOOR_FRAC = 0.05              # never fall below 5% of the configured ceiling
TAR_LRU = 64                        # max open apple source-tar handles (V2-06 fd exhaustion)
TILE_LRU = 4096                     # apple coverage-tile cache entries
# In-memory face-byte cap per apple tar group (sequential pass; sub-batch drain when exceeded).
APPLE_BUF_CAP = int(os.environ.get("REPROJECT_APPLE_BUF_CAP", str(4 << 30)))
BREAKER_LIMIT = 50                  # consecutive network failures before aborting the run
VARIANT_FOV = {"fov90": 90.0, "fov72": 72.0}
YAWS = {"0_180": (0.0, math.pi), "90_270": (math.pi / 2, 3 * math.pi / 2)}
BING_SIDE = {"0_180": (0, 2), "90_270": (1, 3)}
APPLE_FACES = {"face0_face2": (0, 2), "face1_face3": (1, 3)}

def _mapillary_token():
    t = os.environ.get("MAPILLARY_TOKEN")
    if t:
        return t
    envp = f"{REPO}/.env"
    if os.path.exists(envp):
        for line in open(envp):
            line = line.strip()
            if line.startswith("MAPILLARY_TOKEN="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    print("[warn] MAPILLARY_TOKEN not in env or .env -- using embedded literal fallback", flush=True)
    return os.environ["MAPILLARY_TOKEN"]  # from the gitignored .env — never hardcode (redacted 2026-09-03)|26306008275704753|47fb4220752c5a7685acd8a8e57020d7"

def _assert_out_root():
    rp = os.path.realpath(OUT_ROOT)
    if "/graph_pipeline/outputs" in rp:
        raise SystemExit(f"OUT_ROOT {rp} resolves under graph_pipeline/outputs -- refusing (D12). "
                         f"Set REPROJECT_OUT to a location outside the canonical output trees.")

def _variants_for(source, fov_mode):
    """{variant_name: fov_deg}. Apple is coverage-capped: one variant, per-image fov in meta."""
    if source == "apple":
        return {"fov_capped": None}
    if source == "mapillary_pano_ch":
        return {"fov90": 90.0}   # D14: fov90 is THE kept variant
    if fov_mode == "both":
        return dict(VARIANT_FOV)
    return {"fov90": 90.0} if fov_mode == "original" else {"fov72": 72.0}

# ---------------------------------------------------------------- reprojection helpers
_E2P = {}                            # Equi2Pers per fov (identical ctor args -> identical numerics)
def equi_to_pers(equi_pil, yaw, fov):
    arr = np.transpose(np.array(equi_pil.convert("RGB")), (2, 0, 1))
    e2p = _E2P.get(fov)
    if e2p is None:
        e2p = _E2P[fov] = Equi2Pers(height=OUT_SIZE, width=OUT_SIZE, fov_x=fov)
    p = e2p(arr, rots={"roll": 0.0, "pitch": 0.0, "yaw": yaw})
    return Image.fromarray(np.transpose(p, (1, 2, 0)).astype("uint8"))

def bing_side_face(cube_pil, idx, fov):
    face = cube_pil.height                      # face size derived from the cube (V2-21 note)
    f = cube_pil.crop((idx * face, 0, (idx + 1) * face, face))
    frac = math.tan(math.radians(fov / 2)) / math.tan(math.radians(45.0))
    s = int(round(face * frac)); l = (face - s) // 2
    return f.crop((l, l, l + s, l + s)).resize((OUT_SIZE, OUT_SIZE))

def _apple_lens_params(cm):
    """(fov_s, fov_h, cy) floats from a streetlevel camera_metadata OR the fallback stub.
    Extracted so the reprojection can cross a process-pool boundary (streetlevel objects are
    not reliably picklable); the MATH below is unchanged."""
    lp = cm.lens_projection
    return (float(lp.fov_s), float(lp.fov_h), float(lp.cy))

def apple_face_to_rect(face_pil, cm):
    """Reproject one stored Apple raw face to a level rectilinear 518^2 view (validated recipe).
    Returns (image, achieved_fov_deg) — apple's fov is below-horizon-capped, recorded in meta."""
    return _apple_face_to_rect_p(face_pil, *_apple_lens_params(cm))

def _apple_face_to_rect_p(face_pil, fov_s, fov_h, cy):
    """The validated recipe, parameterized. Byte-identical to the cm-object path."""
    class _LP:  # keeps the arithmetic below literally unchanged
        pass
    lp = _LP(); lp.fov_s, lp.fov_h, lp.cy = fov_s, fov_h, cy
    EW, EH = 4096, 2048
    equi = Image.new("RGB", (EW, EH), (0, 0, 0))
    phi_start = math.pi - (lp.fov_s / 2)
    theta_start = (math.pi / 2) - (lp.fov_h / 2) - lp.cy
    fw = lp.fov_s * (EH / math.pi); fh = lp.fov_h * (EH / math.pi)
    equi.paste(face_pil.resize((math.ceil(fw), math.ceil(fh))),
               (math.ceil(phi_start * (EH / math.pi)), math.ceil(theta_start * (EH / math.pi))))
    below = math.degrees(lp.fov_h / 2 - lp.cy)
    fov = min(2 * below * 0.95, math.degrees(lp.fov_s) * 0.95, 72.0)
    return equi_to_pers(equi, 0.0, fov), fov

# ---------------------------------------------------------------- write-time QC (V2-19)
MAGENTA_FRAC_DROP = 0.15    # a crop with >15% magenta pixels is a corrupt SOURCE pano (F10 class)

def crop_qc_flags(arr):
    """Deterministic sanity flags on one crop. arr: HxW[x3] uint8.
    frac_black = >=25% of 64x64 gray pixels < 10; near_uniform = global std < 4;
    border_black = any full 4-px edge band with mean < 10;
    magenta_glitch = >15% of pixels with R-G>40 AND B-G>40.

    NOTE on frac_black/near_uniform/border_black: BADGE ONLY. Verified 2026-07-15 by eye — the
    "51% black" crops are dark forest scenes in deep shade, i.e. legitimate photographs. These
    flags measure DARKNESS, not damage, and must never gate ingestion.

    magenta_glitch is different and IS a drop signal: it is the F10 corrupt-tunnel class
    (results_1_audit F10 — it contaminated v1's axis08 "Abstraction"). The corruption is in the
    SOURCE pano, so re-cropping cannot repair it; v2 would faithfully re-import garbage.
    Measured 2026-07-15 on 1,012 live google crops: legitimate crops sit at magenta-frac ~0
    (mean 0.0013, p99 0.000) while the glitch reads 0.32-0.36 — a ~100x separation from p99, so
    the 0.15 threshold is far from any real scene. Unlike geometric distortion (undetectable:
    bow AUC 0.478) this class is cleanly separable, so it is worth acting on."""
    a = arr.astype(np.float32)
    g = a.mean(axis=2) if a.ndim == 3 else a
    iy = np.linspace(0, g.shape[0] - 1, 64).astype(int)
    ix = np.linspace(0, g.shape[1] - 1, 64).astype(int)
    g64 = g[np.ix_(iy, ix)]
    flags = []
    if float((g64 < 10).mean()) >= 0.25:
        flags.append("frac_black")
    if float(g64.std()) < 4.0:
        flags.append("near_uniform")
    if min(float(g64[:4].mean()), float(g64[-4:].mean()),
           float(g64[:, :4].mean()), float(g64[:, -4:].mean())) < 10:
        flags.append("border_black")
    if a.ndim == 3:
        r, gg, b = a[..., 0], a[..., 1], a[..., 2]
        if float((((r - gg) > 40) & ((b - gg) > 40)).mean()) > MAGENTA_FRAC_DROP:
            flags.append("magenta_glitch")
    return flags

def _apple_faces_worker(jobs):
    """Picklable pool worker: reproject a BATCH of apple faces -> [(jpeg_bytes, qc_flags, fov)].
    jobs: [(face_png_bytes, (w,h), fov_s, fov_h, cy)]. Faces cross as raw RGB bytes (lossless —
    never re-encoded; the only lossy step stays the final q90 crop save, as in every other lane).
    Exists because the apple lane reprojected 4 faces/pano INLINE on one core while ~16 sat idle
    (measured 2026-07-15: 0.76 panos/s -> 7.4 days). google/bing/mapillary already pool via
    _crops_worker; this gives apple the same treatment."""
    out = []
    for raw, wh, fov_s, fov_h, cy in jobs:
        # wh=None -> raw is the STORED JPEG: decode here so the decode parallelizes too and only
        # a few MB cross the pool boundary instead of ~65 MB of raw RGB per face (the main thread
        # was measured 91% busy decoding while 10 workers sat at ~5%).
        face = (Image.open(io.BytesIO(raw)).convert("RGB") if wh is None
                else Image.frombytes("RGB", wh, raw))
        im, fov = _apple_face_to_rect_p(face, fov_s, fov_h, cy)
        b, flags = _pack_crop(im)
        out.append((b, flags, fov))
    return out

def _pack_crop(im):
    """crop -> (jpeg_bytes, qc_flags). The single serialization+QC path for every lane."""
    arr = np.asarray(im.convert("RGB"))
    flags = crop_qc_flags(arr)
    b = io.BytesIO(); im.save(b, format="JPEG", quality=90)
    return (b.getvalue(), flags)

def _rgb_array(im):
    """Raw HxWx3 uint8 array of a PIL image — the LOSSLESS pool-boundary format for stitched
    (google/bing) sources (C5): no lossy intermediate generation may enter the pixel path
    between the validated stitch and the validated reprojection."""
    return np.asarray(im.convert("RGB"))

# ---------------------------------------------------------------- process pool (CPU reprojection)
_PPOOL = None
def _ppool():
    global _PPOOL
    if _PPOOL is None:
        _PPOOL = ProcessPoolExecutor(max_workers=int(os.environ.get("REPROJECT_POOL_WORKERS", "4")))
    return _PPOOL

def _crops_worker(img_src, jobs):
    """Pool entry: decode the source ONCE, render every (kind, arg, fov) job, return packed crops.
    img_src: encoded image bytes (mapillary: the ORIGINAL downloaded JPEG, verbatim) or a raw
    HxWx3 uint8 ndarray (google/bing stitched sources — lossless across the boundary, C5).
    kind='pers' -> equi_to_pers(yaw=arg); kind='bing' -> bing_side_face(idx=arg)."""
    im = (Image.fromarray(img_src) if isinstance(img_src, np.ndarray)
          else Image.open(io.BytesIO(img_src)).convert("RGB"))
    out = []
    for kind, a, fov in jobs:
        c = equi_to_pers(im, a, fov) if kind == "pers" else bing_side_face(im, int(a), fov)
        out.append(_pack_crop(c))
    return out

# ---------------------------------------------------------------- retry / throttle / breaker (V2-04)
class Transient(Exception):
    """Retryable failure: NEVER produces a done_panos entry — requeued via attempts.json."""

class Throttle:
    """Polite global min-inter-request spacing per provider (monotonic-clock token spacing),
    with AIMD adaptive backoff (v1-ingestion lineage, upgraded from per-request to rate-level):
    penalize() on any 429/5xx HALVES the current rate, once per PENALTY_COOLDOWN_S episode, down
    to a floor of RATE_FLOOR_FRAC x the ceiling; ok() recovers +10% per 50 clean requests back
    toward the configured ceiling. The configured --*-rps is therefore a CEILING; the provider's
    live behavior sets the operating rate."""
    def __init__(self, rps, name="throttle"):
        self.max_rate = max(rps, 0.01); self.rate = self.max_rate; self.name = name
        self._next = 0.0; self._lock = asyncio.Lock(); self._ok_run = 0; self._last_penalty = -1e9
    async def wait(self):
        async with self._lock:
            now = time.monotonic(); delay = self._next - now
            self._next = max(now, self._next) + (1.0 / self.rate)
        if delay > 0:
            await asyncio.sleep(delay)
    def penalize(self, why=""):
        # ONE halving per EPISODE, not per failed response. With N concurrent workers a single
        # rate-limit episode returns N near-simultaneous 429/503s; halving on each collapsed the
        # rate 2^N-fold (observed 2026-07-15: 281 -> 0.5 rps in seconds, 12 halvings). Real AIMD
        # reacts once per feedback window. Penalties inside PENALTY_COOLDOWN_S of the last one are
        # the SAME episode and are ignored. Floor is a fraction of the ceiling, never absolute.
        now = time.monotonic()
        if now - self._last_penalty < PENALTY_COOLDOWN_S:
            return
        self._last_penalty = now
        old = self.rate
        self.rate = max(self.max_rate * RATE_FLOOR_FRAC, self.rate / 2.0); self._ok_run = 0
        if self.rate < old:
            print(f"[{self.name}] BACKOFF {old:.1f}->{self.rate:.1f} rps ({why})", flush=True)
    def ok(self):
        self._ok_run += 1
        if self._ok_run >= 50 and self.rate < self.max_rate:
            self._ok_run = 0
            self.rate = min(self.max_rate, self.rate * 1.10)
            print(f"[{self.name}] recover -> {self.rate:.1f} rps", flush=True)

class _ThrottledRequestCM:
    """async-with wrapper for one GET: waits on the tile throttle, then delegates."""
    def __init__(self, session, throttle, url, kw):
        self._session, self._throttle, self._url, self._kw = session, throttle, url, kw
        self._cm = None
    async def __aenter__(self):
        await self._throttle.wait()
        self._cm = self._session.get(self._url, **self._kw)
        r = await self._cm.__aenter__()
        if r.status == 429 or r.status >= 500:
            self._throttle.penalize(f"http{r.status}")
        else:
            self._throttle.ok()
        return r
    async def __aexit__(self, *exc):
        return await self._cm.__aexit__(*exc)

class TileThrottledSession:
    """aiohttp.ClientSession proxy that paces every .get() through its own Throttle (C4).
    streetlevel's pano downloaders touch the session ONLY via `async with session.get(...)`
    (util.download_files_async / util.get_image_async — verified in the installed source), so
    pacing .get() throttles every tile GET without patching streetlevel internals. All other
    attributes proxy to the wrapped session."""
    def __init__(self, session, throttle):
        self._session, self._throttle = session, throttle
    def get(self, url, **kw):
        return _ThrottledRequestCM(self._session, self._throttle, url, kw)
    def __getattr__(self, name):
        return getattr(self._session, name)

class SyncThrottle:
    def __init__(self, rps):
        self.min_int = 1.0 / max(rps, 0.01); self._next = 0.0
    def wait(self):
        now = time.monotonic(); d = self._next - now
        self._next = max(now, self._next) + self.min_int
        if d > 0:
            time.sleep(d)

class Breaker:
    """Consecutive network-stage failure counter: rate-limit-episode protection."""
    def __init__(self, limit=BREAKER_LIMIT):
        self.limit = limit; self.consec = 0; self.tripped = False
    def ok(self):
        self.consec = 0
    def fail(self):
        self.consec += 1
        if self.consec > self.limit and not self.tripped:
            self.tripped = True
            print(f"[breaker] >{self.limit} consecutive network failures -- rate-limit episode? "
                  f"aborting run (worklist preserved; rerun to resume)", flush=True)

async def _aget(ctx, url, tries=4, timeout=30, none_on=()):
    """GET -> bytes. Status in none_on -> None (permanent miss). Transient after bounded retries."""
    last = "?"
    for a in range(tries):
        await ctx["throttle"].wait()
        try:
            async with ctx["session"].get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                if r.status == 200:
                    ctx["throttle"].ok()
                    return await r.read()
                if r.status in none_on:
                    return None
                last = f"http{r.status}"
                if r.status == 429 or r.status >= 500:
                    ctx["throttle"].penalize(last)
                await asyncio.sleep((2 ** a) * (3.0 if (r.status == 429 or r.status >= 500) else 1.0))
                continue
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last = type(e).__name__
            await asyncio.sleep(2 ** a)
    raise Transient(f"GET {url.split('?')[0][-60:]}: {last}")

async def _acall_sync(ctx, fn, *fargs, tries=4):
    """Sync streetlevel call via the thread pool, bounded retry + backoff."""
    last = "?"
    for a in range(tries):
        await ctx["throttle"].wait()
        try:
            return await ctx["loop"].run_in_executor(ctx["tpool"], functools.partial(fn, *fargs))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last = type(e).__name__
            await asyncio.sleep(2 ** a)
    raise Transient(f"{getattr(fn, '__name__', 'call')}: {last}")

async def _aretry(coro_factory, throttle, tries=4, timeout=300, what="download"):
    """Bounded retry around an async download (e.g. streetlevel get_panorama_async)."""
    last = "?"
    for a in range(tries):
        await throttle.wait()
        try:
            return await asyncio.wait_for(coro_factory(), timeout)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last = type(e).__name__
            await asyncio.sleep(2 ** a)
    raise Transient(f"{what}: {last}")

def _z17_tile(lat, lon):
    """Slippy-map (web-mercator XYZ) tile coords at zoom 17 — the EXACT tile streetlevel's
    lookaround get_coverage_tile_by_latlon fetches (geo.wgs84_to_tile_coord(lat, lon, 17)),
    so an apple tile-cache hit is by construction the right tile for the queried pano (C2)."""
    scale = 1 << 17
    x = int((lon + 180.0) / 360.0 * scale)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * scale)
    return x, y

def _haversine_m(lat1, lon1, lat2, lon2):
    rl1, rl2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(rl1) * math.cos(rl2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 12742000.0 * math.asin(math.sqrt(a))

# ---------------------------------------------------------------- ledger (done/attempts/status)
class SourceLedger:
    """Owns <source>/done_panos.txt (append-only), status/status-*.parquet chunks and
    status/attempts.json. Invariants (V2-04): errors NEVER enter done; a pano enters done only
    after (a) every requested variant's shard tar containing it is finalized, or (b) it is
    permanently dropped (dropped_* resolve). Status rows are written BEFORE done lines."""
    def __init__(self, source, variants, max_attempts):
        self.source = source
        self.dir = f"{OUT_ROOT}/{source}"; os.makedirs(f"{self.dir}/status", exist_ok=True)
        self.done_path = f"{self.dir}/done_panos.txt"
        self.attempts_path = f"{self.dir}/status/attempts.json"
        self.attempts = {}
        if os.path.exists(self.attempts_path):
            with open(self.attempts_path) as f:
                self.attempts = json.load(f)
        # Prune attempts entries for panos that are ALREADY DONE. record_drop/expect pop on the
        # happy path, but entries orphaned by an interrupted or pre-fix run persist forever and
        # make a finished source look like it has pending work (observed 2026-07-15: 445 stale
        # mapillary_pano entries, every one already done + status-rowed as dropped_unresolvable —
        # they survived a CAMPAIGN_COMPLETE and cost real diagnosis time). done_panos is the
        # authority on what is finished; attempts is only a retry counter for UN-done work.
        if self.attempts and os.path.exists(self.done_path):
            with open(self.done_path) as f:
                done_pids = {l.split("|")[0].strip() for l in f if l.strip()}
            stale = [k for k in self.attempts if k in done_pids]
            if stale:
                for k in stale:
                    self.attempts.pop(k, None)
                print(f"[{source}] pruned {len(stale)} stale attempts entries (already done)",
                      flush=True)
        self.variants = set(variants); self.max_attempts = max_attempts
        self.fovset = "+".join(sorted(self.variants))   # done-line fov tag (C6)
        self.pending = {}                     # pid -> {"need", "seen", "records"}
        self.buf = []; self.done_buf = []     # status rows + (pid, fovset) done lines awaiting write
        # Panos this run left UN-DONE and requeued (transient errors / apple incomplete reads).
        # They have no crops, no done line and no status row -- they exist ONLY as an attempts.json
        # bump, and the V2-04 contract is that a LATER RUN retries them. main() therefore exits
        # nonzero when this is >0 so the campaign driver actually performs that later run.
        self.requeued = 0
        ex = glob.glob(f"{self.dir}/status/status-*.parquet")
        self.chunk = 1 + max([int(os.path.basename(p).split("-")[1].split(".")[0]) for p in ex],
                             default=-1)
        self._err_since_save = 0
    def expect(self, pid, records):
        self.pending[pid] = {"need": set(self.variants), "seen": set(), "records": records}
    def variant_flushed(self, variant, pids):
        for pid in pids:
            p = self.pending.get(pid)
            if p is None:
                continue          # e.g. partial apple pano written but deliberately left un-done
            p["seen"].add(variant)
            if p["need"] <= p["seen"]:
                self.buf.extend(p["records"]); self.done_buf.append((pid, self.fovset))
                self.attempts.pop(str(pid), None)
                del self.pending[pid]
        self._write()
    def record_drop(self, pid, records):
        """Permanent drop: gets a status row AND a done entry (never reattempted). Drops are
        variant-independent (the pano is gone for EVERY fov) -> done fov tag '*' (C6)."""
        self.buf.extend(records); self.done_buf.append((pid, "*"))
        self.attempts.pop(str(pid), None)
        if len(self.done_buf) >= 500:
            self._write()
    def record_error(self, pid, why=None):
        """Transient failure: bump attempts, NO done entry -> requeued next run. Permanent drop
        once attempts >= max_attempts (the last error label, e.g. 'error:historical_refetch',
        is recorded on the drop row). Returns 'transient' | 'permanent'."""
        n = self.attempts.get(str(pid), 0) + 1
        self.attempts[str(pid)] = n
        self._err_since_save += 1
        if self._err_since_save >= 25:
            self._save_attempts()
        if n >= self.max_attempts:
            rec = {"pano_id": pid, "source": self.source,
                   "resolve": "dropped_error_permanent", "attempts": n}
            if why:
                rec["last_error"] = str(why)[:200]
            self.record_drop(pid, [rec])
            return "permanent"
        self.requeued += 1
        return "transient"
    def record_suffix_error(self, pid, suffix, why):
        """Attempts-tracked per-suffix read failure (apple corrupt/missing tar member — C3).
        Bumps a '<pid>|<suffix>' attempts key; at max_attempts the SUFFIX is permanently dropped
        (per-suffix dropped_error_permanent status row, no done entry — the pano completes or
        drops through the normal path once no suffix blocks it). Returns 'transient'|'permanent'."""
        key = f"{pid}|{suffix}"
        n = self.attempts.get(key, 0) + 1
        self.attempts[key] = n
        self._err_since_save += 1
        if self._err_since_save >= 25:
            self._save_attempts()
        if n >= self.max_attempts:
            self.buf.append({"pano_id": pid, "source": self.source, "suffix": suffix,
                             "resolve": "dropped_error_permanent", "attempts": n,
                             "last_error": str(why)[:200]})
            self.attempts.pop(key, None)
            return "permanent"
        return "transient"
    def _write(self):
        if not self.done_buf and not self.buf:
            return
        if self.buf:
            pd.DataFrame(self.buf).to_parquet(f"{self.dir}/status/status-{self.chunk:06d}.parquet")
            self.chunk += 1; self.buf = []
        if self.done_buf:
            with open(self.done_path, "a") as f:
                for pid, fs in self.done_buf:
                    f.write(f"{pid}|{fs}\n")               # variant-tagged done line (C6)
                f.flush(); os.fsync(f.fileno())
            self.done_buf = []
    def _save_attempts(self):
        tmp = self.attempts_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.attempts, f)
        os.replace(tmp, self.attempts_path)
        self._err_since_save = 0
    def close(self):
        self._write(); self._save_attempts()

# ---------------------------------------------------------------- output writer (crash-safe)
# A pano is marked done ONLY when its shard tar is finalized (via the ledger), so a crash
# mid-shard re-processes the .part shard's panos on resume instead of skipping them.
class ShardWriter:
    """Tar writer for one (source, fov-variant) lane. NOT concurrency-safe: every add_pano must
    come from the single writer coroutine / main loop."""
    def __init__(self, source, variant, ledger):
        self.dir = f"{OUT_ROOT}/{source}/{variant}"; os.makedirs(self.dir, exist_ok=True)
        self.source, self.variant, self.ledger = source, variant, ledger
        self.shard_idx = self._resume_shard_idx()
        self.count = 0; self.tf = None; self._fobj = None; self.pids = []
        self.qc_imgs = 0; self.qc_flagged = 0
    def _resume_shard_idx(self):
        ex = sorted(glob.glob(f"{self.dir}/corrected-{self.source}-*.tar"))
        return (int(os.path.basename(ex[-1]).split("-")[-1].split(".")[0]) + 1) if ex else 0
    def _open(self):
        self._path = f"{self.dir}/corrected-{self.source}-{self.shard_idx:06d}.tar.part"
        self._fobj = open(self._path, "wb")               # external fileobj -> we own fsync+close
        self.tf = tarfile.open(fileobj=self._fobj, mode="w")
    def add_pano(self, pano_id, samples):
        """samples: list of (sample_key, crop1, crop2, meta); crop = (jpeg, qc_flags) | PIL | None."""
        if self.tf is None:
            self._open()
        for sk, c1, c2, meta in samples:
            qc = {}
            for tag, c in (("img1", c1), ("img2", c2)):
                if c is None:
                    continue
                data, flags = c if isinstance(c, tuple) else _pack_crop(c)
                self.qc_imgs += 1
                if flags:
                    self.qc_flagged += 1; qc[tag] = flags
                ti = tarfile.TarInfo(f"{sk}.{tag}.jpg"); ti.size = len(data)
                self.tf.addfile(ti, io.BytesIO(data))
            if qc:
                meta["qc_flags"] = qc
            mb = json.dumps(meta).encode()
            ti = tarfile.TarInfo(f"{sk}.meta.json"); ti.size = len(mb)
            self.tf.addfile(ti, io.BytesIO(mb))
        self.pids.append(pano_id); self.count += 1
        if self.count >= SHARD_SIZE:
            self.flush()
    def flush(self):
        if self.tf is None:
            # 2026-07-18 (operator): a PURE-DROP batch opens no tar, but its records are
            # TERMINAL (dropped_*_permanent) and MUST ledger — otherwise the drops requeue
            # every run until CAMPAIGN_GAVE_UP (observed: apple's last 1,191 corrupt-source
            # panos looped 8 runs). No tar is involved; status+done write directly.
            if self.pids:
                pids, self.pids = self.pids, []
                self.ledger.variant_flushed(self.variant, pids)
            return
        self.tf.close()                                    # writes tar terminator (ext fileobj stays open)
        self._fobj.flush(); os.fsync(self._fobj.fileno())  # durability before finalize (V2-27)
        self._fobj.close()
        os.rename(self._path, self._path[:-5])
        dfd = os.open(self.dir, os.O_DIRECTORY)            # persist the rename itself
        os.fsync(dfd); os.close(dfd)
        pids, self.pids = self.pids, []
        self.tf = None; self._fobj = None; self.shard_idx += 1; self.count = 0
        self.ledger.variant_flushed(self.variant, pids)    # ledger writes status THEN done
    def close(self):
        self.flush()
    def qc_report(self):
        rate = (self.qc_flagged / self.qc_imgs) if self.qc_imgs else 0.0
        print(f"[{self.source}/{self.variant}] qc: {self.qc_flagged}/{self.qc_imgs} "
              f"crops flagged ({rate:.3%})", flush=True)

def _legacy_fovset(source):
    """fov set attributed to legacy bare done lines (C6 migration): status/done_meta.json
    'legacy_fovset' when the operator recorded the historical run's fov-mode, else the full
    'both' set for the source (the pre-fix default; apple's single fov_capped)."""
    mp = f"{OUT_ROOT}/{source}/status/done_meta.json"
    if os.path.exists(mp):
        try:
            with open(mp) as f:
                m = json.load(f)
            if m.get("legacy_fovset"):
                return set(m["legacy_fovset"])
        except Exception:
            pass
    return set(_variants_for(source, "both"))

def load_done(source):
    """pid -> set of fov variants the pano is finalized under. {'*'} = permanently dropped
    (counts as done for EVERY variant). Line formats: '<pid>|<v1>+<v2>' (variant-tagged, C6),
    '<pid>|*' (permanent drop), bare '<pid>' (legacy -> _legacy_fovset)."""
    p = f"{OUT_ROOT}/{source}/done_panos.txt"
    done = {}
    if not os.path.exists(p):
        return done
    legacy = None
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "|" in line:
                pid, fs = line.rsplit("|", 1)
                vs = {"*"} if fs == "*" else set(v for v in fs.split("+") if v)
            else:
                pid = line
                if legacy is None:
                    legacy = _legacy_fovset(source)
                vs = legacy
            done.setdefault(pid, set()).update(vs)
    return done

# ---------------------------------------------------------------- worklist
def worklist(source, done, variants):
    """Not-done panos for the CURRENT run's variant set. A pano done under a NARROWER fov set
    than requested is NOT done (C6) — it is reprocessed for the missing variant (duplicate
    crops for the already-done variant are acceptable; the bridge dedups on image_uid).
    done: pid -> fov set from load_done ({'*'} = permanent drop, done for every variant)."""
    if source == "mapillary_pano_ch":
        return _census_worklist(done, variants)
    m = pd.read_parquet(MANIFEST, columns=["source", "suffix", "pano_id", "image_type",
                                           "embedding_file", "sample_key", "lat", "lon", "global_index",
                                           "is_ugc", "capture_date"])
    g = m[m.source == source].copy()
    g = g[g["pano_id"].notna()]                            # NaN/empty pano ids are unworkable (D13)
    g["pano_id"] = g["pano_id"].astype(str).str.strip()
    g = g[~g["pano_id"].isin(["", "nan", "None", "NaN", "none"])]
    req = set(variants)
    panos = []
    for pid, sub in g.groupby("pano_id"):
        got = done.get(pid)
        if got is not None and ("*" in got or req <= got):
            continue
        panos.append((pid, sub))
    return panos

def _ledger_worklist(path, source, done, variants):
    """Biel acquisition ledger worklist (2026-09-30, DECISIONS: new images processed exactly like the corpus). The parquet
    carries the manifest branch's columns (source, suffix, pano_id, image_type, embedding_file, sample_key, lat, lon,
    global_index, is_ugc, capture_date); grouping, done-set and attempts semantics are identical to worklist()."""
    g = pd.read_parquet(path); g = g[g.source == source].copy(); g = g[g["pano_id"].notna()]
    g["pano_id"] = g["pano_id"].astype(str).str.strip(); g = g[~g["pano_id"].isin(["", "nan", "None", "NaN", "none"])]
    req = set(variants); panos = []
    for pid, sub in g.groupby("pano_id", sort=False):
        got = done.get(pid)
        if got is not None and ("*" in got or req <= got):
            continue
        panos.append((pid, sub))
    return panos

def _census_worklist(done, variants):
    """mapillary_pano_ch worklist from the CH census. Synthesizes the two suffix rows per pano
    (0_180 / 90_270) so build_meta + _emit_crops read the same columns the manifest branch supplies.
    equirect->gnomonic needs no camera intrinsics (the equirect is the calibrated sphere), so census
    rows carrying only id/lon/lat/captured_at suffice. done: pid -> fov set (same load_done contract)."""
    req = set(variants)                                       # {'fov90'}
    done_ch = {pid for pid, fs in done.items() if "*" in fs or req <= fs}
    c = pd.read_parquet(CENSUS_PANO_CH, columns=["id", "lon", "lat", "captured_at"])
    c["pano_id"] = c["id"].astype(str).str.strip()
    c = c[~c["pano_id"].isin(["", "nan", "None", "NaN", "none"])]
    c = c[~c["pano_id"].isin(done_ch)]                        # ~885k -> not-done only
    if not len(c):
        return []
    g = c.loc[c.index.repeat(2)].copy().reset_index(drop=True)
    g["suffix"] = np.tile(["0_180", "90_270"], len(c))
    g["source"] = "mapillary_pano_ch"
    g["sample_key"] = "mlypanoch_" + g["pano_id"] + "_" + g["suffix"]
    g["is_ugc"] = True
    g["capture_date"] = g["captured_at"].astype("int64").astype(str)   # epoch-ms string (manifest convention)
    g["lat"] = g["lat"].astype(float); g["lon"] = g["lon"].astype(float)
    panos = []
    for pid, sub in g.groupby("pano_id", sort=False):
        got = done.get(pid)
        if got is not None and ("*" in got or req <= got):
            continue
        panos.append((pid, sub))
    return panos

def pilot_sample(panos, n, seed):
    """Seeded random SAMPLE of the not-done worklist (D13). Distinct from --limit (head-of-list)."""
    return random.Random(seed).sample(panos, min(n, len(panos)))

def build_meta(pid, sub, status, extra=None, fov_variant=None):
    """One sample's meta.json. fov_variant (the emitting writer's fov90/fov72/fov_capped) is
    REQUIRED — image_uid is per-variant (C1); it may come via the param or extra['fov_variant']."""
    r0 = sub.iloc[0]; provider = r0.source
    suffix = (extra or {}).get("suffix", r0.suffix)
    fv = fov_variant or (extra or {}).get("fov_variant")
    if not fv:
        raise ValueError("build_meta: fov_variant is required (image_uid is per-variant, C1)")
    meta = {"pano_id": pid, "provider": provider, "suffix": suffix,
            "crop_version": 2, "resolve": status, "license": LICENSE.get(provider, "unknown"),
            "is_ugc": (bool(r0.is_ugc) if "is_ugc" in sub.columns and pd.notna(r0.is_ugc) else None),
            "capture_date": (str(r0.capture_date) if "capture_date" in sub.columns and pd.notna(r0.capture_date) else None),
            "lat": float(r0.lat), "lon": float(r0.lon),
            # per-image, per-variant stable identity (img1/img2 are separate v2 rows)
            "image_uid_img1": image_uid(provider, pid, suffix, "img1", fv),
            "image_uid_img2": image_uid(provider, pid, suffix, "img2", fv)}
    if extra:
        meta.update(extra)
    return meta

def _srec(pid, source, resolve, **kw):
    r = {"pano_id": pid, "source": source, "resolve": resolve}; r.update(kw); return r

# ---------------------------------------------------------------- shared async worker pool
async def _emit_crops(pid, sub, ctx, img_src, status, extra, source, mode):
    """Render EVERY requested fov variant from one downloaded source image (D8 dual emission).
    img_src: JPEG bytes (mapillary, verbatim) or raw uint8 ndarray (google/bing stitch — C5).
    mode='pers' (google/mapillary yaw pairs) or 'bing' (side-face index pairs)."""
    variants = ctx["variants"]
    jobs, slots = [], []
    groups = list(sub.groupby("suffix"))
    for vname, fov in variants.items():
        for suf, ssub in groups:
            a, b = (YAWS if mode == "pers" else BING_SIDE).get(suf, (0.0, math.pi) if mode == "pers" else (0, 2))
            jobs += [(mode, a, fov), (mode, b, fov)]
            slots.append((vname, fov, suf, ssub))
    packed = await ctx["loop"].run_in_executor(_ppool(), _crops_worker, img_src, jobs)
    samples = {v: [] for v in variants}
    qc_fail = 0
    for i, (vname, fov, suf, ssub) in enumerate(slots):
        c1, c2 = packed[2 * i], packed[2 * i + 1]
        qc_fail += (1 if c1[1] else 0) + (1 if c2[1] else 0)
        sk = ssub.iloc[0].sample_key
        meta = build_meta(pid, ssub, status, dict(extra, suffix=suf, sample_key=sk,
                                                  fov_deg=fov, fov_variant=vname),
                          fov_variant=vname)
        samples[vname].append((sk, c1, c2, meta))
    # CORRUPT-SOURCE DROP (F10 magenta class). The corruption is in the downloaded pano itself, so
    # every variant/suffix/image of it is garbage (verified 2026-07-15: all 8 crops of pano
    # cx1gy5OlDjr5CWNjEiDetA). Re-cropping cannot repair a corrupt source, and v2 exists to keep
    # exactly this out of the embeddings — it contaminated v1's axis08 (results_1_audit F10).
    # Whole-pano drop, logged with a reason; NEVER silent. Only magenta_glitch drops: the other
    # flags (dark scenes) are badges (see crop_qc_flags).
    if any("magenta_glitch" in c[1] for v in samples for (_sk, c1, c2, _m) in samples[v] for c in (c1, c2)):
        return ("drop", [_srec(pid, source, "dropped_glitch_magenta", **extra)])
    rec = _srec(pid, source, status, variants="+".join(variants), qc_fail_imgs=qc_fail, **extra)
    return ("ok", samples, [rec])

async def _pool_run(source, panos, args, ledger, variants, pano_coro):
    """N worker coroutines pull panos from a queue; ONE writer coroutine serializes every
    ShardWriter/ledger mutation (ShardWriter is not concurrency-safe)."""
    if args.limit:
        panos = panos[:args.limit]
    _ppool()                                               # spawn pool before threads exist (fork safety)
    q = asyncio.Queue()
    for item in panos:
        q.put_nowait(item)
    results = asyncio.Queue(maxsize=args.workers * 2)
    writers = {v: ShardWriter(source, v, ledger) for v in variants}
    breaker = Breaker()
    counts = {"ok": 0, "drop": 0, "err": 0}
    connector = aiohttp.TCPConnector(limit=int(os.environ.get("REPROJECT_CONN_LIMIT", "16")), keepalive_timeout=45)
    async with aiohttp.ClientSession(connector=connector, headers=UA) as session:
        # Both throttles logged as "[throttle]" before, so BACKOFF/recover lines were
        # indistinguishable -- the exact signal the 2026-07-15 AIMD collapse was diagnosed from.
        ctx = {"session": session, "throttle": Throttle(args.max_rps, name=f"{source}/pano-rps"),
               "loop": asyncio.get_running_loop(),
               "tpool": ThreadPoolExecutor(max_workers=max(4, args.workers)),
               "args": args, "variants": variants, "source": source,
               # per-HTTP-request pacing for the tile fan-out inside streetlevel (C4)
               "tile_session": TileThrottledSession(session, Throttle(args.tile_rps,
                                                                     name=f"{source}/tile-rps"))}
        async def worker():
            while not breaker.tripped:
                try:
                    pid, sub = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                try:
                    res = await pano_coro(pid, sub, ctx)   # ("ok", samples_by_variant, recs) | ("drop", recs)
                    await results.put((pid,) + res)
                except Transient as e:
                    await results.put((pid, "err", str(e)))
                except asyncio.CancelledError:
                    raise
                except Exception as e:                     # unexpected -> transient too (never done)
                    await results.put((pid, "err", f"{type(e).__name__}: {e}"))
            await results.put(None)
        async def writer_loop():
            sentinels, total = 0, 0
            while sentinels < args.workers:
                item = await results.get()
                if item is None:
                    sentinels += 1; continue
                pid, kind, *rest = item
                if kind == "ok":
                    samples_by_variant, records = rest
                    breaker.ok()
                    ledger.expect(pid, records)            # BEFORE add_pano: flush may complete it
                    for v, s in samples_by_variant.items():
                        if s:
                            writers[v].add_pano(pid, s)
                elif kind == "drop":
                    breaker.ok()                           # network answered; the pano is just gone
                    ledger.record_drop(pid, rest[0])
                else:
                    # The breaker exists to catch a RATE-LIMIT / CONNECTIVITY episode. Not every
                    # transient is one: 'error:historical_refetch' means the network ANSWERED and
                    # the pano is simply only present as a historical (superseded) entry whose
                    # full metadata we cannot obtain. Because the worklist is pano_id-ordered, a
                    # contiguous block of old panos produced >50 of these in a row and self-aborted
                    # the run (observed 2026-07-15: 83 panos, breaker tripped, rc=2) even though
                    # connectivity was perfect. Counting a DATA condition as a NETWORK failure
                    # stalls the campaign on exactly the panos the C0 rescue path was added for.
                    if not str(rest[0]).startswith("error:historical_refetch"):
                        breaker.fail()
                    else:
                        breaker.ok()
                    verdict = ledger.record_error(pid, why=rest[0])
                    print(f"[{source}] {pid} transient failure ({rest[0]}) -> {verdict}", flush=True)
                counts[kind] += 1; total += 1
                if total % 500 == 0:
                    print(f"[{source}] {total}/{len(panos)} panos "
                          f"(ok {counts['ok']} drop {counts['drop']} err {counts['err']})", flush=True)
        tasks = [asyncio.create_task(worker()) for _ in range(args.workers)]
        tasks.append(asyncio.create_task(writer_loop()))
        await asyncio.gather(*tasks)
        ctx["tpool"].shutdown(wait=False)
    for w in writers.values():
        w.close()
        w.qc_report()
    return counts["ok"] + counts["drop"] + counts["err"], breaker.tripped

# ---------------------------------------------------------------- GOOGLE
def _google_patch():
    from streetlevel.dataclasses import Tile
    import streetlevel.streetview.streetview as sv_internal
    def gen(pano, zoom):
        s = pano.image_sizes[zoom]; tw = pano.tile_size.x; th = pano.tile_size.y
        U = ("https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile"
             "&panoid={0}&x={1}&y={2}&zoom={3}&nbt=1&fover=2")
        return [Tile(x, y, U.format(pano.id, x, y, zoom))
                for x, y in itertools.product(range(math.ceil(s.x / tw)), range(math.ceil(s.y / th)))]
    sv_internal._generate_tile_list = gen

async def _google_pano(pid, sub, ctx):
    from streetlevel import streetview
    r0 = sub.iloc[0]; args = ctx["args"]
    radius = int(getattr(args, "google_radius", 50) or 50)
    p = await _acall_sync(ctx, streetview.find_panorama, r0.lat, r0.lon, radius)
    if p is None:
        if getattr(args, "worklist_parquet", None):        # acquisition mode (2026-09-30): the metadata endpoint answers None transiently
            raise Transient("no_pano_at_coords")           # as well as for true absence; requeue (attempts-bounded), never a permanent drop
        return ("drop", [_srec(pid, "google", "dropped_no_pano_at_coords")])
    cands = [c for c in ([p] + list(getattr(p, "historical", None) or [])) if c is not None]
    pano = next((c for c in cands if str(c.id) == pid), None)
    extra = {}
    if pano is not None:
        status = "id_match"
    elif args.allow_coord_fallback:                        # D9: OFF by default, <=8 m nearest
        best, bd = None, 8.0
        for c in cands:
            clat, clon = getattr(c, "lat", None), getattr(c, "lon", None)
            if clat is None or clon is None:
                continue
            d = _haversine_m(r0.lat, r0.lon, clat, clon)
            if d <= bd:
                best, bd = c, d
        if best is None:
            return ("drop", [_srec(pid, "google", "dropped_id_not_in_historical")])
        pano, status = best, "coord_default"
        extra = {"substitute_pano_id": str(pano.id), "substitute_dist_m": round(bd, 2)}
    else:
        return ("drop", [_srec(pid, "google", "dropped_id_not_in_historical")])
    if getattr(pano, "image_sizes", None) is None:         # historical entries are sparse: refetch full
        hid, hlat, hlon = str(pano.id), getattr(pano, "lat", None), getattr(pano, "lon", None)
        full = await _acall_sync(ctx, streetview.find_panorama_by_id, hid)
        if ((full is None or getattr(full, "image_sizes", None) is None)
                and hlat is not None and hlon is not None):
            # by-id is unreliable in this streetlevel (None even for valid ids — C0): fall back
            # to re-resolving at the historical candidate's OWN coords and id-matching in that
            # response (current + historical).
            p2 = await _acall_sync(ctx, streetview.find_panorama, hlat, hlon)
            if p2 is not None:
                cands2 = [c for c in ([p2] + list(getattr(p2, "historical", None) or []))
                          if c is not None]
                m = next((c for c in cands2 if str(c.id) == hid), None)
                if m is not None and getattr(m, "image_sizes", None) is not None:
                    full = m
        if full is None or getattr(full, "image_sizes", None) is None:
            # The id matched a HISTORICAL (superseded) entry, and Google will not serve its full
            # metadata: by-id is broken in this streetlevel (C0) and re-resolving at its own coords
            # returns the same sparse stub. Without image_sizes we cannot build a correct tile
            # grid.
            #
            # This is an HONEST DROP, not a transient (revised 2026-07-15). Three reasons:
            #  1. It is NOT a network condition — the network answered; the metadata simply is not
            #     served. Retrying 3x cannot change that, and treating it as transient made the
            #     breaker abort whole runs on the pano_id-ordered blocks of old panos (observed:
            #     83 panos -> rc=2 with perfect connectivity).
            #  2. The tempting fix — borrow image_sizes from the CURRENT pano at these coords —
            #     is REJECTED: 2019-era panos can have smaller tile grids than today's, so we
            #     would fetch beyond the pano's extent and stitch BLACK PADDING into a canvas that
            #     still passes the 2:1 aspect check, i.e. silently produce badly-cropped images.
            #     Guessing dimensions to save a pano trades the program's core requirement.
            #  3. A logged drop is recoverable; a bad image in the corpus is not.
            return ("drop", [_srec(pid, "google", "dropped_historical_no_metadata")])
        pano = full
    equi = await _aretry(lambda: streetview.get_panorama_async(
        pano, ctx["tile_session"], zoom=min(3, len(pano.image_sizes) - 1)),
        ctx["throttle"], what="google_equi")
    if equi.width != 2 * equi.height:
        return ("drop", [_srec(pid, "google", "dropped_badpano")])
    equi_src = await ctx["loop"].run_in_executor(ctx["tpool"], _rgb_array, equi)   # lossless (C5)
    extra["date"] = str(getattr(pano, "date", None))
    return await _emit_crops(pid, sub, ctx, equi_src, status, extra, "google", "pers")

def run_google(panos, args, ledger, variants):
    _google_patch()
    return asyncio.run(_pool_run("google", panos, args, ledger, variants, _google_pano))

# ---------------------------------------------------------------- BING
async def _bing_pano(pid, sub, ctx):
    from streetlevel import streetside
    r0 = sub.iloc[0]
    p = await _acall_sync(ctx, streetside.find_panorama_by_id, int(float(pid)))
    if not p:
        ps = await _acall_sync(ctx, streetside.find_panoramas, r0.lat, r0.lon)
        p = ps[0] if ps else None
    if not p:
        return ("drop", [_srec(pid, "bing", "dropped_unresolvable")])
    cube = await _aretry(lambda: streetside.get_panorama_async(
        p, ctx["tile_session"], zoom=min(2, p.max_zoom)), ctx["throttle"], what="bing_cube")
    if abs(cube.width / cube.height - 6) > 0.1:
        return ("drop", [_srec(pid, "bing", "dropped_badcube")])
    status = "id_match" if str(getattr(p, "id", "")) == pid else "coord_default"
    cube_src = await ctx["loop"].run_in_executor(ctx["tpool"], _rgb_array, cube)   # lossless (C5)
    return await _emit_crops(pid, sub, ctx, cube_src, status, {}, "bing", "bing")

def run_bing(panos, args, ledger, variants):
    return asyncio.run(_pool_run("bing", panos, args, ledger, variants, _bing_pano))

# ---------------------------------------------------------------- MAPILLARY_PANO
async def _mapillary_pano_pano(pid, sub, ctx):
    murl = (f"https://graph.mapillary.com/{pid}?fields=thumb_original_url,thumb_2048_url,camera_type"
            f"&access_token={ctx['token']}")
    # Mapillary answers a deleted/inaccessible image with HTTP 400 ("does not exist, cannot be
    # loaded due to missing permissions"), NOT 404. Treating it as transient burned 4 retries x 3
    # run-attempts per dead pano AND mislabeled real attrition as error (corrupting the D13 measure).
    jb = await _aget(ctx, murl, none_on=(400, 404))
    if jb is None:
        return ("drop", [_srec(pid, ctx["source"], "dropped_unresolvable")])
    j = json.loads(jb)
    url, field = j.get("thumb_original_url"), "thumb_original_url"
    if not url:
        url, field = j.get("thumb_2048_url"), "thumb_2048_url"
    if not url:
        return ("drop", [_srec(pid, ctx["source"], "dropped_unresolvable")])
    ib = await _aget(ctx, url, none_on=(400, 404), timeout=60)
    if ib is None:
        return ("drop", [_srec(pid, ctx["source"], "dropped_unresolvable")])
    w, h = Image.open(io.BytesIO(ib)).size                 # header-only decode
    if abs(w / h - 2) > 0.1:
        return ("drop", [_srec(pid, ctx["source"], "dropped_notpano", source_res=[w, h])])
    extra = {"source_res": [w, h], "thumb_field": field, "camera_type": j.get("camera_type")}
    return await _emit_crops(pid, sub, ctx, ib, "id_match", extra, ctx["source"], "pers")

async def _mapillary_run(panos, args, ledger, variants, source="mapillary_pano"):
    token = _mapillary_token()
    async def coro(pid, sub, ctx):
        ctx.setdefault("token", token)
        return await _mapillary_pano_pano(pid, sub, ctx)
    return await _pool_run(source, panos, args, ledger, variants, coro)

def run_mapillary_pano(panos, args, ledger, variants):
    return asyncio.run(_mapillary_run(panos, args, ledger, variants))

def run_mapillary_pano_ch(panos, args, ledger, variants):
    return asyncio.run(_mapillary_run(panos, args, ledger, variants, source="mapillary_pano_ch"))

# ---------------------------------------------------------------- APPLE (in-place from stored faces)
def _apple_tar_index():
    idx = {}
    for d in APPLE_TAR_DIRS:
        for t in glob.glob(f"{d}/*.tar"):
            idx.setdefault(os.path.basename(t), t)
    return idx

def _apple_orientation(pano):
    """Defensive orientation capture for post-hoc leveling audit — NEVER used in projection."""
    if pano is None:
        return None
    o = {}
    for k in ("heading", "pitch", "roll"):
        v = getattr(pano, k, None)
        if v is not None:
            try:
                o[k] = float(v)
            except (TypeError, ValueError):
                o[k] = str(v)
    ro = getattr(pano, "raw_orientation", None)
    if ro is not None:
        try:
            o["raw_orientation"] = [float(x) for x in ro]
        except (TypeError, ValueError):
            o["raw_orientation"] = str(ro)
    return o or None

# --- tar-sequential worklist (2026-07-15 pilot fix) --------------------------------------
# The pilot's random pano order forced a fresh getmember() header scan (~100+MB of seeks) on a
# GB-scale USB tar for nearly every pano. The fix: group panos by source tar, read each tar
# ONCE front-to-back collecting all needed members, then process the group's panos.
_APPLE_MISSING = object()      # sequential pass reached EOF; member is not in the tar
_APPLE_CORRUPT = object()      # member unreadable, or the archive died before reaching it
_APPLE_UNAVAILABLE = object()  # tar unopenable right now (drive gone) -> wait, no attempts bump

def _apple_pano_tars(sub):
    """Per-suffix source-tar basenames for one pano's manifest rows (suffix group order)."""
    return [ssub.iloc[0].embedding_file.replace(".pt", ".tar") for _, ssub in sub.groupby("suffix")]

def _apple_group_by_tar(panos, tar_idx):
    """Group the (pid, sub) worklist by primary source tar -> ([(tar_name, [(pid, sub), ...])],
    waiting). Primary tar = the VISIBLE tar holding most of the pano's suffixes (ties: first in
    suffix order). Panos with NO visible tar are returned in `waiting` (early-skip semantics:
    wait for the drives -- no record, no metadata fetch). Groups are ordered by (mount point,
    tar name) so each drive is read end-to-end; panos inside a group are secondary-sorted by
    the exact z17 coverage-tile key (C2) to keep the tile-metadata cache hot. Suffixes stored
    in a DIFFERENT tar than the pano's primary (rare) are read via the LRU random-access
    fallback at process time."""
    groups, waiting = {}, []
    for pid, sub in panos:
        vis = [t for t in _apple_pano_tars(sub) if t in tar_idx]
        if not vis:
            waiting.append((pid, sub))
            continue
        groups.setdefault(max(vis, key=vis.count), []).append((pid, sub))
    ordered = []
    for tn in sorted(groups, key=lambda t: (os.path.dirname(tar_idx[t]), t)):
        ordered.append((tn, sorted(groups[tn],
                                   key=lambda it: _z17_tile(it[1].iloc[0].lat, it[1].iloc[0].lon))))
    return ordered, waiting

def _apple_face_getter(group_tar, lookup, fallback_read_face):
    """Face reader for one grouped pano: members of the group's tar come from the sequential-
    pass buffer (lookup); suffixes stored in a DIFFERENT tar fall back to the LRU random-access
    reader. Status vocabulary is identical to the pre-grouping read_face."""
    def face(ef, sk, tag):
        tn = ef.replace(".pt", ".tar")
        if tn != group_tar:
            return fallback_read_face(ef, sk, tag)
        v = lookup(f"{sk}.{tag}.jpg")
        if v is _APPLE_UNAVAILABLE:
            return None, "tar_unavailable"
        if v is _APPLE_MISSING:
            return None, "member_missing"
        if not isinstance(v, (bytes, bytearray)):          # _APPLE_CORRUPT / unexpected
            return None, "corrupt"
        try:
            Image.open(io.BytesIO(v))   # header-only parse: validates structure, decodes NO pixels
            return v, "ok"             # raw JPEG bytes; the DECODE happens in the pool worker
        except Exception:                                  # bad jpeg bytes
            return None, "corrupt"
    return face

def _apple_collect_group(tar_path, entries, process_ready, buf_cap=None):
    """Satisfy one tar group's face reads with ONE sequential pass over the source tar.

    entries: [(pid, sub, needed_member_names)] in processing (z17) order. The tar is streamed
    front-to-back: headers are read in file order and each wanted member's bytes are extracted
    at encounter (no per-member getmember() scans); the scan early-exits once every wanted
    member has been seen. Every pano is then processed EXACTLY once via
    process_ready(pid, sub, lookup), where lookup(name) -> bytes | _APPLE_MISSING |
    _APPLE_CORRUPT | _APPLE_UNAVAILABLE.

    Memory bound: when buffered bytes exceed buf_cap (default APPLE_BUF_CAP), panos whose
    members are already fully collected are processed immediately (sub-batch drain) and their
    bytes freed -- the tar is STILL read only once. (A pano needs at most a few ~5-15 MB faces,
    so a drain always frees space in practice; if nothing is complete yet the cap is soft.)
    An unopenable tar resolves every group member to _APPLE_UNAVAILABLE ('wait for the drive',
    same as the random-access path). A mid-stream archive error marks unreached members
    _APPLE_CORRUPT (the random-access path could not read them either).

    Returns True when process_ready requested a stop (--limit / breaker), else False."""
    if buf_cap is None:
        buf_cap = APPLE_BUF_CAP
    want = {}                                              # member name -> refcount
    for _, _, names in entries:
        for nm in names:
            want[nm] = want.get(nm, 0) + 1
    buf = {}                                               # member name -> bytes | sentinel
    state = {"bytes": 0, "stop": False}
    processed = set()
    def _lookup(nm):
        return buf.get(nm, _APPLE_CORRUPT)
    def _drain(final):
        for i, (pid, sub, names) in enumerate(entries):
            if state["stop"]:
                return
            if i in processed:
                continue
            if not final and not all(nm in buf for nm in names):
                continue
            if process_ready(pid, sub, _lookup) is False:  # limit/breaker: leave the rest un-done
                state["stop"] = True
                return
            processed.add(i)
            for nm in names:                               # free bytes once no pano needs them
                want[nm] -= 1
                if want[nm] == 0:
                    v = buf.pop(nm, None)
                    if isinstance(v, (bytes, bytearray)):
                        state["bytes"] -= len(v)
    remaining = set(want)
    try:
        tf = tarfile.open(tar_path)
    except Exception:
        # 2026-07-18 (operator): distinguish "drive gone" from "tar EXISTS but is
        # corrupt/unreadable". The old blanket _APPLE_UNAVAILABLE ('wait forever, no
        # attempts bump') mis-classified ~15 truncated archive tars and locked the
        # lane's last 1,191 panos in an infinite requeue -> CAMPAIGN_GAVE_UP. A tar
        # whose path EXISTS but won't open is CORRUPT -> attempts-tracked so the C3
        # cap terminates the loop (per-suffix dropped_error_permanent).
        sentinel = _APPLE_CORRUPT if os.path.exists(tar_path) else _APPLE_UNAVAILABLE
        for nm in remaining:
            buf[nm] = sentinel
        _drain(final=True)
        return state["stop"]
    aborted = False
    try:
        it = iter(tf)                                      # incremental next(): header-by-header
        while remaining and not state["stop"]:
            try:
                m = next(it)
            except StopIteration:
                break
            except Exception:                              # truncated/corrupt archive mid-stream
                aborted = True
                break
            nm = m.name
            if nm not in remaining:
                continue
            remaining.discard(nm)
            try:
                f = tf.extractfile(m)
                data = f.read() if f is not None else None
            except Exception:
                data = None
            if data is None:
                buf[nm] = _APPLE_CORRUPT
            else:
                buf[nm] = data
                state["bytes"] += len(data)
            if state["bytes"] > buf_cap:
                _drain(final=False)
    finally:
        try:
            tf.close()
        except Exception:
            pass
    for nm in remaining:                                   # never reached in the stream
        buf[nm] = _APPLE_CORRUPT if aborted else _APPLE_MISSING
    _drain(final=True)
    return state["stop"]

def run_apple(panos, args, ledger, variants):
    from streetlevel import lookaround
    tar_idx = _apple_tar_index()
    open_tars = OrderedDict(); bad_tars = set()
    tile_cache = OrderedDict()
    thr = SyncThrottle(args.max_rps)
    breaker = Breaker()
    writer = ShardWriter("apple", "fov_capped", ledger)
    def _tar(tn):
        tf = open_tars.get(tn)
        if tf is not None:
            open_tars.move_to_end(tn); return tf
        if tn in bad_tars:
            return None
        try:
            tf = tarfile.open(tar_idx[tn])
        except FileNotFoundError:                          # listed at scan time, drive gone now
            bad_tars.add(tn); return None
        except (tarfile.TarError, OSError):                # present but corrupt/unreadable
            bad_tars.add(tn); return None
        open_tars[tn] = tf
        if len(open_tars) > TAR_LRU:                       # LRU eviction (V2-06 fd exhaustion)
            _, old = open_tars.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return tf
    def read_face(ef, sk, tag):
        """-> (PIL|None, 'ok'|'tar_unavailable'|'member_missing'|'corrupt'). CROSS-TAR fallback
        only: grouped members come from the _apple_collect_group sequential pass."""
        tn = ef.replace(".pt", ".tar")
        if tn not in tar_idx:
            return None, "tar_unavailable"
        tf = _tar(tn)
        if tf is None:
            # exists-but-unopenable = CORRUPT (attempts-tracked, C3 terminates);
            # only a truly absent path is 'wait for the drive' (2026-07-18 fix).
            return (None, "corrupt") if os.path.exists(tar_idx[tn]) else (None, "tar_unavailable")
        try:
            m = tf.getmember(f"{sk}.{tag}.jpg")
            raw = tf.extractfile(m).read()
            Image.open(io.BytesIO(raw))    # header-only validation; decode deferred to the pool
            return raw, "ok"
        except KeyError:
            return None, "member_missing"
        except Exception:                                  # truncated tar / bad jpeg / io error
            return None, "corrupt"
    def _tile(lat, lon):
        key = _z17_tile(lat, lon)                          # exact fetched-tile key (C2)
        if key in tile_cache:
            tile_cache.move_to_end(key); return tile_cache[key]
        # HARD TIMEOUT (2026-07-15 bugfix): streetlevel's coverage-tile call has NO timeout, so a
        # stuck connection blocks this synchronous runner FOREVER — the retry loop below can never
        # fire because nothing ever raises. Observed live: the apple lane sat at 3,500 panos with
        # main thread 0% CPU, 0 MB/s disk, wchan=wait_woken on an open socket, making zero progress
        # while 16 cores idled. Run the call in a worker thread and abandon it on timeout.
        for a in range(4):
            thr.wait()
            try:
                fut = _TILE_TP.submit(lookaround.get_coverage_tile_by_latlon, lat, lon)
                tile = fut.result(timeout=TILE_TIMEOUT_S)
                break
            except FuturesTimeout:
                fut.cancel()          # the thread may linger; the pool is bounded and it is I/O-bound
                print(f"[apple] coverage-tile timeout ({TILE_TIMEOUT_S}s) at {lat:.5f},{lon:.5f} "
                      f"-> retry {a + 1}/4", flush=True)
            except Exception:
                time.sleep(2 ** a)
        else:
            raise Transient("get_coverage_tile")
        tile_cache[key] = tile
        if len(tile_cache) > TILE_LRU:
            tile_cache.popitem(last=False)
        return tile
    def _meta_pano(tile, pid, lat, lon):
        """exact id -> nearest tile pano <=15 m (metadata donor) -> None (fallback constants)."""
        tpanos = list(getattr(tile, "panos", None) or []) if tile is not None else []
        try:
            ipid = int(pid)
        except (TypeError, ValueError):
            ipid = None
        pano = next((p for p in tpanos if p.id == ipid), None) if ipid is not None else None
        if pano is not None:
            return pano, "metadata", {}
        best, bd = None, 15.0
        for p in tpanos:
            plat, plon = getattr(p, "lat", None), getattr(p, "lon", None)
            if plat is None or plon is None:
                continue
            d = _haversine_m(lat, lon, plat, plon)
            if d <= bd:
                best, bd = p, d
        if best is not None:
            return best, "metadata_nearest", {"metadata_donor_id": str(best.id),
                                              "metadata_donor_dist_m": round(bd, 2)}
        return None, "fallback_fov", {}
    print(f"[apple] {len(tar_idx)} tars visible across mount points", flush=True)
    # Tar-SEQUENTIAL worklist (2026-07-15 pilot fix): panos grouped by primary source tar
    # ((mount, name) order; z17-sorted WITHIN each tar for tile-cache locality); each group's
    # faces come from ONE front-to-back pass over its tar (_apple_collect_group) instead of
    # per-member getmember() header scans. Panos with NO visible tar wait for the drives:
    # no record, no metadata fetch (a missing drive must not churn 486k metadata calls).
    groups, waiting = _apple_group_by_tar(panos, tar_idx)
    print(f"[apple] {sum(len(g) for _, g in groups)} panos across {len(groups)} tar groups; "
          f"{len(waiting)} waiting on unmounted drives (skipped, no record)", flush=True)
    # Waiting panos are un-done work with NO record of any kind (that is the intended semantics:
    # wait for the drive, do not burn metadata calls). But the run must therefore NOT report
    # success -- otherwise the driver prints CAMPAIGN_COMPLETE with a drive still unmounted and
    # those panos are lost silently instead of being re-processed when the drives return.
    ledger.requeued += len(waiting)
    n = 0; counts = {"ok": 0, "drop": 0, "err": 0}

    def _process_pano(pid, sub, face_getter):
        """One pano, verbatim pre-grouping semantics (tile fetch -> metadata -> per-suffix
        faces -> ledger/done/QC rules, all unchanged); face reads go through face_getter.
        Returns False when the run must stop (--limit reached / breaker tripped)."""
        nonlocal n
        if args.limit and n >= args.limit:
            return False
        if breaker.tripped:
            return False
        n += 1
        r0 = sub.iloc[0]
        try:
            try:
                tile = _tile(r0.lat, r0.lon)
                breaker.ok()
            except Transient as e:
                breaker.fail(); ledger.record_error(pid, why=str(e)); counts["err"] += 1
                return not breaker.tripped
            pano, st, donor_extra = _meta_pano(tile, pid, r0.lat, r0.lon)
            orient = _apple_orientation(pano)
            samples, rows, incomplete, qc_fail = [], [], False, 0
            pend = []          # deferred reprojections for this pano (pooled below)
            for suf, ssub in sub.groupby("suffix"):
                fa, fb = APPLE_FACES.get(suf, (0, 2)); sk = ssub.iloc[0].sample_key
                ef = ssub.iloc[0].embedding_file
                f1, why1 = face_getter(ef, sk, "img1"); f2, why2 = face_getter(ef, sk, "img2")
                if f1 is None or f2 is None:
                    whys = {w for f, w in ((f1, why1), (f2, why2)) if f is None}
                    if whys <= {"tar_unavailable"}:        # drive unmounted NOW: wait for it,
                        incomplete = True                  # no attempts bump
                    else:
                        # corrupt / missing member: attempts-tracked per suffix (C3) — a
                        # persistently bad member must not reprocess (and duplicate-write)
                        # the pano forever; max-attempts -> per-suffix dropped_error_permanent
                        # and the suffix stops blocking pano completion.
                        why = "corrupt" if "corrupt" in whys else "member_missing"
                        if ledger.record_suffix_error(pid, suf, why) == "transient":
                            incomplete = True
                    continue
                st_suf = st
                try:
                    cma = pano.camera_metadata[fa]; cmb = pano.camera_metadata[fb]
                except (AttributeError, IndexError, TypeError):
                    cma, cmb = _apple_fallback_cm(fa), _apple_fallback_cm(fb)
                    st_suf = "fallback_fov"
                # Defer the reprojection: all of this pano's faces go to the pool together
                # (4 faces/pano across REPROJECT_POOL_WORKERS cores instead of 4 inline on one).
                pend.append((suf, sk, ssub, st_suf,
                             (f1, None) + _apple_lens_params(cma),
                             (f2, None) + _apple_lens_params(cmb)))
            # Reproject this pano's faces IN PARALLEL (4 faces/pano across the pool) instead of
            # inline on one core. Order is preserved: jobs go out flattened per suffix and come
            # back in the same order, so meta/QC/ledger assembly below is identical to the
            # sequential path. A pool failure falls back to inline so a worker crash cannot lose
            # a pano (it just runs slow).
            if pend:
                jobs = [j for p in pend for j in (p[4], p[5])]
                try:
                    # FAN THE FACES ACROSS THE POOL. submit(worker, jobs) handed the whole batch
                    # to ONE worker, so a pano's 4 faces were reprojected SERIALLY while the other
                    # 9 workers idled — measured: main thread futex_do_wait, workers 85% total
                    # (0.85 of 10 cores), 2.08 panos/s. One task per face uses the pool properly.
                    pool = _ppool()
                    futs = [pool.submit(_apple_faces_worker, [j]) for j in jobs]
                    res = [f.result()[0] for f in futs]
                except Exception as e:
                    print(f"[apple] pool reproject failed ({type(e).__name__}) -> inline", flush=True)
                    res = _apple_faces_worker(jobs)
                for i, (suf, sk, ssub, st_suf, _j1, _j2) in enumerate(pend):
                    (b1, fl1, fov1), (b2, fl2, fov2) = res[2 * i], res[2 * i + 1]
                    c1, c2 = (b1, fl1), (b2, fl2)
                    qc_fail += (1 if fl1 else 0) + (1 if fl2 else 0)
                    extra = dict(donor_extra, suffix=suf, sample_key=sk, fov_variant="fov_capped",
                                 fov_deg={"img1": round(fov1, 2), "img2": round(fov2, 2)})
                    if orient:
                        extra["pano_orientation"] = orient
                    samples.append((sk, c1, c2, build_meta(pid, ssub, st_suf, extra,
                                                           fov_variant="fov_capped")))
                    rows.append(_srec(pid, "apple", st_suf, suffix=suf, **donor_extra))

            if incomplete:
                # Some suffix reads failed RIGHT NOW: write what we have but do NOT mark done —
                # the pano is fully reprocessed later; duplicate crops across shards are
                # acceptable (the v2 bridge dedups on image_uid). Unmounted drives retry
                # indefinitely; corrupt/missing members are BOUNDED by the per-suffix attempts
                # cap (C3), so the reprocessing loop always terminates.
                if samples:
                    writer.add_pano(pid, samples)
                counts["err"] += 1
                ledger.requeued += 1      # un-done work: main() must exit nonzero so a later run retries
                return True
            prec = _srec(pid, "apple", st if samples else "dropped_no_tar_permanent",
                         variants="fov_capped", qc_fail_imgs=qc_fail, **donor_extra)
            if samples:
                ledger.expect(pid, [prec] + rows)
                writer.add_pano(pid, samples)
                counts["ok"] += 1
            else:
                ledger.record_drop(pid, [prec] + rows)
                counts["drop"] += 1
        except Exception as e:                             # unexpected -> transient, never done
            verdict = ledger.record_error(pid, why=f"{type(e).__name__}: {e}"); counts["err"] += 1
            print(f"[apple] {pid} unexpected failure ({type(e).__name__}: {e}) -> {verdict}", flush=True)
        if n % 500 == 0:
            print(f"[apple] {n} panos (ok {counts['ok']} drop {counts['drop']} err {counts['err']})", flush=True)
        return True

    stop = False
    for tar_name, group in groups:
        if stop:
            break
        entries = []                                       # (pid, sub, member names in THIS tar)
        for pid, sub in group:
            need = set()
            for _suf, ssub in sub.groupby("suffix"):
                if ssub.iloc[0].embedding_file.replace(".pt", ".tar") == tar_name:
                    sk = ssub.iloc[0].sample_key
                    need.add(f"{sk}.img1.jpg"); need.add(f"{sk}.img2.jpg")
            entries.append((pid, sub, need))
        def _on_ready(pid, sub, lookup, _tn=tar_name):
            return _process_pano(pid, sub, _apple_face_getter(_tn, lookup, read_face))
        stop = _apple_collect_group(tar_idx[tar_name], entries, _on_ready)
    for tf in open_tars.values():
        try:
            tf.close()
        except Exception:
            pass
    writer.close()
    writer.qc_report()
    return n, breaker.tripped

class _FallbackLP:
    def __init__(self, wide):
        self.fov_s = 2.1598 if wide else 1.1781; self.fov_h = 1.70; self.cy = 0.28
class _FallbackCM:
    def __init__(self, wide):
        self.lens_projection = _FallbackLP(wide)
def _apple_fallback_cm(face_idx):
    return _FallbackCM(wide=(face_idx in (0, 2)))

# ---------------------------------------------------------------- main
RUNNERS = {"google": run_google, "bing": run_bing, "mapillary_pano": run_mapillary_pano,
           "mapillary_pano_ch": run_mapillary_pano_ch, "apple": run_apple}

def main():
    ap = argparse.ArgumentParser(description="v2 corrected-crop producer (crop_version=2)")
    ap.add_argument("--source", required=True, choices=list(RUNNERS) + ["all"])
    ap.add_argument("--limit", type=int, default=0, help="head-of-worklist cap (smoke tests)")
    ap.add_argument("--pilot", type=int, default=0, help="seeded random SAMPLE of N not-done panos (D13)")
    ap.add_argument("--pilot-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="concurrent pano workers (async sources)")
    ap.add_argument("--max-rps", type=float, default=8.0,
                    help="PANO-LEVEL throttle: spaces top-level provider ops (metadata lookups, "
                         "one whole-pano download acquisition per attempt), not each HTTP request")
    ap.add_argument("--tile-rps", type=float, default=32.0,
                    help="HTTP-request-level throttle for the tile GETs inside streetlevel pano "
                         "downloads (google equirect / bing cube) -- the dominant request class")
    ap.add_argument("--max-attempts", type=int, default=3,
                    help="run-level attempts before dropped_error_permanent")
    ap.add_argument("--fov-mode", choices=["72", "original", "both"], default="both",
                    help="google/bing/mapillary_pano fov emission (D8); apple ignores this")
    ap.add_argument("--allow-coord-fallback", action="store_true",
                    help="google: accept nearest pano <=8 m when the stored id is gone (D9; OFF for M1)")
    ap.add_argument("--worklist-parquet", default=None, help="acquisition-ledger worklist (manifest-branch columns) instead of the manifest")
    ap.add_argument("--google-radius", type=int, default=50, help="google: search radius (m) for the coordinate resolution; the id must still match")
    ap.add_argument("--apple-tar-dir", action="append", default=[], help="extra directory of staged apple face tars (biel acquisition)")
    args = ap.parse_args()
    for d in args.apple_tar_dir:
        if d not in APPLE_TAR_DIRS: APPLE_TAR_DIRS.append(d)
    _assert_out_root()
    lock = open(f"/tmp/reproject_fix_{args.source}.lock", "w")   # per-source: sources may run concurrently
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another reproject_fix.py --source {args.source} is running; exit"); sys.exit(1)
    # "all" excludes bing (DROPPED from v2 — catastrophic corruption, lowest value)
    sources = ["apple", "google", "mapillary_pano"] if args.source == "all" else [args.source]
    rc = 0
    for src in sources:
        variants = _variants_for(src, args.fov_mode)
        ledger = SourceLedger(src, list(variants), args.max_attempts)
        done = load_done(src)
        panos = _ledger_worklist(args.worklist_parquet, src, done, variants) if args.worklist_parquet else worklist(src, done, variants)
        keep = []                                          # attempts already exhausted (e.g. crash
        for pid, sub in panos:                             # before the drop landed): drop now
            na = ledger.attempts.get(pid, 0)
            if na >= args.max_attempts:
                ledger.record_drop(pid, [_srec(pid, src, "dropped_error_permanent", attempts=na)])
            else:
                keep.append((pid, sub))
        panos = keep
        if args.pilot:
            panos = pilot_sample(panos, args.pilot, args.pilot_seed)
        print(f"[{src}] {len(panos)} panos to do ({len(done)} already done; "
              f"variants={'+'.join(variants)})", flush=True)
        t0 = time.time()
        n, tripped = RUNNERS[src](panos, args, ledger, variants)
        ledger.close()
        print(f"[{src}] processed {n} panos in {time.time()-t0:.0f}s", flush=True)
        if tripped:
            print(f"[{src}] ABORTED by circuit breaker (>{BREAKER_LIMIT} consecutive network "
                  f"failures) -- fix connectivity/rate limits and rerun to resume", flush=True)
            rc = 2
            break
        if ledger.requeued and not (args.pilot or args.limit):
            # V2-04 requires these panos to be RETRIED by a later run (up to --max-attempts, then
            # dropped with resolve=dropped_error_permanent). A requeued pano has no crops, no done
            # line and no status row, so exiting 0 here would make the driver print CAMPAIGN_COMPLETE
            # and lose them silently -- invisible to the D13 attrition ledger (neither ok nor drop).
            # Nonzero => the driver's resume loop performs the next attempt. Sampled runs
            # (--pilot/--limit) keep rc=0: they are not expected to drain the worklist.
            print(f"[{src}] {ledger.requeued} panos left REQUEUED (transient failures, attempts "
                  f"< {args.max_attempts}) -- run is NOT complete; exiting nonzero so the driver "
                  f"resumes them (V2-04)", flush=True)
            rc = rc or 3
    if rc:
        sys.exit(rc)

if __name__ == "__main__":
    main()
