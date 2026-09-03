"""
DINOv3 ViT-7B16 Embedding Extraction Pipeline
===============================================
Extracts 4096D visual embeddings from WebDataset .tar shards with
EPSG:2056 spatial normalization. Production-grade, checkpoint-safe.

Hardware: 1x NVIDIA RTX 5090 (32GB VRAM)
Input:    .tar shards on external Thunderbolt drive
Output:   .pt files with bfloat16 embeddings + float32 coordinates
          + per-row identity columns mirroring the vith16plus format exactly:
          sample_keys[N] (tar-member key) and image_type[N] ("img1"/"img2"),
          row-aligned with the embeddings rows. Persisted ALWAYS (legacy and
          --v2); extra dict keys do not perturb existing consumers.

v2 provenance contract (v2/DECISIONS_2026-07-15.md D16; audit V2-02 / V2-07)
-----------------------------------------------------------------------------
- ``--shard-dir DIR`` (repeatable): explicit allow-list of directories scanned
  (non-recursively) for tars. When given, the default SHARDS_DIR glob is NOT
  used and no other root is scanned. REQUIRED with --v2.
- ``--output-dir DIR``: destination for the per-shard .pt files. REQUIRED with
  --v2, where it is REFUSED if it realpath-resolves to any canonical v1 output
  dir (training_data_7b / training_data_vith16plus / training_data_vjepa2).
- ``--v2``: tar basenames matching ``dataset-*`` are REFUSED with a hard error
  listing the offenders — only ``corrected-*`` / ``expansion-*`` basenames are
  accepted. A run-manifest JSON (processing_run provenance stub: script, args,
  shard dirs, glob result count, model id, dtype/autocast policy, torch/CUDA
  versions) is written into the output dir at start.
- Full-consumption saves (ALL modes): a shard's .pt is written ONLY if its tar
  was consumed without an exception. On a mid-shard exception the partial rows
  are dropped, the shard + exception summary is appended to
  ``<output-dir>/failed_shards.txt``, and processing continues. The final
  summary states "<n> shards failed; see failed_shards.txt" and the exit code
  is nonzero if any shard failed.
- Row-count reconciliation (ALL modes): before each tar, a fast namelist scan
  (no extraction) counts complete samples (unique keys with ``<key>.img1.jpg``
  + ``<key>.img2.jpg`` + ``<key>.meta.json`` — this extractor's ``to_tuple``
  decode drops samples missing ANY of the three, review C9); after extraction,
  rows_written must equal the schema's expectation: ``2 * complete_pairs`` for
  a PAIR tar (one row per img1 + one per img2), or ``n_img_meta`` (unique keys
  with BOTH ``<key>.img.jpg`` AND ``<key>.meta.json``) for an ``--expansion``
  SINGLE-frame tar — the same C9 rule applied to the single-frame ``to_tuple``.
  On mismatch in --v2 mode the .pt is renamed to .pt.partial and recorded
  (enforcing); in legacy mode it is a warning-only report (legacy pass/fail
  unchanged).
- Dual-FOV disambiguation (review C7): in --v2 the .pt stem / resume key is
  ``<parent-dir>__<tar-basename>`` — the corrected fov90/fov72 tars share
  basenames (the FOV variant lives only in the directory name), so a
  basename-keyed resume would silently skip one variant as 'done'. Allow-lists
  whose tars still collide after this rule are REFUSED. Legacy --shard-dir
  (no --v2) REFUSES corrected-*/expansion-* tars outright (review C8): they
  are processable ONLY under the full v2 guard set.
- Schema declaration guard (review C10, EXTENDED for WS-C): in --v2 every tar
  is checked against the DECLARED mode. Without ``--expansion`` a tar with
  .jpg members but ZERO .img1.jpg members is a single-frame (expansion-schema)
  tar — hard error, the pair pipeline would silently extract nothing from it
  (the original C10, kept byte-compatible via v2_check_pair_schema on the pair
  branch). With ``--expansion`` the namelist is classified and must agree with
  the declaration: a pair tar is a hard error (C10-inverse), as is an
  ambiguous or unrecognized .jpg schema. See ``--expansion`` below.

--expansion — the WS-C single-frame mode (v2/WSC_SCRAPE_SPEC.md)
-----------------------------------------------------------------
Ported from extract_aim_embeddings.py / extract_vjepa2_embeddings.py (the
reference implementations; pattern mirrored INLINE per this directory's
convention — extractors are self-contained, no shared import module). The WS-C
expansion is SINGLE frames written as one ``<key>.img.jpg`` member per sample —
NOT the img1/img2 pair samples this extractor was hard-wired to.

  pair sample:       <key>.img1.jpg  <key>.img2.jpg  <key>.meta.json  -> 2 rows
  expansion sample:  <key>.img.jpg                   <key>.meta.json  -> 1 row
                     image_type is the single literal "img"

MODE = DECLARED BY --expansion, MEASURED FROM THE NAMELIST, AND THE TWO MUST
AGREE, per tar, before any decode. A single-frame tar without --expansion and
a pair tar with it are BOTH hard errors, so a mis-inference is impossible in
either direction. RECONCILIATION IS PER-SCHEMA:

  pair tars       rows == 2 * complete_pairs   (img1 + img2 + meta.json, C9)
  expansion tars  rows == n_img_meta           (img.jpg + meta.json,     C9)

C9 DIVERGENCE (deliberate, pinned by _test_expansion_mode.py): aim/vjepa2
default a missing meta.json to b"{}" and reconcile ``n_img``; THIS extractor's
``to_tuple`` DROPS meta-less samples, so its expansion expectation is
``n_img_meta`` — the expectation always follows the extractor's own decode.
Duplicate expansion sample keys are a hard error (webdataset groups members by
key, so a repeated key makes the expected row count ambiguous — a writer
defect). ``--expansion`` requires ``--v2``. Fingerprint sidecars (.rows.json)
record the single-schema expectation with complete_pairs=null.

With NO new flags passed, behavior is byte-identical to v1 for the
embeddings/coords outputs (same default paths, same globs, same model and
preprocessing code); the only always-on change is the additional
sample_keys/image_type columns in the saved dicts.

Layered PATCH-TOKEN persistence (v2 WS-E; spec: PATCH_TOKENS.md)
-----------------------------------------------------------------
Env PATCH_TOKENS gates it: DEFAULT ON in --v2, OFF in legacy (v1 byte-behavior
unchanged). Layer A (ALL rows): final-norm patch tokens (x_norm_patchtokens,
CLS/registers excluded; 32x32=1024 @518) pooled to 4x4 equal blocks, projected
to 256-D by the fixed-seed sparse random projection, fp16 -> per-shard sidecar
<stem>.patch16x256.pt, rows aligned 1:1 with the embedding rows. Layer B (full
1024-token grid at 256-D) only for uids listed in PATCH_FULL_SAMPLE ->
<stem>.patchfull256.pt. Pool+projection run on-GPU before the .cpu() transfer;
sidecars are atomic and resume-skipped when rows + projection sha1 match.
"""

import argparse
import os
import sys
import json
import glob
import hashlib
import tarfile
import time
import logging
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import webdataset as wds
from PIL import Image
from torchvision.transforms import v2 as T
from pyproj import Transformer

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# Layered patch-token persistence (v2 WS-E; PATCH_TOKENS env gate; spec in
# scripts/archive_ingestion/PATCH_TOKENS.md). Sibling module — resolvable both
# when run as a script and when imported as a module.
try:
    import patch_token_layers as ptl
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import patch_token_layers as ptl

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _resolve_first(candidates, what):
    """First existing candidate, else raise. The historical `baukultur_vpr/...` paths route
    through a symlink to '/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr' that no
    longer exists (2026-07-15): weights + shards live in the repo / on Data_2 now. Resolve at
    import so a dangling path fails LOUDLY here instead of silently globbing zero shards."""
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"{what}: none of these exist:\n  " + "\n  ".join(candidates))

WEIGHTS_PATH = _resolve_first([
    "/home/jubooz/landscape_signatures/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
    "/home/jubooz/landscape_signatures/baukultur_vpr/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
], "DINOv3 7B weights")
# Legacy-mode default only; v2 runs pass explicit --shard-dir allow-lists (D16). Data_2/Shards is
# a PARTIAL v1 set (1001 tars) — the canonical v1 run spanned several mounts — so a legacy re-run
# here is NOT a v1 reproduction. Kept resolvable so the module imports; the empty-shard guard
# below refuses to no-op silently.
SHARDS_DIR   = next((p for p in ["/home/jubooz/landscape_signatures/baukultur_vpr/data/shards",
                                 "/media/jubooz/Data_2/Shards"] if os.path.isdir(p)),
                    "/home/jubooz/landscape_signatures/baukultur_vpr/data/shards")
OUTPUT_DIR   = "/home/jubooz/landscape_signatures/training_data_7b"
TARGET_SIZE  = 518

# ---------------------------------------------------------------------------
# Performance knobs — ALL OPT-IN. Defaults below reproduce v1 behavior exactly
# (batch 48, no compile, no channels_last), so a bare invocation is unchanged.
#
# Benchmarked 2026-07-15 against the REAL model + a REAL shard on the 5090.
# Forward-only, 518^2 inputs, bf16; "cos" = min per-image cosine vs the eager
# batch-48 baseline over a fixed 96-image sample (gate: >= 0.999):
#
#   eager batch 48 (96 img/fwd)             12.2 img/s   peak 30.2 GB   <- v1 default
#   eager + channels_last                   12.1 img/s   cos 0.99991  (no gain)
#   eager batch >= 64                       OOM (activations alone need ~17 GB)
#   --compile              batch 48         14.9 img/s   peak 22.5 GB   cos 0.99988  (+22%)
#   --compile              batch 64/80/96   14.8 img/s   (flat — batch buys nothing)
#   --compile max-autotune-no-cudagraphs    15.1 img/s   peak 26.8 GB   cos 0.99989  (+24%)
#
# Two v1 comments were wrong and are corrected here:
#   * "we're I/O bound, not compute bound" — the forward IS the bottleneck.
#     Decode of a v2 518^2 crop costs 3.4 ms/img/core = 292 img/s on ONE core,
#     ~20x the GPU's appetite. (NB: webdataset gives a single-tar shard list to
#     ONE worker, so NUM_WORKERS>1 does not parallelize a shard — measured
#     identical decode rate at 1/4/16 workers. Harmless at 518^2; it was the
#     real cap on v1's 5632x3840 panos, where 1 worker only sustained ~14 img/s.)
#   * "torch.compile locks 8.5 GB in CUDA Graphs" — true only of
#     mode="reduce-overhead". The default mode uses no CUDA Graphs and is both
#     faster AND ~7.5 GB LIGHTER than eager (inductor fuses the norm/elementwise
#     tails), which is why --compile is the recommended production setting.
#
# CUDA-graph modes ("reduce-overhead") are deliberately NOT recommended: at
# ~8 s per forward, kernel-launch overhead is already ~0% of runtime.
# ---------------------------------------------------------------------------
BATCH_SIZE    = int(os.environ.get("EXTRACT_BATCH_SIZE", "48"))   # pairs/batch => 2N images/forward
NUM_WORKERS   = int(os.environ.get("EXTRACT_NUM_WORKERS", "16"))
COMPILE_MODE  = os.environ.get("EXTRACT_COMPILE") or None         # e.g. "default"
CHANNELS_LAST = os.environ.get("EXTRACT_CHANNELS_LAST", "") == "1"
HUB_REPO     = "facebookresearch/dinov3"
HUB_MODEL    = "dinov3_vit7b16"

# EPSG:2056 (CH1903+/LV95) fixed global bounds for stable normalization
MIN_EASTING  = 2400000.0
MAX_EASTING  = 2900000.0
MIN_NORTHING = 1000000.0
MAX_NORTHING = 1350000.0

# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('extract_7b_embeddings.log')
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# v2 provenance contract helpers (v2/DECISIONS_2026-07-15.md D16; V2-02/V2-07)
# Shared verbatim across the three extractors (7B / vith16plus / vjepa2).
# Pure functions — importable and testable without loading any model.
# ---------------------------------------------------------------------------
CANONICAL_OUTPUT_DIRS = (
    "/home/jubooz/landscape_signatures/training_data_7b",
    "/home/jubooz/landscape_signatures/training_data_vith16plus",
    "/home/jubooz/landscape_signatures/training_data_vjepa2",
)
V2_ACCEPTED_PREFIXES = ("corrected-", "expansion-")
V2_REFUSED_PREFIX = "dataset-"
FAILED_SHARDS_FILENAME = "failed_shards.txt"

# --- tar schemas (shared verbatim with extract_aim_embeddings.py) -----------
# PAIR (v1 archive + the corrected v2 core): <key>.img1.jpg + <key>.img2.jpg
#      -> 2 rows/sample, image_type "img1"/"img2".
# SINGLE (the WS-C expansion, v2/WSC_SCRAPE_SPEC.md): <key>.img.jpg
#      -> 1 row/sample, image_type "img" (ONE literal, not img1/img2).
# meta.json is REQUIRED in both schemas HERE (review C9: this extractor's
# to_tuple drops meta-less samples — deliberately unlike aim/vjepa2, which
# default it to b"{}" and keep them). These suffixes are the schema contract
# the expansion writer must honor; nothing else infers them.
PAIR_MEMBER_1, PAIR_MEMBER_2 = "img1.jpg", "img2.jpg"
SINGLE_MEMBER = "img.jpg"
PAIR_IMAGE_TYPES = ("img1", "img2")
SINGLE_IMAGE_TYPE = "img"
SCHEMA_PAIR, SCHEMA_SINGLE = "pair", "single"
ROWS_PER_SAMPLE = {SCHEMA_PAIR: 2, SCHEMA_SINGLE: 1}


class TarScan(tuple):
    """Namelist facts about one tar. A tuple subclass so index/unpack access
    keeps working, with named fields for readability. IDENTICAL across the
    extractors; what DIFFERS is which fields each one reconciles against, per
    its own C9 decode rule (see expected_rows_for).

    complete     unique keys forming a complete PAIR sample, per THIS
                 extractor's C9 rule (img1+img2+meta.json here, because our
                 to_tuple drops meta-less samples; aim/vjepa2 require only the
                 jpg pair)
    n_img1       .img1.jpg members         } feed the schema classifier
    n_jpg        ALL .jpg members          }
    n_img        .img.jpg members          (expansion frames)
    n_img_keys   UNIQUE keys with an .img.jpg member
    n_img_meta   unique keys with BOTH .img.jpg AND .meta.json — the expansion
                 analogue of `complete`. Counted by every extractor so the field
                 set stays identical; THIS extractor reconciles expansion tars
                 against it (C9 drops meta-less samples); aim/vjepa2 use n_img.
    """
    __slots__ = ()

    def __new__(cls, complete, n_img1, n_jpg, n_img=0, n_img_keys=0, n_img_meta=0):
        return super().__new__(cls, (complete, n_img1, n_jpg, n_img, n_img_keys,
                                     n_img_meta))

    complete = property(lambda s: s[0])
    n_img1 = property(lambda s: s[1])
    n_jpg = property(lambda s: s[2])
    n_img = property(lambda s: s[3])
    n_img_keys = property(lambda s: s[4])
    n_img_meta = property(lambda s: s[5])

    _FIELDS = ("complete", "n_img1", "n_jpg", "n_img", "n_img_keys", "n_img_meta")

    def _replace(self, **kw):
        bad = set(kw) - set(TarScan._FIELDS)
        if bad:
            raise TypeError(f"TarScan._replace got unexpected field(s) {sorted(bad)}")
        return TarScan(**{k: kw.get(k, getattr(self, k)) for k in TarScan._FIELDS})

    def __repr__(self):
        return "TarScan(" + ", ".join(
            f"{f}={v}" for f, v in zip(TarScan._FIELDS, self)) + ")"


def v2_check_output_dir(output_dir):
    """--v2 REFUSES any canonical v1 output dir (compared by realpath)."""
    rp = os.path.realpath(output_dir)
    for canon in CANONICAL_OUTPUT_DIRS:
        if rp == os.path.realpath(canon):
            raise SystemExit(
                f"[v2] REFUSED --output-dir {output_dir!r}: resolves to the canonical v1 "
                f"output dir {canon!r} — v2 extractions must write to a fresh directory.")
    return rp


def v2_filter_basenames(basenames):
    """--v2 allow-list rule: 'dataset-*' is a HARD ERROR (v1 distorted tars);
    only corrected-*/expansion-* basenames are accepted; anything else is
    skipped. Returns (accepted, skipped) sorted basename lists."""
    offenders = sorted(b for b in basenames if b.startswith(V2_REFUSED_PREFIX))
    if offenders:
        shown = ", ".join(offenders[:20]) + (" ..." if len(offenders) > 20 else "")
        raise SystemExit(
            f"[v2] REFUSED: {len(offenders)} v1 'dataset-*' tar(s) inside the --shard-dir "
            f"allow-list: {shown} — v2 mode only accepts corrected-*/expansion-* basenames.")
    accepted, skipped = [], []
    for b in sorted(basenames):
        (accepted if b.startswith(V2_ACCEPTED_PREFIXES) else skipped).append(b)
    return accepted, skipped


def v2_shard_key(path):
    """Resume/output key for an allow-listed tar in --v2 mode:
    '<parent-dir-name>__<basename>'. The dual-FOV corrected tars share
    basenames across .../fov90/ and .../fov72/ (the FOV variant lives only in
    the directory name), so a basename-keyed resume/output would silently
    collapse one variant into the other (review C7). The parent-dir name folds
    the variant into the .pt stem."""
    rp = os.path.realpath(path)
    return f"{os.path.basename(os.path.dirname(rp))}__{os.path.basename(rp)}"


def enumerate_explicit_shard_dirs(shard_dirs, v2_mode, legacy_pattern="*.tar"):
    """Explicit allow-list enumeration (D16): scan ONLY the given directories,
    non-recursively — NO auto-scan of any default root. Returns {name: path},
    where `name` is the resume/output key (always ends in '.tar').

    Legacy (--shard-dir WITHOUT --v2): name = tar basename, first-listed dir
    wins a basename collision (v1 semantics) — and corrected-*/expansion-*
    tars are REFUSED outright (review C8): v2-era tars are processable ONLY
    under the full --v2 guard set (dataset-* refusal, fresh output dir, run
    manifest, enforcing reconciliation).

    --v2: name = '<parent-dir>__<basename>' (v2_shard_key) so dual-FOV tars
    with identical basenames under fov90/ vs fov72/ dirs stay distinct
    (review C7); any residual key collision (same parent-dir name AND same
    basename from different paths) is a HARD ERROR."""
    if not v2_mode:
        seen = {}
        for d in shard_dirs:
            if not os.path.isdir(d):
                raise SystemExit(f"--shard-dir {d!r} is not a directory")
            for p in sorted(glob.glob(os.path.join(d, legacy_pattern))):
                seen.setdefault(os.path.basename(p), p)
        offenders = sorted(b for b in seen if b.startswith(V2_ACCEPTED_PREFIXES))
        if offenders:
            shown = ", ".join(offenders[:10]) + (" ..." if len(offenders) > 10 else "")
            raise SystemExit(
                f"[legacy] REFUSED: {len(offenders)} corrected-*/expansion-* tar(s) in "
                f"--shard-dir without --v2 ({shown}) — corrected/expansion tars are "
                f"processable ONLY under the full v2 guard set; pass --v2 with "
                f"--output-dir (review C8).")
        return seen
    # --v2: gather unique tars, apply the basename allow-list, key by v2_shard_key.
    by_realpath = {}
    for d in shard_dirs:
        if not os.path.isdir(d):
            raise SystemExit(f"--shard-dir {d!r} is not a directory")
        for p in sorted(glob.glob(os.path.join(d, "*.tar"))):
            by_realpath.setdefault(os.path.realpath(p), p)
    accepted, skipped = v2_filter_basenames(
        sorted({os.path.basename(rp) for rp in by_realpath}))
    if skipped:
        logger.warning(f"[v2] ignoring {len(skipped)} tar(s) with unrecognized basenames "
                       f"(not corrected-*/expansion-*): {', '.join(skipped[:10])}"
                       + (" ..." if len(skipped) > 10 else ""))
    accepted_set = set(accepted)
    seen = {}
    for rp in sorted(by_realpath):
        if os.path.basename(rp) not in accepted_set:
            continue
        key = v2_shard_key(rp)
        if key in seen:
            raise SystemExit(
                f"[v2] REFUSED: shard-key collision {key!r}: {seen[key]!r} vs "
                f"{by_realpath[rp]!r} — two allow-listed tars share BOTH parent-dir "
                f"name and basename, so their .pt outputs would overwrite each other; "
                f"rename one parent directory (the v2 .pt stem is "
                f"'<parentdir>__<basename>', review C7).")
        seen[key] = by_realpath[rp]
    return seen


def scan_tar_complete_pairs(tar_path):
    """Fast tarfile-namelist scan (headers only, nothing extracted).

    Row-semantics invariant (review C9): the 7B decode path is
    to_tuple(...) — a sample missing ANY required member yields NO rows — so a
    'complete' PAIR sample here requires <key>.img1.jpg + <key>.img2.jpg +
    <key>.meta.json, and the expansion analogue is n_img_meta (<key>.img.jpg +
    <key>.meta.json). Unlike aim/vjepa2, which default meta.json to b"{}" and
    require only the jpg member(s).

    Returns a TarScan (see the class) or None if the tar cannot be scanned. It
    counts BOTH schemas unconditionally: the counts are what the declared-mode
    guards then cross-check, so a scan never assumes which schema it is
    looking at."""
    k1, k2, kimg, km = set(), set(), set(), set()
    n_jpg = n_img = 0
    try:
        with tarfile.open(tar_path, "r") as tf:
            for m in tf:
                n = m.name
                if n.endswith(".meta.json"):
                    km.add(n[:-10])
                    continue
                if not n.endswith(".jpg"):
                    continue
                n_jpg += 1
                if n.endswith(".img1.jpg"):
                    k1.add(n[:-9])
                elif n.endswith(".img2.jpg"):
                    k2.add(n[:-9])
                elif n.endswith(".img.jpg"):
                    n_img += 1
                    kimg.add(n[:-8])
    except Exception as e:
        logger.warning(f"  tar namelist scan failed for {tar_path}: {e}")
        return None
    # `complete` REQUIRES meta.json ON PURPOSE (C9: this extractor's to_tuple
    # drops meta-less samples), and the expansion reconciliation constant is
    # n_img_meta on the same rule — see expected_rows_for.
    return TarScan(complete=len(k1 & k2 & km), n_img1=len(k1), n_jpg=n_jpg,
                   n_img=n_img, n_img_keys=len(kimg), n_img_meta=len(kimg & km))


def v2_check_pair_schema(tar_path, n_img1, n_jpg):
    """--v2 guard (review C10): a tar with .jpg members but ZERO .img1.jpg
    members is a single-frame (expansion-schema) tar — the img1/img2 pair
    pipeline would silently extract nothing from it. Hard error.

    This is the PAIR-branch guard, byte-compatible with the original C10
    (including its pass-through of zero-.jpg tars). It is relaxed ONLY under
    --expansion, where main() routes every tar through
    v2_check_declared_schema instead."""
    if n_img1 == 0 and n_jpg > 0:
        raise SystemExit(
            f"[v2] {tar_path}: this is a SINGLE-frame (expansion) tar "
            f"({n_jpg} .jpg member(s), 0 .{PAIR_MEMBER_1}) but the run did not declare "
            f"--expansion — the img1/img2 pair pipeline would extract nothing from it. "
            f"Pass --expansion (single-frame mode), or drop this tar from the "
            f"allow-list. A pair run and an expansion run cannot be mixed: the decode "
            f"path is bound once per run.")


def classify_tar_schema(tar_path, scan):
    """Classify one tar from its NAMELIST alone: SCHEMA_PAIR | SCHEMA_SINGLE.

    The namelist is the classifier; --expansion is a declaration that
    v2_check_declared_schema then cross-checks against this verdict. Anything
    that is neither schema — or is BOTH — is a hard error: an extractor that
    guessed here would emit a plausible-looking wrong row count for a whole
    shard, which is precisely the failure D16's reconciliation exists to stop.
    """
    has_pair, has_single = scan.n_img1 > 0, scan.n_img > 0
    if has_pair and has_single:
        raise SystemExit(
            f"[v2] {tar_path}: AMBIGUOUS tar schema — {scan.n_img1} .img1.jpg member(s) "
            f"AND {scan.n_img} .img.jpg member(s). A tar is either a pair tar or a "
            f"single-frame (expansion) tar, never both; refusing to guess which "
            f"reconciliation invariant applies.")
    if has_pair:
        return SCHEMA_PAIR
    if has_single:
        return SCHEMA_SINGLE
    if scan.n_jpg > 0:
        raise SystemExit(
            f"[v2] {tar_path}: UNRECOGNIZED tar schema — {scan.n_jpg} .jpg member(s), but "
            f"none match '<key>.{PAIR_MEMBER_1}' (pair) or '<key>.{SINGLE_MEMBER}' "
            f"(expansion). This extractor reads only those two schemas.")
    raise SystemExit(
        f"[v2] {tar_path}: no .jpg members at all — an empty or non-image tar cannot be "
        f"classified, and an unclassified tar cannot be reconciled.")


def v2_check_declared_schema(tar_path, scan, expansion):
    """--v2 guard (review C10, EXTENDED for the WS-C expansion).

    The DECLARED mode (--expansion) and the MEASURED schema (namelist) must
    agree, per tar, before any decode. Original C10 = the `expansion and not
    declared` branch; the inverse branch is new and equally necessary — a run
    declared --expansion over pair tars would decode a member that does not
    exist and reconcile against the wrong invariant.

    A run is homogeneous by construction (the decode fn is bound once per
    shard's loader from the run-level schema), so this also refuses a MIXED
    allow-list: the first tar of the wrong schema exits, naming itself.

    Returns the measured schema, which always equals the declared one on return.
    """
    schema = classify_tar_schema(tar_path, scan)
    declared = SCHEMA_SINGLE if expansion else SCHEMA_PAIR
    if schema == declared:
        return schema
    if schema == SCHEMA_SINGLE:
        raise SystemExit(
            f"[v2] {tar_path}: this is a SINGLE-frame (expansion) tar "
            f"({scan.n_img} .{SINGLE_MEMBER} member(s), 0 .{PAIR_MEMBER_1}) but the run "
            f"did not declare --expansion — the img1/img2 pair pipeline would extract "
            f"nothing from it. Pass --expansion (single-frame mode), or drop this tar "
            f"from the allow-list. A pair run and an expansion run cannot be mixed: "
            f"the decode path is bound once per run.")
    raise SystemExit(
        f"[v2] {tar_path}: --expansion was declared but this is a PAIR tar "
        f"({scan.n_img1} .{PAIR_MEMBER_1} member(s), 0 .{SINGLE_MEMBER}) — single-frame "
        f"decode would find no '{SINGLE_MEMBER}' member and reconcile against the wrong "
        f"invariant (rows == n_img_meta, not 2 * complete_pairs). Drop --expansion, or "
        f"drop this tar from the allow-list.")


def expected_rows_for(tar_path, scan, schema):
    """Rows the tar MUST yield, per schema (D16 reconciliation).

    pair    2 * complete_pairs   (unique keys with img1 + img2 + meta.json —
                                  THIS extractor's C9 rule)
    single  n_img_meta           (unique keys with BOTH .img.jpg AND
                                  .meta.json — the pair invariant is WRONG
                                  here; there are no pairs to double)

    C9 — the expectation must match THIS extractor's decode, not a neighbour's.
    Here the to_tuple decode DROPS meta-less samples, so an expansion frame is
    a row only when its meta.json exists and the count is n_img_meta, NOT
    n_img. aim/vjepa2 default meta.json to b"{}" and keep the sample, so they
    reconcile against n_img instead — same class, deliberately different
    constant (pinned by _test_expansion_mode.py).

    Duplicate expansion sample keys (n_img members != n_img_keys) make the
    expected row count ambiguous — webdataset groups members by key, so a
    repeated key does not reliably yield one sample per member. That is a
    writer defect and it fails loud rather than reconciling against a number
    that could be either.
    """
    if schema == SCHEMA_SINGLE:
        if scan.n_img != scan.n_img_keys:
            raise SystemExit(
                f"[v2] {tar_path}: {scan.n_img} .{SINGLE_MEMBER} member(s) but only "
                f"{scan.n_img_keys} unique sample key(s) — duplicate keys make the "
                f"expected row count ambiguous (webdataset groups members by key). "
                f"This is an expansion-writer defect; refusing to reconcile.")
        return scan.n_img_meta
    return 2 * scan.complete


def record_failed_shard(output_dir, shard_name, reason):
    """Append one line per failure/warning to <output_dir>/failed_shards.txt."""
    os.makedirs(output_dir, exist_ok=True)
    reason = " ".join(str(reason).split())
    with open(os.path.join(output_dir, FAILED_SHARDS_FILENAME), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{shard_name}\t{reason}\n")


# ---------------------------------------------------------------------------
# Content fingerprinting (2026-07-16 — audit V2-07, demanded 2026-07-15, never built)
#
# THE HOLE THIS CLOSES: resume was `<stem>.pt exists` and nothing else. No tar content was ever
# fingerprinted (grep sha1|mtime|st_size over this file used to return ZERO hits), and crop_version
# is a hardcoded constant that participates in image_uid. So re-cropping a tar IN PLACE — exactly
# what the pending lens-undistortion rework does — changes the pixels but not the tar name and not
# image_uid: the extractor would see the .pt, skip the shard, exit 0 and print DRAINED, and we would
# ship embeddings of the OLD distorted pixels while believing they were corrected. Silent, and
# undetectable after the fact.
#
# The sidecar also fixes a second hole: `rows` was read from the IN-MEMORY tensor after the rename,
# so the file actually on disk was never certified. The sidecar is written AFTER the rename and
# records what the published file should contain, so a verifier can re-open it and check.
#
# ON MISMATCH WE RE-EXTRACT, we do not hard-error: the user's standing rule is "never skip shards or
# leave any incomplete — redo them if they are partial". A changed tar IS work to redo. That also
# makes the undistortion rework self-healing: rewrite the tars, and the next pass re-extracts them
# automatically instead of silently skipping.
# ---------------------------------------------------------------------------
FINGERPRINT_SUFFIX = ".rows.json"


def _tar_stat(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _tar_sha1(path, _buf=8 * 1024 * 1024):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(_buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sidecar_path(output_dir, shard_name):
    return os.path.join(output_dir, shard_name.replace(".tar", "") + FINGERPRINT_SUFFIX)


def write_fingerprint(output_dir, shard_name, tar_path, rows, expected_rows, expected_pairs,
                      backfilled=False):
    """Written AFTER the atomic rename, so it describes the file that is actually published."""
    d = _tar_stat(tar_path)
    d.update(sha1=_tar_sha1(tar_path), tar_basename=os.path.basename(tar_path), tar_path=tar_path,
             rows=rows, expected_rows=expected_rows, complete_pairs=expected_pairs,
             saved_at=time.strftime("%Y-%m-%dT%H:%M:%S"), backfilled=bool(backfilled))
    p = sidecar_path(output_dir, shard_name)
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)          # atomic, same as the .pt
    return d


def _drop_fingerprint(output_dir, shard_name):
    """A .pt that just became .pt.partial must NOT keep a sidecar saying it is good."""
    try:
        os.remove(sidecar_path(output_dir, shard_name))
    except OSError:
        pass


def _backfill_missing_sidecar(output_dir, name, tar_path, schema=SCHEMA_PAIR):
    """A valid .pt from before the fingerprint fix has no sidecar. Rather than re-extract it (wasted
    GPU), pin its source tar now — but ONLY after confirming the .pt's real row count matches the
    tar, so a backfill can never bless a shard whose bytes disagree with its tar. Returns True if
    the .pt is kept (sidecar written), False if it was quarantined for re-extraction.

    ``schema`` follows the RUN's declared mode (main passes it): the expected
    row count is per-schema (expected_rows_for), so an expansion .pt is never
    judged against the pair invariant. Default SCHEMA_PAIR = the pre-expansion
    behavior, byte-identical.

    `name` ends in '.tar' (the shard_map key); the .pt/sidecar stems drop that suffix."""
    stem = name[:-4] if name.endswith(".tar") else name
    pt_path = os.path.join(output_dir, stem + ".pt")
    scan = scan_tar_complete_pairs(tar_path)
    expected_rows = None if scan is None else expected_rows_for(tar_path, scan, schema)
    try:
        obj = torch.load(pt_path, map_location="cpu")
        rows = int(obj["embeddings"].shape[0])
    except Exception as e:                                                  # noqa: BLE001
        logger.warning(f"  [resume] {name}: .pt unreadable during backfill ({type(e).__name__}) "
                       f"— RE-EXTRACTING")
        try:
            os.replace(pt_path, pt_path + ".stale")
        except OSError:
            pass
        return False
    if expected_rows is not None and rows != expected_rows:
        os.replace(pt_path, pt_path + ".stale")
        record_failed_shard(output_dir, name,
                            f"RE-EXTRACT: backfill found rows={rows} != expected={expected_rows} "
                            f"(the pre-fingerprint .pt disagrees with its tar); old .pt -> .pt.stale")
        logger.warning(f"  [resume] {name}: backfill row mismatch {rows}!={expected_rows} "
                       f"— RE-EXTRACTING (old .pt -> .pt.stale)")
        return False
    write_fingerprint(output_dir, name, tar_path, rows, expected_rows,
                      scan.complete if (scan is not None and schema == SCHEMA_PAIR)
                      else None, backfilled=True)
    logger.info(f"  [resume] {name}: fingerprint BACKFILLED (rows={rows}, tar pinned)")
    return True


def fingerprint_verdict(output_dir, shard_name, tar_path):
    """-> ('ok'|'changed'|'missing', detail). Fast path stat(); sha1 only as the tiebreak, so a
    normal pass costs one stat per shard, not a re-read of every tar."""
    p = sidecar_path(output_dir, shard_name)
    if not os.path.exists(p):
        return "missing", "no fingerprint sidecar"
    try:
        with open(p) as f:
            rec = json.load(f)
    except Exception as e:                                              # noqa: BLE001
        return "missing", f"unreadable sidecar ({type(e).__name__})"
    now = _tar_stat(tar_path)
    if rec.get("size") == now["size"] and rec.get("mtime_ns") == now["mtime_ns"]:
        return "ok", "size+mtime match"
    # size/mtime moved: could be a real rewrite, or just a touch/copy. sha1 decides.
    sha = _tar_sha1(tar_path)
    if sha == rec.get("sha1"):
        rec.update(now)                                                # re-pin, content identical
        with open(p + ".tmp", "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(p + ".tmp", p)
        return "ok", "sha1 match (stat drifted; re-pinned)"
    return "changed", (f"CONTENT CHANGED: sha1 {str(rec.get('sha1'))[:12]} -> {sha[:12]}, "
                       f"size {rec.get('size')} -> {now['size']}")


def write_run_manifest(output_dir, args, shard_dirs, tar_basenames, model_id,
                       weights_path, dtype_policy, extra=None):
    """--v2 processing-run provenance stub (D16): records what ran, over which
    allow-listed dirs/tars, with which model + dtype policy + library versions."""
    manifest = {
        "schema": "extractor_run_manifest/v1",
        "script": os.path.abspath(__file__),
        "argv": sys.argv[1:],
        "args": dict(vars(args)),
        "mode": "v2",
        "shard_dirs": [os.path.realpath(d) for d in (shard_dirs or [])],
        "n_tars_discovered": len(tar_basenames),
        "tar_basenames": sorted(tar_basenames),
        "output_dir": os.path.realpath(output_dir),
        "model_id": model_id,
        "weights_path": weights_path,
        "dtype_policy": dtype_policy,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": sys.version.split()[0],
        "hostname": os.uname().nodename,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        manifest.update(extra)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir,
                        f"run_manifest_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    os.replace(path + ".tmp", path)
    logger.info(f"[v2] run manifest written: {path}")
    return path

# ---------------------------------------------------------------------------
# Coordinate transformer (WGS84 → CH1903+/LV95)
# ---------------------------------------------------------------------------
_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)

def normalize_coords_lv95(lat: float, lon: float) -> tuple:
    """Convert WGS84 to EPSG:2056 and min-max normalize to [-1, 1]."""
    easting, northing = _wgs84_to_lv95.transform(lon, lat)  # pyproj: (x=lon, y=lat)
    norm_e = 2.0 * (easting  - MIN_EASTING)  / (MAX_EASTING  - MIN_EASTING)  - 1.0
    norm_n = 2.0 * (northing - MIN_NORTHING) / (MAX_NORTHING - MIN_NORTHING) - 1.0
    return norm_e, norm_n

# ---------------------------------------------------------------------------
# Variable-resolution transform pipeline
# ---------------------------------------------------------------------------
_normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

def adaptive_transform(img: Image.Image) -> torch.Tensor:
    """Handle variable resolutions:
    - 518x518: direct normalize
    - Other: resize shortest edge to 518, center crop, normalize
    """
    t = T.ToImage()(img)
    t = T.ToDtype(torch.float32, scale=True)(t)
    
    if t.shape[1] == TARGET_SIZE and t.shape[2] == TARGET_SIZE:
        return _normalize(t)
    else:
        t = T.Resize(TARGET_SIZE, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
        t = T.CenterCrop(TARGET_SIZE)(t)
        return _normalize(t)

# ---------------------------------------------------------------------------
# WebDataset decode pipeline
# ---------------------------------------------------------------------------
def decode_sample(sample):
    """Yields (img1_tensor, img2_tensor, norm_easting, norm_northing, sample_key)."""
    img1_pil, img2_pil, meta, key = sample
    try:
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0

    t1 = adaptive_transform(img1_pil)
    t2 = adaptive_transform(img2_pil)
    ne, nn_ = normalize_coords_lv95(lat, lon)

    return t1, t2, ne, nn_, key

def collate_fn(batch):
    """Stack img1 and img2 into a single mega-batch for maximum GPU throughput."""
    img1s, img2s, eastings, northings, keys = zip(*batch)

    # Concatenate img1 and img2 into one tall batch → 2*B images
    all_imgs = torch.stack(img1s + img2s, dim=0)

    # Coordinates are shared per pair — duplicate for both images
    coords = torch.tensor(
        list(zip(eastings, northings)) * 2,  # duplicate for img1 and img2
        dtype=torch.float32
    )

    # Per-row identity columns, vith16plus format: row i of the first half is
    # img1 of pair i, row i of the second half is img2 of pair i.
    sample_keys = list(keys) + list(keys)
    image_types = ["img1"] * len(keys) + ["img2"] * len(keys)

    return all_imgs, coords, sample_keys, image_types


def decode_sample_single(sample):
    """SINGLE (expansion) schema: <key>.img.jpg -> ONE transformed frame.

    Yields (img_tensor, norm_easting, norm_northing, sample_key). The pipeline
    is to_tuple('img.jpg', 'meta.json', '__key__') — like the pair path, a
    sample missing EITHER member yields NO rows (C9: this extractor drops
    meta-less samples, and expected_rows_for reconciles n_img_meta on the same
    rule — deliberately unlike aim/vjepa2, whose decode keeps them)."""
    img_pil, meta, key = sample
    try:
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0

    t = adaptive_transform(img_pil)
    ne, nn_ = normalize_coords_lv95(lat, lon)

    return t, ne, nn_, key


def collate_single_fn(batch):
    """SINGLE: ONE row per sample; image_type is the single literal 'img'.

    Same 4-tuple return shape as collate_fn, so process_shard's batch loop
    reads both without branching — only rows-per-sample differs."""
    imgs, eastings, northings, keys = zip(*batch)
    all_imgs = torch.stack(imgs, dim=0)
    coords = torch.tensor(list(zip(eastings, northings)), dtype=torch.float32)
    return all_imgs, coords, list(keys), [SINGLE_IMAGE_TYPE] * len(keys)

# ---------------------------------------------------------------------------
# VRAM monitoring
# ---------------------------------------------------------------------------
def log_vram(tag: str = ""):
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        resrv = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"[VRAM {tag}] Allocated: {alloc:.2f} GB | Reserved: {resrv:.2f} GB | Total: {total:.2f} GB")

# ---------------------------------------------------------------------------
# Per-shard extraction (D16 full-consumption + reconciliation contract)
# ---------------------------------------------------------------------------
def _write_patch_sidecars(patch_ctx, output_dir, shard_name):
    """Layer A/B patch-token sidecar write — called ONLY on the paths where the
    embedding .pt survives as .pt (never for .pt.partial / failed shards), so
    sidecar rows stay aligned 1:1 with the published embedding rows. A sidecar
    failure must never fail the shard (the embeddings are valid): warn, and the
    hole is countable/regenerable (quarantine the .pt -> .pt.stale to redo)."""
    if patch_ctx is None:
        return
    try:
        patch_ctx.write(output_dir, shard_name, log=logger.info)
    except Exception as e:                                            # noqa: BLE001
        logger.warning(f"  [patch] {shard_name}: sidecar write failed "
                       f"({type(e).__name__}: {e}) — embeddings saved; patch sidecar "
                       f"missing (quarantine the .pt -> .pt.stale to regenerate)")


def process_shard(embed_batch, shard_path, output_dir, expected_rows, v2_mode,
                  batch_size=None, num_workers=None, shard_name=None, patch_ctx=None,
                  schema=SCHEMA_PAIR, reconcile_detail=""):
    """Fully consume ONE tar and atomically save its .pt.

    ``embed_batch``: callable mapping a stacked CPU float32 image batch to a
    [N, D] embedding tensor on CPU (the model forward lives in the caller so
    this function is testable without loading any model).

    ``expected_rows``: the EXACT row count the tar must yield, already resolved
    per schema by expected_rows_for() (2 * complete_pairs for a PAIR tar,
    n_img_meta for an --expansion SINGLE-frame tar). None = tar scan failed.
    Reconciliation compares rows to THIS — it never re-derives the schema, so
    the pair invariant can never leak onto a single-frame tar. (Pre-expansion
    this parameter was ``expected_pairs``; the caller now resolves rows.)

    ``schema``: SCHEMA_PAIR (default — the img1/img2 path, byte-identical to
    the pre-expansion behavior) or SCHEMA_SINGLE (--expansion:
    to_tuple('img.jpg','meta.json','__key__') -> ONE row per sample,
    image_type 'img'). The decode + collate are bound here by FUNCTION
    IDENTITY from the schema argument, never via a module global — under
    spawn, DataLoader workers re-import this module and pickle the mapped fns
    by qualified name, so the choice must be baked into what got pickled (the
    aim/vjepa2 make_loader rule). Batch size is in PAIRS: the single-frame
    loader takes 2x that many SAMPLES, so both schemas forward the same
    2*batch_size images per step (identical VRAM/throughput profile, and the
    compile pad width images_per_fwd still fits).

    ``reconcile_detail``: human string naming the counts the expectation came
    from (failure messages only).

    ``shard_name``: the .pt stem / resume key. Default (None) derives it from
    the tar basename (legacy behavior); --v2 callers pass the parent-prefixed
    v2_shard_key stem so dual-FOV twins get distinct .pts (review C7).

    ``patch_ctx``: a patch_token_layers.ShardPatchCollector (or None = exact
    legacy behavior). When given, ``embed_batch`` is the patch-aware forward
    ``(imgs, sample_keys, image_types) -> (emb, layer_a, layer_b_entries)`` and
    the Layer A/B sidecars are written next to the .pt on the success paths.
    Expansion rows flow through the same collector; their Layer B uid is
    '<sample_key>::img' (ptl.uid_for with the single image_type literal).

    D16 contract:
    - the .pt is written ONLY if the tar was consumed without an exception;
      on a mid-shard exception partial rows are dropped and the failure is
      appended to <output_dir>/failed_shards.txt;
    - rows_written must equal expected_rows. Mismatch: --v2 renames the .pt
      to .pt.partial (enforcing); legacy mode warns + records only (pass/fail
      behavior unchanged).

    Returns (saved: bool, failed: bool, rows: int).
    """
    batch_size = BATCH_SIZE if batch_size is None else batch_size
    num_workers = NUM_WORKERS if num_workers is None else num_workers
    if shard_name is None:
        shard_name = os.path.basename(shard_path).replace(".tar", "")
    out_path = os.path.join(output_dir, f"{shard_name}.pt")

    if schema == SCHEMA_SINGLE:
        dataset = (
            wds.WebDataset([shard_path], shardshuffle=False, empty_check=False, handler=wds.warn_and_continue)
            .decode("pil", handler=wds.warn_and_continue)
            .to_tuple("img.jpg", "meta.json", "__key__", handler=wds.warn_and_continue)
            .map(decode_sample_single)
        )
        collate = collate_single_fn
        loader_batch = batch_size * 2          # same 2N images/forward as pair mode
    else:
        dataset = (
            wds.WebDataset([shard_path], shardshuffle=False, empty_check=False, handler=wds.warn_and_continue)
            .decode("pil", handler=wds.warn_and_continue)
            .to_tuple("img1.jpg", "img2.jpg", "meta.json", "__key__", handler=wds.warn_and_continue)
            .map(decode_sample)
        )
        collate = collate_fn
        loader_batch = batch_size

    dl_kwargs = dict(
        batch_size=loader_batch,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 4
    dataloader = torch.utils.data.DataLoader(dataset, **dl_kwargs)

    shard_embeddings = []
    shard_coords = []
    shard_keys = []
    shard_types = []
    shard_samples = 0

    try:
        for batch_idx, (imgs, coords, skeys, stypes) in enumerate(dataloader):
            if patch_ctx is not None:
                emb, pa, pfull = embed_batch(imgs, skeys, stypes)   # patch-aware forward
                patch_ctx.add(pa, skeys, stypes, pfull)
            else:
                emb = embed_batch(imgs)               # [2*B, D] on CPU

            shard_embeddings.append(emb)              # bfloat16 (model dtype)
            shard_coords.append(coords)               # float32
            shard_keys.extend(skeys)
            shard_types.extend(stypes)
            shard_samples += imgs.size(0)

            if (batch_idx + 1) % 10 == 0:
                logger.info(f"  Batch {batch_idx+1}: {shard_samples} images processed")
                log_vram("Mid-shard")
    except Exception as e:
        # D16 full-consumption contract: NEVER save partial rows.
        logger.warning(f"  Error mid-shard {shard_name} (partial rows NOT saved): {e}")
        record_failed_shard(output_dir, shard_name,
                            f"mid-shard exception ({type(e).__name__}: {e}); partial rows not saved")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False, True, 0

    if not shard_embeddings:
        if v2_mode:
            record_failed_shard(output_dir, shard_name,
                                f"no rows extracted (expected_rows={expected_rows})")
            return False, True, 0
        logger.warning(f"  No valid samples in {shard_name}, skipping.")
        return False, False, 0

    # Concatenate and save (atomic on Linux — no corrupt files on kill)
    all_emb = torch.cat(shard_embeddings, dim=0)       # [N, 4096] bfloat16
    all_coords = torch.cat(shard_coords, dim=0)        # [N, 2]    float32
    assert all_emb.shape[0] == all_coords.shape[0] == len(shard_keys) == len(shard_types)

    torch.save({"embeddings": all_emb, "coords": all_coords,
                "sample_keys": shard_keys, "image_type": shard_types}, out_path + ".tmp")
    os.rename(out_path + ".tmp", out_path)

    rows = all_emb.shape[0]
    if expected_rows is not None and rows != expected_rows:
        if v2_mode:
            os.rename(out_path, out_path + ".partial")
            _drop_fingerprint(output_dir, shard_name)   # never let a sidecar certify a partial
            record_failed_shard(output_dir, shard_name,
                                f"row-count reconciliation FAILED: rows={rows} "
                                f"expected={expected_rows} ({reconcile_detail}); "
                                f"kept as .pt.partial")
            logger.error(f"  [reconcile] {shard_name}: rows={rows} != expected={expected_rows} "
                         f"— renamed to .pt.partial (--v2 enforcing)")
            return False, True, rows
        record_failed_shard(output_dir, shard_name,
                            f"WARN-ONLY row-count mismatch (legacy mode): rows={rows} "
                            f"expected={expected_rows}")
        logger.warning(f"  [reconcile] {shard_name}: rows={rows} != expected={expected_rows} "
                       f"(warning-only in legacy mode)")
        _write_patch_sidecars(patch_ctx, output_dir, shard_name)
        return True, False, rows
    if expected_rows is None and v2_mode:
        # defensive: --v2 excludes unscannable tars up front, but never certify blind
        os.rename(out_path, out_path + ".partial")
        _drop_fingerprint(output_dir, shard_name)
        record_failed_shard(output_dir, shard_name,
                            "reconciliation impossible (tar scan failed); kept as .pt.partial")
        return False, True, rows
    # Pin the SOURCE TAR's content to this .pt, AFTER the rename so it describes the published
    # file. Without this, re-cropping a tar in place (the lens-undistortion rework) would leave the
    # .pt in place, the resume glob would skip the shard, and we would ship stale distorted
    # embeddings while printing DRAINED. See the fingerprint block above.
    if shard_path:
        # complete_pairs is a PAIR-schema concept; single-frame sidecars record null
        # (their expectation is n_img_meta and lives in expected_rows).
        expected_pairs = (expected_rows // 2
                          if (expected_rows is not None and schema == SCHEMA_PAIR) else None)
        try:
            write_fingerprint(output_dir, shard_name, shard_path, rows, expected_rows,
                              expected_pairs)
        except Exception as e:                                            # noqa: BLE001
            # A missing fingerprint means the NEXT run re-extracts this shard (verdict 'missing').
            # That is wasted GPU, never wrong data — so warn, do not fail the shard.
            logger.warning(f"  [fingerprint] {shard_name}: could not write sidecar "
                           f"({type(e).__name__}: {e}) — the next pass will RE-EXTRACT this shard")
    _write_patch_sidecars(patch_ctx, output_dir, shard_name)
    return True, False, rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="DINOv3 ViT-7B16 embedding extractor "
                    "(v1-compatible defaults; --v2 for the audited provenance mode)")
    ap.add_argument("--shard-dir", action="append", dest="shard_dirs", metavar="DIR", default=None,
                    help="explicit allow-listed shard directory (repeatable, scanned "
                         "non-recursively); when given, the default shards dir is NOT used. "
                         "REQUIRED with --v2.")
    ap.add_argument("--output-dir", default=None, metavar="DIR",
                    help=f"output directory for per-shard .pt files (default: {OUTPUT_DIR}). "
                         "REQUIRED with --v2.")
    ap.add_argument("--v2", action="store_true",
                    help="v2 provenance mode (D16): requires --shard-dir + --output-dir, refuses "
                         "dataset-* tars and canonical v1 output dirs, writes a run manifest, "
                         "and enforces tar-vs-.pt row-count reconciliation.")
    ap.add_argument("--expansion", action="store_true",
                    help="single-frame (WS-C expansion) mode: samples are ONE '<key>.img.jpg' "
                         "member -> ONE row with image_type 'img', reconciled as "
                         "rows == n_img_meta (unique keys with BOTH img.jpg AND meta.json — "
                         "this extractor's to_tuple drops meta-less samples, review C9; NOT "
                         "the 2*complete_pairs pair invariant). REQUIRES --v2. This is a "
                         "DECLARATION: every allow-listed tar is independently classified "
                         "from its namelist and any disagreement (single tar without "
                         "--expansion, pair tar with it, or a mixed / ambiguous allow-list) "
                         "is a hard error.")
    # --- performance knobs (opt-in; omitting all of them = v1 behavior) ---
    ap.add_argument("--batch-size", type=int, default=None, metavar="N",
                    help=f"pairs per batch; 2N images per forward (default {BATCH_SIZE}, "
                         f"env EXTRACT_BATCH_SIZE). Measured: no throughput gain above 48 "
                         f"once --compile is on; >=64 OOMs without it.")
    ap.add_argument("--num-workers", type=int, default=None, metavar="N",
                    help=f"DataLoader decode workers (default {NUM_WORKERS}, env "
                         f"EXTRACT_NUM_WORKERS). NB webdataset hands a single-tar shard "
                         f"list to ONE worker, so this does not parallelize within a shard.")
    ap.add_argument("--compile", nargs="?", const="default", default=None, metavar="MODE",
                    help="torch.compile the backbone (RECOMMENDED: ~+22%% throughput and "
                         "~7.5 GB LESS peak VRAM than eager; min cosine 0.99988 vs eager). "
                         "Bare --compile uses inductor's default mode; pass a MODE such as "
                         "max-autotune-no-cudagraphs for ~+2%% more at a longer compile. "
                         "Env EXTRACT_COMPILE. Avoid CUDA-graph modes (reduce-overhead): "
                         "no benefit at ~8 s/forward and they inflate VRAM.")
    ap.add_argument("--channels-last", action="store_true", default=None,
                    help="feed NHWC (env EXTRACT_CHANNELS_LAST=1). Measured NO gain on this "
                         "ViT (12.1 vs 12.2 img/s) — only the patch-embed conv is affected. "
                         "Exposed for completeness; not recommended.")
    return ap


def validate_cli(args, parser):
    if args.v2:
        if not args.shard_dirs:
            parser.error("--v2 requires at least one --shard-dir")
        if not args.output_dir:
            parser.error("--v2 requires --output-dir")
        v2_check_output_dir(args.output_dir)
    if args.expansion and not args.v2:
        parser.error("--expansion requires --v2: expansion tars are v2-era and are "
                     "processable ONLY under the full v2 guard set (review C8). Legacy "
                     "mode exists for a deliberate v1-tar control run, and v1 tars are "
                     "always img1/img2 pair tars.")
    return args


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------
@torch.inference_mode()
def main(args=None):
    v2_mode = bool(args and args.v2)
    # --expansion declares the SINGLE-frame WS-C schema for the whole run
    # (validate_cli enforces that it implies --v2). One schema per run: every
    # tar's namelist must agree with the declaration before any decode.
    expansion = bool(args and getattr(args, "expansion", False))
    schema = SCHEMA_SINGLE if expansion else SCHEMA_PAIR
    output_dir = os.path.realpath(args.output_dir) if (args and args.output_dir) else OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Resolve the opt-in perf knobs (CLI > env > v1 default) ----
    def _knob(attr, fallback):
        v = getattr(args, attr, None) if args else None
        return fallback if v is None else v

    batch_size = _knob("batch_size", BATCH_SIZE)
    num_workers = _knob("num_workers", NUM_WORKERS)
    compile_mode = _knob("compile", COMPILE_MODE)
    channels_last = bool(_knob("channels_last", CHANNELS_LAST))
    images_per_fwd = batch_size * 2
    if (batch_size, num_workers, compile_mode, channels_last) != (48, 16, None, False):
        logger.info(f"[perf] batch_size={batch_size} ({images_per_fwd} img/forward) "
                    f"num_workers={num_workers} compile={compile_mode or 'off'} "
                    f"channels_last={channels_last}")

    # ---- Enumerate shards (explicit allow-list when --shard-dir; legacy glob otherwise) ----
    # shard_map: {name: path}. `name` is the resume/output key: the tar basename
    # in legacy mode, the parent-prefixed v2_shard_key in --v2 (review C7).
    if args and args.shard_dirs:
        shard_map = enumerate_explicit_shard_dirs(args.shard_dirs, v2_mode,
                                                  legacy_pattern="dataset-*.tar")
        logger.info(f"Found {len(shard_map)} shards in {len(args.shard_dirs)} allow-listed dir(s)")
    else:
        shard_map = {os.path.basename(p): p
                     for p in sorted(glob.glob(os.path.join(SHARDS_DIR, "dataset-*.tar")))}
        logger.info(f"Found {len(shard_map)} shards in {SHARDS_DIR}")

    # An empty shard set is a CONFIGURATION ERROR, never a completed run: the pre-2026-07-15
    # code globbed a dangling symlink path, logged "Found 0 shards", and exited rc=0 as if the
    # extraction had succeeded (audit-class silent no-op). Refuse instead.
    if not shard_map:
        raise SystemExit(
            f"REFUSED: 0 shards found in "
            f"{args.shard_dirs if (args and args.shard_dirs) else SHARDS_DIR!r} — nothing to "
            f"extract. A run that finds no input is a misconfiguration, not a success.")

    # ---- Identify already-completed shards for resumption (keyed by NAME, so
    # dual-FOV twins resume independently in --v2) ----
    #
    # A shard counts DONE only if its .pt exists AND its content fingerprint still matches the tar
    # on disk (audit V2-07). A .pt whose tar was re-cropped since (the lens-undistortion rework) is
    # STALE: delete it and re-extract, per the standing "redo them if they are partial" rule. In
    # --v2 a .pt with NO sidecar (extracted before this fix, or by a crashed write) is also treated
    # as stale and re-verified rather than trusted blind. Legacy mode keeps the pure .pt-exists rule
    # so a bare v1 re-run is byte-identical.
    have_pt = set()
    for f in glob.glob(os.path.join(output_dir, "*.pt")):
        have_pt.add(os.path.basename(f)[:-3] + ".tar")     # <stem>.pt -> <stem>.tar (the map key)

    completed, n_restale, n_backfill = set(), 0, 0
    for name in have_pt:
        if name not in shard_map:
            completed.add(name)                # tar no longer offered this run; leave its .pt alone
            continue
        if not v2_mode:
            completed.add(name)
            continue
        verdict, detail = fingerprint_verdict(output_dir, name, shard_map[name])
        if verdict == "ok":
            completed.add(name)
        elif verdict == "changed":
            # The tar was re-cropped since extraction (the lens-undistortion rework). The .pt is
            # STALE — quarantine it and re-extract. This is what makes undistortion self-healing.
            stem = name[:-4]
            stale_pt = os.path.join(output_dir, stem + ".pt")
            try:
                os.replace(stale_pt, stale_pt + ".stale")
            except OSError:
                pass
            _drop_fingerprint(output_dir, name)
            record_failed_shard(output_dir, name,
                                f"RE-EXTRACT: tar content changed since extraction ({detail}); "
                                f"old .pt -> .pt.stale")
            logger.warning(f"  [resume] {name}: {detail} — RE-EXTRACTING (old .pt -> .pt.stale)")
            n_restale += 1
        else:
            # 'missing' sidecar: a .pt from before this fix, or a save whose sidecar write failed.
            # A v2 .pt (not .pt.partial) already passed row-count reconciliation, so it is VALID —
            # BACKFILL its fingerprint against the current tar instead of wasting GPU re-extracting
            # a good shard. We derive rows from the .pt-exists invariant (rows == 2*complete_pairs in
            # v2 enforcing mode) and confirm against the .pt's real row count, so a backfill can
            # never certify a shard whose bytes disagree with its tar.
            keep = _backfill_missing_sidecar(output_dir, name, shard_map[name],
                                             schema=schema)
            if keep:
                completed.add(name)
                n_backfill += 1
            else:
                n_restale += 1                 # backfill refused -> re-extract (already quarantined)

    remaining = [(name, path) for name, path in sorted(shard_map.items())
                 if name not in completed]
    logger.info(f"Already completed: {len(completed)} | Remaining: {len(remaining)}"
                + (f" | fingerprints backfilled: {n_backfill}" if n_backfill else "")
                + (f" | stale re-queued: {n_restale}" if n_restale else ""))

    # ---- Layered patch-token persistence (v2 WS-E; PATCH_TOKENS env gate;
    # DEFAULT ON in --v2, OFF in legacy — v1 byte-behavior unchanged) ----
    patch_cfg = ptl.resolve_config(v2_mode)
    patch_rt = ptl.build_runtime(
        patch_cfg, dim_in=4096, output_dir=output_dir,
        backbone="7b_v2" if v2_mode else "7b",
        token_source="dinov3_vit7b16 final-norm patch tokens (x_norm_patchtokens; "
                     "CLS + register tokens excluded) @518, grid 32x32",
        log=logger.info)
    if patch_rt is not None and completed:
        n_holes = sum(1 for name in completed if name in shard_map and not os.path.exists(
            ptl.layer_a_path(output_dir, name[:-4])))
        if n_holes:
            logger.warning(f"[patch] {n_holes} completed shard(s) lack a Layer A sidecar "
                           f"(extracted before patch persistence). They are NOT re-forwarded "
                           f"by this pass; quarantine their .pt (-> .pt.stale) to backfill.")

    if v2_mode:
        write_run_manifest(
            output_dir=output_dir, args=args, shard_dirs=args.shard_dirs,
            tar_basenames=sorted(shard_map),
            model_id=f"{HUB_REPO}/{HUB_MODEL}", weights_path=WEIGHTS_PATH,
            dtype_policy="weights bf16; forward bf16 (no autocast); L2-normalized output; "
                         "embeddings stored bf16, coords f32"
                         + (f"; torch.compile(mode={compile_mode}, dynamic=False) with "
                            f"tail-batch zero-padding (pad rows dropped pre-normalize)"
                            if compile_mode else "")
                         + ("; channels_last input" if channels_last else ""),
            extra={"batch_size": batch_size, "num_workers": num_workers,
                   "images_per_forward": images_per_fwd, "compile_mode": compile_mode,
                   "channels_last": channels_last, "target_size": TARGET_SIZE,
                   "schema_mode": schema,
                   "rows_per_sample": ROWS_PER_SAMPLE[schema],
                   "sample_members": ([SINGLE_MEMBER, "meta.json"] if expansion
                                      else [PAIR_MEMBER_1, PAIR_MEMBER_2, "meta.json"]),
                   "image_types": ([SINGLE_IMAGE_TYPE] if expansion
                                   else list(PAIR_IMAGE_TYPES)),
                   "reconciliation_invariant": (
                       "rows == n_img_meta (C9: this extractor's to_tuple drops "
                       "meta-less samples)" if expansion
                       else "rows == 2 * complete_pairs"),
                   "row_order": ("one row per sample (image_type='img')" if expansion
                                 else "per-batch blocked (img1 half then img2 half)"),
                   "schema_declared_and_measured": (
                       "--expansion declares the schema; every tar's namelist is "
                       "checked against it and any disagreement is a hard error "
                       "(review C10 + inverse)."),
                   "patch_tokens": patch_cfg.note()})

    if not remaining:
        logger.info("All shards processed. Nothing to do.")
        return 0

    # ---- Model setup ----
    logger.info(f"Loading {HUB_MODEL} backbone (pretrained=False)...")
    model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=False)

    logger.info(f"Injecting weights from: {WEIGHTS_PATH}")
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    model = model.to(dtype=torch.bfloat16, device=device).eval()
    log_vram("After model load")

    forward = model
    forward_tokens = None
    if patch_rt is not None:
        # ONE forward serves both products: forward_features' final-norm dict
        # carries the CLS (the hub forward returns it through an Identity head)
        # AND the patch-token grid. x_norm_patchtokens EXCLUDES the CLS and the
        # register/storage tokens by construction — exactly the Layer A source.
        def _fwd_cls_tokens(x):
            ret = model.forward_features(x)
            if "x_norm_clstoken" not in ret or "x_norm_patchtokens" not in ret:
                raise RuntimeError(
                    f"forward_features keys {sorted(ret)} lack x_norm_clstoken/"
                    f"x_norm_patchtokens — the DINOv3 feature API changed; update the "
                    f"patch-token readout before extracting.")
            return ret["x_norm_clstoken"], ret["x_norm_patchtokens"]
        forward_tokens = _fwd_cls_tokens
    if compile_mode:
        # Default mode = NO CUDA Graphs: measured +22% throughput AND ~7.5 GB less
        # peak VRAM than eager. The first batch pays the compile (~25 s default,
        # ~95 s max-autotune), amortized over the whole run.
        ckw = {} if compile_mode == "default" else {"mode": compile_mode}
        logger.info(f"torch.compile(mode={compile_mode}, dynamic=False) — "
                    f"the first batch pays the compile cost")
        if forward_tokens is not None:
            forward_tokens = torch.compile(_fwd_cls_tokens, dynamic=False, **ckw)
        else:
            forward = torch.compile(model, dynamic=False, **ckw)
    log_vram("Model ready")

    def embed_batch(imgs):
        n = imgs.shape[0]
        imgs = imgs.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        if channels_last:
            imgs = imgs.contiguous(memory_format=torch.channels_last)
        if compile_mode and n < images_per_fwd:
            # A shard's final batch is short. Under dynamic=False that shape would
            # re-trace once PER SHARD (~25 s x ~1k shards ≈ 7 h). Pad back to the
            # compiled width and drop the pad rows before normalize: ViT rows are
            # independent, verified padded-vs-unpadded min cosine 1.0000007.
            imgs = torch.cat(
                [imgs, imgs.new_zeros(images_per_fwd - n, *imgs.shape[1:])], dim=0)
            emb = forward(imgs)[:n]                     # [n, 4096]
        else:
            # Forward pass — CLS token extraction
            emb = forward(imgs)                          # [2*B, 4096]
        return F.normalize(emb, p=2, dim=-1).cpu()

    def embed_batch_tokens(imgs, sample_keys, image_types):
        """Patch-aware twin of embed_batch: ONE forward -> (emb, layerA, layerB).

        The CLS embedding follows the identical dtype/normalize/pad policy as
        embed_batch (bf16 forward, bf16 L2-normalize, pad rows dropped). Pool +
        projection run ON the GPU (patch_token_layers.batch_products) so only
        16x256 fp16 rows (+ any Layer B members) cross to the CPU.
        """
        n = imgs.shape[0]
        imgs = imgs.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        if channels_last:
            imgs = imgs.contiguous(memory_format=torch.channels_last)
        if compile_mode and n < images_per_fwd:
            imgs = torch.cat(
                [imgs, imgs.new_zeros(images_per_fwd - n, *imgs.shape[1:])], dim=0)
        cls, tokens = forward_tokens(imgs)               # [N',4096], [N',1024,4096]
        emb = F.normalize(cls[:n], p=2, dim=-1).cpu()
        pa, pfull = patch_rt.batch_products(tokens[:n], sample_keys, image_types)
        del tokens
        return emb, pa, pfull

    # ---- Process each shard individually ----
    total_start = time.time()
    n_failed = 0

    for shard_idx, (shard_tar, shard_path) in enumerate(remaining):
        shard_name = shard_tar[:-4] if shard_tar.endswith(".tar") else shard_tar

        logger.info(f"\n{'='*60}")
        logger.info(f"[{shard_idx+1}/{len(remaining)}] Processing: {shard_name}")
        log_vram("Shard start")
        shard_start = time.time()

        # D16 row-count reconciliation pre-scan (tar headers only, no extraction)
        scan = scan_tar_complete_pairs(shard_path)
        if scan is None:
            expected_rows, reconcile_detail = None, ""
            if v2_mode:
                record_failed_shard(output_dir, shard_name,
                                    "tar namelist scan failed — shard skipped in --v2 mode")
                n_failed += 1
                continue
        else:
            if v2_mode:
                if expansion:
                    # C10-inverse (+ ambiguous/unrecognized): the declared SINGLE
                    # schema must match the namelist — a pair tar here is a hard
                    # error before any decode.
                    v2_check_declared_schema(shard_path, scan, True)
                else:
                    # original C10, byte-identical pair behavior (the guard is
                    # relaxed ONLY under --expansion, where the branch above
                    # owns the schema check).
                    v2_check_pair_schema(shard_path, scan.n_img1, scan.n_jpg)
            expected_rows = expected_rows_for(shard_path, scan, schema)
            reconcile_detail = (f"schema=single, n_img_meta={scan.n_img_meta}"
                                if expansion else f"complete_pairs={scan.complete}")

        patch_ctx = patch_rt.new_collector() if patch_rt is not None else None
        saved, failed, rows = process_shard(
            embed_batch_tokens if patch_rt is not None else embed_batch,
            shard_path, output_dir, expected_rows, v2_mode,
            batch_size=batch_size, num_workers=num_workers,
            shard_name=shard_name, patch_ctx=patch_ctx,
            schema=schema, reconcile_detail=reconcile_detail)
        if failed:
            n_failed += 1
        if saved:
            elapsed = time.time() - shard_start
            rate = rows / elapsed if elapsed > 0 else 0
            logger.info(f"  Saved {shard_name}.pt — {rows} embeddings, "
                        f"{elapsed:.1f}s ({rate:.0f} img/s)")
        log_vram("Shard end")
        torch.cuda.empty_cache()

    total_elapsed = time.time() - total_start
    logger.info(f"\n{'='*60}")
    if n_failed:
        logger.error(f"EXTRACTION FINISHED WITH FAILURES — {n_failed} shards failed; "
                     f"see {os.path.join(output_dir, FAILED_SHARDS_FILENAME)}")
        logger.info(f"Output directory: {output_dir}")
        return 1
    logger.info(f"EXTRACTION COMPLETE — {len(remaining)} shards in {total_elapsed/60:.1f} minutes")
    logger.info(f"Output directory: {output_dir}")
    return 0

if __name__ == "__main__":
    _parser = build_arg_parser()
    _args = validate_cli(_parser.parse_args(), _parser)
    sys.exit(main(_args) or 0)
