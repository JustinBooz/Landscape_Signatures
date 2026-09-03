"""
V-JEPA 2.1 ViT-G/16 @ 384px Embedding Extraction  (third backbone)
===================================================================
Extracts 1664-D visual embeddings from the WebDataset .tar shards using the
frozen V-JEPA 2.1 target_encoder — a DIFFERENT representation FAMILY from
DINOv3 (JEPA latent prediction vs DINO self-distillation). If the raw V-JEPA
manifold is ALSO a continuum, the continuum finding is representation-general.

MODEL. app/vjepa_2_1 ``vit_gigantic_xformers`` (embed_dim 1664, depth 48,
heads 26, mlp 64/13, patch 16, tubelet 2, RoPE), built from the vjepa2_1 branch
in tools/vjepa2_repo, weights = the slimmed encoder-only checkpoint
(models/weights/vjepa2_1_vitG_384_encoder.pt — produced + strict-load-verified
by scripts/one_off/slim_vjepa21_checkpoint.py).

IMAGE PROTOCOL (native image path — what 2.1 ADDED, the user's choice).
V-JEPA 2.1 introduced an image modality: input (B,3,1,384,384) with T == 1
trips ``check_temporal_dim`` → ``patch_embed_img`` + ``img_mod_embed`` (the
image-specific patch embed + modality token), yielding 576 tokens. We mean-pool
the final-norm tokens → 1664-D → L2-normalize. (The official IN1K eval instead
replicates the image to an 18-frame *video* clip through the VIDEO path — ~9×
the compute and a different modality; ``--smoke`` quantifies the gap.)

PREPROCESSING mirrors the official image eval (evals/image_classification_frozen
/eval.py make_transforms, eval branch): resize shortest side → 438 (=384·256/224),
center-crop 384, ImageNet mean/std. JPEG draft decode (1/4-res DCT) for speed on
the 13.4 MP frames, as in the vith extractor.

OUTPUT (per tar, atomic, pair-interleaved like the vith extractor so the
(stem, sample_key, image_type) join to vith is exact):
  training_data_vjepa2/{stem}.pt =
    {embeddings[N,1664] bf16, coords[N,2] f32, sample_keys[N], image_type[N]}

Resumable: skips a tar whose .pt already exists. Drive-aware: processes every
shard currently mounted; re-run after mounting more drives (the chain driver
does this on a webhook prompt).

v2 provenance contract (v2/DECISIONS_2026-07-15.md D16; audit V2-02 / V2-07)
-----------------------------------------------------------------------------
THIS EXTRACTOR IS EXPLICITLY IN SCOPE FOR THE v2 EDITS (it was omitted from
the original v2 plan's edit enumeration — that omission was the bug: this
script is doubly v1-locked, by the ``dataset-*`` basename filter inside
``discover_shards`` AND by ``target_stems()`` deriving its work list from the
v1 7B/vith output dirs). For a v2 extraction it REQUIRES the explicit flags:

  --v2 --shard-dir DIR [--shard-dir DIR ...] --output-dir DIR

- ``--shard-dir`` (repeatable): explicit allow-list of directories scanned
  (non-recursively) for tars. When given, the recursive /media/jubooz/* walk
  is NOT used (the recursive walk exists ONLY in legacy default mode). In
  --v2 mode, tar basenames matching ``dataset-*`` are REFUSED with a hard
  error listing the offenders — only ``corrected-*`` / ``expansion-*`` are
  accepted — and the target set is the allow-listed tars themselves
  (``target_stems()`` is NOT consulted).
- ``--output-dir``: destination for the per-shard .pt files. REQUIRED with
  --v2, where it is REFUSED if it realpath-resolves to any canonical v1
  output dir (training_data_7b / training_data_vith16plus /
  training_data_vjepa2).
- ``--v2`` also writes a run-manifest JSON (processing_run provenance stub:
  script, args, shard dirs, glob result count, model id, dtype/autocast
  policy, torch/CUDA versions) into the output dir at start.
- Full-consumption saves (ALL modes): a shard's .pt is written ONLY if its
  tar was proven fully consumed; on a mid-chunk exception, shards whose row
  counts do not exactly match the tar namelist are NOT saved — each is
  appended (with the exception summary) to ``<output-dir>/failed_shards.txt``
  and processing continues. Final summary reports failures; exit code is
  nonzero if any shard failed.
- Row-count reconciliation (ALL modes): before each chunk, a fast tarfile
  namelist scan resolves the expected ROWS per tar — ``2 * complete_pairs``
  for a PAIR tar (unique keys with BOTH ``<key>.img1.jpg`` and
  ``<key>.img2.jpg``), or ``n_img_members`` for an ``--expansion`` SINGLE-frame
  tar (the pair invariant is WRONG there). meta.json is NOT required in either
  schema: this extractor's decode defaults it to ``b"{}"`` and keeps the sample
  (review C9). rows_written must equal the expected rows. Mismatch: --v2
  renames the .pt to .pt.partial and records it (enforcing); legacy mode is
  a warning-only report.
- Dual-FOV disambiguation (review C7): in --v2 the .pt stem / resume key is
  ``<parent-dir>__<tar-basename>`` — the corrected fov90/fov72 tars share
  basenames (the FOV variant lives only in the directory name), so a
  basename-keyed resume would silently skip one variant as 'done'. Allow-lists
  whose tars still collide after this rule are REFUSED. Legacy --shard-dir
  (no --v2) REFUSES corrected-*/expansion-* tars outright (review C8): they
  are processable ONLY under the full v2 guard set.
- Schema declaration guard (review C10, EXTENDED for WS-C): in --v2 every tar
  is classified from its namelist and must match the DECLARED mode. Without
  ``--expansion`` a single-frame tar is a hard error (the original C10); with
  ``--expansion`` a pair tar is a hard error (C10-inverse); an ambiguous or
  unrecognized .jpg schema is a hard error either way. See ``--expansion``.

--expansion — the WS-C single-frame mode (v2/WSC_SCRAPE_SPEC.md)
-----------------------------------------------------------------
The WS-C expansion is ~6.6M SINGLE frames (Policy B pool 6,617,232) written as
one ``<key>.img.jpg`` member per sample — NOT the img1/img2 pair samples this
extractor was hard-wired to. Without this mode >50% of the v2 corpus cannot be
embedded at all.

  pair sample:       <key>.img1.jpg  <key>.img2.jpg  [<key>.meta.json]  -> 2 rows
  expansion sample:  <key>.img.jpg                   [<key>.meta.json]  -> 1 row
                     image_type is the single literal "img"

MODE = DECLARED BY --expansion, MEASURED FROM THE NAMELIST, AND THE TWO MUST
AGREE. The namelist is the classifier; ``--expansion`` is a required declaration
cross-checked against it, per tar, before any decode. Flag alone would let a
typo decode a member that does not exist; namelist alone would let the run's
semantics silently follow the data, which D16 forbids (the operator's allow-list
is the declared target set). Requiring agreement makes a mis-inference a hard
error in BOTH directions instead of a silently wrong row count. A run is
homogeneous by construction (the decode fn is bound once per loader), so a mixed
allow-list is refused rather than half-decoded.

RECONCILIATION IS PER-SCHEMA:
  pair tars       rows == 2 * complete_pairs
  expansion tars  rows == n_img_members   (duplicate keys -> hard error)

``--expansion`` requires ``--v2`` (expansion tars are v2-era; legacy mode is a
deliberate v1-tar control run and v1 tars are always pair tars).

With NO new flags passed, behavior is byte-identical to v1 for the
embeddings/coords outputs (same recursive discovery, same dataset-* filter,
same v1 target stems, same model/preprocessing code).

Layered PATCH-TOKEN persistence (v2 WS-E; spec: PATCH_TOKENS.md): env
PATCH_TOKENS gates it, DEFAULT ON in --v2, OFF in legacy. Layer A (ALL rows):
the final image-path token grid (24x24 = 576 tokens @384) pooled to 4x4 equal
blocks, fixed-seed sparse-projected to 256-D, fp16 -> <stem>.patch16x256.pt
sidecar, rows aligned 1:1 with the embedding rows. Layer B (full 576-token
grid at 256-D) only for uids listed in PATCH_FULL_SAMPLE ->
<stem>.patchfull256.pt. The embedding bytes are identical either way (same
tensor + op order in embed_image_path_tokens).

Usage:
  conda run -n baukultur_vpr python scripts/archive_ingestion/extract_vjepa2_embeddings.py
  ... --smoke 2000      # native-vs-18frame agreement + throughput, no writes
  ... --list-missing    # how many target stems still lack a .pt
  ... --v2 --shard-dir /path/to/corrected_tars --output-dir /path/to/v2_out
  ... --v2 --expansion --shard-dir /path/to/expansion_tars --output-dir /path/to/v2_out
"""

import argparse
import glob
import io
import json
import logging
import os
import sys
import tarfile
import time
from collections import defaultdict

import numpy as np
import torch
import torch.multiprocessing as mp
import webdataset as wds
from PIL import Image
from pyproj import Transformer
from torchvision.transforms import v2 as T

try:
    mp.set_start_method("spawn", force=True)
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

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- repo + model ----------------------------------------------------------
REPO = "/home/jubooz/landscape_signatures/tools/vjepa2_repo"
sys.path.insert(0, REPO)
WEIGHTS = "/home/jubooz/landscape_signatures/models/weights/vjepa2_1_vitG_384_encoder.pt"
OUTPUT_DIR = "/home/jubooz/landscape_signatures/training_data_vjepa2"
EXPECTED_DIM = 1664
CROP = 384
RESIZE_SHORT = int(CROP * 256 / 224)   # 438 — official eval ratio

SHARD_ROOTS = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/DISK_1/shards",
    "/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]
BATCH = int(os.environ.get("VJEPA_BATCH", "64"))         # PAIRS per step (×2 images)
WORKERS = int(os.environ.get("VJEPA_WORKERS", "12"))     # decode workers (capped: share CPU w/ heavy chain)
PREFETCH = int(os.environ.get("VJEPA_PREFETCH", "6"))
CHUNK = int(os.environ.get("VJEPA_CHUNK", "40"))         # shards per multi-shard chunk
COMPILE = os.environ.get("VJEPA_COMPILE", "1") == "1"    # ON by default — the giant is compute-bound
COMPILE_MODE = os.environ.get("VJEPA_COMPILE_MODE", "reduce-overhead")  # CUDA graphs (fixed shape)
NFRAMES_VIDEO = 18                                        # the official image-as-video protocol

MIN_E, MAX_E = 2400000.0, 2900000.0
MIN_N, MAX_N = 1000000.0, 1350000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("extract_vjepa2_embeddings.log")])
logger = logging.getLogger(__name__)
_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)

# CLI-resolved runtime config (set in __main__; defaults = legacy v1 behavior).
_CLI_SHARD_DIRS = None
_CLI_V2 = False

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
# meta.json is optional in BOTH (review C9). These suffixes are the schema
# contract the expansion writer must honor; nothing else infers them.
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
                 extractor's C9 rule (img1+img2 here; the 7B extractor also
                 requires meta.json, because its to_tuple drops meta-less samples)
    n_img1       .img1.jpg members         } feed the schema classifier
    n_jpg        ALL .jpg members          }
    n_img        .img.jpg members          (expansion frames)
    n_img_keys   UNIQUE keys with an .img.jpg member
    n_img_meta   unique keys with BOTH .img.jpg AND .meta.json — the expansion
                 analogue of `complete`. Counted by every extractor so the field
                 set stays identical; USED only by extractors whose decode drops
                 meta-less samples (the 7B one). Here, C9 keeps them.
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

    Row-semantics invariant (review C9): this extractor's decode path defaults
    a missing meta.json to b"{}" and KEEPS the sample (coords fall back to
    lat/lon=0.0), so a 'complete' PAIR sample requires ONLY <key>.img1.jpg +
    <key>.img2.jpg, and every <key>.img.jpg is one expansion row — meta.json is
    deliberately NOT required in either schema (unlike the 7B extractor, whose
    to_tuple drops meta-less samples).

    Returns a TarScan (see the class) or None if the tar cannot be scanned. It
    counts BOTH schemas unconditionally: the counts are what classify_tar_schema
    then cross-checks against the declared mode, so a scan never assumes which
    schema it is looking at."""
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
    # `complete` omits meta.json ON PURPOSE (C9: this extractor keeps meta-less
    # samples). n_img_meta is counted anyway so the TarScan field set is
    # identical across extractors — the 7B one, whose to_tuple DOES drop
    # meta-less samples, reconciles against it.
    return TarScan(complete=len(k1 & k2), n_img1=len(k1), n_jpg=n_jpg,
                   n_img=n_img, n_img_keys=len(kimg), n_img_meta=len(kimg & km))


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
    loader), so this also refuses a MIXED allow-list: the first tar of the
    wrong schema exits, naming itself.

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
        f"invariant (rows == n_img, not 2 * complete_pairs). Drop --expansion, or drop "
        f"this tar from the allow-list.")


def expected_rows_for(tar_path, scan, schema):
    """Rows the tar MUST yield, per schema (D16 reconciliation).

    pair    2 * complete_pairs   (unique keys with BOTH img1 and img2)
    single  n_img_members        — the pair invariant is WRONG here; there are
                                   no pairs to double, and every <key>.img.jpg
                                   is exactly one row.

    C9 — the expectation must match THIS extractor's decode, not a neighbour's.
    Here a meta-less sample is KEPT (coords fall back to lat/lon = 0.0), so
    every .img.jpg member is a row and the count is n_img, NOT n_img_meta. The
    7B extractor's to_tuple DROPS meta-less samples, so its patch reconciles
    against n_img_meta instead — same class, deliberately different constant.
    (A meta-less expansion frame therefore lands here with coords (0,0), which
    is outside CH: the WS-C writer contract should guarantee meta.json per
    sample; this extractor does not silently correct for it.)

    Duplicate expansion sample keys (n_img_members != n_img_keys) make the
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
        return scan.n_img
    return 2 * scan.complete


def record_failed_shard(output_dir, shard_name, reason):
    """Append one line per failure/warning to <output_dir>/failed_shards.txt."""
    os.makedirs(output_dir, exist_ok=True)
    reason = " ".join(str(reason).split())
    with open(os.path.join(output_dir, FAILED_SHARDS_FILENAME), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{shard_name}\t{reason}\n")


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


def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    return (2.0 * (e - MIN_E) / (MAX_E - MIN_E) - 1.0,
            2.0 * (n - MIN_N) / (MAX_N - MIN_N) - 1.0)


def fast_draft_transform(img_bytes: bytes) -> torch.Tensor:
    """Draft JPEG decode (≈1/4-res DCT) → resize shortest side to RESIZE_SHORT
    (bicubic, official eval) → center crop CROP. Returns uint8 CHW (GPU normalizes)."""
    img = Image.open(io.BytesIO(img_bytes))
    img.draft("RGB", (RESIZE_SHORT, RESIZE_SHORT))
    img.load()
    img = img.convert("RGB")
    w, h = img.size
    scale = RESIZE_SHORT / min(w, h)
    img = img.resize((max(int(w * scale), CROP), max(int(h * scale), CROP)),
                     Image.Resampling.BICUBIC)
    t = T.ToImage()(img)
    _, th, tw = t.shape
    dy, dx = (th - CROP) // 2, (tw - CROP) // 2
    return t[:, dy:dy + CROP, dx:dx + CROP]


def _sample_lat_lon(sample):
    """meta.json -> (lat, lon), defaulting to (0.0, 0.0) on a missing/garbage
    meta (review C9: the sample is KEPT — this extractor never drops a frame for
    a meta gap, and scan_tar_complete_pairs counts rows on the same rule)."""
    meta = {}
    try:
        meta = json.loads(sample.get("meta.json", b"{}"))
    except Exception:
        pass
    try:
        return float(meta.get("lat", 0.0)), float(meta.get("lon", 0.0))
    except Exception:
        return 0.0, 0.0


def decode_sample_raw(sample):
    """PAIR schema: <key>.img1.jpg + <key>.img2.jpg -> two transformed frames."""
    lat, lon = _sample_lat_lon(sample)
    t1 = fast_draft_transform(sample.get(PAIR_MEMBER_1, b""))
    t2 = fast_draft_transform(sample.get(PAIR_MEMBER_2, b""))
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return t1, t2, ne, nn_, sample.get("__key__", ""), sample.get("__url__", "")


def decode_sample_single(sample):
    """SINGLE (expansion) schema: <key>.img.jpg -> ONE transformed frame.

    The wds pipeline is `.map(decode_sample_single)` — the analogue of the
    to_tuple("img.jpg", "meta.json", "__key__") form — so a missing meta.json
    keeps the sample (C9) instead of dropping it, matching the row count
    expected_rows_for() derives from the namelist.
    """
    lat, lon = _sample_lat_lon(sample)
    t = fast_draft_transform(sample.get(SINGLE_MEMBER, b""))
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return t, ne, nn_, sample.get("__key__", ""), sample.get("__url__", "")


def collate_fn(batch):
    # PAIR-INTERLEAVED: row 2j = img1, row 2j+1 = img2 of pair j (vith parity →
    # exact (stem, sample_key, image_type) join). NOTE the 7b/vith collate stacks
    # img1s then img2s (blocked); we interleave on purpose.
    t1s, t2s, es, ns, keys, urls = zip(*batch)
    imgs, coords, skeys, stypes = [], [], [], []
    for j in range(len(keys)):
        imgs.append(t1s[j]); imgs.append(t2s[j])
        coords.append((es[j], ns[j])); coords.append((es[j], ns[j]))
        skeys.append(keys[j]); skeys.append(keys[j])
        stypes.append(PAIR_IMAGE_TYPES[0]); stypes.append(PAIR_IMAGE_TYPES[1])
    return (torch.stack(imgs, 0), torch.tensor(coords, dtype=torch.float32),
            skeys, stypes, list(urls))


def collate_single_fn(batch):
    # SINGLE: ONE row per sample; image_type is the single literal "img".
    # Same 5-tuple shape as collate_fn, so the prefetcher / process_chunk read
    # both without branching — only rows-per-sample differs.
    ts, es, ns, keys, urls = zip(*batch)
    return (torch.stack(list(ts), 0),
            torch.tensor(list(zip(es, ns)), dtype=torch.float32),
            list(keys), [SINGLE_IMAGE_TYPE] * len(keys), list(urls))


_SKIP_DIRS = {"$RECYCLE.BIN", "System Volume Information", ".Trashes", ".Trash-1000",
              ".Spotlight-V100", ".fseventsd", "lost+found"}


def discover_shards(shard_dirs=None, v2_mode=None):
    """Map tar basename -> path.

    D16 explicit allow-list mode (``--shard-dir`` given, read from the CLI
    globals when not passed): scan ONLY those directories, non-recursively —
    NO recursive /media walk. In --v2 the corrected-*/expansion-* allow-list
    applies (dataset-* is a hard error); in legacy mode the historic
    ``dataset-*.tar`` filter is kept.

    Legacy default mode (no --shard-dir): map ``dataset-*.tar`` basename ->
    path for every shard on a mounted drive. RECURSIVE walk (shards are NOT
    all at a predictable depth — e.g. '/DISK_1' keeps most under /shards
    but some live elsewhere). Walks every /media/jubooz/* mount plus the
    explicit SHARD_ROOTS, pruning Windows/macOS system + hidden dirs. Dedup by
    basename (first hit wins). Only ``dataset-*.tar`` is collected, so stray
    archives are ignored and the target-stem filter in main() still applies."""
    if shard_dirs is None:
        shard_dirs = _CLI_SHARD_DIRS
    if v2_mode is None:
        v2_mode = _CLI_V2
    if shard_dirs:
        return enumerate_explicit_shard_dirs(shard_dirs, v2_mode,
                                             legacy_pattern="dataset-*.tar")
    bases = set(SHARD_ROOTS) | set(glob.glob("/media/jubooz/*"))
    seen = {}
    for base in sorted(bases):
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True):
            # prune junk / hidden dirs in place so os.walk never descends them
            dirnames[:] = [d for d in dirnames
                           if d not in _SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.startswith("dataset-") and fn.endswith(".tar"):
                    seen.setdefault(fn, os.path.join(dirpath, fn))
    logger.info(f"  discovered {len(seen)} unique dataset shards across mounted drives")
    return seen


def target_stems():
    """Union of the 7b + vith shard stems — the full target set (so a drive that
    only the older runs saw is still scheduled)."""
    s = set()
    for d in ("training_data_7b", "training_data_vith16plus"):
        s |= {os.path.basename(p).replace(".pt", ".tar")
              for p in glob.glob(f"/home/jubooz/landscape_signatures/{d}/*.pt")}
    return s


# --- model -----------------------------------------------------------------
def build_model(device, num_frames=2, img_temporal_dim_size=1):
    from app.vjepa_2_1.models import vision_transformer as vit21
    model = vit21.vit_gigantic_xformers(
        img_size=(CROP, CROP), patch_size=16, num_frames=num_frames, tubelet_size=2,
        use_rope=True, uniform_power=True, img_temporal_dim_size=img_temporal_dim_size,
        use_sdpa=True, use_activation_checkpointing=False)
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    # KEEP weights float32 and run the forward under autocast(bf16): the RoPE
    # rotation upcasts q/k to float32 internally, so a manually-bf16 model hits a
    # q(float)/v(bf16) dtype mismatch in scaled_dot_product_attention. float32
    # weights + autocast is the faithful inference recipe (tensor-core speed,
    # matches pure-float32 at cos≈0.99999) and sidesteps the mismatch.
    model = model.to(device=device).eval()
    if COMPILE:
        # The giant (1.85B, 48 layers, 576 tokens @384px) is GPU-COMPUTE bound, so
        # kernel fusion + CUDA graphs is the biggest single throughput lever. CUDA
        # graphs (reduce-overhead) require a FIXED input shape — embed_image_path pads
        # every (incl. the last partial) batch to 2*BATCH so exactly ONE graph is
        # captured and never recompiled.
        model = torch.compile(model, mode=COMPILE_MODE)
    return model


def gpu_normalize(imgs_uint8, device, mean=[None], std=[None]):
    if mean[0] is None:
        mean[0] = IMAGENET_MEAN.to(device=device, dtype=torch.float32)
        std[0] = IMAGENET_STD.to(device=device, dtype=torch.float32)
    x = imgs_uint8.to(device=device, non_blocking=True).float().div_(255.0)
    return x.sub_(mean[0]).div_(std[0])             # float32; autocast handles bf16 inside


@torch.inference_mode()
def embed_image_path(model, imgs, fixed_n=None):
    """Native IMAGE path: (B,3,384,384) -> (B,3,1,384,384) -> mean-pool tokens -> unit.

    ``fixed_n`` pads the batch (repeating the last frame) to a constant image count so
    a torch.compile CUDA-graph captures a SINGLE shape — the last partial batch of each
    chunk would otherwise force an expensive recompile. Padding is sliced off the output."""
    n = imgs.shape[0]
    if fixed_n and n < fixed_n:
        imgs = torch.cat([imgs, imgs[-1:].expand(fixed_n - n, -1, -1, -1)], 0)
    x = imgs.unsqueeze(2)                            # T == 1 -> patch_embed_img + img_mod_embed
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model(x)                               # (B, 576, 1664) bf16
    emb = tok.float().mean(dim=1)                    # mean-pool tokens
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    return emb[:n]


@torch.inference_mode()
def embed_image_path_tokens(model, imgs, fixed_n=None):
    """Patch-token twin of embed_image_path: ONE forward -> (emb, tokens).

    ``tokens`` = the FINAL image-path token grid (B, 576, 1664) in f32 — the
    Layer A/B token source (24x24 @384 patch-16, native image path). ``emb`` =
    L2(token mean): the identical tensor and op order as embed_image_path, so
    the embedding bytes do not depend on whether patch persistence is on.
    """
    n = imgs.shape[0]
    if fixed_n and n < fixed_n:
        imgs = torch.cat([imgs, imgs[-1:].expand(fixed_n - n, -1, -1, -1)], 0)
    x = imgs.unsqueeze(2)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model(x)                               # (B, 576, 1664) bf16
    tok = tok.float()
    emb = torch.nn.functional.normalize(tok.mean(dim=1), p=2, dim=-1)
    return emb[:n], tok[:n]


@torch.inference_mode()
def embed_video_path(model_v, imgs, nframes=NFRAMES_VIDEO):
    """Official image-as-video protocol: replicate to nframes -> VIDEO path."""
    x = imgs.unsqueeze(2).repeat(1, 1, nframes, 1, 1)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model_v(x)                             # (B, 9*576, 1664) bf16
    emb = tok.float().mean(dim=1)
    return torch.nn.functional.normalize(emb, p=2, dim=-1)


class AsyncPrefetcher:
    """Overlaps the H2D transfer + normalize of the NEXT batch with the current
    batch's forward. CUDA-only (it owns a torch.cuda.Stream)."""

    def __init__(self, loader, device):
        self.it = iter(loader); self.device = device
        self.stream = torch.cuda.Stream(device=device); self.nb = None; self._pre()

    def _pre(self):
        try:
            imgs, coords, skeys, stypes, urls = next(self.it)
        except StopIteration:
            self.nb = None; return
        with torch.cuda.stream(self.stream):
            g = gpu_normalize(imgs, self.device)
        self.nb = (g, coords, skeys, stypes, urls)

    def __iter__(self): return self

    def __next__(self):
        if self.nb is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        b = self.nb; self._pre(); return b


class _CpuPrefetcher:
    """CPU/offline fallback (tests): same interface, no CUDA streams."""

    def __init__(self, loader, device):
        self.it = iter(loader); self.device = device

    def __iter__(self):
        for imgs, coords, skeys, stypes, urls in self.it:
            yield gpu_normalize(imgs, self.device), coords, skeys, stypes, urls


def make_prefetcher(loader, device):
    """AsyncPrefetcher on CUDA; a stream-free equivalent otherwise.

    Production is always CUDA, so this changes nothing there — it exists so the
    chunk/reconciliation path (notably the --expansion single-frame mode) is
    exercisable offline with a stub embed, no GPU. Ported from the AIM
    extractor, where the same split is already proven.
    """
    if device.type == "cuda":
        return AsyncPrefetcher(loader, device)
    return _CpuPrefetcher(loader, device)


def make_loader(shard_paths, schema=SCHEMA_PAIR):
    """Bind the decode + collate for `schema` by FUNCTION IDENTITY, never via a
    module global.

    THIS IS A CORRECTNESS REQUIREMENT, not style. mp.set_start_method("spawn")
    is forced at import, so DataLoader workers re-import this module and pickle
    `.map(fn)` / `collate_fn` BY QUALIFIED NAME. A global like `_EXPANSION` set
    in main() would exist only in the parent: every worker would re-import the
    module, read the import-time default (pair), and decode `img1.jpg` out of
    single-frame samples. Passing the schema down and selecting the function
    here means the worker imports the RIGHT function, because the choice is
    baked into what got pickled.

    Batch size is in SAMPLES; the GPU sees rows_per_sample x that. It is scaled
    so BOTH schemas forward the SAME 2*BATCH images per step, keeping the
    measured VRAM/throughput profile — and `embed_image_path(..., fixed_n=2*BATCH)`
    — identical across modes.
    """
    rps = ROWS_PER_SAMPLE[schema]
    decode = decode_sample_single if schema == SCHEMA_SINGLE else decode_sample_raw
    collate = collate_single_fn if schema == SCHEMA_SINGLE else collate_fn
    ds = (wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                         handler=wds.warn_and_continue)
          .map(decode, handler=wds.warn_and_continue))
    return torch.utils.data.DataLoader(ds, batch_size=(2 * BATCH) // rps,
                                       num_workers=WORKERS,
                                       collate_fn=collate,
                                       pin_memory=torch.cuda.is_available(),
                                       **({"prefetch_factor": PREFETCH} if WORKERS else {}))


def finalize_chunk_shards(shard_data, chunk_shards, output_dir, expected_rows,
                          chunk_error, v2_mode, reconcile_detail=None, patch_rt=None):
    """Write per-shard .pt files under the D16 full-consumption + reconciliation
    contract (see module docstring).

    ``patch_rt`` (patch_token_layers.PatchTokenRuntime or None = byte-identical
    legacy behavior): when given, each shard's accumulated "patch_a"/"patch_full"
    rows are written as Layer A/B sidecars — ONLY on the paths where the .pt
    survives as .pt (never for .pt.partial / failed shards), so sidecar rows
    stay aligned 1:1 with the published embedding rows.

    shard_data:     url -> {"embs": [...], "coords": [...], "keys": [...], "types": [...]}
    chunk_shards:   [(basename, path)] scheduled for this chunk
    expected_rows:  basename -> the EXACT row count the tar must yield, already
                    resolved per schema by expected_rows_for() (2*complete_pairs
                    for pair tars, n_img members for expansion tars).
                    None = scan failed. Reconciliation compares rows to THIS —
                    it does not know or re-derive the schema, so the pair
                    invariant can never leak onto a single-frame tar.
    reconcile_detail: basename -> human string naming the schema + the counts
                    the expectation came from (failure messages only)
    chunk_error:    the exception that aborted the chunk loop, or None

    On chunk_error, only shards PROVEN fully consumed (rows == expected_rows)
    are saved; every other shard's partial rows are dropped and recorded in
    failed_shards.txt. Reconciliation mismatches: --v2 renames to .pt.partial
    (enforcing); legacy warns + records only. Returns (saved, failed).

    Matching (review C7): rows are matched to shards by the EXACT shard path
    (webdataset's __url__ is the path string we passed), with a basename
    fallback only when that basename is unambiguous — dual-FOV twins share
    basenames, so basename-only matching would cross-attribute rows. `base`
    (the resume/output key; parent-prefixed in --v2) names the .pt stem.
    """
    by_url = dict(shard_data)
    base_counts = defaultdict(int)
    for url in shard_data:
        base_counts[os.path.basename(url)] += 1
    by_base = {os.path.basename(url): d for url, d in shard_data.items()
               if base_counts[os.path.basename(url)] == 1}
    reconcile_detail = reconcile_detail or {}
    saved = failed = 0
    for base, path in chunk_shards:
        d = by_url.get(path)
        if d is None:
            d = by_base.get(os.path.basename(path))
        rows = len(d["keys"]) if d else 0
        exp_rows = expected_rows.get(base)
        detail = reconcile_detail.get(base, "")
        if chunk_error is not None and not (exp_rows is not None and rows == exp_rows and rows > 0):
            record_failed_shard(output_dir, base,
                                f"chunk aborted ({type(chunk_error).__name__}: {chunk_error}); "
                                f"rows={rows} expected={exp_rows}; partial rows NOT saved")
            failed += 1
            continue
        if not d or not d["embs"]:
            if v2_mode:
                record_failed_shard(output_dir, base,
                                    f"no rows extracted (expected_rows={exp_rows})")
                failed += 1
            continue
        stem = base.replace(".tar", "")
        out = os.path.join(output_dir, f"{stem}.pt")
        all_emb = torch.cat(d["embs"], 0).to(torch.bfloat16)
        assert all_emb.shape[1] == EXPECTED_DIM
        assert all_emb.shape[0] == len(d["keys"]) == len(d["types"])
        torch.save({"embeddings": all_emb, "coords": torch.cat(d["coords"], 0),
                    "sample_keys": d["keys"], "image_type": d["types"]}, out + ".tmp")
        os.rename(out + ".tmp", out)

        if exp_rows is not None and rows != exp_rows:
            if v2_mode:
                os.rename(out, out + ".partial")
                record_failed_shard(output_dir, base,
                                    f"row-count reconciliation FAILED: rows={rows} "
                                    f"expected={exp_rows} ({detail}); kept as .pt.partial")
                logger.error(f"  [reconcile] {base}: rows={rows} != expected={exp_rows} "
                             f"({detail}) — renamed to .pt.partial (--v2 enforcing)")
                failed += 1
                continue
            record_failed_shard(output_dir, base,
                                f"WARN-ONLY row-count mismatch (legacy mode): rows={rows} "
                                f"expected={exp_rows} ({detail})")
            logger.warning(f"  [reconcile] {base}: rows={rows} != expected={exp_rows} "
                           f"(warning-only in legacy mode)")
        elif exp_rows is None and v2_mode:
            # defensive: --v2 excludes unscannable tars up front, but never certify blind
            os.rename(out, out + ".partial")
            record_failed_shard(output_dir, base,
                                "reconciliation impossible (tar scan failed); kept as .pt.partial")
            failed += 1
            continue
        if patch_rt is not None:
            # Layer A/B sidecars for a shard whose .pt survived. A sidecar failure
            # must never fail the shard (the embeddings are valid): warn; the hole
            # is countable (quarantine the .pt to regenerate).
            try:
                patch_rt.write_shard(output_dir, stem, d.get("patch_a") or [],
                                     d["keys"], d["types"], d.get("patch_full") or [],
                                     log=logger.info)
            except Exception as e:                                    # noqa: BLE001
                logger.warning(f"  [patch] {stem}: sidecar write failed "
                               f"({type(e).__name__}: {e}) — embeddings saved; patch "
                               f"sidecar missing (quarantine the .pt to regenerate)")
        saved += 1
    return saved, failed


def process_chunk(model, device, shard_list, ci, nch, t_all, output_dir=None, v2_mode=False,
                  expansion=False, patch_rt=None):
    """D16: per-shard .pts are written by finalize_chunk_shards ONLY for tars
    proven fully consumed; failures land in failed_shards.txt.

    `expansion` DECLARES the single-frame schema for this chunk; in --v2 every
    tar's namelist must agree with it (v2_check_declared_schema) before a byte
    is decoded. `patch_rt` (or None = legacy path) routes Layer A/B patch-token
    rows through the same per-url accumulator, so sidecar rows align 1:1 with
    the embedding rows of each shard. Returns (saved, failed).
    """
    output_dir = output_dir or OUTPUT_DIR
    schema = SCHEMA_SINGLE if expansion else SCHEMA_PAIR
    rps = ROWS_PER_SAMPLE[schema]

    # D16 row-count reconciliation pre-scan (tar headers only, no extraction)
    expected_rows, reconcile_detail = {}, {}
    pre_failed = 0
    kept = []
    for name, path in shard_list:
        scan = scan_tar_complete_pairs(path)
        if scan is None:
            expected_rows[name] = None
            if v2_mode:
                record_failed_shard(output_dir, name,
                                    "tar namelist scan failed — shard skipped in --v2 mode")
                pre_failed += 1
            else:
                kept.append((name, path))
        else:
            if v2_mode:
                # C10 (+ inverse): declared mode vs measured namelist. Hard error
                # on ANY disagreement — this is what makes a mis-inferred schema
                # impossible instead of a silently wrong row count.
                v2_check_declared_schema(path, scan, expansion)
                expected_rows[name] = expected_rows_for(path, scan, schema)
            else:
                # legacy = v1 pair tars only (corrected-*/expansion-* are refused
                # at discovery, review C8), so the pair invariant always applies.
                expected_rows[name] = 2 * scan.complete
            reconcile_detail[name] = (
                f"schema={schema}, "
                + (f"n_img={scan.n_img}" if schema == SCHEMA_SINGLE
                   else f"complete_pairs={scan.complete}"))
            kept.append((name, path))
    shard_list = kept
    shard_paths = [p for _, p in shard_list]
    if not shard_paths:
        return 0, pre_failed

    acc = defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": [],
                               "patch_a": [], "patch_full": []})
    n_imgs, t0 = 0, time.time()
    chunk_error = None
    try:
        for imgs, coords, skeys, stypes, urls in make_prefetcher(
                make_loader(shard_paths, schema), device):
            if patch_rt is not None:
                emb_g, tokens = embed_image_path_tokens(model, imgs, fixed_n=2 * BATCH)
                emb = emb_g.cpu()
                pa, pfull = patch_rt.batch_products(tokens, skeys, stypes)
                del tokens
            else:
                emb = embed_image_path(model, imgs, fixed_n=2 * BATCH).cpu()  # (2B, 1664)
                pa = pfull = None
            B = len(urls)                                       # urls is per-SAMPLE
            for j in range(B):
                for r in range(j * rps, (j + 1) * rps):         # pair: 2j, 2j+1 | single: j
                    acc[urls[j]]["embs"].append(emb[r].unsqueeze(0))
                    acc[urls[j]]["coords"].append(coords[r].unsqueeze(0))
                    acc[urls[j]]["keys"].append(skeys[r])
                    acc[urls[j]]["types"].append(stypes[r])
                    if pa is not None:
                        acc[urls[j]]["patch_a"].append(pa[r].unsqueeze(0))
            if pfull:
                for (ri, uid, fkey, ftype, ftok) in pfull:      # row ri -> sample ri // rps
                    acc[urls[ri // rps]]["patch_full"].append((uid, fkey, ftype, ftok))
            n_imgs += emb.shape[0]
    except Exception as e:
        chunk_error = e
        logger.warning(f"  chunk error: {e}")
        import traceback; traceback.print_exc(); torch.cuda.empty_cache()

    saved, failed = finalize_chunk_shards(acc, shard_list, output_dir,
                                          expected_rows, chunk_error, v2_mode,
                                          reconcile_detail=reconcile_detail,
                                          patch_rt=patch_rt)
    failed += pre_failed
    dt = time.time() - t0
    logger.info(f"  chunk {ci+1}/{nch}: {saved} shards, {n_imgs} imgs in {dt:.0f}s "
                f"({n_imgs/max(dt,1):.0f} img/s) | total {time.time()-t_all:.0f}s")
    del acc; torch.cuda.empty_cache()
    return saved, failed


# --- smoke -----------------------------------------------------------------
@torch.inference_mode()
def smoke(n_target=2000):
    device = torch.device("cuda")
    shard_map = discover_shards()
    if not shard_map:
        logger.error("no shards mounted for smoke"); return
    path = sorted(shard_map.values())[0]
    logger.info(f"[smoke] model build (image + video heads share weights)…")
    model = build_model(device)
    logger.info(f"[smoke] sampling ~{n_target} images from {os.path.basename(path)}")
    loader = make_loader([path])
    imgs_native, t_img, t_vid = [], 0.0, 0.0
    en, ev = [], []
    seen = 0
    for imgs, coords, skeys, stypes, urls in AsyncPrefetcher(loader, device):
        t = time.time(); a = embed_image_path(model, imgs); torch.cuda.synchronize(); t_img += time.time() - t
        t = time.time(); b = embed_video_path(model, imgs); torch.cuda.synchronize(); t_vid += time.time() - t
        en.append(a.cpu()); ev.append(b.cpu()); seen += a.shape[0]
        if seen >= n_target:
            break
    A = torch.cat(en, 0)[:n_target]; B = torch.cat(ev, 0)[:n_target]
    cos = torch.nn.functional.cosine_similarity(A, B, dim=-1)
    # within-sample kNN@10 overlap between the two protocols
    def knn(E, k=10):
        S = E @ E.T; S.fill_diagonal_(-2.0)
        return S.topk(k, dim=1).indices.numpy()
    ka, kb = knn(A), knn(B)
    jac = np.mean([len(set(ka[i]) & set(kb[i])) / len(set(ka[i]) | set(kb[i]))
                   for i in range(len(ka))])
    rep = {"n": int(n_target),
           "cosine_native_vs_18frame_mean": float(cos.mean()),
           "cosine_native_vs_18frame_p10": float(cos.kthvalue(max(1, n_target // 10)).values),
           "knn10_overlap_jaccard": float(jac),
           "img_per_s_native": float(n_target / t_img),
           "img_per_s_18frame": float(n_target / t_vid),
           "speed_ratio_18frame_over_native": float(t_vid / max(t_img, 1e-6)),
           "embedding_dim": int(A.shape[1]), "compile": COMPILE, "batch_pairs": BATCH}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "smoke_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    logger.info(f"[smoke] {json.dumps(rep, indent=2)}")
    return rep


# --- throughput benchmark --------------------------------------------------
def _compute_ceiling(device, sweep):
    """Pure GPU compute throughput on SYNTHETIC tensors (no decode), eager vs
    compiled, across batch sizes — the model's true ceiling and the VRAM/batch
    limit, isolated from the decode pipeline."""
    global COMPILE
    out = []
    for compiled in (False, True):
        COMPILE = compiled
        for bp in sweep:
            fixed = 2 * bp
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                model = build_model(device)
                x = torch.randn(fixed, 3, CROP, CROP, device=device)   # one static batch
                for _ in range(3):                                     # warmup (compile/autotune)
                    embed_image_path(model, x, fixed_n=fixed)
                torch.cuda.synchronize()
                iters = 12; s = time.time()
                for _ in range(iters):
                    embed_image_path(model, x, fixed_n=fixed)
                torch.cuda.synchronize()
                ips = iters * fixed / (time.time() - s)
                vram = torch.cuda.max_memory_allocated() / 1e9
                out.append({"compiled": compiled, "batch_pairs": bp, "imgs": fixed,
                            "compute_img_per_s": round(ips, 1), "peak_vram_gb": round(vram, 1)})
                logger.info(f"[bench compute] compile={compiled} pairs={bp} ({fixed} imgs): "
                            f"{ips:.0f} img/s, peak {vram:.1f}GB")
                del model, x; torch.cuda.empty_cache()
            except RuntimeError as e:
                logger.warning(f"[bench compute] compile={compiled} pairs={bp} FAILED "
                               f"({str(e)[:90]}) — likely OOM; skipping larger")
                torch.cuda.empty_cache(); break
    return out


def _decode_ceiling(device, n_target=6000):
    """Multi-shard decode+collate rate (no model) — can WORKERS keep the GPU fed?
    Uses the production loader over a CHUNK of shards, exactly like extraction."""
    sm = discover_shards()
    shards = [p for _, p in sorted(sm.items())[:CHUNK]]
    if not shards:
        return None
    loader = make_loader(shards)
    n, t0, warm = 0, None, 0
    for imgs, *_ in loader:
        if warm < 2:                       # skip worker spin-up
            warm += 1; t0 = time.time(); continue
        n += imgs.shape[0]
        if n >= n_target:
            break
    rate = n / (time.time() - t0) if t0 else 0.0
    logger.info(f"[bench decode] {WORKERS} workers, {len(shards)} shards: {rate:.0f} img/s")
    return round(rate, 1)


@torch.inference_mode()
def bench():
    """Separate the two regimes (compute ceiling vs decode ceiling); production
    throughput = min(best compute, decode). Writes bench_report.json + ETA."""
    device = torch.device("cuda")
    total_imgs = 7_215_436
    sweep = [int(x) for x in os.environ.get("VJEPA_BENCH_PAIRS", "32,48,64,96,128").split(",")]
    compute = _compute_ceiling(device, sweep)
    decode = _decode_ceiling(device)
    best_c = max((r for r in compute if r["compiled"]), key=lambda r: r["compute_img_per_s"], default=None) \
        or max(compute, key=lambda r: r["compute_img_per_s"], default=None)
    prod = min(best_c["compute_img_per_s"], decode) if (best_c and decode) else (
        best_c["compute_img_per_s"] if best_c else None)
    rep = {"compute_sweep": compute, "decode_img_per_s": decode,
           "best_compute": best_c, "production_img_per_s_est": prod,
           "eta_hours_7p2M": round(total_imgs / (prod * 3600), 1) if prod else None,
           "compile_mode": COMPILE_MODE, "workers": WORKERS, "crop": CROP}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "bench_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    if best_c:
        bound = "DECODE" if (decode and decode < best_c["compute_img_per_s"]) else "COMPUTE"
        logger.info(f"[bench] compute ceiling {best_c['compute_img_per_s']:.0f} img/s "
                    f"@ pairs={best_c['batch_pairs']} ({best_c['peak_vram_gb']:.1f}GB); "
                    f"decode {decode} img/s; {bound}-bound; "
                    f"production~{prod:.0f} img/s; ETA {rep['eta_hours_7p2M']}h. "
                    f"-> VJEPA_BATCH={best_c['batch_pairs']}"
                    + (f"; raise VJEPA_WORKERS (decode-bound)" if bound == "DECODE" else ""))
    return rep


# --- main ------------------------------------------------------------------
@torch.inference_mode()
def main(args=None):
    v2_mode = bool(args and args.v2)
    output_dir = OUTPUT_DIR          # CLI --output-dir already applied in __main__
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_map = discover_shards()    # CLI --shard-dir/--v2 applied via module globals
    if v2_mode:
        # D16: in --v2 the allow-listed tars ARE the target set — target_stems()
        # (derived from the v1 7B/vith output dirs) is NOT consulted.
        targets = set(shard_map)
    else:
        targets = target_stems()
    done = {os.path.basename(f).replace(".pt", ".tar")
            for f in glob.glob(os.path.join(output_dir, "*.pt"))
            if not f.endswith((".patch16x256.pt", ".patchfull256.pt"))}
    remaining = [(n, p) for n, p in sorted(shard_map.items())
                 if n in targets and n not in done]
    logger.info(f"targets={len(targets)} done={len(done)} mounted={len(shard_map)} "
                f"remaining(mounted)={len(remaining)}")

    # ---- Layered patch-token persistence (v2 WS-E; PATCH_TOKENS env gate;
    # DEFAULT ON in --v2, OFF in legacy — v1 byte-behavior unchanged) ----
    patch_cfg = ptl.resolve_config(v2_mode)
    patch_rt = ptl.build_runtime(
        patch_cfg, dim_in=EXPECTED_DIM, output_dir=output_dir,
        backbone="vjepa2_v2" if v2_mode else "vjepa2",
        token_source="vjepa2_1 vit_gigantic final image-path tokens "
                     "(patch_embed_img + img_mod_embed, T=1) @384, grid 24x24",
        log=logger.info)
    if patch_rt is not None and done:
        n_holes = sum(1 for nm in done if not os.path.exists(
            ptl.layer_a_path(output_dir, nm[:-4])))
        if n_holes:
            logger.warning(f"[patch] {n_holes} completed shard(s) lack a Layer A sidecar "
                           f"(extracted before patch persistence). They are NOT re-forwarded "
                           f"by this pass; quarantine their .pt to backfill.")

    if v2_mode:
        write_run_manifest(
            output_dir=output_dir, args=args, shard_dirs=args.shard_dirs,
            tar_basenames=list(shard_map),
            model_id="vjepa2_1 vit_gigantic_xformers @384 (native image path)",
            weights_path=WEIGHTS,
            dtype_policy="weights f32 + autocast bf16 forward (RoPE q/k upcast); "
                         "mean-pooled tokens; f32 L2-normalize; embeddings stored bf16, "
                         "coords f32",
            extra={"batch_pairs": BATCH, "workers": WORKERS, "chunk": CHUNK,
                   "compile": COMPILE, "compile_mode": COMPILE_MODE,
                   "crop": CROP, "resize_short": RESIZE_SHORT,
                   "schema_mode": (SCHEMA_SINGLE if getattr(args, "expansion", False)
                                   else SCHEMA_PAIR),
                   "rows_per_sample": ROWS_PER_SAMPLE[
                       SCHEMA_SINGLE if getattr(args, "expansion", False) else SCHEMA_PAIR],
                   "sample_members": ([SINGLE_MEMBER] if getattr(args, "expansion", False)
                                      else [PAIR_MEMBER_1, PAIR_MEMBER_2]),
                   "image_types": ([SINGLE_IMAGE_TYPE] if getattr(args, "expansion", False)
                                   else list(PAIR_IMAGE_TYPES)),
                   "reconciliation_invariant": (
                       "rows == n_img_members" if getattr(args, "expansion", False)
                       else "rows == 2 * complete_pairs"),
                   "row_order": ("one row per sample (image_type='img')"
                                 if getattr(args, "expansion", False)
                                 else "pair-interleaved (2j=img1, 2j+1=img2)"),
                   "schema_declared_and_measured": (
                       "--expansion declares the schema; every tar's namelist is classified "
                       "independently and MUST agree — any disagreement is a hard error "
                       "(review C10 + inverse)."),
                   "patch_tokens": patch_cfg.note()})

    if not remaining:
        logger.info("nothing to do for currently-mounted drives."); return 0

    model = build_model(device)
    logger.info(f"warmup (compile={COMPILE}/{COMPILE_MODE}, batch={BATCH} pairs={2*BATCH} imgs)…")
    wt = time.time()
    _ = embed_image_path(model, torch.zeros(2 * BATCH, 3, CROP, CROP, dtype=torch.float32, device=device),
                         fixed_n=2 * BATCH)
    torch.cuda.synchronize()
    logger.info(f"warmup OK in {time.time()-wt:.0f}s, dim={_.shape[-1]}")

    # interleave across drives for IO parallelism
    groups = defaultdict(list)
    for n, p in remaining:
        groups["/".join(p.split("/")[:4])].append((n, p))
    inter, iters = [], {d: iter(s) for d, s in groups.items()}
    while iters:
        for d in list(iters):
            try: inter.append(next(iters[d]))
            except StopIteration: del iters[d]
    chunks = [inter[i:i + CHUNK] for i in range(0, len(inter), CHUNK)]
    t_all = time.time(); total = 0; total_failed = 0
    for ci, ch in enumerate(chunks):
        s, fl = process_chunk(model, device, ch, ci, len(chunks), t_all,
                              output_dir=output_dir, v2_mode=v2_mode,
                              expansion=bool(getattr(args, "expansion", False)),
                              patch_rt=patch_rt)
        total += s; total_failed += fl
    if total_failed:
        logger.error(f"DONE WITH FAILURES — {total} shards saved, {total_failed} shards failed "
                     f"in {(time.time()-t_all)/60:.1f} min; see "
                     f"{os.path.join(output_dir, FAILED_SHARDS_FILENAME)}")
        return 1
    logger.info(f"DONE {total} shards in {(time.time()-t_all)/60:.1f} min "
                f"(re-run after mounting more drives)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, metavar="N", default=0,
                    help="compare native vs 18-frame protocol on ~N images, then exit")
    ap.add_argument("--bench", action="store_true",
                    help="sweep batch sizes (compile ON) for max img/s + VRAM + ETA, then exit")
    ap.add_argument("--list-missing", action="store_true")
    ap.add_argument("--shard-dir", action="append", dest="shard_dirs", metavar="DIR", default=None,
                    help="explicit allow-listed shard directory (repeatable, scanned "
                         "non-recursively); when given, the recursive /media auto-walk is NOT "
                         "used. REQUIRED with --v2.")
    ap.add_argument("--output-dir", default=None, metavar="DIR",
                    help=f"output directory for per-shard .pt files (default: {OUTPUT_DIR}). "
                         "REQUIRED with --v2.")
    ap.add_argument("--v2", action="store_true",
                    help="v2 provenance mode (D16): requires --shard-dir + --output-dir; refuses "
                         "dataset-* tars and canonical v1 output dirs; the target set is the "
                         "allow-listed tars (NOT the v1 7b/vith stems); writes a run manifest "
                         "and enforces tar-vs-.pt row-count reconciliation.")
    ap.add_argument("--expansion", action="store_true",
                    help="single-frame (WS-C expansion) mode: samples are ONE '<key>.img.jpg' "
                         "member -> ONE row with image_type 'img', reconciled as "
                         "rows == n_img members (NOT the 2*complete_pairs pair invariant). "
                         "REQUIRES --v2. This is a DECLARATION: every allow-listed tar is "
                         "independently classified from its namelist and any disagreement "
                         "(single tar without --expansion, pair tar with it, or a mixed / "
                         "ambiguous allow-list) is a hard error.")
    args = ap.parse_args()
    if args.v2:
        if not args.shard_dirs:
            ap.error("--v2 requires at least one --shard-dir")
        if not args.output_dir:
            ap.error("--v2 requires --output-dir")
    if args.expansion and not args.v2:
        ap.error("--expansion requires --v2: expansion tars are v2-era and are processable "
                 "ONLY under the full v2 guard set (review C8). Legacy mode exists for a "
                 "deliberate v1-tar control run, and v1 tars are always img1/img2 pair tars.")
    if args.output_dir:
        if args.v2:
            v2_check_output_dir(args.output_dir)
        OUTPUT_DIR = os.path.realpath(args.output_dir)
    _CLI_SHARD_DIRS = args.shard_dirs
    _CLI_V2 = args.v2
    if args.bench:
        bench()
    elif args.list_missing:
        mounted_map = discover_shards()
        tg = set(mounted_map) if args.v2 else target_stems()
        done = {os.path.basename(f).replace(".pt", ".tar")
                for f in glob.glob(os.path.join(OUTPUT_DIR, "*.pt"))
                if not f.endswith((".patch16x256.pt", ".patchfull256.pt"))}
        mounted = set(mounted_map)
        miss = tg - done
        print(f"targets={len(tg)} done={len(done)} missing={len(miss)} "
              f"of-missing-mounted={len(miss & mounted)} not-mounted={len(miss - mounted)}")
    elif args.smoke:
        smoke(args.smoke)
    else:
        sys.exit(main(args) or 0)
