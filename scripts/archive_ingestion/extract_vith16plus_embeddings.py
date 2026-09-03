"""
DINOv3 ViT-H+/16 (vith16plus) Embedding Extraction — MAX THROUGHPUT v4
=======================================================================
Extracts 1280D visual embeddings from the WebDataset .tar shards using the
frozen vith16plus backbone.

PROFILED BOTTLENECK (single-threaded, per sample):
  tar read:    1.2 ms  (0.5%)
  JPEG decode: 199 ms  (80.6%)  ← DOMINANT — 13.4MP images!
  resize+crop: 47 ms   (19%)
  total:       247 ms

KEY OPTIMISATIONS:
  1. Image.draft() — partial JPEG DCT decode at 1/4 resolution: 3.8× speedup
     (199ms → ~52ms per sample, or ~26ms per image)
  2. Multi-shard DataLoader — each worker opens a DIFFERENT .tar file,
     eliminating sequential file-handle contention
  3. torch.compile(mode='reduce-overhead') for Triton-fused inference
  4. Async double-buffered CUDA streams (overlap H2D + inference)
  5. TF32 tensor cores, cudnn.benchmark, expandable_segments

Output: /home/jubooz/landscape_signatures/training_data_vith16plus/{shard}.pt
        dict{embeddings[N,1280] bf16, coords[N,2] f32, sample_keys[N], image_type[N]}

v2 provenance contract (v2/DECISIONS_2026-07-15.md D16; audit V2-02 / V2-07)
-----------------------------------------------------------------------------
- ``--shard-dir DIR`` (repeatable): explicit allow-list of directories scanned
  (non-recursively) for tars. When given, the SHARD_ROOTS + /media/jubooz/*
  auto-scan is NOT used (the auto-scan exists ONLY in legacy default mode).
  REQUIRED with --v2.
- ``--output-dir DIR``: destination for the per-shard .pt files. REQUIRED with
  --v2, where it is REFUSED if it realpath-resolves to any canonical v1 output
  dir (training_data_7b / training_data_vith16plus / training_data_vjepa2).
- ``--v2``: tar basenames matching ``dataset-*`` are REFUSED with a hard error
  listing the offenders — only ``corrected-*`` / ``expansion-*`` basenames are
  accepted. A run-manifest JSON (processing_run provenance stub: script, args,
  shard dirs, glob result count, model id, dtype/autocast policy, torch/CUDA
  versions) is written into the output dir at start.
- Full-consumption saves (ALL modes): a shard's .pt is written ONLY if its tar
  was proven fully consumed. On a mid-chunk exception, shards in the chunk
  whose row counts do not exactly match the tar namelist are NOT saved; each
  is appended (with the exception summary) to
  ``<output-dir>/failed_shards.txt`` and processing continues with the next
  chunk. The final summary reports failures and the exit code is nonzero if
  any shard failed.
- Row-count reconciliation (ALL modes): before each chunk, a fast tarfile
  namelist scan (no extraction) counts complete samples per tar (unique keys
  with BOTH ``<key>.img1.jpg`` and ``<key>.img2.jpg`` — meta.json is NOT
  required: this extractor's decode defaults it to ``b"{}"`` and keeps the
  sample, review C9); after extraction, rows_written must equal
  2 * complete_pairs (one row per img1 + one per img2). On mismatch in --v2
  mode the .pt is renamed to .pt.partial and recorded (enforcing); in legacy
  mode it is a warning-only report (legacy pass/fail behavior unchanged).
- Dual-FOV disambiguation (review C7): in --v2 the .pt stem / resume key is
  ``<parent-dir>__<tar-basename>`` — the corrected fov90/fov72 tars share
  basenames (the FOV variant lives only in the directory name), so a
  basename-keyed resume would silently skip one variant as 'done'. Allow-lists
  whose tars still collide after this rule are REFUSED. Legacy --shard-dir
  (no --v2) REFUSES corrected-*/expansion-* tars outright (review C8): they
  are processable ONLY under the full v2 guard set.
- Expansion-schema guard (review C10): in --v2, a tar with .jpg members but
  ZERO .img1.jpg members is a single-frame (expansion) tar — hard error, the
  pair pipeline would silently extract nothing from it.

With NO new flags passed, behavior is byte-identical to v1 for the
embeddings/coords outputs (same default paths, same auto-scan globs, same
model and preprocessing code).
"""

import argparse
import os
import sys
import glob
import tarfile
import time
import io
import json
import logging
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import webdataset as wds
from PIL import Image
from torchvision.transforms import v2 as T
from pyproj import Transformer

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# ---------------------------------------------------------------------------
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ---------------------------------------------------------------------------
WEIGHTS_PATH = "/home/jubooz/landscape_signatures/models/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
OUTPUT_DIR   = "/home/jubooz/landscape_signatures/training_data_vith16plus"
SHARD_ROOTS  = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/DISK_1/shards",
    "/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]
BATCH_SIZE   = int(os.environ.get("VITH_BATCH", "64"))
NUM_WORKERS  = int(os.environ.get("VITH_WORKERS", "20"))
PREFETCH     = int(os.environ.get("VITH_PREFETCH", "4"))
CHUNK_SIZE   = int(os.environ.get("VITH_CHUNK", "40"))   # shards per multi-shard chunk
TARGET_SIZE  = 518
HUB_REPO     = "facebookresearch/dinov3"
HUB_MODEL    = "dinov3_vith16plus"
EXPECTED_DIM = 1280

MIN_EASTING, MAX_EASTING   = 2400000.0, 2900000.0
MIN_NORTHING, MAX_NORTHING = 1000000.0, 1350000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("extract_vith16plus_embeddings.log")])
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
    lat/lon=0.0), so a 'complete' sample requires ONLY <key>.img1.jpg +
    <key>.img2.jpg — meta.json is deliberately NOT required here (unlike the
    7B extractor, whose to_tuple drops meta-less samples).

    Returns (complete, n_img1_members, n_jpg_members) — the extra counts feed
    the --v2 expansion-schema guard (review C10) — or None if the tar cannot
    be scanned."""
    k1, k2 = set(), set()
    n_jpg = 0
    try:
        with tarfile.open(tar_path, "r") as tf:
            for m in tf:
                n = m.name
                if n.endswith(".jpg"):
                    n_jpg += 1
                if n.endswith(".img1.jpg"):
                    k1.add(n[:-9])
                elif n.endswith(".img2.jpg"):
                    k2.add(n[:-9])
    except Exception as e:
        logger.warning(f"  tar namelist scan failed for {tar_path}: {e}")
        return None
    return len(k1 & k2), len(k1), n_jpg


def v2_check_pair_schema(tar_path, n_img1, n_jpg):
    """--v2 guard (review C10): a tar with .jpg members but ZERO .img1.jpg
    members is a single-frame (expansion-schema) tar — the img1/img2 pair
    pipeline would silently extract nothing from it. Hard error."""
    if n_img1 == 0 and n_jpg > 0:
        raise SystemExit(
            f"[v2] {tar_path}: expansion single-frame tars need the expansion "
            f"extraction mode (not yet implemented) — this extractor only handles "
            f"img1/img2 pair tars ({n_jpg} .jpg member(s), 0 .img1.jpg).")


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


_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)


def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    ne = 2.0 * (e - MIN_EASTING) / (MAX_EASTING - MIN_EASTING) - 1.0
    nn_ = 2.0 * (n - MIN_NORTHING) / (MAX_NORTHING - MIN_NORTHING) - 1.0
    return ne, nn_


def fast_draft_transform(img_bytes: bytes) -> torch.Tensor:
    """JPEG draft decode at reduced resolution + resize + center crop.

    Uses PIL Image.draft() to decode at ~1/4 resolution in the DCT domain
    (3.8× faster than full decode for 13.4 MP images), then bilinear resize
    to TARGET_SIZE and center crop.
    """
    img = Image.open(io.BytesIO(img_bytes))
    # draft() hints the JPEG decoder to output at a smaller size directly
    # from DCT coefficients — never decompresses the full 13.4 MP
    img.draft("RGB", (TARGET_SIZE, TARGET_SIZE))
    img.load()
    img = img.convert("RGB")

    # Now img is ~768×1088 (1/4 of original). Resize to target.
    w, h = img.size
    scale = TARGET_SIZE / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    t = T.ToImage()(img)
    _, th, tw = t.shape
    dy = (th - TARGET_SIZE) // 2
    dx = (tw - TARGET_SIZE) // 2
    return t[:, dy:dy+TARGET_SIZE, dx:dx+TARGET_SIZE]


def decode_sample_raw(sample):
    """WebDataset raw decoder: receives raw bytes, does fast draft decode."""
    key = sample.get("__key__", "")
    url = sample.get("__url__", "")

    img1_bytes = sample.get("img1.jpg", b"")
    img2_bytes = sample.get("img2.jpg", b"")

    meta_bytes = sample.get("meta.json", b"{}")
    try:
        meta = json.loads(meta_bytes)
    except Exception:
        meta = {}

    try:
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0

    t1 = fast_draft_transform(img1_bytes)
    t2 = fast_draft_transform(img2_bytes)
    ne, nn_ = normalize_coords_lv95(lat, lon)
    # Return shard URL so we can split outputs per-shard
    return t1, t2, ne, nn_, key, url


def collate_fn(batch):
    img1s, img2s, eastings, northings, keys, urls = zip(*batch)
    all_imgs = torch.stack(img1s + img2s, dim=0)
    coords = torch.tensor(list(zip(eastings, northings)) * 2, dtype=torch.float32)
    sample_keys = list(keys) + list(keys)
    image_types = ["img1"] * len(keys) + ["img2"] * len(keys)
    # Track which shard each PAIR came from (only need once per pair, not per img)
    return all_imgs, coords, sample_keys, image_types, list(urls)


def discover_shards(shard_dirs=None, v2_mode=False):
    """Map tar basename -> path.

    ``shard_dirs`` given (D16 explicit allow-list): scan ONLY those directories,
    non-recursively — the SHARD_ROOTS + /media auto-scan below is used ONLY in
    legacy default mode (no --shard-dir).
    """
    if shard_dirs:
        return enumerate_explicit_shard_dirs(shard_dirs, v2_mode, legacy_pattern="*.tar")
    roots = list(SHARD_ROOTS)
    for base in sorted(glob.glob("/media/jubooz/*")):
        roots += [base, os.path.join(base, "shards"),
                  os.path.join(base, "finished_shards"), os.path.join(base, "Shards")]
    seen = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for p in sorted(glob.glob(os.path.join(root, "*.tar"))):
            seen.setdefault(os.path.basename(p), p)
    logger.info(f"  discovered {len(seen)} unique tars across mounted drives")
    return seen


# ───────────────────────────── GPU Normalisation ────────────────────────────
_gpu_mean = None
_gpu_std = None


def gpu_preprocess(imgs_uint8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move uint8 batch to GPU, convert to bf16, normalise — fused."""
    global _gpu_mean, _gpu_std
    if _gpu_mean is None:
        _gpu_mean = IMAGENET_MEAN.to(device=device, dtype=torch.bfloat16)
        _gpu_std = IMAGENET_STD.to(device=device, dtype=torch.bfloat16)
    imgs = imgs_uint8.to(device=device, non_blocking=True)
    imgs = imgs.to(dtype=torch.bfloat16).div_(255.0)
    imgs.sub_(_gpu_mean).div_(_gpu_std)
    return imgs


# ─────────────── Double-buffered async prefetch with CUDA streams ───────────
class AsyncPrefetcher:
    """Overlaps GPU H2D transfer of the NEXT batch with inference on CURRENT."""

    def __init__(self, loader, device):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch = None
        self._preload()

    def _preload(self):
        try:
            imgs_uint8, coords, skeys, stypes, urls = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            imgs_gpu = gpu_preprocess(imgs_uint8, self.device)
        self.next_batch = (imgs_gpu, coords, skeys, stypes, urls)

    def __iter__(self):
        return self

    def __next__(self):
        if self.next_batch is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.next_batch
        self._preload()
        return batch


def finalize_chunk_shards(shard_data, chunk_shards, output_dir, expected_pairs,
                          chunk_error, v2_mode):
    """Write per-shard .pt files under the D16 full-consumption + reconciliation
    contract (see module docstring).

    shard_data:     url -> {"embs": [...], "coords": [...], "keys": [...], "types": [...]}
    chunk_shards:   [(basename, path)] scheduled for this chunk
    expected_pairs: basename -> complete-pair count from the tar namelist scan
                    (None = scan failed)
    chunk_error:    the exception that aborted the chunk loop, or None

    On chunk_error, only shards PROVEN fully consumed (rows == 2*complete_pairs)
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
    saved = failed = 0
    for base, path in chunk_shards:
        d = by_url.get(path)
        if d is None:
            d = by_base.get(os.path.basename(path))
        rows = len(d["keys"]) if d else 0
        ep = expected_pairs.get(base)
        exp_rows = None if ep is None else 2 * ep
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
        out_path = os.path.join(output_dir, f"{stem}.pt")

        all_emb = torch.cat(d["embs"], dim=0)
        all_c = torch.cat(d["coords"], dim=0)
        assert all_emb.shape[0] == len(d["keys"]) == len(d["types"])

        torch.save({"embeddings": all_emb, "coords": all_c,
                    "sample_keys": d["keys"], "image_type": d["types"]},
                   out_path + ".tmp")
        os.rename(out_path + ".tmp", out_path)

        if exp_rows is not None and rows != exp_rows:
            if v2_mode:
                os.rename(out_path, out_path + ".partial")
                record_failed_shard(output_dir, base,
                                    f"row-count reconciliation FAILED: rows={rows} "
                                    f"expected={exp_rows} (complete_pairs={ep}); kept as .pt.partial")
                logger.error(f"  [reconcile] {base}: rows={rows} != expected={exp_rows} "
                             f"— renamed to .pt.partial (--v2 enforcing)")
                failed += 1
                continue
            record_failed_shard(output_dir, base,
                                f"WARN-ONLY row-count mismatch (legacy mode): rows={rows} "
                                f"expected={exp_rows}")
            logger.warning(f"  [reconcile] {base}: rows={rows} != expected={exp_rows} "
                           f"(warning-only in legacy mode)")
        elif exp_rows is None and v2_mode:
            # defensive: --v2 excludes unscannable tars up front, but never certify blind
            os.rename(out_path, out_path + ".partial")
            record_failed_shard(output_dir, base,
                                "reconciliation impossible (tar scan failed); kept as .pt.partial")
            failed += 1
            continue
        saved += 1
    return saved, failed


def process_chunk(model, device, shard_list, chunk_idx, total_chunks,
                  global_shard_offset, total_remaining, total_start,
                  output_dir=None, v2_mode=False):
    """Process a chunk of shards using multi-shard DataLoader.

    Uses raw (no-decode) WebDataset so we control JPEG decoding with draft().
    Each DataLoader worker gets assigned different .tar files via
    WebDataset's automatic shard splitting (nodesplitter/workersplitter).

    D16: per-shard .pts are written by finalize_chunk_shards ONLY for tars
    proven fully consumed; failures land in failed_shards.txt.
    Returns (saved, failed).
    """
    output_dir = output_dir or OUTPUT_DIR

    logger.info(f"\n{'='*60}")
    logger.info(f"CHUNK {chunk_idx+1}/{total_chunks}: {len(shard_list)} shards")
    logger.info(f"{'='*60}")

    # D16 row-count reconciliation pre-scan (tar headers only, no extraction)
    expected_pairs = {}
    pre_failed = 0
    kept = []
    for name, path in shard_list:
        scan = scan_tar_complete_pairs(path)
        if scan is None:
            expected_pairs[name] = None
            if v2_mode:
                record_failed_shard(output_dir, name,
                                    "tar namelist scan failed — shard skipped in --v2 mode")
                pre_failed += 1
            else:
                kept.append((name, path))
        else:
            ep, n_img1, n_jpg = scan
            if v2_mode:
                v2_check_pair_schema(path, n_img1, n_jpg)  # C10 hard error
            expected_pairs[name] = ep
            kept.append((name, path))
    shard_list = kept
    shard_paths = [path for _, path in shard_list]
    if not shard_paths:
        return 0, pre_failed

    chunk_t0 = time.time()

    # Multi-shard: WebDataset splits shards across workers automatically!
    # With 40 shards and 20 workers, each worker gets ~2 shards to read in
    # parallel — no contention on a single tar file.
    dataset = (
        wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                       handler=wds.warn_and_continue)
        .map(decode_sample_raw, handler=wds.warn_and_continue))

    dl = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=True, prefetch_factor=PREFETCH)

    # Per-shard accumulators: URL → {embs, coords, keys, types}
    shard_data = defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": []})
    n_imgs = 0
    chunk_error = None

    try:
        prefetcher = AsyncPrefetcher(dl, device)
        for bi, (imgs_bf16, coords, skeys, stypes, urls) in enumerate(prefetcher):
            emb = F.normalize(model(imgs_bf16), p=2, dim=-1).cpu()

            # Split results by source shard URL
            # Each batch has B pairs → B*2 images. urls has B entries (one per pair).
            B = len(urls)
            for j in range(B):
                url = urls[j]
                # img1 is at index j, img2 is at index B+j
                shard_data[url]["embs"].append(emb[j].unsqueeze(0))
                shard_data[url]["embs"].append(emb[B + j].unsqueeze(0))
                shard_data[url]["coords"].append(coords[j].unsqueeze(0))
                shard_data[url]["coords"].append(coords[B + j].unsqueeze(0))
                shard_data[url]["keys"].append(skeys[j])
                shard_data[url]["keys"].append(skeys[B + j])
                shard_data[url]["types"].append(stypes[j])
                shard_data[url]["types"].append(stypes[B + j])

            n_imgs += imgs_bf16.size(0)
            if (bi + 1) % 20 == 0:
                elapsed = time.time() - chunk_t0
                rate = n_imgs / elapsed if elapsed > 0 else 0
                logger.info(f"  batch {bi+1}: {n_imgs} images ({rate:.0f} img/s)")
    except Exception as e:
        chunk_error = e
        logger.warning(f"  error in chunk: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()

    # Save per-shard .pt files (D16 full-consumption + reconciliation contract)
    saved, failed = finalize_chunk_shards(shard_data, shard_list, output_dir,
                                          expected_pairs, chunk_error, v2_mode)
    failed += pre_failed

    chunk_dt = time.time() - chunk_t0
    chunk_rate = n_imgs / chunk_dt if chunk_dt > 0 else 0
    elapsed_total = time.time() - total_start
    shards_done = global_shard_offset + saved
    rate_shards = shards_done / elapsed_total * 60 if elapsed_total > 0 else 0
    eta = (total_remaining - shards_done) / rate_shards if rate_shards > 0 else float("inf")

    logger.info(f"  chunk {chunk_idx+1} done: {saved} shards, {n_imgs} imgs "
                f"in {chunk_dt:.0f}s ({chunk_rate:.0f} img/s)")
    logger.info(f"  PROGRESS: {shards_done}/{total_remaining} shards | "
                f"{rate_shards:.1f} shards/min | ETA: {eta:.0f} min")

    del shard_data
    torch.cuda.empty_cache()
    return saved, failed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="DINOv3 vith16plus embedding extractor "
                    "(v1-compatible defaults; --v2 for the audited provenance mode)")
    ap.add_argument("--shard-dir", action="append", dest="shard_dirs", metavar="DIR", default=None,
                    help="explicit allow-listed shard directory (repeatable, scanned "
                         "non-recursively); when given, the SHARD_ROOTS + /media auto-scan is "
                         "NOT used. REQUIRED with --v2.")
    ap.add_argument("--output-dir", default=None, metavar="DIR",
                    help=f"output directory for per-shard .pt files (default: {OUTPUT_DIR}). "
                         "REQUIRED with --v2.")
    ap.add_argument("--v2", action="store_true",
                    help="v2 provenance mode (D16): requires --shard-dir + --output-dir, refuses "
                         "dataset-* tars and canonical v1 output dirs, writes a run manifest, "
                         "and enforces tar-vs-.pt row-count reconciliation.")
    return ap


def validate_cli(args, parser):
    if args.v2:
        if not args.shard_dirs:
            parser.error("--v2 requires at least one --shard-dir")
        if not args.output_dir:
            parser.error("--v2 requires --output-dir")
        v2_check_output_dir(args.output_dir)
    return args


@torch.inference_mode()
def main(args=None):
    v2_mode = bool(args and args.v2)
    output_dir = os.path.realpath(args.output_dir) if (args and args.output_dir) else OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Discover & resume (before model load — cheap, and --v2 refusals fire early) ──
    shard_map = discover_shards(args.shard_dirs if args else None, v2_mode)
    logger.info(f"shards discovered: {len(shard_map)}")
    completed = {os.path.basename(f).replace(".pt", ".tar")
                 for f in glob.glob(os.path.join(output_dir, "*.pt"))}
    remaining = [(name, path) for name, path in sorted(shard_map.items())
                 if name not in completed]
    logger.info(f"completed: {len(completed)} | remaining (mounted): {len(remaining)}")

    if v2_mode:
        write_run_manifest(
            output_dir=output_dir, args=args, shard_dirs=args.shard_dirs,
            tar_basenames=list(shard_map),
            model_id=f"{HUB_REPO}/{HUB_MODEL}", weights_path=WEIGHTS_PATH,
            dtype_policy="weights bf16; forward bf16; torch.compile(reduce-overhead); "
                         "L2-normalized output; embeddings stored bf16, coords f32",
            extra={"batch_size": BATCH_SIZE, "num_workers": NUM_WORKERS,
                   "chunk_size": CHUNK_SIZE, "target_size": TARGET_SIZE})

    if not remaining:
        logger.info("Nothing to do for currently-mounted drives.")
        return 0

    # ── Load model ──────────────────────────────────────────────────────────
    logger.info(f"Loading {HUB_MODEL} (pretrained=False)...")
    model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=False)
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(dtype=torch.bfloat16, device=device).eval()

    # ── Compile model ───────────────────────────────────────────────────────
    logger.info("Compiling model with torch.compile(mode='reduce-overhead')...")
    model = torch.compile(model, mode="reduce-overhead")

    logger.info("Warmup: compiling Triton kernels...")
    warmup_t0 = time.time()
    dummy = torch.zeros(BATCH_SIZE, 3, TARGET_SIZE, TARGET_SIZE,
                        dtype=torch.bfloat16, device=device)
    out = model(dummy)
    out_dim = int(out.shape[-1])
    logger.info(f"Warmup done in {time.time()-warmup_t0:.1f}s. output dim = {out_dim}")
    assert out_dim == EXPECTED_DIM, f"expected {EXPECTED_DIM}D, got {out_dim}D"
    del dummy, out
    torch.cuda.empty_cache()

    # ── Interleave across drives for I/O parallelism ────────────────────────
    drive_groups = defaultdict(list)
    for name, path in remaining:
        parts = path.split("/")
        drive = "/".join(parts[:4]) if len(parts) >= 4 else "unknown"
        drive_groups[drive].append((name, path))

    interleaved = []
    drive_iters = {d: iter(shards) for d, shards in drive_groups.items()}
    while drive_iters:
        exhausted = []
        for drive, it in drive_iters.items():
            try:
                interleaved.append(next(it))
            except StopIteration:
                exhausted.append(drive)
        for d in exhausted:
            del drive_iters[d]

    logger.info(f"Drives: {', '.join(f'{d}: {len(s)}' for d, s in drive_groups.items())}")

    # ── Process in multi-shard chunks ───────────────────────────────────────
    total_start = time.time()
    total_saved = 0
    total_failed = 0
    chunks = [interleaved[i:i+CHUNK_SIZE] for i in range(0, len(interleaved), CHUNK_SIZE)]

    for ci, chunk in enumerate(chunks):
        saved, failed = process_chunk(
            model, device, chunk, ci, len(chunks),
            total_saved, len(remaining), total_start,
            output_dir=output_dir, v2_mode=v2_mode)
        total_saved += saved
        total_failed += failed

    total_elapsed = (time.time() - total_start) / 60
    if total_failed:
        logger.error(f"DONE WITH FAILURES — {total_saved} shards saved, {total_failed} shards "
                     f"failed in {total_elapsed:.1f} min; see "
                     f"{os.path.join(output_dir, FAILED_SHARDS_FILENAME)}")
        return 1
    logger.info(f"\nDONE {total_saved} shards in {total_elapsed:.1f} min")
    logger.info("Re-run after mounting the remaining drives to extract the rest.")
    return 0


if __name__ == "__main__":
    _parser = build_arg_parser()
    _args = validate_cli(_parser.parse_args(), _parser)
    sys.exit(main(_args) or 0)
