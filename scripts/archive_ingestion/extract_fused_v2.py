"""
EXPERIMENTAL — Fused decode-once / feed-3-backbones v2 extractor (NOT WIRED IN)
================================================================================
STATUS: DESIGN SKELETON (2026-07-15). Not referenced by any driver, doc, or
chain. Do NOT run against production shards until:
  (1) `--bench` has been run and the peak-VRAM report fits with >=2 GB headroom,
  (2) `--equivalence N` has been run vs the three solo extractors on a sample
      shard and per-model cosine >= 0.9999 (518-sized inputs should be ~exact).

WHY. Today each of the three extractors (extract_7b / extract_vith16plus /
extract_vjepa2_embeddings.py) separately opens the tars, decodes every JPEG,
and preprocesses — 3 passes over disk, 3x JPEG decode. This script decodes
each image ONCE and runs the three model forwards sequentially per batch,
writing three independent .pt streams under the full v2/D16 provenance
contract.

HONEST ACCOUNTING (see bench data in training_data_vjepa2/bench_report.json).
Decode was never the GPU bottleneck — with DataLoader workers it is hidden
behind the forward in every pass (v1 13.4MP draft decode measured 27.5
ms/img/core = 436 img/s @ 12 workers; v2 crops are 518^2 / ~1024px, so ~3-10
ms/img/core => 2,000-6,000 img/s at 20 workers vs a 9-11 img/s fused GPU
demand). What fusion buys is:
  - ONE campaign instead of three (no pass-2/3 scheduling, no per-pass
    dataloader respawns, ~2 fewer full ~1 TB tar-read passes, ~2 x ~110
    CPU-core-hours of decode not repeated);
  - expansion crops (transient, D14) deletable per-shard immediately after the
    fused extraction instead of surviving until pass 3;
  - retrieve||extract overlap (PROGRAM_SPEC section 4) covers the WHOLE
    campaign, not just the first backbone;
  - identical row order across the three outputs BY CONSTRUCTION (one decode
    order feeds all three streams) — structurally eliminates the F8 class of
    cross-variant row-scramble bugs;
  - the natural place to also take the 7B torch.compile / batch headroom
    (PROGRAM_SPEC: "~1.5-2x headroom"), which is the actually-large GPU-day
    lever (~3-5 days), vs ~1-2 days from fusion proper.

PREPROCESSING — the three recipes do NOT genuinely match; ONE decode, THREE
faithful tensor lanes from the same decoded PIL image:
  lane A (7B):    full decode -> ToImage -> f32 scale -> (if != 518^2: Resize
                  518 bicubic+antialias + CenterCrop) -> ImageNet normalize on
                  CPU f32; cast bf16 at forward. EXACT extract_7b recipe.
  lane B (vith):  (if != 518^2: PIL bilinear resize short side 518 + center
                  crop) -> uint8 CHW; GPU: bf16 /255 -> normalize. EXACT
                  extract_vith16plus recipe MINUS the draft() hint (see below).
  lane C (vjepa2): PIL bicubic resize short side 438 + center crop 384 ->
                  uint8 CHW; GPU: f32 /255 -> normalize; forward under
                  autocast-bf16 with f32 weights (RoPE q/k upcast — do NOT
                  bf16 the weights). EXACT extract_vjepa2 recipe MINUS draft.
  DEVIATION (documented, deliberate): the fused decode is a FULL decode with
  no Image.draft() hint. VERIFIED against PIL/JpegImagePlugin.py:444 —
  draft picks scale = min(w // target_w, h // target_h) and then the largest
  s in [8,4,2,1] with scale >= s, so it is a NO-OP unless BOTH dimensions are
  >= 2x the target. The threshold is therefore PER-LANE, not global:
    lane B (vith, target 518) -> draft only fires at min(w,h) >= 1036
    lane C (vjepa2, target 438) -> draft fires at min(w,h) >= 876   <-- LOWER
    lane A (7B) -> solo extractor uses .decode("pil") = full decode already,
                   so lane A is EXACTLY the solo recipe, always.
  Against the real v2 size mix (D7/D14):
    corrected core 518^2 (~5.46M)  -> no draft in ANY lane; fused == solo exactly.
    seq 1024x768   (~1.53M)        -> min side 768 < 876; no draft; fused == solo.
    expansion thumb_1024 (~6.84M)  -> longest side pinned 1024, so typical 4:3
      /3:4 frames have min side ~768 -> no draft -> fused == solo. BUT a
      near-square/square UGC frame (min side >= 876, e.g. 1024x1024) DOES draft
      in the SOLO vjepa2 (decodes ~512 then bicubic 512->438) while the fused
      lane C decodes 1024 and bicubic 1024->438. Those rows are NOT numerically
      identical to a solo vjepa2 run. Full decode is the higher-fidelity side,
      so the fused stream is the better one — but two consequences are load-bearing:
        (a) --equivalence MUST include near-square >=876px frames, or it will
            report a false-clean pass (the 518^2 core is trivially exact);
        (b) a vjepa2 hole must NOT be refilled by the solo extractor for those
            frames — it would mix two preprocessing regimes inside one variant.
            Refill with THIS script (--models vjepa2) instead.
  Recorded in the run manifest as decode="full-no-draft".
  DEVIATION 2: sample completeness = img1+img2 present (meta.json optional,
  vith/vjepa2 convention) for ALL THREE streams, so the streams stay
  row-parallel. The solo 7B extractor would DROP meta-less samples (its
  to_tuple contract); the fused 7B stream keeps them with coords (0,0), same
  as vith/vjepa2 always did. v2 tars always carry per-sample meta, so this is
  theoretical.
  ROW ORDER: pair-interleaved (row 2j = img1, 2j+1 = img2 of pair j) for ALL
  three streams — the vjepa2/v2-join convention. The v1 7B/vith collate was
  blocked (img1s then img2s); all v2 consumers key on (stem, sample_key,
  image_type), never on position (D16 / industry manifest), so this is safe
  and makes the three streams positionally identical.

VRAM BUDGET (RTX 5090; card reports Total 33.67 GB; sequential forwards =>
activation peaks do not stack, weights do). THIS IS THE #1 RISK — READ IT.
  weights (co-resident, unavoidable):
      7B bf16 13.43 + vith bf16 1.68 + vjepa2 f32 7.40           = 22.51 GB
  That is 67% of the card spent before a single activation.

  The 7B activation peak is NOT KNOWN and CANNOT be settled from existing logs.
  extract_7b_embeddings.log records memory_allocated (13.43 GB after load =
  weights only; 13.62 GB mid-shard) — a POINT-IN-TIME sample that misses the
  in-forward peak entirely. It never calls max_memory_allocated(). The only
  upper-bound signal is mid-shard Reserved: 30.08 GB of 33.67 GB, i.e. the
  caching allocator grew to ~30 GB while running the 7B ALONE at 48 pairs.
  Reserved >= peak allocated, so 7B transient @96 imgs is <= ~16.6 GB; it is
  probably lower (the v1 7B extractor builds a NEW loader per shard, so every
  shard ends on a differently-shaped partial batch -> per-shape allocator pools
  -> reserved inflates by fragmentation). Analytically a 7B block's live set is
  ~90-100 MB/img (1029 tokens x 4096 bf16, SwiGLU FFN, fp32 RoPE) => ~9 GB @96.
  So the honest bracket is 7B transient ~9-16 GB @ 96 imgs, ~6-11 @ 64, ~3-5.5 @ 32.

  DO NOT reuse vjepa2's activation numbers for the 7B (an earlier draft of this
  file did): bench_report.json's 42 MB/img is for 576 tokens x 1664 dim; the 7B
  is 1.79x the tokens and 2.46x the width => ~4.4x the per-image footprint.

  fused peak = 22.51 + 7B transient:
      @ 48 pairs (96 imgs): 31.5 - 39 GB  -> EXPECTED OOM. Do not start here.
      @ 32 pairs (64 imgs): 28.5 - 33.5 GB -> borderline; may OOM at the top.
      @ 16 pairs (32 imgs): 25.5 - 28 GB  -> ~6-8 GB headroom. SAFE START.
  Default is therefore 16 pairs, NOT 32/48. Throughput is batch-flat for these
  ViTs (vjepa2 measured 56.6-57.2 img/s eager and 72.7-74.6 compiled across
  32-128 pairs; 32 imgs x 1029 tokens still gives a [32928, 4096] GEMM, far past
  the point where the 5090 saturates), so the small batch costs ~nothing.
  --bench is a HARD GATE: it resets peak stats and reports max_memory_allocated
  AND max_memory_reserved with all models resident. Require >= 2 GB headroom on
  RESERVED (not allocated — reserved is what actually OOMs).
  FALLBACK if --bench shows < 2 GB headroom: --models 7b,vith16plus (weights
  only 15.1 GB, ~13-18 GB headroom for the 7B transient => comfortable at 48
  pairs) + a solo vjepa2 pass. This keeps ~2/3 of the fusion benefit and is the
  RECOMMENDED default until the bench says otherwise.

PROJECTED CAMPAIGN (13.8M images, all three) — AND THE HONEST BIT: FUSION
BUYS ~ZERO GPU-DAYS. Sequential forwards on one GPU sum to exactly what three
separate passes' forwards sum to. Decode was never the gate (see above), so
removing 2/3 of the decode removes 2/3 of work that was already free.
  per-image forward @ 518^2 / 384^2 on the 5090:
    7B      83.3 ms  (from the 12 img/s peak; MEASURED, eager)
    vith    ~10.8 ms (ESTIMATE, not measured — FLOPs-scaled: 1.73 TFLOP/img at
                      the ~160-166 TFLOP/s effective rate that the 7B and
                      vjepa2 measurements independently agree on)
    vjepa2  13.4 ms  (MEASURED, 74.6 img/s compiled; 17.5 ms eager)
  three separate passes, GPU time only:
    7B 13.3 d + vith 1.7 d + vjepa2 2.1 d                    = 17.2 GPU-days
  fused, 7B eager:  83.3+10.8+13.4 = 107.5 ms -> 9.30 img/s  = 17.2 GPU-days
  => identical. The fusion delta is second-order (one warmup, one resume scan).

  WHERE THE TIME ACTUALLY IS, and what actually moves it:
  1. torch.compile on the 7B is THE GPU lever. It is 78% of the fused forward.
     At +15-30% -> 64-72 ms -> fused 88-96 ms -> 10.4-11.4 img/s ->
     14.0-15.4 GPU-days. SAVES ~2-3 GPU-days. Nothing else comes close.
  2. Per-pass NON-GPU overhead, which fusion pays ONCE instead of 3x. This is
     measured and it is not small: the v1 7B campaign's modal sustained rate was
     9-10 img/s against a 12 img/s forward ceiling (extract_7b_embeddings.log:
     1176 samples at "9 img/s", 979 at "10 img/s", 184 at "12 img/s") => ~20%
     of that pass was not forward compute. Worse, the older per-shard-loader
     vith build logged 4-8 img/s on 400-500-image apple-recovery shards
     (extract_vith16plus_embeddings.log) — ~10-20x under its GPU ceiling,
     because a 20-worker DataLoader was respawned per shard over slow media.
     A fast model behind a per-shard loader is ALL overhead. Fusing vith+vjepa2
     into the 7B pass makes their fixed costs vanish rather than repeat.
     NOTE extract_7b_embeddings.py STILL builds a per-shard loader (line ~430);
     vith and vjepa2 were since upgraded to CHUNK=40 shards per loader. Chunking
     the 7B is a cheap win available WITHOUT fusion.
  3. Not-GPU-days but real: ~2 fewer full tar-read passes (~1 TB each), ~2x
     ~110 CPU-core-hours of decode not repeated, D14 transient expansion/fov90
     crops deletable per-shard right after the single pass instead of surviving
     until pass 3, and identical row order across the three streams BY
     CONSTRUCTION (structurally kills the F8 cross-variant row-scramble class).
  HONEST TOTAL: fused + 7B-compiled ~14-15.4 GPU-days + M1 fov90 ladder
  (7B-only, ~3.3M) 2.4-3.1 => ~17-18.5 GPU-days vs the 22-25 budgeted. Of that
  ~5-7 day saving, roughly 2-3 days is torch.compile, ~2-4 days is overhead
  amortization + the 7B chunking fix, and ~0 days is decode fusion per se.

FAILURE ISOLATION:
  - decode failure (corrupt member) -> the sample yields no rows for ANY
    stream (parity preserved); the shard then fails row-count reconciliation
    identically in all three streams (.pt.partial) — same semantics as the
    solo extractors.
  - CUDA/runtime error in ANY forward -> the CUDA context is not trusted; the
    whole chunk fails for ALL streams (recorded in each stream's
    failed_shards.txt), processing continues with the next chunk.
  - per-stream .pt / .pt.partial / failed_shards.txt are fully independent, so
    a hole in one backbone can be refilled later by the matching SOLO
    extractor (outputs are join-compatible by (stem, sample_key, image_type)).

CLI (v2-only — there is no legacy mode for the fused path):
  conda run -n baukultur_vpr python scripts/archive_ingestion/extract_fused_v2.py \
      --v2 --shard-dir DIR [--shard-dir DIR ...] --output-root DIR \
      [--models 7b,vith16plus,vjepa2] [--batch-pairs 32] [--workers 20] \
      [--compile-7b] [--bench] [--equivalence N]
Outputs: <output-root>/{7b,vith16plus,vjepa2}/<v2_shard_key stem>.pt with the
native per-model dict {embeddings[N,D] bf16, coords[N,2] f32, sample_keys[N],
image_type[N]}; run manifests + failed_shards.txt per stream.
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
import torch.nn.functional as F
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

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- repo + models -----------------------------------------------------------
VJEPA_REPO = "/home/jubooz/landscape_signatures/tools/vjepa2_repo"
WEIGHTS_7B = ("/home/jubooz/landscape_signatures/baukultur_vpr/models/weights/"
              "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth")
WEIGHTS_VITH = ("/home/jubooz/landscape_signatures/models/weights/"
                "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth")
WEIGHTS_VJEPA = ("/home/jubooz/landscape_signatures/models/weights/"
                 "vjepa2_1_vitG_384_encoder.pt")
HUB_REPO = "facebookresearch/dinov3"

DINO_SIZE = 518                      # 7B + vith input
VJEPA_CROP = 384                     # vjepa2 input
VJEPA_RESIZE_SHORT = int(VJEPA_CROP * 256 / 224)   # 438, official eval ratio

MODEL_ORDER = ("7b", "vith16plus", "vjepa2")       # forward order per batch
MODEL_SPECS = {
    "7b":         {"dim": 4096, "hub": "dinov3_vit7b16"},
    "vith16plus": {"dim": 1280, "hub": "dinov3_vith16plus"},
    "vjepa2":     {"dim": 1664, "hub": None},      # built from VJEPA_REPO
}

BATCH_PAIRS = int(os.environ.get("FUSED_BATCH_PAIRS", "16"))   # x2 imgs/step; see VRAM BUDGET
# 16 pairs = 32 imgs. NOT a throughput compromise (these ViTs are batch-flat;
# vjepa2 measured 56.6-57.2 img/s eager across 32-128 pairs) and it is the only
# setting with a defensible margin against the 22.51 GB of co-resident weights.
# Raise ONLY after --bench reports >= 2 GB headroom on max_memory_RESERVED.
NUM_WORKERS = int(os.environ.get("FUSED_WORKERS", "20"))
PREFETCH    = int(os.environ.get("FUSED_PREFETCH", "4"))
CHUNK_SIZE  = int(os.environ.get("FUSED_CHUNK", "40"))         # shards per multi-shard chunk
COMPILE_VJEPA = os.environ.get("FUSED_COMPILE_VJEPA", "1") == "1"   # proven +31%
COMPILE_VITH  = os.environ.get("FUSED_COMPILE_VITH", "1") == "1"
# 7B compile is a FLAG (not default): reduce-overhead cudagraph pools cost VRAM
# next to two other resident models; bench eager vs "default" mode first.
COMPILE_7B_MODE = os.environ.get("FUSED_COMPILE_7B_MODE", "default")

MIN_E, MAX_E = 2400000.0, 2900000.0
MIN_N, MAX_N = 1000000.0, 1350000.0
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_MEAN_T = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD_T = torch.tensor(IMAGENET_STD).view(3, 1, 1)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("extract_fused_v2.log")])
logger = logging.getLogger(__name__)
_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)

# ---------------------------------------------------------------------------
# v2 provenance contract helpers (v2/DECISIONS_2026-07-15.md D16; V2-02/V2-07)
# Shared verbatim across the extractors. Pure functions — importable and
# testable without loading any model.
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
                f"[v2] REFUSED --output-root {output_dir!r}: resolves to the canonical v1 "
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
    """Resume/output key: '<parent-dir-name>__<basename>' (review C7 — dual-FOV
    corrected tars share basenames across fov90/ vs fov72/ dirs)."""
    rp = os.path.realpath(path)
    return f"{os.path.basename(os.path.dirname(rp))}__{os.path.basename(rp)}"


def enumerate_explicit_shard_dirs(shard_dirs, v2_mode):
    """Explicit allow-list enumeration (D16), --v2 only here: scan ONLY the
    given directories, non-recursively; key by v2_shard_key; residual key
    collisions are a HARD ERROR (review C7)."""
    assert v2_mode, "the fused extractor is v2-only"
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
                f"{by_realpath[rp]!r} — rename one parent directory (review C7).")
        seen[key] = by_realpath[rp]
    return seen


def scan_tar_complete_pairs(tar_path):
    """Fast tarfile-namelist scan. Completeness = img1+img2 present (meta.json
    NOT required — fused convention for ALL streams, see module docstring
    DEVIATION 2). Returns (complete, n_img1, n_jpg) or None."""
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
    """--v2 guard (review C10): single-frame (expansion-schema) tars are a hard
    error for the pair pipeline."""
    if n_img1 == 0 and n_jpg > 0:
        raise SystemExit(
            f"[v2] {tar_path}: expansion single-frame tars need the expansion "
            f"extraction mode (not yet implemented) — this extractor only handles "
            f"img1/img2 pair tars ({n_jpg} .jpg member(s), 0 .img1.jpg).")


def record_failed_shard(output_dir, shard_name, reason):
    os.makedirs(output_dir, exist_ok=True)
    reason = " ".join(str(reason).split())
    with open(os.path.join(output_dir, FAILED_SHARDS_FILENAME), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{shard_name}\t{reason}\n")


def write_run_manifest(output_dir, args, shard_dirs, tar_basenames, model_id,
                       weights_path, dtype_policy, extra=None):
    manifest = {
        "schema": "extractor_run_manifest/v1",
        "script": os.path.abspath(__file__),
        "argv": sys.argv[1:],
        "args": dict(vars(args)),
        "mode": "v2-fused",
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
        # fused-specific provenance
        "decode": "full-no-draft (draft is a no-op <=1036px; see module docstring)",
        "row_order": "pair-interleaved in ALL streams (row 2j=img1, 2j+1=img2)",
        "completeness_rule": "img1+img2 (meta.json optional) in ALL streams",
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


# ---------------------------------------------------------------------------
# STAGE 1 — decode once, three faithful tensor lanes (runs in worker procs)
# ---------------------------------------------------------------------------
_resize_7b = T.Resize(DINO_SIZE, interpolation=T.InterpolationMode.BICUBIC, antialias=True)
_crop_7b = T.CenterCrop(DINO_SIZE)
_normalize_7b = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def _lanes_from_bytes(img_bytes: bytes):
    """ONE full JPEG decode -> (laneA_f32_518, laneB_u8_518, laneC_u8_384).

    laneA: exact extract_7b adaptive_transform (f32, CPU-normalized).
    laneB: exact extract_vith16plus fast_draft_transform minus the draft hint
           (uint8; GPU normalizes in bf16).
    laneC: exact extract_vjepa2 fast_draft_transform minus the draft hint
           (uint8; GPU normalizes in f32).
    """
    img = Image.open(io.BytesIO(img_bytes))
    img.load()
    img = img.convert("RGB")                      # THE single decode
    w, h = img.size

    # --- lane A: 7B (float32 path, torchvision ops) ---
    ta = T.ToImage()(img)
    ta = T.ToDtype(torch.float32, scale=True)(ta)
    if not (h == DINO_SIZE and w == DINO_SIZE):
        ta = _crop_7b(_resize_7b(ta))
    ta = _normalize_7b(ta)

    # --- lane B: vith (uint8 path, PIL bilinear) ---
    if h == DINO_SIZE and w == DINO_SIZE:
        tb = T.ToImage()(img)                     # no resize/crop needed
    else:
        scale = DINO_SIZE / min(w, h)
        imgb = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
        tb = T.ToImage()(imgb)
        _, th, tw = tb.shape
        dy, dx = (th - DINO_SIZE) // 2, (tw - DINO_SIZE) // 2
        tb = tb[:, dy:dy + DINO_SIZE, dx:dx + DINO_SIZE]

    # --- lane C: vjepa2 (uint8 path, PIL bicubic 438 -> crop 384) ---
    scale = VJEPA_RESIZE_SHORT / min(w, h)
    imgc = img.resize((max(int(w * scale), VJEPA_CROP), max(int(h * scale), VJEPA_CROP)),
                      Image.Resampling.BICUBIC)
    tc = T.ToImage()(imgc)
    _, th, tw = tc.shape
    dy, dx = (th - VJEPA_CROP) // 2, (tw - VJEPA_CROP) // 2
    tc = tc[:, dy:dy + VJEPA_CROP, dx:dx + VJEPA_CROP]

    return ta, tb.contiguous(), tc.contiguous()


def decode_sample_fused(sample):
    """webdataset raw sample -> per-pair lanes + identity."""
    meta = {}
    try:
        meta = json.loads(sample.get("meta.json", b"{}"))
    except Exception:
        pass
    try:
        lat, lon = float(meta.get("lat", 0.0)), float(meta.get("lon", 0.0))
    except Exception:
        lat, lon = 0.0, 0.0
    a1, b1, c1 = _lanes_from_bytes(sample.get("img1.jpg", b""))
    a2, b2, c2 = _lanes_from_bytes(sample.get("img2.jpg", b""))
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return (a1, b1, c1, a2, b2, c2, ne, nn_,
            sample.get("__key__", ""), sample.get("__url__", ""))


def collate_fused(batch):
    """PAIR-INTERLEAVED for ALL streams: row 2j = img1, 2j+1 = img2 of pair j."""
    a1, b1, c1, a2, b2, c2, es, ns, keys, urls = zip(*batch)
    A, Bt, Ct, coords, skeys, stypes = [], [], [], [], [], []
    for j in range(len(keys)):
        A.extend((a1[j], a2[j])); Bt.extend((b1[j], b2[j])); Ct.extend((c1[j], c2[j]))
        coords.extend(((es[j], ns[j]), (es[j], ns[j])))
        skeys.extend((keys[j], keys[j]))
        stypes.extend(("img1", "img2"))
    return (torch.stack(A, 0),                     # [2B,3,518,518] f32 (normalized)
            torch.stack(Bt, 0),                    # [2B,3,518,518] u8
            torch.stack(Ct, 0),                    # [2B,3,384,384] u8
            torch.tensor(coords, dtype=torch.float32), skeys, stypes, list(urls))


def make_loader(shard_paths, batch_pairs, workers):
    ds = (wds.WebDataset(shard_paths, shardshuffle=False, empty_check=False,
                         handler=wds.warn_and_continue)
          .map(decode_sample_fused, handler=wds.warn_and_continue))
    kw = dict(batch_size=batch_pairs, num_workers=workers,
              collate_fn=collate_fused, pin_memory=True)
    if workers > 0:
        kw["prefetch_factor"] = PREFETCH
    return torch.utils.data.DataLoader(ds, **kw)


# ---------------------------------------------------------------------------
# STAGE 2 — models (weights co-resident; forwards sequential per batch)
# ---------------------------------------------------------------------------
def build_7b(device, compile_mode=None):
    model = torch.hub.load(HUB_REPO, MODEL_SPECS["7b"]["hub"], pretrained=False)
    sd = torch.load(WEIGHTS_7B, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(dtype=torch.bfloat16, device=device).eval()
    if compile_mode:
        # NOT reduce-overhead by default: cudagraph pools cost VRAM next to two
        # other resident models. Bench "default" / "max-autotune-no-cudagraphs".
        model = torch.compile(model, mode=compile_mode)
    return model


def build_vith(device, compiled=True):
    model = torch.hub.load(HUB_REPO, MODEL_SPECS["vith16plus"]["hub"], pretrained=False)
    sd = torch.load(WEIGHTS_VITH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(dtype=torch.bfloat16, device=device).eval()
    if compiled:
        model = torch.compile(model, mode="reduce-overhead")
    return model


def build_vjepa(device, compiled=True):
    sys.path.insert(0, VJEPA_REPO)
    from app.vjepa_2_1.models import vision_transformer as vit21
    model = vit21.vit_gigantic_xformers(
        img_size=(VJEPA_CROP, VJEPA_CROP), patch_size=16, num_frames=2, tubelet_size=2,
        use_rope=True, uniform_power=True, img_temporal_dim_size=1,
        use_sdpa=True, use_activation_checkpointing=False)
    sd = torch.load(WEIGHTS_VJEPA, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    # KEEP weights float32 + autocast-bf16 forward (RoPE upcasts q/k; a
    # manually-bf16 model dtype-mismatches v in SDPA). 7.4 GB VRAM — budgeted.
    model = model.to(device=device).eval()
    if compiled:
        model = torch.compile(model, mode="reduce-overhead")
    return model


class GpuConsts:
    """Per-device normalize constants, lazily materialized."""
    def __init__(self, device):
        self.mean_bf16 = _MEAN_T.to(device=device, dtype=torch.bfloat16)
        self.std_bf16 = _STD_T.to(device=device, dtype=torch.bfloat16)
        self.mean_f32 = _MEAN_T.to(device=device, dtype=torch.float32)
        self.std_f32 = _STD_T.to(device=device, dtype=torch.float32)


def _pad_to(x, fixed_n):
    """Pad a batch to a CONSTANT image count by repeating the last frame.

    Every compiled lane needs this, not just vjepa2. torch.compile(
    mode="reduce-overhead") captures CUDA graphs per input shape: the last
    partial batch of each chunk is a new shape, which forces a recompile AND
    allocates a second static graph pool. With 22.51 GB of weights already
    resident that is a direct OOM path, and it repeats every chunk. Callers
    slice the padding back off. (The solo vjepa2 extractor does exactly this;
    the fused lanes A/B need it for the same reason once compiled.)"""
    n = x.shape[0]
    if fixed_n and n < fixed_n:
        return torch.cat([x, x[-1:].expand(fixed_n - n, -1, -1, -1)], 0), n
    return x, n


@torch.inference_mode()
def forward_7b(model, A_f32, device, fixed_n=None):
    """lane A is already CPU-normalized f32 (exact 7B recipe); cast bf16 on GPU."""
    x = A_f32.to(device=device, dtype=torch.bfloat16, non_blocking=True)
    x, n = _pad_to(x, fixed_n)
    return F.normalize(model(x), p=2, dim=-1)[:n].cpu()      # [2B,4096] bf16


@torch.inference_mode()
def forward_vith(model, B_u8, device, k: GpuConsts, fixed_n=None):
    x = B_u8.to(device=device, non_blocking=True).to(dtype=torch.bfloat16).div_(255.0)
    x = x.sub_(k.mean_bf16).div_(k.std_bf16)
    x, n = _pad_to(x, fixed_n)
    return F.normalize(model(x), p=2, dim=-1)[:n].cpu()      # [2B,1280] bf16


@torch.inference_mode()
def forward_vjepa(model, C_u8, device, k: GpuConsts, fixed_n):
    x = C_u8.to(device=device, non_blocking=True).float().div_(255.0)
    x = x.sub_(k.mean_f32).div_(k.std_f32)
    n = x.shape[0]
    if fixed_n and n < fixed_n:                    # pad for the CUDA graph shape
        x = torch.cat([x, x[-1:].expand(fixed_n - n, -1, -1, -1)], 0)
    x = x.unsqueeze(2)                             # T==1 -> image path
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        tok = model(x)                             # (N, 576, 1664)
    emb = tok.float().mean(dim=1)
    emb = F.normalize(emb, p=2, dim=-1)[:n]
    return emb.to(torch.bfloat16).cpu()            # [2B,1664] bf16


# ---------------------------------------------------------------------------
# STAGE 3 — chunked extraction with three independent output streams
# ---------------------------------------------------------------------------
def finalize_stream(shard_data, chunk_shards, output_dir, expected_pairs,
                    chunk_error, dim):
    """Per-STREAM D16 full-consumption + reconciliation finalize (v2-enforcing
    always; mirrors the solo extractors' --v2 branch). Returns (saved, failed).

    shard_data: url -> {"embs": [tensor chunks], "coords": [...],
                        "keys": [...], "types": [...]}
    Matching is by exact path with unambiguous-basename fallback (review C7).
    """
    by_url = dict(shard_data)
    base_counts = defaultdict(int)
    for url in shard_data:
        base_counts[os.path.basename(url)] += 1
    by_base = {os.path.basename(url): d for url, d in shard_data.items()
               if base_counts[os.path.basename(url)] == 1}
    saved = failed = 0
    for base, path in chunk_shards:
        d = by_url.get(path) or by_base.get(os.path.basename(path))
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
            record_failed_shard(output_dir, base, f"no rows extracted (expected_rows={exp_rows})")
            failed += 1
            continue
        stem = base.replace(".tar", "")
        out = os.path.join(output_dir, f"{stem}.pt")
        all_emb = torch.cat(d["embs"], 0)
        assert all_emb.shape[1] == dim
        assert all_emb.shape[0] == len(d["keys"]) == len(d["types"])
        torch.save({"embeddings": all_emb, "coords": torch.cat(d["coords"], 0),
                    "sample_keys": d["keys"], "image_type": d["types"]}, out + ".tmp")
        os.rename(out + ".tmp", out)
        if exp_rows is not None and rows != exp_rows:
            os.rename(out, out + ".partial")
            record_failed_shard(output_dir, base,
                                f"row-count reconciliation FAILED: rows={rows} "
                                f"expected={exp_rows} (complete_pairs={ep}); kept as .pt.partial")
            logger.error(f"  [reconcile] {base}: rows={rows} != expected={exp_rows} "
                         f"— renamed to .pt.partial")
            failed += 1
            continue
        if exp_rows is None:
            os.rename(out, out + ".partial")
            record_failed_shard(output_dir, base,
                                "reconciliation impossible (tar scan failed); kept as .pt.partial")
            failed += 1
            continue
        saved += 1
    return saved, failed


class FusedPrefetcher:
    """Moves lanes A/B/C to GPU on a side stream while the current batch runs.
    Normalization stays inside the forward_* fns (recipe-faithful dtypes)."""

    def __init__(self, loader, device):
        self.it = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.nb = None
        self._pre()

    def _pre(self):
        try:
            A, Bt, Ct, coords, skeys, stypes, urls = next(self.it)
        except StopIteration:
            self.nb = None
            return
        with torch.cuda.stream(self.stream):
            # H2D only — per-recipe dtype conversion happens in the forwards.
            A = A.to(self.device, non_blocking=True)
            Bt = Bt.to(self.device, non_blocking=True)
            Ct = Ct.to(self.device, non_blocking=True)
        self.nb = (A, Bt, Ct, coords, skeys, stypes, urls)

    def __iter__(self):
        return self

    def __next__(self):
        if self.nb is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        b = self.nb
        self._pre()
        return b


def process_chunk(models, device, consts, shard_list, ci, nch, t_all,
                  out_dirs, batch_pairs, workers):
    """One multi-shard chunk -> three .pt streams.

    models: {"7b": m, "vith16plus": m, "vjepa2": m} (subset per --models).
    out_dirs: model -> output dir. Returns (saved_total, failed_total) summed
    over streams (per-stream detail is in each stream's failed_shards.txt).
    """
    # D16 pre-scan
    expected_pairs = {}
    pre_failed = 0
    kept = []
    for name, path in shard_list:
        scan = scan_tar_complete_pairs(path)
        if scan is None:
            expected_pairs[name] = None
            for m in models:
                record_failed_shard(out_dirs[m], name,
                                    "tar namelist scan failed — shard skipped")
            pre_failed += len(models)
            continue
        ep, n_img1, n_jpg = scan
        v2_check_pair_schema(path, n_img1, n_jpg)
        expected_pairs[name] = ep
        kept.append((name, path))
    shard_list = kept
    shard_paths = [p for _, p in shard_list]
    if not shard_paths:
        return 0, pre_failed

    acc = {m: defaultdict(lambda: {"embs": [], "coords": [], "keys": [], "types": []})
           for m in models}
    n_imgs, t0 = 0, time.time()
    chunk_error = None
    fixed_n = 2 * batch_pairs
    try:
        for A, Bt, Ct, coords, skeys, stypes, urls in FusedPrefetcher(
                make_loader(shard_paths, batch_pairs, workers), device):
            # ---- sequential forwards, one H2D'd batch, three embeddings ----
            embs = {}
            if "7b" in models:
                embs["7b"] = forward_7b(models["7b"], A, device, fixed_n)
            if "vith16plus" in models:
                embs["vith16plus"] = forward_vith(models["vith16plus"], Bt, device,
                                                  consts, fixed_n)
            if "vjepa2" in models:
                embs["vjepa2"] = forward_vjepa(models["vjepa2"], Ct, device, consts, fixed_n)
            del A, Bt, Ct

            # ---- split rows by source shard (identical order in all streams) ----
            B = len(urls)
            for j in range(B):
                url = urls[j]
                for r in (2 * j, 2 * j + 1):       # pair-interleaved rows
                    for m, e in embs.items():
                        acc[m][url]["embs"].append(e[r].unsqueeze(0))
                        acc[m][url]["coords"].append(coords[r].unsqueeze(0))
                        acc[m][url]["keys"].append(skeys[r])
                        acc[m][url]["types"].append(stypes[r])
            n_imgs += 2 * B
            if n_imgs and (n_imgs // (2 * batch_pairs)) % 20 == 0:
                dt = time.time() - t0
                logger.info(f"  chunk {ci+1}: {n_imgs} imgs ({n_imgs/max(dt,1e-9):.1f} img/s all-{len(models)})")
    except Exception as e:
        # ANY forward/CUDA error poisons the batch for ALL streams (do not
        # trust a context after a CUDA error) — the whole chunk fails
        # everywhere; per-stream reconciliation salvages fully-consumed tars.
        chunk_error = e
        logger.warning(f"  chunk error (fails ALL streams): {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()

    saved = failed = 0
    for m in models:
        s, f = finalize_stream(acc[m], shard_list, out_dirs[m], expected_pairs,
                               chunk_error, MODEL_SPECS[m]["dim"])
        saved += s
        failed += f
    failed += pre_failed
    dt = time.time() - t0
    logger.info(f"  chunk {ci+1}/{nch}: {saved} stream-shards saved, {n_imgs} imgs in {dt:.0f}s "
                f"({n_imgs/max(dt,1):.1f} img/s all-{len(models)}) | total {time.time()-t_all:.0f}s")
    del acc
    torch.cuda.empty_cache()
    return saved, failed


# ---------------------------------------------------------------------------
# --bench: decode ceiling + per-model forward ceilings + combined VRAM peak
# ---------------------------------------------------------------------------
@torch.inference_mode()
def bench(args):
    """No writes. (1) decode+collate rate over real shards (no models);
    (2) per-model forward ceilings on synthetic tensors; (3) all-resident
    combined sequential-forward rate + peak VRAM at the chosen batch.
    GATE: run this before any campaign; require >=2 GB VRAM headroom."""
    device = torch.device("cuda")
    report = {"batch_pairs": args.batch_pairs, "workers": args.workers}

    # (1) decode ceiling (CPU only)
    if args.shard_dirs:
        shard_map = enumerate_explicit_shard_dirs(args.shard_dirs, True)
        paths = [p for _, p in sorted(shard_map.items())[:CHUNK_SIZE]]
        if paths:
            loader = make_loader(paths, args.batch_pairs, args.workers)
            n, t0, warm = 0, None, 0
            for A, Bt, Ct, *_ in loader:
                if warm < 2:
                    warm += 1
                    t0 = time.time()
                    continue
                n += A.shape[0]
                if n >= 6000:
                    break
            report["decode_img_per_s"] = round(n / (time.time() - t0), 1) if t0 else None
            logger.info(f"[bench decode] {report['decode_img_per_s']} img/s")

    # (2)+(3) forward ceilings — build all requested models RESIDENT, then
    # time each alone and the fused sequential loop, reporting peak VRAM.
    models = _build_models(args, device)
    consts = GpuConsts(device)
    n = 2 * args.batch_pairs
    A = torch.randn(n, 3, DINO_SIZE, DINO_SIZE)              # already-normalized stand-in
    Bt = torch.randint(0, 256, (n, 3, DINO_SIZE, DINO_SIZE), dtype=torch.uint8)
    Ct = torch.randint(0, 256, (n, 3, VJEPA_CROP, VJEPA_CROP), dtype=torch.uint8)
    fwd = {"7b": lambda: forward_7b(models["7b"], A, device, n),
           "vith16plus": lambda: forward_vith(models["vith16plus"], Bt, device, consts, n),
           "vjepa2": lambda: forward_vjepa(models["vjepa2"], Ct, device, consts, n)}
    report["weights_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    for m in models:
        for _ in range(3):
            fwd[m]()                                          # warmup / compile
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()                  # per-model peak
        iters = 8
        t0 = time.time()
        for _ in range(iters):
            fwd[m]()
        torch.cuda.synchronize()
        report[f"{m}_img_per_s"] = round(iters * n / (time.time() - t0), 1)
        report[f"{m}_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    # fused loop: this is the number that decides go / no-go.
    torch.cuda.reset_peak_memory_stats()
    iters = 8
    t0 = time.time()
    for _ in range(iters):
        for m in models:
            fwd[m]()
    torch.cuda.synchronize()
    report["fused_img_per_s"] = round(iters * n / (time.time() - t0), 1)
    report["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    # RESERVED is what actually OOMs (the caching allocator does not hand pages
    # back); the v1 7B ran at 13.6 GB allocated but 30.08 GB reserved. Gate on this.
    report["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    report["total_vram_gb"] = round(total_gb, 2)
    report["headroom_gb"] = round(total_gb - report["peak_reserved_gb"], 2)
    report["VERDICT"] = ("GO" if report["headroom_gb"] >= 2.0 else
                         "NO-GO: fall back to --models 7b,vith16plus + solo vjepa2, "
                         "or halve --batch-pairs")
    if report.get("fused_img_per_s"):
        rate = report["fused_img_per_s"]
        report["gpu_days_13p8M"] = round(13_800_000 / (rate * 86400), 1)
    logger.info(f"[bench] {json.dumps(report, indent=2)}")
    return report


# ---------------------------------------------------------------------------
# --equivalence: fused lanes vs solo-extractor recipes on N real samples
# ---------------------------------------------------------------------------
def equivalence(args):
    """TODO(pre-campaign gate): decode N samples through (a) the fused lanes
    and (b) the three solo extractors' preprocess fns imported from their
    scripts; forward both through the resident models; report per-model cosine
    stats. PASS: min cosine >= 0.9999 for 518^2 inputs (should be ~exact) and
    >= 0.999 for resized inputs (bicubic-vs-draft differences only for
    >1036 px sources). Not implemented in this skeleton."""
    raise SystemExit("--equivalence is not implemented in the skeleton yet")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _build_models(args, device):
    models = {}
    if "7b" in args.models:
        logger.info("loading 7B (bf16, ~13.4 GB)…")
        models["7b"] = build_7b(device, COMPILE_7B_MODE if args.compile_7b else None)
    if "vith16plus" in args.models:
        logger.info("loading vith16plus (bf16, ~1.7 GB)…")
        models["vith16plus"] = build_vith(device, compiled=COMPILE_VITH)
    if "vjepa2" in args.models:
        logger.info("loading vjepa2 (f32 + autocast, ~7.4 GB)…")
        models["vjepa2"] = build_vjepa(device, compiled=COMPILE_VJEPA)
    return models


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="EXPERIMENTAL fused decode-once/3-backbone v2 extractor "
                    "(v2-only; NOT wired into any driver)")
    ap.add_argument("--v2", action="store_true", required=False,
                    help="required — the fused extractor has no legacy mode")
    ap.add_argument("--shard-dir", action="append", dest="shard_dirs", metavar="DIR",
                    default=None, help="explicit allow-listed shard directory (repeatable)")
    ap.add_argument("--output-root", default=None, metavar="DIR",
                    help="root for the three per-model output subdirs "
                         "(<root>/7b, <root>/vith16plus, <root>/vjepa2)")
    ap.add_argument("--models", default="7b,vith16plus,vjepa2",
                    help="comma subset of 7b,vith16plus,vjepa2 (e.g. the M1 fov90 "
                         "ladder runs --models 7b)")
    ap.add_argument("--batch-pairs", type=int, default=BATCH_PAIRS)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--compile-7b", action="store_true",
                    help=f"torch.compile the 7B with mode={COMPILE_7B_MODE!r} "
                         "(bench first; est. +15-30%)")
    ap.add_argument("--bench", action="store_true", help="measure, write nothing")
    ap.add_argument("--equivalence", type=int, metavar="N", default=0,
                    help="compare fused vs solo recipes on N samples (gate; TODO)")
    return ap


def validate_cli(args, parser):
    args.models = tuple(m for m in MODEL_ORDER if m in
                        {s.strip() for s in args.models.split(",") if s.strip()})
    if not args.models:
        parser.error("--models must name at least one of: " + ",".join(MODEL_ORDER))
    if not args.v2:
        parser.error("the fused extractor is v2-only: pass --v2")
    if not args.shard_dirs:
        parser.error("--v2 requires at least one --shard-dir")
    if not args.output_root and not args.bench:
        parser.error("--v2 requires --output-root (unless --bench)")
    if args.output_root:
        v2_check_output_dir(args.output_root)
        for m in args.models:
            v2_check_output_dir(os.path.join(args.output_root, m))
    return args


DTYPE_POLICIES = {
    "7b": "weights bf16; lane-A CPU f32 normalize + bf16 cast at forward (exact "
          "extract_7b recipe); L2-normalized; stored bf16",
    "vith16plus": "weights bf16; lane-B GPU bf16 /255+normalize (exact "
                  "extract_vith16plus recipe, decode=full-no-draft); L2-normalized; stored bf16",
    "vjepa2": "weights f32 + autocast bf16 forward (RoPE q/k upcast); lane-C GPU f32 "
              "normalize; mean-pooled tokens; f32 L2-normalize; stored bf16",
}


@torch.inference_mode()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = os.path.realpath(args.output_root)
    out_dirs = {m: os.path.join(out_root, m) for m in args.models}
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    shard_map = enumerate_explicit_shard_dirs(args.shard_dirs, True)
    logger.info(f"[v2-fused] {len(shard_map)} allow-listed tars, models={args.models}")

    # resume: a shard is DONE only when EVERY selected stream has its .pt.
    # (Mixed per-model states — e.g. from a crashed run or an earlier solo pass —
    #  re-run all selected forwards but finalize skips streams whose .pt exists.)
    done_per_model = {m: {os.path.basename(f).replace(".pt", ".tar")
                          for f in glob.glob(os.path.join(out_dirs[m], "*.pt"))}
                      for m in args.models}
    remaining = [(n, p) for n, p in sorted(shard_map.items())
                 if any(n not in done_per_model[m] for m in args.models)]
    logger.info("per-model done: " +
                ", ".join(f"{m}:{len(done_per_model[m])}" for m in args.models) +
                f" | remaining: {len(remaining)}")
    for m in args.models:
        write_run_manifest(
            output_dir=out_dirs[m], args=args, shard_dirs=args.shard_dirs,
            tar_basenames=sorted(shard_map),
            model_id={"7b": f"{HUB_REPO}/dinov3_vit7b16",
                      "vith16plus": f"{HUB_REPO}/dinov3_vith16plus",
                      "vjepa2": "vjepa2_1 vit_gigantic_xformers @384 (native image path)"}[m],
            weights_path={"7b": WEIGHTS_7B, "vith16plus": WEIGHTS_VITH,
                          "vjepa2": WEIGHTS_VJEPA}[m],
            dtype_policy=DTYPE_POLICIES[m],
            extra={"fused": True, "fused_models": list(args.models),
                   "batch_pairs": args.batch_pairs, "workers": args.workers,
                   "chunk_size": CHUNK_SIZE, "compile_7b": bool(args.compile_7b)})
    if not remaining:
        logger.info("all selected streams complete — nothing to do.")
        return 0

    models = _build_models(args, device)
    consts = GpuConsts(device)

    logger.info("warmup (compile kernels, one dummy batch through every model)…")
    wt = time.time()
    n = 2 * args.batch_pairs
    if "7b" in models:
        forward_7b(models["7b"], torch.zeros(n, 3, DINO_SIZE, DINO_SIZE), device)
    if "vith16plus" in models:
        forward_vith(models["vith16plus"],
                     torch.zeros(n, 3, DINO_SIZE, DINO_SIZE, dtype=torch.uint8), device, consts)
    if "vjepa2" in models:
        forward_vjepa(models["vjepa2"],
                      torch.zeros(n, 3, VJEPA_CROP, VJEPA_CROP, dtype=torch.uint8),
                      device, consts, n)
    torch.cuda.synchronize()
    logger.info(f"warmup OK in {time.time()-wt:.0f}s | "
                f"VRAM allocated {torch.cuda.memory_allocated()/1e9:.1f} GB, "
                f"reserved {torch.cuda.memory_reserved()/1e9:.1f} GB")

    chunks = [remaining[i:i + CHUNK_SIZE] for i in range(0, len(remaining), CHUNK_SIZE)]
    t_all = time.time()
    total_saved = total_failed = 0
    for ci, ch in enumerate(chunks):
        s, f = process_chunk(models, device, consts, ch, ci, len(chunks), t_all,
                             out_dirs, args.batch_pairs, args.workers)
        total_saved += s
        total_failed += f
    dt_min = (time.time() - t_all) / 60
    if total_failed:
        logger.error(f"DONE WITH FAILURES — {total_saved} stream-shards saved, "
                     f"{total_failed} failed in {dt_min:.1f} min; see per-stream "
                     f"failed_shards.txt under {out_root}")
        return 1
    logger.info(f"DONE {total_saved} stream-shards in {dt_min:.1f} min")
    return 0


if __name__ == "__main__":
    _parser = build_arg_parser()
    _args = validate_cli(_parser.parse_args(), _parser)
    if _args.bench:
        bench(_args)
    elif _args.equivalence:
        equivalence(_args)
    else:
        sys.exit(main(_args) or 0)
