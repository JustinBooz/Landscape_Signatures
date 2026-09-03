"""
AIM-7B (AIMv1) Embedding Extraction  —  the v2 THIRD BACKBONE
==============================================================
Extracts frozen AIM-7B visual embeddings from the v2 WebDataset .tar shards.
AIM is an **autoregressive pure-pixel** model (causal ViT, per-patch normalized
pixel MSE in raster order) — a THIRD SSL paradigm alongside DINOv3-7B
(self-distillation) and V-JEPA 2.1 (masked-latent prediction). It REPLACES
DINOv3 ViT-H/16+ (vith16plus) in the v2 instrument set (user decision,
2026-07-15, which supersedes register D10's deferral): three distinct paradigms
carry the representation-generality argument; two DINOv3 sizes + one JEPA do not.

  paradigm span:  DINOv3 self-distillation | V-JEPA2 masked-latent | AIM autoregressive-pixel

Contamination note (disclose, do not hide): AIM's *target* is pure pixels (no
CLIP/text/tokenizer/latent teacher), but its DFN-2B+ corpus was assembled by a
CLIP-based data-filtering network — language touched data SELECTION, not the
training target. See v2/PEER_BACKBONE.md §1.

INPUT PROTOCOL — 224px NATIVE, pinned by the user (2026-07-15)
---------------------------------------------------------------
AIM is patch-14 @ 224px (256 tokens) and was trained AND benchmarked there
(84.0% frozen attentive probe). We run it at its NATIVE 224 — we do NOT
interpolate positional embeddings to the 518 crop: on a CAUSAL model, a
518-token grid is off-distribution in exactly the dimension the objective is
defined over (raster-order prediction), and the published frozen quality is a
224 number. Precedent: V-JEPA 2.1 already runs at its native 384, not 518.

  FRAMING IS IDENTICAL ACROSS BACKBONES — only the model's input resize differs.
  Every backbone sees the same center square of the same corrected v2 crop:
    7B / vith :  short side -> 518, center crop 518
    vjepa2    :  short side -> 438, center crop 384   (official eval 256/224 ratio)
    AIM       :  short side -> 224, center crop 224   (ratio 1.0 — see below)
  For the v2 corrected core (stored 518x518) this is a pure 518 -> 224 downscale
  of the very same pixels the other backbones consume.

  RATIO 1.0 IS A DELIBERATE DEVIATION FROM AIM's OWN val_transforms, which uses
  ratio 0.875 — `size = ceil(224/0.875)` = Resize(256) + CenterCrop(224),
  verified 2026-07-15 in aim/v1/torch/data.py. (An earlier note in this file
  asserted "AIM val_transforms ratio: 1.0"; that was simply FALSE.) We keep 1.0
  anyway, and the framing contract is why: a 0.875 crop would show AIM a
  TIGHTER frame than 7B/vjepa2 get, confounding the cross-backbone comparison
  with field-of-view — the one thing this protocol exists to hold fixed. The
  lane's measured probe numbers were also produced at ratio 1.0, so 1.0 is the
  protocol those numbers actually describe. `--check-transform` reports the
  0.875 divergence every run so the deviation stays visible (measured max|diff|
  3.20 in normalized units — large by construction, not a defect).

  NO Image.draft() HINT (deliberate deviation from the vith/vjepa2 extractors).
  draft() picks scale = min(w // target_w, h // target_h), then the largest
  s in [8,4,2,1] with scale >= s — i.e. it fires only when BOTH dims are >= 2x
  the target. At target 224 that threshold is min(w,h) >= 448, so draft WOULD
  fire on the 518^2 v2 crops (DCT-decoding them at 259^2 before the bicubic),
  changing the pixels vs. both the model's own transform and the other
  backbones' view of the same crop. The 518^2 crops are cheap to decode in
  full, so we decode in full and bicubic straight to 224. Recorded in the run
  manifest as decode="full-no-draft" (same reasoning as extract_fused_v2.py).

REGISTERED READOUT — mean-pool of trunk blocks 14-19, then f32 L2-normalize
---------------------------------------------------------------------------
AIM has NO CLS token (per-patch objective), so the readout MUST pool patch
tokens. Decided 2026-07-15 from the aim-setup lane's measurements
(v2/aim_lane/{aim_contract_report,probe_results}.json) — do not change:

  --pooling mean --pool-blocks 14-19   (DEFAULTS)  "meanpool_best"
      Mean over blocks 14-19 AND over tokens, in f32, then f32 L2-normalize.
      14-19 is the checkpoint's own registered probe set (LAYERS_BEST) — AIM
      reads its best features from the MIDDLE blocks, not the last. Confirmed
      on OUR data, not merely inherited: kNN top-1 CIFAR-10 .719 (vs .382 for
      the last block — decisive) and Swiss-landscape STL .196 (vs .184 — same
      direction, but the CIs overlap, so weak there).
      Disclosure: the 14-19 index set was chosen by AIM's authors to maximize
      IN-1k probe accuracy, so it carries a mild HYPERPARAMETER-level IN-1k
      signal — far weaker than supervised weights, and corroborated above.

  --pooling attentive                  DIAGNOSTIC ONLY — NOT for study fields.
      Runs the checkpoint's head.* attention-pooling weights, which are
      ImageNet-1k **LABEL-TRAINED** (main_attnprobe.py trains them with
      nn.CrossEntropyLoss on IN-1k labels; head.bn also carries IN-1k
      BatchNorm running stats). It is stronger (CIFAR .970, STL .236) and it
      is REJECTED anyway: reading out through it imports label supervision
      into a frozen-SSL extraction — the same class of contamination that
      disqualified AIMv2/EVA/BEiT (v2/PEER_BACKBONE.md §1), there via text,
      here via labels. Its advantage is also concentrated where it is least
      relevant (object semantics +.251 on CIFAR vs +.040 on landscape).
      The extractor emits a loud warning and the production path never even
      downloads the head checkpoint.

HONEST QUALITY POSITION — AIM is a robustness CONTROL, not a quality peer
-------------------------------------------------------------------------
Frozen kNN top-1, each backbone at its own registered protocol (sanity floor,
not a benchmark reproduction; STL uses a spatially-blocked split so it cannot
be won by place recognition):

  readout                      CIFAR-10 (chance .100)   STL-33 (chance .0303)
  DINOv3-7B CLS @518               0.9935                   0.3000
  AIM meanpool_best @224           0.7190                   0.1961  <- ours
  AIM meanpool_last @224           0.3820                   0.1842
  AIM attentive (label-trained)    0.9700                   0.2358

AIM's label-free readout is USABLE but materially WEAKER than DINOv3 (0.196 vs
0.300 on landscape = 65% of DINOv3; 6.5x vs 9.9x chance). Per the registered
gate in v2/PEER_BACKBONE.md this backbone is therefore reported as a
**deliberately-weaker robustness control, not a quality peer** — exactly what
that document predicted ("plan for the third backbone to be the weakest and
noisiest of the trio"). The gap also conflates model AND input resolution
(224 vs 518, 5.4x fewer pixels); that is the decision-relevant contrast (what
v2 actually runs), not a controlled model comparison.

DIM / TAG — 4096, and the tag string COLLIDES with DINOv3-7B's
--------------------------------------------------------------
Width is read from the loaded checkpoint at runtime and never assumed
(--expect-dim asserts it). Measured 2026-07-15: **4096** -> reduction tag
`native4096`. That is the SAME STRING as DINOv3-7B's tag, but a COMPLETELY
DIFFERENT SPACE (autoregressive-pixel vs self-distillation; 224/256 tokens vs
518). It never collides on disk — tags are scoped by variant OUTPUT_DIR
(aim_v2 -> outputs_v2_aim) — only in cross-backbone REPORTS. **Disambiguate by
variant, never by tag**: a bare "native4096" in any table is ambiguous and
must be written as e.g. "aim_v2/native4096" vs "7b_v2/native4096". Every tag
this extractor logs or writes to the run manifest is variant-qualified
accordingly (see `qualified_tag`).

STOP-AT-BLOCK 19 IS THE PRODUCTION PATH (37% cheaper, bit-identical readout)
----------------------------------------------------------------------------
The registered readout only needs blocks <= 19, so blocks 20-31 are dead
compute: the forward exits after block 19 (--stop-at-block, default 19). This
is upstream's own designed behavior — Transformer.forward breaks the block loop
at max_block_id, and AverageLayers.max_block_id is exactly max(14..19) = 19.
Measured @224 (lane bench, bf16, GPU forward only, data loading excluded):

  B=64  full 32 blocks    66.1 img/s   2.41 GPU-days @13.8M   19.24 GB
  B=64  stop at block 19 104.9 img/s   1.52 GPU-days @13.8M   17.62 GB  <- pinned
  B=128 stop at block 19 106.2 img/s   1.50 GPU-days @13.8M   21.67 GB
  (B=256 OOMs. For scale: DINOv3-7B @518 benches 12.1 img/s = 13.17 GPU-days.)

CAVEAT: those exclude image decode. AIM's GPU path is so fast that extraction
becomes **data-loading bound** (the lane measured ~16.6 img/s single-threaded
on large JPEGs) — AIM_WORKERS parallel decode is what realizes the rate.

OUTPUT (per tar, atomic; schema IDENTICAL to the vith16plus extractor it
replaces, so every v2 consumer joins it by (stem, sample_key, image_type)):
  <output-dir>/{stem}.pt =
    {embeddings[N,D] bf16, coords[N,2] f32, sample_keys[N], image_type[N]}
PAIR tars: rows are PAIR-INTERLEAVED (row 2j = img1, 2j+1 = img2 of pair j) —
the vjepa2 / v2 convention (extract_fused_v2.py "ROW ORDER").
EXPANSION tars (--expansion): ONE row per sample, image_type is the single
literal "img". v2 consumers key on (stem, sample_key, image_type) and never on
position (D16), so both orders are safe.

Layered PATCH-TOKEN persistence (v2 WS-E; spec: PATCH_TOKENS.md): env
PATCH_TOKENS gates it, DEFAULT ON in --v2, OFF in legacy. Layer A (ALL rows):
the per-token mean over the SAME registered block window 14-19 (16x16 = 256
tokens @224 patch-14) pooled to 4x4 equal blocks, fixed-seed sparse-projected
to 256-D, fp16 -> <stem>.patch16x256.pt sidecar, rows aligned 1:1 with the
embedding rows. Layer B (full 256-token grid at 256-D) only for uids listed in
PATCH_FULL_SAMPLE -> <stem>.patchfull256.pt. Disabled under --pooling attentive
(label-trained diagnostic; must not produce study artifacts).

--expansion — the WS-C single-frame mode (v2/WSC_SCRAPE_SPEC.md)
-----------------------------------------------------------------
The WS-C expansion is ~6.6M SINGLE frames (Policy B pool 6,617,232), written as
one ``<key>.img.jpg`` member per sample — NOT the img1/img2 pair samples every
v1-era extractor was hard-wired to. Without this mode >50% of the v2 corpus
cannot be embedded at all (the C10 guard below makes such a tar a hard error).

  pair sample:       <key>.img1.jpg  <key>.img2.jpg  [<key>.meta.json]  -> 2 rows
  expansion sample:  <key>.img.jpg                   [<key>.meta.json]  -> 1 row

MODE = DECLARED BY --expansion, MEASURED FROM THE NAMELIST, AND THE TWO MUST
AGREE. The namelist is the classifier (it is the ground truth about what is in
the tar); ``--expansion`` is a REQUIRED DECLARATION that is cross-checked
against it, per tar, before any decode. Either alone is unsafe:

  * flag alone   — ``--expansion`` typed at a directory of pair tars would
                   decode ``img.jpg`` out of samples that have no such member
                   and reconcile against the wrong invariant.
  * namelist alone — the run's semantics would silently follow the data, which
                   is exactly what D16 forbids: the operator's allow-list is the
                   declared target set. A writer bug emitting ``.img.jpg`` into
                   a corrected shard would be silently accepted as "expansion"
                   instead of caught.

Requiring AGREEMENT makes a mis-inference impossible in BOTH directions — every
disagreement names the offending tar and exits nonzero. A run is HOMOGENEOUS by
construction: the decode fn is bound once per loader, so a mixed pair/single
allow-list is refused rather than half-decoded. A tar carrying BOTH .img1.jpg
and .img.jpg members, or .jpg members of neither schema, is ambiguous — hard
error in both modes.

RECONCILIATION IS PER-SCHEMA — the pair invariant is WRONG for single frames:
  pair tars       rows == 2 * complete_pairs   (unique keys with img1 AND img2)
  expansion tars  rows == n_img_members        (every <key>.img.jpg is one row)
Duplicate sample keys in an expansion tar (n_img_members != n unique keys) make
rows ambiguous and are a hard error — a writer defect, not a data condition.

NOTE ``--expansion`` requires ``--v2``: expansion tars are v2-era and are
processable ONLY under the full v2 guard set (legacy mode already refuses
expansion-*/corrected-* basenames outright, review C8).

v2 provenance contract (v2/DECISIONS_2026-07-15.md D16; audit V2-02 / V2-07)
-----------------------------------------------------------------------------
AIM is a v2-era backbone with NO v1 run to stay byte-compatible with, so the
contract is applied in its STRONGEST form:
- ``--shard-dir DIR`` (repeatable) is ALWAYS REQUIRED and is scanned
  non-recursively. This script has NO auto-scan mode at all — no SHARD_ROOTS,
  no /media/jubooz/* walk, no v1-output-derived target list. The allow-listed
  tars ARE the target set.
- ``--output-dir DIR`` is ALWAYS REQUIRED (there is no default output dir to
  land in by accident). With --v2 it is REFUSED if it realpath-resolves to any
  canonical v1 output dir (training_data_7b / training_data_vith16plus /
  training_data_vjepa2).
- ``--v2``: tar basenames matching ``dataset-*`` are REFUSED with a hard error
  listing the offenders — only ``corrected-*`` / ``expansion-*`` are accepted.
  A run-manifest JSON (script, args, shard dirs, tar count, model id, dtype +
  autocast policy, pooling, torch/CUDA versions) is written into the output dir
  BEFORE the model is loaded.
- Full-consumption saves (ALL modes): a shard's .pt is written ONLY if its tar
  was proven fully consumed; on a mid-chunk exception, shards whose row counts
  do not exactly match the tar namelist are NOT saved — each is appended (with
  the exception summary) to ``<output-dir>/failed_shards.txt`` and processing
  continues. Exit code is nonzero if any shard failed.
- Row-count reconciliation (ALL modes): a fast tarfile namelist scan counts the
  expected ROWS per tar — ``2 * complete_pairs`` for a PAIR tar (unique keys
  with BOTH ``<key>.img1.jpg`` and ``<key>.img2.jpg``), or ``n_img_members``
  for an --expansion SINGLE-frame tar (the pair invariant is WRONG there).
  meta.json is NOT required in either schema: like vith/vjepa2 this extractor
  defaults a missing meta.json to b"{}" and keeps the sample (review C9).
  rows_written must equal the expected rows. Mismatch: --v2 renames the .pt to
  .pt.partial and records it (enforcing); legacy mode warns only.
- Dual-FOV disambiguation (review C7): in --v2 the .pt stem / resume key is
  ``<parent-dir>__<tar-basename>`` — the corrected fov90/fov72 tars share
  basenames (the FOV variant lives only in the directory name). Allow-lists
  whose tars still collide after this rule are REFUSED.
- Legacy ``--shard-dir`` (no --v2) REFUSES corrected-*/expansion-* tars
  outright (review C8) — v2-era tars are processable ONLY under the full v2
  guard set. Legacy mode exists here only for a deliberate v1-tar control run,
  and v1 tars are always PAIR tars, so legacy is pair-only by construction
  (``--expansion`` requires ``--v2``).
- Schema declaration guard (review C10, EXTENDED for WS-C): in --v2 every tar is
  classified from its namelist and must match the DECLARED mode. Without
  ``--expansion`` a single-frame tar is a hard error (the original C10); with
  ``--expansion`` a pair tar is a hard error (C10-inverse); an ambiguous or
  unrecognized .jpg schema is a hard error in both. See "--expansion" above.

DTYPE TRAP — the AIM analogue of the V-JEPA2 RoPE trap. It is REAL and it bites
-------------------------------------------------------------------------------
`SinCosPosEmbed._get_1d_sincos_pos_embed_from_grid` hardcodes
`torch.arange(...).float()`, so the analytic pos-embed is ALWAYS fp32 whatever
dtype the model is; `ViTPreprocessor.forward` then does `pos_embed.to(device)` —
**device only, never dtype** — so `bf16 tokens + fp32 pos_embed` type-promotes to
fp32 and the next bf16 LayerNorm dies with
`expected scalar type Float but found BFloat16`. MEASURED: an unpatched bf16
model CANNOT RUN AT ALL (`unpatched_bf16_runs: false`). The plain
`.to(dtype=bfloat16)` recipe used for DINOv3-7B does NOT transfer to AIM.

Two fixes, both measured against an fp32 reference on the same 8 real frames:

  --dtype bf16          bf16 weights + cast the sincos output to the token dtype
                        (`_patch_sincos_dtype`).  cos vs fp32 **0.999982**,
                        weights **12.97 GB**.  <- DEFAULT, lane-pinned. sin/cos
                        are still COMPUTED in fp32 and only stored in bf16, so
                        this is an ordinary activation-precision choice.
  --dtype f32-autocast  fp32 weights + autocast(bf16) — the V-JEPA2 precedent.
                        cos vs fp32 0.999932, weights **26.54 GB** of 32.

The patch is *more* faithful than autocast AND uses half the memory, so bf16 is
the default. NOTE f32-autocast's 26.54 GB of weights leaves almost no
activation headroom on the 32 GB card — the pinned B=64 stop@19 bench (17.62 GB
peak) was measured in bf16 and is NOT reachable with fp32 weights.

Usage:
  conda run -n baukultur_vpr python scripts/archive_ingestion/extract_aim_embeddings.py \
      --v2 --shard-dir /home/jubooz/landscape_signatures/v2_data/corrected_crops/google/fov72 \
      --output-dir /home/jubooz/landscape_signatures/v2_data/embeddings_aim7b \
      --expect-dim 4096
  # WS-C expansion (single-frame <key>.img.jpg tars) — --expansion is REQUIRED
  # and is cross-checked against every tar's namelist:
  conda run -n baukultur_vpr python scripts/archive_ingestion/extract_aim_embeddings.py \
      --v2 --expansion \
      --shard-dir /home/jubooz/landscape_signatures/v2_data/expansion_crops/wsc \
      --output-dir /home/jubooz/landscape_signatures/v2_data/embeddings_aim7b \
      --expect-dim 4096
  ... --check-transform 32   # CPU-only: our transform vs AIM's own val_transforms
  ... --list-missing         # how many allow-listed tars still lack a .pt

Install (the lane's verified recipe — v2/aim_lane/README.md):
  git clone --depth 1 https://github.com/apple/ml-aim.git tools/ml_aim
  pip install --no-deps ./tools/ml_aim/aim-v1
  # NEVER `pip install aim` (PyPI `aim` is the aimhubio experiment TRACKER and
  # squats the same import name). --no-deps is MANDATORY: our torch is a
  # pre-release, PEP 440 excludes pre-releases from `>=2.0.0`, so a
  # dep-resolving install would "fix" torch and kill sm_120 Blackwell.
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

# --- model / protocol ------------------------------------------------------
# Load recipe VERIFIED by the aim-setup lane 2026-07-15 (v2/aim_lane/README.md):
# the identity is an ARCH STRING into aim.v1.constants, not an HF hub id. The
# PEER_BACKBONE spellings were both wrong and are corrected here:
#   * arch is "aim-7B-5B-imgs", NOT "aim-7B-5bimgs".
#   * there is no `apple/aim-7B` route: constants.BACKBONES pulls from
#     `apple/AIM`; `apple/aim-7B` 307-redirects to `apple/AIM-7B`, a DIFFERENT
#     repo (the HF-mixin pytorch_model.bin route).
DEFAULT_ARCH = "aim-7B-5B-imgs"            # AIMv1 — NOT AIMv2 (v2 autoregresses TEXT)
DEFAULT_WEIGHTS = None                     # local backbone .pth; default = torch.hub cache
DEFAULT_AIM_REPO = None                    # local ml-aim clone to sys.path.insert, if not pip-installed

CROP = 224                                 # AIM native (patch-14 -> 16x16 = 256 tokens). PINNED by the user.
# RESIZE ratio 1.0 — a DELIBERATE, REGISTERED DEVIATION from AIM's own
# val_transforms, which uses ratio 0.875 (`size = ceil(224/0.875)` = Resize(256)
# + CenterCrop(224), verified in aim/v1/torch/data.py — an EARLIER NOTE IN THIS
# FILE CLAIMING "val_transforms ratio: 1.0" WAS FACTUALLY WRONG). We do NOT
# adopt the 0.875 zoom: the user's pinned framing contract is that every
# backbone sees THE SAME center square of the same corrected v2 crop, and a
# 0.875 center crop would show AIM a tighter frame than 7B/vjepa2 see —
# confounding the cross-backbone comparison with field-of-view. The lane's
# measured probe numbers were produced at ratio 1.0, so this is also the
# protocol those numbers describe. --check-transform quantifies both the
# residual vs an exact-geometry reference and the ratio-0.875 divergence.
RESIZE_SHORT = CROP

# BATCH is in PAIRS (x2 images): 32 pairs = the pinned B=64 bench point
# (104.9 img/s, 1.52 GPU-days @13.8M, 17.62 GB peak). B=128 is only +1.2%
# faster for +4 GB; B=256 OOMs.
BATCH = int(os.environ.get("AIM_BATCH", "32"))
# The GPU forward is ~8.8x cheaper than DINOv3@518, so extraction is
# DATA-LOADING bound (lane: ~16.6 img/s single-threaded decode). Workers, not
# batch size, are what realize the bench rate.
WORKERS = int(os.environ.get("AIM_WORKERS", "12"))      # decode workers
PREFETCH = int(os.environ.get("AIM_PREFETCH", "6"))
CHUNK = int(os.environ.get("AIM_CHUNK", "40"))          # shards per multi-shard chunk
# compile stays OFF: the lane's bench shows the forward is already ~9x faster
# than the decode path can feed it, so a compiled forward buys nothing real
# while risking silent recompiles per shape. Not a pending value — a decision
# made against the measurement.
COMPILE = os.environ.get("AIM_COMPILE", "0") == "1"
COMPILE_MODE = os.environ.get("AIM_COMPILE_MODE", "reduce-overhead")

# Registered readout (2026-07-15). Blocks are 0-indexed outputs of trunk.blocks;
# 14-19 is the checkpoint's own LAYERS_BEST probe set, and 19 = max(14..19) is
# exactly where the forward can stop (upstream's AverageLayers.max_block_id).
POOL_BLOCKS_DEFAULT = (14, 15, 16, 17, 18, 19)
STOP_AT_BLOCK_DEFAULT = 19
# Upstream defect (apple/ml-aim @ 2026-07): the shipped aim-7B head checkpoint
# contains `head.linear.bias`, but models._aim() builds AttentionPoolingClassifier
# with linear_bias=False and never forwards a linear_bias kwarg — so the
# DOCUMENTED `load_pretrained('aim-7B-5B-imgs', backend='torch')` raises
# (load_head=True implies strict=True). We load strict=False but ASSERT the
# discrepancy is exactly and only this key, so a genuinely corrupt checkpoint
# still fails loudly. head.linear is unused by every readout here.
KNOWN_UPSTREAM_UNEXPECTED = {"head.linear.bias"}

# LV95 normalization bounds — byte-identical to the 7B / vith16plus / vjepa2
# extractors. COPIED, never re-derived: any drift here silently decalibrates
# every coord in the variant.
MIN_E, MAX_E = 2400000.0, 2900000.0
MIN_N, MAX_N = 1000000.0, 1350000.0
# VERIFIED 2026-07-15 against aim/v1/torch/data.py: AIM's val_transforms
# normalizes with exactly these ImageNet constants — identical to every other
# backbone here. --check-transform re-asserts it against the installed package
# (it imports the consts from ml-aim and compares, rather than trusting this
# copy). The copy exists so the decode path needs no ml-aim import per worker.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("extract_aim_embeddings.log")])
logger = logging.getLogger(__name__)
_wgs84_to_lv95 = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)

# Runtime-resolved config (set in main/__main__ — never guessed at import).
_RESOLVED_DIM = None                        # embedding width, read from the loaded checkpoint
_POOLING = "mean"                           # registered: mean (attentive = diagnostic only)
_POOL_BLOCKS = POOL_BLOCKS_DEFAULT          # registered: blocks 14-19 ("meanpool_best")
_STOP_AT_BLOCK = STOP_AT_BLOCK_DEFAULT      # registered: exit the forward after block 19
_AUTOCAST_BF16 = False                      # set by --dtype (f32-autocast)

VARIANT = "aim_v2"          # the config.py variant this extractor feeds (outputs_v2_aim)


def parse_pool_blocks(spec):
    """Parse --pool-blocks: '14-19' | '14,15,16' | '19' | 'last'.

    Returns a sorted tuple of 0-indexed block ids, or the string 'last'
    (= the final block + post_trunk_norm, i.e. AIM's 'meanpool_last' readout —
    measurably WORSE than 14-19: CIFAR .382 vs .719).
    """
    s = str(spec).strip().lower()
    if s == "last":
        return "last"
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                raise SystemExit(f"--pool-blocks {spec!r}: range {part!r} is inverted")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    if not out:
        raise SystemExit(f"--pool-blocks {spec!r}: parsed to no blocks")
    if min(out) < 0:
        raise SystemExit(f"--pool-blocks {spec!r}: block ids are 0-indexed and non-negative "
                         f"(use 'last' for the final block)")
    return tuple(sorted(out))


def qualified_tag(dim, variant=VARIANT):
    """The reduction tag, ALWAYS variant-qualified.

    AIM-7B's width (4096) equals DINOv3-7B's, so the registered `native<width>`
    tag string is literally the same for both — while the SPACES are unrelated
    (autoregressive-pixel @224 vs self-distillation @518). It never collides on
    disk (tags are scoped by variant OUTPUT_DIR) but a bare 'native4096' in any
    cross-backbone report is ambiguous. Everything this extractor logs/records
    goes through here so the backbone is never in doubt.
    """
    return f"{variant}/native{dim}"


# ---------------------------------------------------------------------------
# v2 provenance contract helpers (v2/DECISIONS_2026-07-15.md D16; V2-02/V2-07)
# Shared verbatim across the extractors (7B / vith16plus / vjepa2 / aim).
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

# --- tar schemas -----------------------------------------------------------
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


# --- data ------------------------------------------------------------------
def normalize_coords_lv95(lat, lon):
    e, n = _wgs84_to_lv95.transform(lon, lat)
    return (2.0 * (e - MIN_E) / (MAX_E - MIN_E) - 1.0,
            2.0 * (n - MIN_N) / (MAX_N - MIN_N) - 1.0)


def aim_transform(img_bytes: bytes) -> torch.Tensor:
    """FULL decode -> resize shortest side to 224 (bicubic) -> center crop 224.

    Equivalent to AIM's val_transforms geometry (Resize(224, BICUBIC) +
    CenterCrop(224)); for the square 518^2 v2 crops it is a pure 518 -> 224
    bicubic downscale of exactly the pixels the other backbones consume.
    Returns uint8 CHW — the GPU does /255 + ImageNet normalize (vith/vjepa2
    convention), which is numerically the ToTensor+Normalize tail of
    val_transforms.

    NO draft() hint on purpose (see the module docstring): at target 224 draft
    fires at min(w,h) >= 448 and would DCT-decode the 518^2 crops at 259^2.
    PIL bicubic resize is antialiased (support-scaled filter), matching
    torchvision's Resize(..., BICUBIC) on a PIL image, which delegates to it.
    """
    img = Image.open(io.BytesIO(img_bytes))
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
    t1 = aim_transform(sample.get(PAIR_MEMBER_1, b""))
    t2 = aim_transform(sample.get(PAIR_MEMBER_2, b""))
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
    t = aim_transform(sample.get(SINGLE_MEMBER, b""))
    ne, nn_ = normalize_coords_lv95(lat, lon)
    return t, ne, nn_, sample.get("__key__", ""), sample.get("__url__", "")


def collate_fn(batch):
    # PAIR-INTERLEAVED: row 2j = img1, row 2j+1 = img2 of pair j (the vjepa2 /
    # v2 convention — extract_fused_v2.py "ROW ORDER"). v2 consumers join on
    # (stem, sample_key, image_type), never on row position (D16).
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


def discover_shards(shard_dirs=None, v2_mode=False):
    """Map resume/output key -> tar path, from the EXPLICIT allow-list only.

    Unlike the v1-era extractors this script has NO auto-scan fallback at all
    (D16): no SHARD_ROOTS, no /media/jubooz/* walk, no v1-output-derived target
    stems. AIM is a v2-era backbone with no v1 behavior to preserve, so
    --shard-dir is unconditionally required and the allow-listed tars ARE the
    target set. Pattern is '*.tar' in both modes so that a legacy-mode run
    pointed at a corrected/expansion dir is REFUSED loudly (review C8) rather
    than silently finding zero tars.
    """
    if not shard_dirs:
        raise SystemExit(
            "--shard-dir is REQUIRED (repeatable): this extractor never auto-scans "
            "for shards (D16 — the provenance guarantee is that the allow-list is "
            "the target set).")
    return enumerate_explicit_shard_dirs(shard_dirs, v2_mode, legacy_pattern="*.tar")


# --- model -----------------------------------------------------------------
def _import_aim(aim_repo=None):
    """Import the ml-aim (AIMv1) package (install recipe in the module docstring)."""
    if aim_repo:
        sys.path.insert(0, aim_repo)
    try:
        import aim  # noqa: F401
        from aim.v1 import constants  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            f"ml-aim (aim-v1) is not importable ({e}). Install it:\n"
            f"  git clone --depth 1 https://github.com/apple/ml-aim.git tools/ml_aim\n"
            f"  pip install --no-deps ./tools/ml_aim/aim-v1\n"
            f"or pass --aim-repo /path/to/ml-aim/aim-v1. NOTE: `pip install aim` installs "
            f"the aimhubio experiment TRACKER, which squats the same import name — if `aim` "
            f"imports but `aim.v1` does not, that is what happened. Do NOT vendor a "
            f"reimplementation here.")


def _patch_sincos_dtype(model, dtype):
    """Make the analytic sincos pos-embed match the model dtype (THE DTYPE TRAP).

    SinCosPosEmbed always computes in fp32 and ViTPreprocessor moves it by
    DEVICE ONLY, so bf16 tokens + fp32 pos-embed promote to fp32 and the next
    bf16 LayerNorm raises. Measured: unpatched bf16 cannot run at all. sin/cos
    stay COMPUTED in fp32 and are only stored in `dtype` — an ordinary
    activation-precision choice, measured at cos 0.999982 vs an fp32 reference
    (better than autocast's 0.999932, at half the weight memory).
    """
    pe = model.preprocessor.pos_embed
    if getattr(pe, "_dtype_patched", False):
        return
    orig_forward = pe.forward

    def fwd(h, w, embed_dim, _orig=orig_forward, _dt=dtype):
        return _orig(h, w, embed_dim).to(_dt)

    pe.forward = fwd
    pe._dtype_patched = True


def _backbone_url(arch=DEFAULT_ARCH, aim_repo=None):
    """The backbone checkpoint URL for the run manifest. Tolerant: the manifest
    is written BEFORE the model loads (D16), so a missing ml-aim must not turn
    provenance-recording into a crash — build_model raises the real error a
    moment later."""
    try:
        _import_aim(aim_repo)
        from aim.v1 import constants
        return constants.BACKBONES[arch]
    except Exception:
        return f"<unresolved: aim.v1.constants.BACKBONES[{arch!r}]>"


def build_model(device, arch=DEFAULT_ARCH, weights=None, aim_repo=None,
                dtype="bf16", need_head=False):
    """Load frozen AIM-7B by the aim-setup lane's VERIFIED recipe (2026-07-15).

    Deliberately NOT `aim.v1.utils.load_pretrained(...)`: that is the documented
    entry point and it is BROKEN for aim-7B as shipped (load_head=True implies
    strict=True, and the head checkpoint carries the stray `head.linear.bias`
    that models._aim() never builds). We reproduce its steps and load
    strict=False while asserting the discrepancy is EXACTLY the one known
    upstream defect — so a genuinely wrong or corrupt checkpoint still fails
    loudly rather than loading a half-initialized 6.4B model.

    The IN-1k label-trained head is downloaded/loaded ONLY when it is actually
    read out (`need_head`, i.e. --pooling attentive, a diagnostic). The
    production path never fetches it.
    """
    _import_aim(aim_repo)
    from aim.v1 import constants
    from aim.v1.torch import models

    if arch != DEFAULT_ARCH:
        raise SystemExit(
            f"--arch {arch!r}: this extractor builds the 7B trunk only (models.aim_7B); "
            f"the registered v2 backbone is {DEFAULT_ARCH!r}. Known archs: "
            f"{sorted(constants.BACKBONES)}.")

    # probe_layers sets trunk.post_transformer_layer (AverageLayers) — the
    # checkpoint's own registered best-probe block set, LAYERS_BEST = 14..19.
    model = models.aim_7B(probe_layers=constants.LAYERS_BEST[arch])
    if weights:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
    else:
        sd = torch.hub.load_state_dict_from_url(constants.BACKBONES[arch], map_location="cpu")
    if need_head:
        sd = {**sd, **torch.hub.load_state_dict_from_url(
            constants.HEADS_BEST[arch], map_location="cpu")}
    res = model.load_state_dict(sd, strict=False)
    missing, unexpected = set(res.missing_keys), set(res.unexpected_keys)
    if not need_head:
        missing -= {k for k in missing if k.startswith("head.")}   # head deliberately not loaded
    if missing or not unexpected <= KNOWN_UPSTREAM_UNEXPECTED:
        raise SystemExit(
            f"AIM checkpoint load mismatch beyond the known upstream defect "
            f"({sorted(KNOWN_UPSTREAM_UNEXPECTED)}): missing={sorted(missing)[:8]} "
            f"unexpected={sorted(unexpected)[:8]} — refusing to extract from a model "
            f"that did not load cleanly.")
    del sd

    if dtype == "bf16":
        model = model.to(dtype=torch.bfloat16, device=device).eval()
        _patch_sincos_dtype(model, torch.bfloat16)     # REQUIRED — see the dtype trap
    elif dtype == "f32-autocast":
        model = model.to(dtype=torch.float32, device=device).eval()   # caller autocasts
    else:
        raise SystemExit(f"unknown --dtype {dtype!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    model._load_report = {"missing": sorted(res.missing_keys),
                          "unexpected": sorted(res.unexpected_keys)}
    # _aim() ALWAYS builds a head module, so `model.head is not None` proves
    # nothing about whether its weights were loaded — without this flag, an
    # attentive readout off a need_head=False model would silently pool through
    # RANDOM head weights and emit plausible-looking garbage.
    model._head_loaded = bool(need_head)
    if COMPILE:
        model = torch.compile(model, mode=COMPILE_MODE)
    return model


def _forward_block_features(model, x):
    """Run the trunk and return the per-block feature list; feats[i] = (B,N,D)
    output of trunk block i (0-indexed).

    STOP-AT-BLOCK: `max_block_id` makes upstream's block loop `break` at that
    block, so with the registered readout (blocks 14-19) the forward exits after
    block 19 and blocks 20-31 are never computed — 66.1 -> 104.9 img/s, i.e.
    2.41 -> 1.52 GPU-days over the 13.8M corpus, for a bit-identical readout.
    -1 runs all 32 blocks (upstream's "no early exit" sentinel).

    NOTE `return_features=True` returns the feature LIST and returns EARLY —
    post_trunk_norm and post_transformer_layer are NOT applied. That is exactly
    what we want (we do our own pooling); it also means feats[-1] is the last
    COMPUTED block, not necessarily block 31 (see _pool's 'last' branch).
    """
    tokens = model.preprocessor(x)
    return model.trunk(tokens, mask=None, max_block_id=_STOP_AT_BLOCK,
                       return_features=True)


def _attn_pool_xcls(head, x):
    """AttentionPoolingClassifier.forward up to x_cls (stopping before .linear).

    DIAGNOSTIC ONLY — these are ImageNet-1k LABEL-TRAINED weights. Verified by
    the lane against the real head: linear(x_cls) reproduces head(x) and
    model(x) to max|diff| = 0.0.
    """
    B, N, C = x.shape
    x = head.bn(x.transpose(-2, -1)).transpose(-2, -1)   # IN-1k BatchNorm running stats
    cls = head.cls_token.expand(B, -1, -1)
    q = cls.reshape(B, head.num_queries, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    k = head.k(x).reshape(B, N, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    v = head.v(x).reshape(B, N, head.num_heads, C // head.num_heads).permute(0, 2, 1, 3)
    x_cls = F.scaled_dot_product_attention(q, k, v)
    x_cls = x_cls.transpose(1, 2).reshape(B, head.num_queries, C)
    return x_cls.mean(dim=1) if head.average_pool else x_cls[:, 0]


def _pool(model, feats):
    """Pool the per-block features -> (B, D). AIM has no CLS token.

    REGISTERED: mean over blocks 14-19 and over tokens, accumulated in f32.
    Mean-over-blocks and mean-over-tokens COMMUTE, so this is algebraically the
    registered readout while never materializing a 6x(B,N,D) f32 stack (which
    would cost ~3 GB at B=128) — and it accumulates in f32 rather than the
    forward dtype, which is strictly more faithful, per this extractor's
    f32-pool-tail convention.
    """
    if _POOLING == "mean":
        if _POOL_BLOCKS == "last":
            # AIM's 'meanpool_last': final block + post_trunk_norm. Requires the
            # full 32-block forward (validated in main()).
            last = feats[-1]
            if model.trunk.post_trunk_norm is not None:
                last = model.trunk.post_trunk_norm(last)
            return last.float().mean(dim=1)
        acc = None
        for i in _POOL_BLOCKS:
            m = feats[i].float().mean(dim=1)          # (B, D), token mean in f32
            acc = m if acc is None else acc.add_(m)
        return acc / len(_POOL_BLOCKS)
    if _POOLING == "attentive":
        head = getattr(model, "head", None)
        if head is None or getattr(head, "cls_token", None) is None:
            raise SystemExit("--pooling attentive: the loaded model exposes no attention-"
                             "pooling head (build_model must be called with need_head=True).")
        if not getattr(model, "_head_loaded", False):
            raise SystemExit(
                "--pooling attentive: the head module exists but its PRETRAINED weights were "
                "never loaded (build_model(need_head=False)) — pooling through a random-init "
                "head would emit plausible-looking garbage. Refusing.")
        blocks = (POOL_BLOCKS_DEFAULT if _POOL_BLOCKS == "last" else _POOL_BLOCKS)
        stacked = torch.stack([feats[i] for i in blocks], dim=-1).mean(dim=-1)
        return _attn_pool_xcls(head, stacked).float()
    raise SystemExit(f"unknown --pooling {_POOLING!r}")


@torch.inference_mode()
def embed_pooled(model, imgs, fixed_n=None):
    """(B,3,224,224) -> pooled, L2-normalized (B,D) float32.

    ``fixed_n`` pads the batch (repeating the last frame) to a constant image
    count so a torch.compile CUDA-graph captures a SINGLE shape; padding is
    sliced off the output. Pooling + normalize run in f32 regardless of the
    forward dtype (vjepa2 convention).
    """
    n = imgs.shape[0]
    if fixed_n and n < fixed_n:
        imgs = torch.cat([imgs, imgs[-1:].expand(fixed_n - n, -1, -1, -1)], 0)
    if _AUTOCAST_BF16:
        with torch.autocast(imgs.device.type, dtype=torch.bfloat16):
            feats = _forward_block_features(model, imgs)
            emb = _pool(model, feats)
    else:
        feats = _forward_block_features(model, imgs)
        emb = _pool(model, feats)
    emb = F.normalize(emb.float(), p=2, dim=-1)
    return emb[:n]


@torch.inference_mode()
def embed_pooled_tokens(model, imgs, fixed_n=None):
    """Patch-token twin of embed_pooled: ONE forward -> (emb, tokens).

    ``tokens`` = the PER-TOKEN mean over the SAME registered block window
    (_POOL_BLOCKS, default 14-19) that the readout pools — the Layer A/B token
    source for AIM (which has no CLS; the tokens must come from the readout
    window, not some other layer). 'last' pools the post_trunk_norm final block
    instead. f32, (B, 256, D) at 224px patch-14.

    ``emb`` = L2(mean over tokens) — algebraically the registered readout
    (mean-over-blocks and mean-over-tokens commute, both accumulated in f32).
    The fp summation ORDER differs microscopically from embed_pooled's
    per-block accumulate; that is immaterial: AIM is v2-only (no v1
    byte-contract) and this path runs only when patch tokens are ON — recorded
    in the run manifest.
    """
    n = imgs.shape[0]
    if fixed_n and n < fixed_n:
        imgs = torch.cat([imgs, imgs[-1:].expand(fixed_n - n, -1, -1, -1)], 0)

    def _window_tokens():
        feats = _forward_block_features(model, imgs)
        if _POOL_BLOCKS == "last":
            last = feats[-1]
            if model.trunk.post_trunk_norm is not None:
                last = model.trunk.post_trunk_norm(last)
            return last.float()
        acc = None
        for i in _POOL_BLOCKS:
            f = feats[i].float()
            acc = f.clone() if acc is None else acc.add_(f)
        return acc.div_(len(_POOL_BLOCKS))

    if _AUTOCAST_BF16:
        with torch.autocast(imgs.device.type, dtype=torch.bfloat16):
            tokens = _window_tokens()
    else:
        tokens = _window_tokens()
    emb = F.normalize(tokens.mean(dim=1), p=2, dim=-1)
    return emb[:n], tokens[:n]


def gpu_normalize(imgs_uint8, device, dtype, mean=[None], std=[None], _cached=[None]):
    if _cached[0] != (str(device), dtype):
        mean[0] = IMAGENET_MEAN.to(device=device, dtype=dtype)
        std[0] = IMAGENET_STD.to(device=device, dtype=dtype)
        _cached[0] = (str(device), dtype)
    x = imgs_uint8.to(device=device, non_blocking=True).to(dtype=dtype).div_(255.0)
    return x.sub_(mean[0]).div_(std[0])


class AsyncPrefetcher:
    """Overlaps the H2D transfer + normalize of the NEXT batch with the
    current batch's forward."""

    def __init__(self, loader, device, dtype):
        self.it = iter(loader); self.device = device; self.dtype = dtype
        self.stream = torch.cuda.Stream(device=device); self.nb = None; self._pre()

    def _pre(self):
        try:
            imgs, coords, skeys, stypes, urls = next(self.it)
        except StopIteration:
            self.nb = None; return
        with torch.cuda.stream(self.stream):
            g = gpu_normalize(imgs, self.device, self.dtype)
        self.nb = (g, coords, skeys, stypes, urls)

    def __iter__(self): return self

    def __next__(self):
        if self.nb is None:
            raise StopIteration
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        b = self.nb; self._pre(); return b


class _CpuPrefetcher:
    """CPU/offline fallback (tests, --check-transform): same interface, no
    CUDA streams."""

    def __init__(self, loader, device, dtype):
        self.it = iter(loader); self.device = device; self.dtype = dtype

    def __iter__(self):
        for imgs, coords, skeys, stypes, urls in self.it:
            yield gpu_normalize(imgs, self.device, self.dtype), coords, skeys, stypes, urls


def make_prefetcher(loader, device, dtype):
    if device.type == "cuda":
        return AsyncPrefetcher(loader, device, dtype)
    return _CpuPrefetcher(loader, device, dtype)


def make_loader(shard_paths, schema=SCHEMA_PAIR):
    """Bind the decode + collate for `schema` by FUNCTION IDENTITY, never via a
    module global.

    THIS IS A CORRECTNESS REQUIREMENT, not style. mp.set_start_method("spawn")
    is forced at import, so DataLoader workers re-import this module and pickle
    `.map(fn)` / `collate_fn` BY QUALIFIED NAME. A global like `_EXPANSION` set
    in main() would exist only in the parent: every worker would re-import the
    module, read the import-time default (pair), and decode `img1.jpg` out of
    single-frame samples — empty bytes, in a warn_and_continue handler. Passing
    the schema down and selecting the function here means the worker imports the
    RIGHT function, because the choice is baked into what got pickled.
    (WORKERS=0 hides this — the tests run in-process — so it must be designed
    out, not tested out.)

    Batch size is in SAMPLES; the GPU sees rows_per_sample x that. It is scaled
    so BOTH schemas forward the SAME 2*BATCH images per step = the pinned B=64
    bench point (104.9 img/s, 17.62 GB peak), keeping the measured VRAM/throughput
    profile identical across modes.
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
        if _RESOLVED_DIM is not None:
            assert all_emb.shape[1] == _RESOLVED_DIM, \
                f"{base}: rows are {all_emb.shape[1]}-D, model resolved {_RESOLVED_DIM}-D"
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


def process_chunk(model, device, shard_list, ci, nch, t_all, output_dir,
                  v2_mode=False, dtype=torch.bfloat16, expansion=False, patch_rt=None):
    """D16: per-shard .pts are written by finalize_chunk_shards ONLY for tars
    proven fully consumed; failures land in failed_shards.txt.

    `expansion` DECLARES the single-frame schema for this chunk; in --v2 every
    tar's namelist must agree with it (v2_check_declared_schema) before a byte
    is decoded. `patch_rt` (or None = legacy path) routes Layer A/B patch-token
    rows through the same per-url accumulator, so sidecar rows align 1:1 with
    the embedding rows of each shard. Returns (saved, failed).
    """
    os.makedirs(output_dir, exist_ok=True)   # main() already did; keep the writer self-sufficient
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
                make_loader(shard_paths, schema), device, dtype):
            if patch_rt is not None:
                emb_g, tokens = embed_pooled_tokens(
                    model, imgs, fixed_n=2 * BATCH if COMPILE else None)
                emb = emb_g.cpu()
                pa, pfull = patch_rt.batch_products(tokens, skeys, stypes)
                del tokens
            else:
                emb = embed_pooled(model, imgs,
                                   fixed_n=2 * BATCH if COMPILE else None).cpu()
                pa = pfull = None
            B = len(urls)                                   # urls is per-SAMPLE
            for j in range(B):
                for r in range(j * rps, (j + 1) * rps):     # pair: 2j, 2j+1 | single: j
                    acc[urls[j]]["embs"].append(emb[r].unsqueeze(0))
                    acc[urls[j]]["coords"].append(coords[r].unsqueeze(0))
                    acc[urls[j]]["keys"].append(skeys[r])
                    acc[urls[j]]["types"].append(stypes[r])
                    if pa is not None:
                        acc[urls[j]]["patch_a"].append(pa[r].unsqueeze(0))
            if pfull:
                for (ri, uid, fkey, ftype, ftok) in pfull:   # row ri -> sample ri // rps
                    acc[urls[ri // rps]]["patch_full"].append((uid, fkey, ftype, ftok))
            n_imgs += emb.shape[0]
    except Exception as e:
        chunk_error = e
        logger.warning(f"  chunk error: {e}")
        import traceback; traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    saved, failed = finalize_chunk_shards(acc, shard_list, output_dir,
                                          expected_rows, chunk_error, v2_mode,
                                          reconcile_detail=reconcile_detail,
                                          patch_rt=patch_rt)
    failed += pre_failed
    dt = time.time() - t0
    logger.info(f"  chunk {ci+1}/{nch}: {saved} shards, {n_imgs} imgs in {dt:.0f}s "
                f"({n_imgs/max(dt,1):.0f} img/s) | total {time.time()-t_all:.0f}s")
    del acc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return saved, failed


def resolve_dim(model, device, dtype):
    """Read the embedding width FROM THE LOADED CHECKPOINT (never assumed) via a
    single 1-image warmup forward. Returns (dim, n_tokens, n_blocks_run).

    Expected for the registered protocol (lane-measured 2026-07-15):
    dim=4096, n_tokens=256 (16x16 @224, zero pos-embed interpolation),
    n_blocks_run=20 (blocks 0..19 — the stop-at-19 early exit).
    """
    x = torch.zeros(1, 3, CROP, CROP, dtype=dtype, device=device)
    if _AUTOCAST_BF16:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            feats = _forward_block_features(model, x)
    else:
        feats = _forward_block_features(model, x)
    if not isinstance(feats, (list, tuple)) or not feats or feats[0].ndim != 3:
        raise SystemExit(
            f"expected a per-block list of (B, N, D) features from the trunk, got "
            f"{type(feats).__name__} — the ml-aim feature API changed under us; "
            f"re-verify against v2/aim_lane/aim_common.py before extracting.")
    need = (max(POOL_BLOCKS_DEFAULT) if _POOL_BLOCKS == "last" else max(_POOL_BLOCKS))
    if len(feats) <= need:
        raise SystemExit(
            f"[readout] REFUSED: the forward produced {len(feats)} block(s) (0..{len(feats)-1}) "
            f"but the readout needs block {need} — --stop-at-block {_STOP_AT_BLOCK} cuts the "
            f"forward before the pooled blocks.")
    emb = embed_pooled(model, x)
    return int(emb.shape[-1]), int(feats[0].shape[1]), len(feats)


# --- offline transform check (CPU-only; no GPU, no extraction) --------------
def check_transform(n=32, aim_repo=None):
    """CPU-only: measure our fast transform against TWO references.

    ml-aim DOES ship `aim.v1.torch.data.val_transforms` (verified), so it is
    the authority on the normalize consts — and it disagrees with us on
    GEOMETRY, deliberately:

      ref_geometry  torchvision Resize(224, BICUBIC) + CenterCrop(224) +
                    ToTensor + Normalize(ml-aim's OWN consts). Same geometry as
                    ours, so this isolates ONE question: is the fast
                    uint8-PIL-resize + GPU-normalize path equivalent to the
                    float32 torchvision path? MEASURED 2026-07-15 over the 32
                    synthetic shapes: max|diff| = **0.0**, i.e. bit-identical
                    (torchvision's Resize on a PIL image delegates to PIL
                    bicubic, and ToTensor is exactly our /255) — so the fast
                    path is the reference path, not an approximation of it.

      val_transforms  ml-aim's own, ratio 0.875 (Resize(256)+CenterCrop(224)).
                    We do NOT use it: the user's pinned framing contract gives
                    every backbone THE SAME center square, and a 0.875 zoom
                    would hand AIM a tighter frame than 7B/vjepa2 get. The
                    divergence is REPORTED (it is large by construction) so the
                    deviation stays visible rather than silently assumed away.

    Also asserts our IMAGENET_MEAN/STD copies against ml-aim's constants. No
    GPU, no weights.
    """
    _import_aim(aim_repo)
    try:
        from aim.v1.torch.data import IMAGENET_MEAN as AIM_MEAN
        from aim.v1.torch.data import IMAGENET_STD as AIM_STD
        from aim.v1.torch.data import val_transforms
    except Exception as e:
        raise SystemExit(f"ml-aim exposes no aim.v1.torch.data.val_transforms ({e}) — "
                         f"the reference transform moved; re-verify before extracting.")
    from torchvision import transforms as _tv

    # compare in f32 (our copies are f32 tensors; ml-aim's are Python doubles —
    # an exact == would always fail on the f32 rounding, not on a real mismatch)
    consts_match = bool(
        torch.allclose(IMAGENET_MEAN.flatten(), torch.tensor(AIM_MEAN, dtype=torch.float32))
        and torch.allclose(IMAGENET_STD.flatten(), torch.tensor(AIM_STD, dtype=torch.float32)))
    if not consts_match:
        raise SystemExit(
            f"[check-transform] REFUSED: our normalize consts {IMAGENET_MEAN.flatten().tolist()}"
            f"/{IMAGENET_STD.flatten().tolist()} != ml-aim's {list(AIM_MEAN)}/{list(AIM_STD)} — "
            f"fix IMAGENET_MEAN/STD before extracting.")

    ref_geom = _tv.Compose([
        _tv.Resize(CROP, interpolation=_tv.InterpolationMode.BICUBIC),
        _tv.CenterCrop(CROP), _tv.ToTensor(), _tv.Normalize(AIM_MEAN, AIM_STD)])
    ref_val = val_transforms(CROP)
    rng = np.random.default_rng(0)
    worst_geom = worst_val = 0.0
    for i in range(n):
        # mix of the real v2 shapes: square 518 crops + non-square seq/expansion frames
        h, w = [(518, 518), (768, 1024), (1024, 768), (1024, 1024)][i % 4]
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=95)
        b = buf.getvalue()
        ours = gpu_normalize(aim_transform(b).unsqueeze(0), torch.device("cpu"),
                             torch.float32)[0]
        img = Image.open(io.BytesIO(b)).convert("RGB")
        rg, rv = ref_geom(img), ref_val(img)
        if tuple(ours.shape) != (3, CROP, CROP) or tuple(rg.shape) != (3, CROP, CROP):
            raise SystemExit(f"shape mismatch: ours {tuple(ours.shape)} vs "
                             f"ref_geometry {tuple(rg.shape)} vs expected {(3, CROP, CROP)}")
        worst_geom = max(worst_geom, float((ours - rg).abs().max()))
        worst_val = max(worst_val, float((ours - rv).abs().max()))
    rep = {
        "n": n, "crop": CROP, "resize_short": RESIZE_SHORT,
        "normalize_consts_match_ml_aim": consts_match,
        "max_abs_diff_vs_ref_geometry": worst_geom,
        "max_abs_diff_vs_val_transforms_0875": worst_val,
        "val_transforms_resize": int(np.ceil(CROP / 0.875)),
        # measured exactly 0.0 on 2026-07-15 (both paths delegate to PIL bicubic),
        # so any nonzero residual means the resize path changed under us
        "verdict_geometry": ("MATCH" if worst_geom < 1e-3 else
                             f"DIVERGENT ({worst_geom:.4f}) — investigate the resize path"),
        "note_0875": ("EXPECTED divergence: ml-aim's val_transforms zooms to ratio 0.875; "
                      "the registered v2 protocol is ratio 1.0 so AIM sees the SAME center "
                      "square as 7B/vjepa2 (framing contract, user 2026-07-15)."),
    }
    logger.info(f"[check-transform] {json.dumps(rep, indent=2)}")
    return rep


# --- main ------------------------------------------------------------------
@torch.inference_mode()
def main(args):
    global _RESOLVED_DIM, _POOLING, _POOL_BLOCKS, _STOP_AT_BLOCK, _AUTOCAST_BF16
    _POOLING = args.pooling
    _POOL_BLOCKS = parse_pool_blocks(args.pool_blocks)
    _STOP_AT_BLOCK = args.stop_at_block
    _AUTOCAST_BF16 = (args.dtype == "f32-autocast")

    # --- readout guards: refuse an incoherent stop/pool combination up front,
    # before any weights are fetched (a silently-truncated forward would emit a
    # wrong-but-plausible embedding for the whole corpus).
    if _POOL_BLOCKS == "last":
        if _STOP_AT_BLOCK != -1:
            raise SystemExit(
                f"--pool-blocks last needs the FULL forward: pass --stop-at-block -1 "
                f"(got {_STOP_AT_BLOCK}, which would make 'last' mean block "
                f"{_STOP_AT_BLOCK}, not the final block).")
        logger.warning("[readout] --pool-blocks last is AIM's 'meanpool_last' — measurably "
                       "WORSE than the registered 14-19 (CIFAR .382 vs .719). Diagnostic only.")
    elif _STOP_AT_BLOCK != -1 and _STOP_AT_BLOCK < max(_POOL_BLOCKS):
        raise SystemExit(
            f"--stop-at-block {_STOP_AT_BLOCK} cuts the forward before pooled block "
            f"{max(_POOL_BLOCKS)} (--pool-blocks {args.pool_blocks}).")
    if _POOLING == "attentive":
        logger.warning(
            "[readout] *** --pooling attentive is DIAGNOSTIC ONLY *** it reads out through "
            "the checkpoint's head.* weights, which are IMAGENET-1k LABEL-TRAINED (plus "
            "IN-1k BatchNorm running stats). This imports label supervision into a "
            "frozen-SSL extraction — the same contamination class that disqualified "
            "AIMv2/EVA/BEiT (v2/PEER_BACKBONE.md §1). These embeddings MUST NOT produce "
            "study fields. The registered readout is --pooling mean --pool-blocks 14-19.")
    if _POOL_BLOCKS != "last" and tuple(_POOL_BLOCKS) != POOL_BLOCKS_DEFAULT:
        logger.warning(f"[readout] --pool-blocks {args.pool_blocks} deviates from the "
                       f"REGISTERED block set {POOL_BLOCKS_DEFAULT} (decided 2026-07-15) — "
                       f"diagnostic only unless separately registered.")
    v2_mode = bool(args.v2)
    output_dir = os.path.realpath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fwd_dtype = torch.float32 if _AUTOCAST_BF16 else torch.bfloat16

    # ---- Layered patch-token persistence (v2 WS-E; PATCH_TOKENS env gate;
    # DEFAULT ON in --v2). The runtime itself is built AFTER resolve_dim — AIM's
    # width is checkpoint-resolved, never assumed — but the gate + contract are
    # resolved here so the run manifest (written pre-load, D16) records them.
    patch_cfg = ptl.resolve_config(v2_mode)
    if patch_cfg.enabled and args.pooling != "mean":
        logger.warning("[patch] patch-token persistence DISABLED for this run: "
                       "--pooling attentive is the IN-1k label-trained diagnostic readout "
                       "and must not produce study artifacts (Layer A/B are study fields).")
        patch_cfg.enabled = False

    # Discover & resume BEFORE the model load — cheap, and every --v2 refusal
    # fires before ~13 GB of weights touch the GPU.
    shard_map = discover_shards(args.shard_dirs, v2_mode)
    done = {os.path.basename(f).replace(".pt", ".tar")
            for f in glob.glob(os.path.join(output_dir, "*.pt"))
            if not f.endswith((".patch16x256.pt", ".patchfull256.pt"))}
    remaining = [(n, p) for n, p in sorted(shard_map.items()) if n not in done]
    logger.info(f"allow-listed tars={len(shard_map)} done={len(done)} "
                f"remaining={len(remaining)}")

    if v2_mode:
        write_run_manifest(
            output_dir=output_dir, args=args, shard_dirs=args.shard_dirs,
            tar_basenames=list(shard_map),
            model_id=f"AIMv1 {args.arch} @{CROP}px native (patch-14, 256 tokens, "
                     f"analytic SinCosPosEmbed — no pos-embed interpolation)",
            weights_path=args.weights or f"url:{_backbone_url(args.arch, args.aim_repo)}",
            dtype_policy=(
                ("weights f32 + autocast bf16 forward (cos 0.999932 vs f32 ref)"
                 if _AUTOCAST_BF16 else
                 "weights bf16 + sincos-dtype patch (cos 0.999982 vs f32 ref)")
                + f"; {args.pooling}-pooled patch tokens over blocks {args.pool_blocks} "
                  f"(AIM has no CLS); f32 pool + f32 L2-normalize; embeddings stored "
                  f"bf16, coords f32"),
            extra={"batch_pairs": BATCH, "workers": WORKERS, "chunk": CHUNK,
                   "compile": COMPILE, "compile_mode": COMPILE_MODE,
                   "crop": CROP, "resize_short": RESIZE_SHORT,
                   "resize_ratio": 1.0,
                   "resize_ratio_note": (
                       "REGISTERED DEVIATION: ml-aim's val_transforms uses ratio 0.875 "
                       "(Resize(256)+CenterCrop(224)); we use 1.0 so AIM sees the same "
                       "center square as 7b_v2/vjepa2_v2 (user framing contract)."),
                   "decode": "full-no-draft",
                   "pooling": args.pooling, "pool_blocks": args.pool_blocks,
                   "stop_at_block": args.stop_at_block,
                   "readout": ("meanpool_best (LAYERS_BEST 14-19)"
                               if (args.pooling == "mean"
                                   and parse_pool_blocks(args.pool_blocks) == POOL_BLOCKS_DEFAULT)
                               else f"NON-REGISTERED: {args.pooling}/{args.pool_blocks}"),
                   "label_contaminated": (args.pooling == "attentive"),
                   "variant": VARIANT,
                   "schema_mode": (SCHEMA_SINGLE if args.expansion else SCHEMA_PAIR),
                   "rows_per_sample": ROWS_PER_SAMPLE[
                       SCHEMA_SINGLE if args.expansion else SCHEMA_PAIR],
                   "sample_members": ([SINGLE_MEMBER] if args.expansion
                                      else [PAIR_MEMBER_1, PAIR_MEMBER_2]),
                   "image_types": ([SINGLE_IMAGE_TYPE] if args.expansion
                                   else list(PAIR_IMAGE_TYPES)),
                   "reconciliation_invariant": ("rows == n_img_members" if args.expansion
                                                else "rows == 2 * complete_pairs"),
                   "schema_declared_and_measured": (
                       "--expansion declares the schema; every tar's namelist is classified "
                       "independently and MUST agree — any disagreement is a hard error "
                       "(review C10 + inverse)."),
                   "reduction_tag_note": (
                       "tag = native<width>; AIM's width equals DINOv3-7B's, so the tag "
                       "STRING collides in cross-backbone reports while the SPACES are "
                       "unrelated — always qualify by variant (aim_v2/native<width>)."),
                   "row_order": ("one row per sample (image_type='img')" if args.expansion
                                 else "pair-interleaved (2j=img1, 2j+1=img2)"),
                   "expect_dim": args.expect_dim,
                   "lv95_bounds": [MIN_E, MAX_E, MIN_N, MAX_N],
                   "patch_tokens": patch_cfg.note()})

    if not remaining:
        logger.info("nothing to do — every allow-listed tar already has a .pt.")
        return 0

    model = build_model(device, arch=args.arch, weights=args.weights,
                        aim_repo=args.aim_repo, dtype=args.dtype,
                        need_head=(args.pooling == "attentive"))
    registered = tuple(getattr(model.trunk.post_transformer_layer, "layers", ()))
    if _POOL_BLOCKS != "last" and registered and tuple(_POOL_BLOCKS) != registered:
        logger.warning(f"[readout] --pool-blocks {tuple(_POOL_BLOCKS)} != the CHECKPOINT's own "
                       f"registered probe layers {registered} (LAYERS_BEST).")
    wt = time.time()
    _RESOLVED_DIM, n_tokens, n_blocks = resolve_dim(model, device, fwd_dtype)
    logger.info(f"warmup OK in {time.time()-wt:.0f}s | tokens={n_tokens} "
                f"blocks_run={n_blocks} (stop_at={_STOP_AT_BLOCK}) dim={_RESOLVED_DIM} "
                f"-> reduction tag {qualified_tag(_RESOLVED_DIM)}  [NOTE: the bare string "
                f"'native{_RESOLVED_DIM}' is ALSO DINOv3-7B's tag — different space; "
                f"disambiguate by variant, never by tag] (pooling={args.pooling}, "
                f"blocks={args.pool_blocks}, dtype={args.dtype}, compile={COMPILE})")
    if args.expect_dim is not None and _RESOLVED_DIM != args.expect_dim:
        raise SystemExit(f"[dim] REFUSED: checkpoint resolved {_RESOLVED_DIM}-D but "
                         f"--expect-dim {args.expect_dim} — refusing to write a "
                         f"mis-tagged variant.")

    # ---- patch-token runtime: dim now checkpoint-resolved; grid = n_tokens ----
    patch_rt = ptl.build_runtime(
        patch_cfg, dim_in=_RESOLVED_DIM, output_dir=output_dir, backbone=VARIANT,
        token_source=(f"aim-7B final-block tokens (post_trunk_norm) @224, grid 16x16"
                      if _POOL_BLOCKS == "last" else
                      f"aim-7B per-token mean over trunk blocks {args.pool_blocks} "
                      f"(the registered readout window; pre-post_trunk_norm) @224, "
                      f"grid 16x16"),
        log=logger.info)
    if patch_rt is not None and done:
        n_holes = sum(1 for nm in done if not os.path.exists(
            ptl.layer_a_path(output_dir, nm[:-4])))
        if n_holes:
            logger.warning(f"[patch] {n_holes} completed shard(s) lack a Layer A sidecar "
                           f"(extracted before patch persistence). They are NOT re-forwarded "
                           f"by this pass; quarantine their .pt to backfill.")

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
                              output_dir=output_dir, v2_mode=v2_mode, dtype=fwd_dtype,
                              expansion=bool(args.expansion), patch_rt=patch_rt)
        total += s; total_failed += fl
    if total_failed:
        logger.error(f"DONE WITH FAILURES — {total} shards saved, {total_failed} shards failed "
                     f"in {(time.time()-t_all)/60:.1f} min; see "
                     f"{os.path.join(output_dir, FAILED_SHARDS_FILENAME)}")
        return 1
    logger.info(f"DONE {total} shards in {(time.time()-t_all)/60:.1f} min "
                f"(tag {qualified_tag(_RESOLVED_DIM)})")
    return 0


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="AIM-7B (AIMv1, autoregressive pure-pixel) embedding extractor — the v2 "
                    "third backbone, run at its NATIVE 224px input. v2/D16 provenance contract.")
    ap.add_argument("--shard-dir", action="append", dest="shard_dirs", metavar="DIR",
                    default=None,
                    help="explicit allow-listed shard directory (repeatable, scanned "
                         "non-recursively). ALWAYS REQUIRED — this extractor never auto-scans.")
    ap.add_argument("--output-dir", default=None, metavar="DIR",
                    help="output directory for per-shard .pt files. ALWAYS REQUIRED; with --v2 "
                         "it is refused if it resolves to a canonical v1 output dir.")
    ap.add_argument("--v2", action="store_true",
                    help="v2 provenance mode (D16): refuses dataset-* tars and canonical v1 "
                         "output dirs, keys shards by <parent-dir>__<basename>, writes a run "
                         "manifest before model load, and ENFORCES tar-vs-.pt row-count "
                         "reconciliation.")
    ap.add_argument("--expansion", action="store_true",
                    help="single-frame (WS-C expansion) mode: samples are ONE '<key>.img.jpg' "
                         "member -> ONE row with image_type 'img', reconciled as "
                         "rows == n_img members (NOT the 2*complete_pairs pair invariant). "
                         "REQUIRES --v2. This is a DECLARATION: every allow-listed tar is "
                         "independently classified from its namelist and any disagreement "
                         "(single tar without --expansion, pair tar with it, or a mixed / "
                         "ambiguous allow-list) is a hard error.")
    ap.add_argument("--arch", default=DEFAULT_ARCH,
                    help=f"AIMv1 arch string into aim.v1.constants (default: {DEFAULT_ARCH}; "
                         f"NOT an HF hub id — there is no working apple/aim-7B route).")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, metavar="PATH",
                    help="local AIM backbone .pth; overrides the constants.BACKBONES URL "
                         "(default: torch.hub cache).")
    ap.add_argument("--aim-repo", default=DEFAULT_AIM_REPO, metavar="DIR",
                    help="path to a local ml-aim clone (sys.path.insert) if not pip-installed.")
    ap.add_argument("--pooling", choices=("mean", "attentive"), default="mean",
                    help="patch-token readout (AIM has no CLS). REGISTERED: mean. "
                         "'attentive' is DIAGNOSTIC ONLY — it runs the checkpoint's "
                         "IMAGENET-1k LABEL-TRAINED head and must never produce study "
                         "fields (v2/PEER_BACKBONE.md §1).")
    ap.add_argument("--pool-blocks", default="14-19", metavar="SPEC",
                    help="0-indexed trunk blocks to mean-pool: '14-19' (REGISTERED, = the "
                         "checkpoint's LAYERS_BEST), '14,15,16', or 'last' (AIM's weaker "
                         "meanpool_last; needs --stop-at-block -1).")
    ap.add_argument("--dtype", choices=("bf16", "f32-autocast"), default="bf16",
                    help="dtype policy. Default bf16 = bf16 weights + the REQUIRED sincos "
                         "dtype patch (unpatched bf16 cannot run at all); cos 0.999982 vs "
                         "an f32 reference, 12.97 GB. 'f32-autocast' = f32 weights + "
                         "autocast bf16 (the V-JEPA2 precedent); cos 0.999932, 26.54 GB — "
                         "little activation headroom on a 32 GB card.")
    ap.add_argument("--stop-at-block", type=int, default=STOP_AT_BLOCK_DEFAULT, metavar="N",
                    help=f"exit the forward after trunk block N; -1 runs all 32. Default "
                         f"{STOP_AT_BLOCK_DEFAULT} = max(registered pool blocks), so blocks "
                         f"20-31 are never computed: 104.9 vs 66.1 img/s (1.52 vs 2.41 "
                         f"GPU-days @13.8M) for a bit-identical readout.")
    ap.add_argument("--expect-dim", type=int, default=None, metavar="D",
                    help="assert the checkpoint's resolved embedding width equals D "
                         "(measured 2026-07-15: 4096 -> tag aim_v2/native4096). "
                         "Recommended for production: --expect-dim 4096.")
    ap.add_argument("--list-missing", action="store_true",
                    help="report how many allow-listed tars still lack a .pt, then exit")
    ap.add_argument("--check-transform", type=int, metavar="N", default=0,
                    help="CPU-only: compare the fast transform against AIM's own "
                         "val_transforms on N synthetic images, then exit (no GPU, no weights)")
    return ap


def validate_cli(args, parser):
    if args.check_transform:
        return args
    if not args.shard_dirs:
        parser.error("--shard-dir is required (repeatable) — this extractor never auto-scans")
    if not args.output_dir:
        parser.error("--output-dir is required (there is no default output dir)")
    if args.expansion and not args.v2:
        parser.error("--expansion requires --v2: expansion tars are v2-era and are "
                     "processable ONLY under the full v2 guard set (review C8). Legacy "
                     "mode exists for a deliberate v1-tar control run, and v1 tars are "
                     "always img1/img2 pair tars.")
    if args.v2:
        v2_check_output_dir(args.output_dir)
    return args


if __name__ == "__main__":
    _parser = build_arg_parser()
    _args = validate_cli(_parser.parse_args(), _parser)
    if _args.check_transform:
        check_transform(_args.check_transform, _args.aim_repo)
    elif _args.list_missing:
        _map = discover_shards(_args.shard_dirs, _args.v2)
        _done = {os.path.basename(f).replace(".pt", ".tar")
                 for f in glob.glob(os.path.join(os.path.realpath(_args.output_dir), "*.pt"))
                 if not f.endswith((".patch16x256.pt", ".patchfull256.pt"))}
        _miss = set(_map) - _done
        print(f"allow-listed={len(_map)} done={len(_done)} missing={len(_miss)}")
    else:
        sys.exit(main(_args) or 0)
