#!/usr/bin/env python
"""WS3d — causal-ablation validation of the VLM-derived axis-pole names.

For each named axis pole (32 MCCA axes x 2 poles + 32 ICA axes x 2 poles), tests whether
REMOVING the pole-defining concept from member images actually shifts the image's axis score
in the predicted direction (toward the opposite pole), against a matched-area random-ablation
control. Also tests whether Stage B's saliency regions are causally load-bearing. A measurement
instrument on the FROZEN 7b backbone — read-only w.r.t. the pipeline, NOT in run_pipeline.STEPS
(see future_work.md "WS3d — Causal validation").

Three arms
  Arm 1 (saliency): per Stage B region json, ablate the top-scoring region (area within
         ARM1_AREA_CELLS) vs RAND_DRAWS translated copies of the SAME mask; per dominant axis,
         test |Delta_region| > mean_k |Delta_rand_k| on that axis (Wilcoxon greater, BH over
         the 32 axes).
  Arm 2 (concepts): per pole part in pole_terms.json, take the top-CONCEPTS_PROBE concepts by
         weight, find a SAM3 prompt that localizes each concept in >= PROBE_RATE_MIN of the
         probe images (keep at most CONCEPTS_KEEP localizable concepts), segment all N_IMAGES
         member images, then per gid compare the concept ablation against RAND_DRAWS translated
         controls on the target axis:  d_i = dir x (mean_k s_rand_k,i − s_concept,i)  with
         dir = pole_sign x empirical_sign, so predicted d_i > 0 = "removing the concept moves
         the score toward the opposite pole more than matched random removal". Wilcoxon greater,
         effect = median(d)/sigma_axis, ONE BH family across all concept tests of both batteries.
  Arm 3 (operator sensitivity): the sha1(gid)%10==0 subset is re-ablated with a Gaussian-blur
         fill; Pearson r between fill-d and blur-d + count of per-concept verdict flips at
         nominal alpha.

PRE-REGISTERED ABLATION OPERATOR (binding)
  Primary  : fill masked pixels with the ImageNet mean color in [0,1] space — identically zero
             after ImageNet normalization (the backbone's "no signal" value).
  Sensitivity: Gaussian-blur fill (scipy.ndimage.gaussian_filter, sigma=BLUR_SIGMA, per channel,
             composite img*(1-m) + blur*m) on the BLUR_FRAC subset only.
  Random control: the SAME mask translated by a uniform random (dy, dx) via np.roll (both axes,
             wraparound; area exactly preserved), rejecting draws with IoU > RAND_MAX_IOU vs the
             original; after RAND_TRIES rejected tries the minimum-IoU draw is accepted and the
             fallback is recorded (rand_iou / iou_fallback columns). RAND_DRAWS independent
             draws per item, deterministic per (part, concept, gid, k).
  All ablations act on the canonical 518 center-crop in [0,1] CHW space BEFORE ImageNet
  normalization; the crop is byte-identical to Stage B's `_load_crop` (stage_b_patch.py).

Verdicts (arm 2, per concept; one BH family = every concept test with n >= MIN_N_STAT):
  CAUSAL_CONFIRMED   q <= ALPHA and effect >= EFFECT_FLOOR
  NOT_CONFIRMED      tested (n >= MIN_N_STAT) but gate not met
  UNDERPOWERED       fewer than MIN_N_STAT complete (concept + all rand draws) gids
  NOT_LOCALIZABLE    no SAM3 prompt reached PROBE_RATE_MIN on the probe subset
  NOT_PROBED         planned but not probed (CONCEPTS_KEEP already reached)
Localize status per gid: ok / none (no instance >= threshold, or union area frac < AREA_FRAC[0])
/ oversize (union area frac > AREA_FRAC[1]).

CLI (each stage resumable/idempotent — skips work whose output exists; delete the stage's
outputs under outputs/ws3d/ to redo):
  plan            [--limit N]              CPU  (baukultur_vpr)  sigma scales + both arm plans
  probe-concepts  [--limit N]              GPU  (vlm_gemma4)     SAM3 prompt probing
  localize        [--limit N]              GPU  (vlm_gemma4)     SAM3 masks for kept concepts
  embed           [--limit N] [--batch B]  GPU  (baukultur_vpr)  DINOv3-7b forwards
  stats                                    CPU  (baukultur_vpr)  tests + report
  selftest                                 CPU  no GPU, no model downloads
`--limit` caps parts (plan/probe-concepts), (part, concept) tasks (localize), or queue items
processed this run (embed) for smoke tests.

Outputs (all under graph_pipeline/outputs/ws3d/): sigma.json, plan_arm1.parquet,
plan_arm2.parquet, plan_meta.json, concept_prompts.json, masks/*.npz,
embed_chunks/chunk_*.parquet, embed_meta.json, ws3d_causal.json, ws3d_report.md.
"""
import os
import re
import sys
import json
import glob
import time
import hashlib
import argparse
import numpy as np

PIPE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PIPE)
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B21): under a v2 run every path below
# lives in outputs_v2_7b/, so the stage skip-if-artifact logic starts from an
# EMPTY outputs_v2_7b/ws3d — the completed v1 verdicts can never be re-emitted
# as v2 results. N/EMB_DIM come from the shape sidecar (lazily; selftest runs
# without data), never a hardcoded 7_215_142.
interp_common.require_anchor_variant("ws3d_causal_ablation")
OUT = interp_common.anchor_dir()
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(OUT, "ws3d")
WS3D = os.path.join(OUT, "ws3d")
MASK_DIR = os.path.join(WS3D, "masks")
CHUNK_DIR = os.path.join(WS3D, "embed_chunks")
IMG_DIR = os.path.join(OUT, "archetype_images")
REGION_DIR = os.path.join(OUT, "archetype_regions")
SAMPLES = os.path.join(OUT, "archetype_samples.parquet")
PROJ_NPZ = os.path.join(OUT, "axis_atlas", "axis_projectors.npz")
AXES_EXTRA_NPZ = os.path.join(OUT, "axes_extra", "axes_extra.npz")
ICA_ORIENT_JSON = os.path.join(OUT, "axes_extra", "ica_orientation.json")
ICA_SCORES_NPY = os.path.join(OUT, "axes_extra", "axes_extra_scores_full.npy")
EMB_MMAP = os.path.join(OUT, "embeddings_normed.mmap")
POLE_TERMS = os.path.join(OUT, "vlm_characterization", "pole_terms.json")
SIGMA_JSON = os.path.join(WS3D, "sigma.json")
PLAN_ARM1 = os.path.join(WS3D, "plan_arm1.parquet")
PLAN_ARM2 = os.path.join(WS3D, "plan_arm2.parquet")
PLAN_META = os.path.join(WS3D, "plan_meta.json")
CONCEPT_PROMPTS = os.path.join(WS3D, "concept_prompts.json")
EMBED_META = os.path.join(WS3D, "embed_meta.json")
CAUSAL_JSON = os.path.join(WS3D, "ws3d_causal.json")
REPORT_MD = os.path.join(WS3D, "ws3d_report.md")

DINO7B_WEIGHTS = ("/home/jubooz/landscape_signatures/models/weights/"
                  "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth")
DINO_HUB = ("facebookresearch/dinov3", "dinov3_vit7b16")
SAM3_ID = "facebook/sam3"

# N/EMB_DIM from the shape sidecar, lazily (WSF B21) — see _resolve_shape()
N_ROWS = EMB_DIM = None


def _resolve_shape():
    global N_ROWS, EMB_DIM
    if N_ROWS is None:
        N_ROWS, EMB_DIM, _dt = interp_common.n_rows_dim(OUT)
    return N_ROWS, EMB_DIM
CROP, GRID, PATCH = 518, 32, 16
N_AXES = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---- pre-registered design constants ----
ARM1_PER_AXIS = 80              # arm-1 regions per dominant axis
ARM1_AREA_CELLS = (8, 460)      # admissible region area (32x32 grid cells, inclusive)
CONCEPTS_PROBE = 5              # top concepts by weight probed per pole part
CONCEPTS_KEEP = 3               # max localizable concepts kept per part
N_IMAGES = 40                   # member images per part (caption_set, rank order)
PROBE_N = 12                    # probe-subset size for prompt acceptance
PROBE_RATE_MIN = 0.25           # min detection rate for a prompt to be accepted
RAND_DRAWS = 3                  # translated random-control draws per ablation
RAND_MAX_IOU = 0.30             # max IoU of a translated control vs the original mask
RAND_TRIES = 12                 # rejection tries before accepting the min-IoU draw
SAM3_THRESHOLD = 0.4            # instance score threshold
SAM3_MASK_THRESHOLD = 0.5       # mask binarization threshold
AREA_FRAC = (0.005, 0.60)       # admissible union-mask area fraction
MIN_N_STAT = 15                 # min complete gids for a powered test
EFFECT_FLOOR = 0.05             # min |effect| in sigma units for confirmation
ALPHA = 0.05                    # FDR level (BH q)
BLUR_FRAC = 0.10                # blur-sensitivity subset, implemented as sha1(gid) % 10 == 0
BLUR_SIGMA = 9.0                # Gaussian-blur fill sigma (pixels)
EMBED_BATCH = int(os.environ.get("WS3D_BATCH", 12))   # env-overridable forward batch
CHUNK = 512                     # embed rows per parquet chunk (resume granularity)
SIGMA_SAMPLE = 300000           # rows sampled for the per-axis sigma scales
SEED = 0

MCOLS = [f"m{a:02d}" for a in range(N_AXES)]
ICOLS = [f"i{a:02d}" for a in range(N_AXES)]
BASE_COLS = ["row_kind", "battery", "part", "concept_idx", "gid", "axis_idx",
             "pole_sign", "mask_area_frac", "rand_iou", "iou_fallback"]
COLS = BASE_COLS + MCOLS + ICOLS
RAND_KINDS = [f"rand{k}" for k in range(RAND_DRAWS)]
ARM1_KINDS = ["arm1_region"] + [f"arm1_rand{k}" for k in range(RAND_DRAWS)]
_PART_RE = re.compile(r"^(axis|ica)(\d{2})([+-])$")


def log(m):
    print(f"[ws3d {time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# ============================== image / mask primitives ==============================
def load_crop_pil(path):
    """Canonical 518 crop, byte-identical to stage_b_patch._load_crop pre-normalization:
    PIL open -> RGB -> resize shortest edge to 518 (BICUBIC, max(round(w*sc),518) guard)
    -> center-crop 518x518. Returns a PIL.Image (SAM3 input)."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    w, h = img.size
    sc = CROP / min(w, h)
    img = img.resize((max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)), Image.BICUBIC)
    w2, h2 = img.size
    dx, dy = (w2 - CROP) // 2, (h2 - CROP) // 2
    return img.crop((dx, dy, dx + CROP, dy + CROP))


def load_crop01(path):
    """518 crop as CHW float32 in [0,1] — UN-normalized; ablations act in this space and
    ImageNet normalization is applied AFTERWARDS (embed stage)."""
    a = np.asarray(load_crop_pil(path), dtype=np.float32) / 255.0
    return np.transpose(a, (2, 0, 1)).copy()


def box_to_mask(y0, x0, y1, x1):
    """32x32 grid box (row-major, half-open, Stage B convention) -> (518,518) bool pixel mask.
    Patch (i,j) covers pixels [i*16,(i+1)*16) x [j*16,(j+1)*16); an edge index == 32 extends
    to 518 so the 6px remainder is covered."""
    m = np.zeros((CROP, CROP), bool)
    py0, px0 = int(y0) * PATCH, int(x0) * PATCH
    py1 = CROP if int(y1) >= GRID else int(y1) * PATCH
    px1 = CROP if int(x1) >= GRID else int(x1) * PATCH
    m[py0:py1, px0:px1] = True
    return m


def fill_mean(img01, mask):
    """Primary operator: masked pixels -> ImageNet mean color in [0,1] (== zeros post-norm)."""
    out = img01.copy()
    for c in range(3):
        out[c][mask] = np.float32(IMAGENET_MEAN[c])
    return out


def fill_blur(img01, mask, sigma=BLUR_SIGMA):
    """Sensitivity operator: per-channel Gaussian blur, composite img*(1-m) + blur*m."""
    from scipy.ndimage import gaussian_filter
    blur = np.stack([gaussian_filter(img01[c], sigma) for c in range(3)], 0)
    m = mask.astype(np.float32)[None]
    return (img01 * (1.0 - m) + blur * m).astype(np.float32)


def translate_mask(mask, rng, max_iou=RAND_MAX_IOU, tries=RAND_TRIES):
    """SAME mask translated by a random (dy,dx) via np.roll (both axes, wraparound; area exactly
    preserved). Rejects draws with IoU > max_iou vs the original; after `tries` tries accepts the
    min-IoU draw. Returns (mask, iou, fallback_used)."""
    area = int(mask.sum())
    if area == 0:
        return mask.copy(), 0.0, True
    H, W = mask.shape
    best, best_iou = None, np.inf
    for _ in range(tries):
        dy, dx = int(rng.integers(0, H)), int(rng.integers(0, W))
        m2 = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
        inter = int(np.logical_and(mask, m2).sum())
        iou = inter / float(2 * area - inter)
        if iou <= max_iou:
            return m2, float(iou), False
        if iou < best_iou:
            best, best_iou = m2, iou
    return best, float(best_iou), True


def pack_masks(masks):
    n = masks.shape[0]
    return np.packbits(masks.reshape(n, -1), axis=1)


def unpack_masks(packed, n, shape):
    return np.unpackbits(packed, axis=1, count=shape[0] * shape[1]).reshape(n, *shape).astype(bool)


def gid_in_blur_subset(gid):
    """Deterministic BLUR_FRAC subset: sha1 of the gid string, mod round(1/BLUR_FRAC) == 0."""
    h = int(hashlib.sha1(str(int(gid)).encode()).hexdigest(), 16)
    return (h % round(1.0 / BLUR_FRAC)) == 0


def _part_hash(part):
    return int.from_bytes(hashlib.sha1(part.encode()).digest()[:4], "big")


def item_rng(part, concept_idx, gid, k):
    """Deterministic per-item RNG for translated controls — identical across resume runs
    regardless of processing order."""
    return np.random.default_rng([SEED, _part_hash(part), int(concept_idx), int(gid), int(k)])


def part_axis_sign(part):
    """'axis01+' -> ('mcca', 0, +1); 'ica07-' -> ('ica', 6, -1); None if not a pole part id."""
    m = _PART_RE.match(part)
    if not m:
        return None
    battery = "mcca" if m.group(1) == "axis" else "ica"
    return battery, int(m.group(2)) - 1, (1 if m.group(3) == "+" else -1)


def battery_cols(battery):
    return MCOLS if battery == "mcca" else ICOLS


def _candidate_prompts(label, terms):
    """[label] + terms sorted longest-first, case-insensitively deduped, max 3."""
    out, seen = [], set()
    for c in [label] + sorted(terms or [], key=lambda t: -len(t or "")):
        c = (c or "").strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
        if len(out) == 3:
            break
    return out


def _load_axis_ops():
    z = np.load(PROJ_NPZ)
    proj = z["7b_projector"].astype(np.float32)          # (4096, 32)
    mu = z["7b_mu"].astype(np.float32)                   # (4096,)
    ze = np.load(AXES_EXTRA_NPZ)
    W = ze["W"].astype(np.float32)                       # (4096, 32)
    b = ze["b"].astype(np.float32)                       # (32,)
    return proj, mu, W, b


# ============================== plan (CPU) ==============================
def _plan_sigma():
    if os.path.exists(SIGMA_JSON):
        log("sigma.json exists — skip")
        return
    proj, mu, W, b = _load_axis_ops()
    _resolve_shape()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(N_ROWS, size=SIGMA_SAMPLE, replace=False))
    log(f"sigma: projecting {SIGMA_SAMPLE} random embedding rows (seed {SEED})...")
    emb = interp_common.open_normed_mmap(OUT)
    sc = np.empty((SIGMA_SAMPLE, N_AXES), np.float32)
    step = 16384
    for i0 in range(0, SIGMA_SAMPLE, step):
        rows = idx[i0:i0 + step]
        X = np.asarray(emb[rows], dtype=np.float32)
        sc[i0:i0 + len(rows)] = (X - mu) @ proj
        if (i0 // step) % 5 == 4:
            log(f"  sigma mcca pass: {i0 + len(rows)}/{SIGMA_SAMPLE}")
    sigma_mcca = sc.std(axis=0)
    ica_full = np.load(ICA_SCORES_NPY, mmap_mode="r")
    sigma_ica = np.asarray(ica_full[idx], dtype=np.float32).std(axis=0)
    if not (np.isfinite(sigma_mcca).all() and np.isfinite(sigma_ica).all()
            and (sigma_mcca > 0).all() and (sigma_ica > 0).all()):
        raise SystemExit("[ws3d] ERROR: non-finite or zero sigma scale")
    _atomic_json(dict(mcca=[float(x) for x in sigma_mcca], ica=[float(x) for x in sigma_ica],
                      n_sample=SIGMA_SAMPLE, seed=SEED,
                      sources=dict(mcca="embeddings_normed.mmap -> (e-mu)@7b_projector",
                                   ica="axes_extra_scores_full.npy rows"),
                      date=_now()), SIGMA_JSON)
    log(f"sigma.json written (mcca median {np.median(sigma_mcca):.4f}, "
        f"ica median {np.median(sigma_ica):.4f})")


def _plan_arm1(limit=None):
    import pandas as pd
    if os.path.exists(PLAN_ARM1):
        log("plan_arm1.parquet exists — skip")
        return pd.read_parquet(PLAN_ARM1)
    files = sorted(glob.glob(os.path.join(REGION_DIR, "*.json")))
    log(f"arm1: scanning {len(files)} region jsons...")
    cands = []
    for fp in files:
        try:
            gid = int(os.path.basename(fp)[:-5])
        except ValueError:
            continue
        if not os.path.exists(os.path.join(IMG_DIR, f"{gid}.jpg")):
            continue
        rj = _read_json(fp)
        best = None
        for r in rj.get("regions", []):
            if not (ARM1_AREA_CELLS[0] <= int(r["area"]) <= ARM1_AREA_CELLS[1]):
                continue
            if best is None or float(r["score"]) > float(best["score"]):
                best = r
        if best is None:
            continue
        ax = int(best["dominant_axis"])
        if not (0 <= ax < N_AXES):
            raise SystemExit(f"[ws3d] ERROR: dominant_axis {ax} out of range in {fp} "
                             "(regions not on the 32-axis projectors?)")
        y0, x0, y1, x1 = [int(v) for v in best["box"]]
        cands.append((gid, ax, y0, x0, y1, x1, int(best["area"]), float(best["score"])))
    cands.sort(key=lambda c: (-c[-1], c[0]))                 # rank by region score
    quota = ARM1_PER_AXIS if limit is None else min(ARM1_PER_AXIS, limit)
    counts, rows = {}, []
    for c in cands:                                          # greedy fill, each gid used once
        ax = c[1]
        if counts.get(ax, 0) >= quota:
            continue
        counts[ax] = counts.get(ax, 0) + 1
        rows.append(c)
    df = pd.DataFrame(rows, columns=["gid", "axis_idx", "y0", "x0", "y1", "x1",
                                     "area_cells", "score"])
    df = df.sort_values(["axis_idx", "score", "gid"],
                        ascending=[True, False, True]).reset_index(drop=True)
    tmp = PLAN_ARM1 + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, PLAN_ARM1)
    per_ax = df.groupby("axis_idx").size()
    log(f"arm1 plan: {len(df)} regions over {df.axis_idx.nunique()} axes "
        f"(quota {quota}; per-axis min {int(per_ax.min()) if len(per_ax) else 0} / "
        f"max {int(per_ax.max()) if len(per_ax) else 0})")
    return df


def _plan_arm2(limit=None):
    import pandas as pd
    if os.path.exists(PLAN_ARM2) and os.path.exists(PLAN_META):
        log("plan_arm2.parquet + plan_meta.json exist — skip")
        return pd.read_parquet(PLAN_ARM2), _read_json(PLAN_META)
    pt = _read_json(POLE_TERMS)
    pt_parts = pt["parts"]
    samp = pd.read_parquet(SAMPLES, columns=["archetype_id", "kind", "global_index",
                                             "rank", "caption_set"])
    pole = samp[samp.kind.isin(["axis_pole", "ica_pole"])]
    all_ids = sorted(set(pole.archetype_id.unique())
                     | {p for p in pt_parts if part_axis_sign(p)})
    rows, skipped = [], []
    n_parts = 0
    for pid in all_ids:
        parsed = part_axis_sign(pid)
        if parsed is None:
            continue
        battery, axis_idx, pole_sign = parsed
        if limit is not None and n_parts >= limit:
            break
        if pid not in pt_parts:
            skipped.append(dict(part=pid, reason="no_pole_terms_entry"))
            continue
        g = pole[(pole.archetype_id == pid) & pole.caption_set].drop_duplicates("global_index")
        g = g.sort_values(["rank", "global_index"])
        gids = [int(x) for x in g.global_index
                if os.path.exists(os.path.join(IMG_DIR, f"{int(x)}.jpg"))][:N_IMAGES]
        if len(gids) < MIN_N_STAT:
            skipped.append(dict(part=pid, reason=f"too_few_images ({len(gids)})"))
            continue
        concepts = sorted(pt_parts[pid].get("concepts", []),
                          key=lambda c: -float(c.get("weight", 0)))[:CONCEPTS_PROBE]
        if not concepts:
            skipped.append(dict(part=pid, reason="no_concepts"))
            continue
        for ci, c in enumerate(concepts):
            terms_js = json.dumps(c.get("terms", []))
            for j, gid in enumerate(gids):
                rows.append(dict(battery=battery, part=pid, axis_idx=axis_idx,
                                 pole_sign=pole_sign, concept_idx=ci,
                                 concept_label=str(c.get("label", "")), terms=terms_js,
                                 gid=gid, is_probe=j < PROBE_N))
        n_parts += 1
    df = pd.DataFrame(rows)
    fpr = hashlib.sha1("\n".join(sorted(
        f"{r['part']}:{r['concept_idx']}:{r['gid']}" for r in rows)).encode()).hexdigest()
    meta = dict(date=_now(), seed=SEED, limit=limit, n_parts=n_parts,
                n_concept_rows=len(df),
                n_part_concepts=int(df[["part", "concept_idx"]].drop_duplicates().shape[0]) if len(df) else 0,
                params=dict(ARM1_PER_AXIS=ARM1_PER_AXIS, ARM1_AREA_CELLS=list(ARM1_AREA_CELLS),
                            CONCEPTS_PROBE=CONCEPTS_PROBE, CONCEPTS_KEEP=CONCEPTS_KEEP,
                            N_IMAGES=N_IMAGES, PROBE_N=PROBE_N, PROBE_RATE_MIN=PROBE_RATE_MIN,
                            RAND_DRAWS=RAND_DRAWS, RAND_MAX_IOU=RAND_MAX_IOU,
                            RAND_TRIES=RAND_TRIES, SAM3_THRESHOLD=SAM3_THRESHOLD,
                            SAM3_MASK_THRESHOLD=SAM3_MASK_THRESHOLD, AREA_FRAC=list(AREA_FRAC),
                            MIN_N_STAT=MIN_N_STAT, EFFECT_FLOOR=EFFECT_FLOOR, ALPHA=ALPHA,
                            BLUR_FRAC=BLUR_FRAC, BLUR_SIGMA=BLUR_SIGMA, CHUNK=CHUNK,
                            SIGMA_SAMPLE=SIGMA_SAMPLE),
                skipped_parts=skipped, fingerprint=fpr)
    tmp = PLAN_ARM2 + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, PLAN_ARM2)
    _atomic_json(meta, PLAN_META)
    log(f"arm2 plan: {n_parts} parts x <= {CONCEPTS_PROBE} concepts x <= {N_IMAGES} images "
        f"= {len(df)} rows ({meta['n_part_concepts']} part-concepts); "
        f"{len(skipped)} parts skipped; fingerprint {fpr[:12]}")
    return df, meta


def stage_plan(limit=None):
    os.makedirs(WS3D, exist_ok=True)
    _plan_sigma()
    _plan_arm1(limit)
    _plan_arm2(limit)
    log("plan done")


# ============================== SAM3 stages (GPU, vlm_gemma4) ==============================
def _sam3_load():
    import torch
    from transformers import Sam3Processor, Sam3Model
    log(f"loading SAM3 ({SAM3_ID}, bf16, cuda)...")
    proc = Sam3Processor.from_pretrained(SAM3_ID)
    model = Sam3Model.from_pretrained(SAM3_ID, torch_dtype=torch.bfloat16).to("cuda").eval()
    return proc, model


def _sam3_free(model):
    import gc
    import torch
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _sam3_union(proc, model, pil_img, prompt):
    """One 518-crop + one text prompt -> (union bool (518,518) or None, n_instances, max_score).
    Union = OR of instance masks with score >= SAM3_THRESHOLD. Returns None if no instance.
    API pinned by probe (2026-07-07): post_process_instance_segmentation -> dict with
    'scores' (N,), 'boxes' (N,4), 'masks' (N,518,518) int64 {0,1}; the empty case returns
    masks (0,288,288) so guard on N before touching masks."""
    import torch
    inputs = proc(images=pil_img, text=prompt, return_tensors="pt")
    inputs = {k: (v.to(device="cuda", dtype=torch.bfloat16)
                  if torch.is_tensor(v) and v.is_floating_point() else v.to("cuda"))
              for k, v in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs)
    if hasattr(out, "items"):                    # post_process float ops: upcast bf16 fields
        for k, v in list(out.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                out[k] = v.float()
    res = proc.post_process_instance_segmentation(
        out, threshold=SAM3_THRESHOLD, mask_threshold=SAM3_MASK_THRESHOLD,
        target_sizes=[(CROP, CROP)])[0]
    scores = res["scores"].detach().float().cpu().numpy()
    if scores.size == 0:
        return None, 0, 0.0
    keep = scores >= SAM3_THRESHOLD
    if not keep.any():
        return None, 0, float(scores.max())
    masks = res["masks"].detach().cpu().numpy().astype(bool)
    if masks.ndim != 3 or masks.shape[1:] != (CROP, CROP):
        return None, 0, float(scores.max())
    return masks[keep].any(axis=0), int(keep.sum()), float(scores.max())


def stage_probe_concepts(limit=None):
    import pandas as pd
    if not os.path.exists(PLAN_ARM2):
        raise SystemExit("[ws3d] ERROR: plan_arm2.parquet missing — run plan first")
    df = pd.read_parquet(PLAN_ARM2)
    done = _read_json(CONCEPT_PROMPTS) if os.path.exists(CONCEPT_PROMPTS) else {}
    parts = sorted(df.part.unique())
    todo = [p for p in parts if p not in done]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        log("probe-concepts: nothing to do")
        return
    log(f"probe-concepts: {len(todo)} parts to probe ({len(done)} already done)")
    proc, model = _sam3_load()
    needed = int(np.ceil(PROBE_N * PROBE_RATE_MIN))
    n_calls = tot_kept = tot_concepts = 0
    try:
        for pi, part in enumerate(todo):
            sub = df[df.part == part]
            battery = str(sub.battery.iloc[0])
            axis_idx = int(sub.axis_idx.iloc[0])
            pole_sign = int(sub.pole_sign.iloc[0])
            probe_gids = [int(g) for g in
                          sub[sub.is_probe].drop_duplicates("gid").gid][:PROBE_N]
            crops = {g: load_crop_pil(os.path.join(IMG_DIR, f"{g}.jpg")) for g in probe_gids}
            out_cs, kept = [], 0
            for ci in sorted(sub.concept_idx.unique()):
                crow = sub[sub.concept_idx == ci].iloc[0]
                label, terms = str(crow.concept_label), json.loads(crow.terms)
                if kept >= CONCEPTS_KEEP:
                    out_cs.append(dict(concept_idx=int(ci), label=label, prompt=None,
                                       status="NOT_PROBED", tried=[]))
                    continue
                tried, chosen = [], None
                for pr in _candidate_prompts(label, terms):
                    det = n_run = 0
                    for j, g in enumerate(probe_gids):
                        union, n_inst, mx = _sam3_union(proc, model, crops[g], pr)
                        n_calls += 1
                        n_run += 1
                        if union is not None:
                            frac = float(union.mean())
                            if AREA_FRAC[0] <= frac <= AREA_FRAC[1]:
                                det += 1
                        if det + (len(probe_gids) - 1 - j) < needed:
                            break                              # cannot reach the bar
                    rate = det / float(len(probe_gids))
                    tried.append(dict(prompt=pr, rate=round(rate, 3), n_run=n_run))
                    if rate >= PROBE_RATE_MIN:
                        chosen = pr
                        break
                if chosen is not None:
                    kept += 1
                out_cs.append(dict(concept_idx=int(ci), label=label, prompt=chosen,
                                   status="ok" if chosen else "NOT_LOCALIZABLE", tried=tried))
            tot_kept += kept
            tot_concepts += sum(1 for c in out_cs if c["status"] != "NOT_PROBED")
            done[part] = dict(battery=battery, axis_idx=axis_idx, pole_sign=pole_sign,
                              concepts=out_cs)
            _atomic_json(done, CONCEPT_PROMPTS)
            log(f"probe [{pi + 1}/{len(todo)}] {part}: kept {kept} "
                f"(running keep-rate {tot_kept}/{tot_concepts}, {n_calls} SAM3 calls)")
    finally:
        _sam3_free(model)
    log(f"probe-concepts done: {len(done)} parts in {CONCEPT_PROMPTS}")


def stage_localize(limit=None):
    import pandas as pd
    if not (os.path.exists(CONCEPT_PROMPTS) and os.path.exists(PLAN_ARM2)):
        raise SystemExit("[ws3d] ERROR: run plan + probe-concepts first")
    cp = _read_json(CONCEPT_PROMPTS)
    df = pd.read_parquet(PLAN_ARM2)
    os.makedirs(MASK_DIR, exist_ok=True)
    tasks = []
    for part in sorted(cp):
        ent = cp[part]
        for c in ent["concepts"]:
            if c.get("status") != "ok":
                continue
            fp = os.path.join(MASK_DIR, f"{ent['battery']}__{part}__{c['concept_idx']}.npz")
            if not os.path.exists(fp):
                tasks.append((part, ent, c, fp))
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        log("localize: nothing to do")
        return
    log(f"localize: {len(tasks)} (part, concept) tasks")
    proc, model = _sam3_load()
    try:
        for ti, (part, ent, c, fp) in enumerate(tasks):
            sub = df[(df.part == part) & (df.concept_idx == c["concept_idx"])]
            gids = [int(g) for g in sub.gid]                  # plan (rank) order
            masks = np.zeros((len(gids), CROP, CROP), bool)
            status = np.zeros(len(gids), np.uint8)            # 0=ok, 1=none, 2=oversize
            areas = np.zeros(len(gids), np.float32)
            for i, g in enumerate(gids):
                union, n_inst, mx = _sam3_union(
                    proc, model, load_crop_pil(os.path.join(IMG_DIR, f"{g}.jpg")), c["prompt"])
                if union is None:
                    status[i] = 1
                    continue
                frac = float(union.mean())
                areas[i] = frac
                if frac > AREA_FRAC[1]:
                    status[i] = 2
                elif frac < AREA_FRAC[0]:
                    status[i] = 1
                else:
                    masks[i] = union
            tmp = fp + ".tmp.npz"
            np.savez_compressed(tmp, gids=np.array(gids, np.int64), status=status,
                                packed=pack_masks(masks), mask_shape=np.array([CROP, CROP]),
                                areas=areas, prompt=c["prompt"], concept_label=c["label"],
                                concept_idx=np.int64(c["concept_idx"]),
                                axis_idx=np.int64(ent["axis_idx"]),
                                pole_sign=np.int64(ent["pole_sign"]),
                                battery=ent["battery"],
                                status_legend="0=ok,1=none,2=oversize")
            os.replace(tmp, fp)
            n_ok = int((status == 0).sum())
            log(f"localize [{ti + 1}/{len(tasks)}] {os.path.basename(fp)}: "
                f"ok={n_ok} none={int((status == 1).sum())} oversize={int((status == 2).sum())}")
    finally:
        _sam3_free(model)
    log("localize done")


# ============================== embed (GPU, baukultur_vpr) ==============================
def _load_dino7b():
    import torch
    log(f"loading DINOv3 {DINO_HUB[1]} (bf16, cuda)...")
    model = torch.hub.load(DINO_HUB[0], DINO_HUB[1], pretrained=False, verbose=False)
    model.load_state_dict(torch.load(DINO7B_WEIGHTS, map_location="cpu", weights_only=True))
    return model.to(dtype=torch.bfloat16, device="cuda").eval()


def _build_queue():
    """Deterministic forward queue from plan + masks. Returns (items, fingerprint).
    Order: (a) clean forwards, gid-sorted; (b) arm1 region + rand draws, plan order;
    (c) per mask npz sorted by (battery, part, concept_idx): concept + rand draws
    (+ blur pair on the blur subset) per ok gid, npz row order."""
    import pandas as pd
    if not (os.path.exists(PLAN_ARM1) and os.path.exists(PLAN_ARM2)):
        raise SystemExit("[ws3d] ERROR: plans missing — run plan first")
    a1 = pd.read_parquet(PLAN_ARM1)
    a1 = a1.sort_values(["axis_idx", "score", "gid"],
                        ascending=[True, False, True]).reset_index(drop=True)
    npz_meta = []
    clean = {int(g) for g in a1.gid}
    for fp in sorted(glob.glob(os.path.join(MASK_DIR, "*.npz"))):
        base = os.path.basename(fp)[:-4]
        battery, part, ci = base.split("__")
        z = np.load(fp)
        gids = z["gids"].astype(np.int64)
        status = z["status"].astype(int)
        npz_meta.append(dict(path=fp, battery=battery, part=part, ci=int(ci),
                             gids=gids, status=status,
                             axis_idx=int(z["axis_idx"]), pole_sign=int(z["pole_sign"])))
        clean |= {int(g) for g, s in zip(gids, status) if s == 0}
    npz_meta.sort(key=lambda d: (d["battery"], d["part"], d["ci"]))
    items = []
    for gid in sorted(clean):
        items.append(dict(row_kind="clean", battery="", part="", concept_idx=-1, gid=gid,
                          axis_idx=-1, pole_sign=0, src=None, k=-1))
    for r in a1.itertuples():
        common = dict(battery="mcca", part="", concept_idx=-1, gid=int(r.gid),
                      axis_idx=int(r.axis_idx), pole_sign=0,
                      src=("box", int(r.y0), int(r.x0), int(r.y1), int(r.x1)))
        items.append(dict(row_kind="arm1_region", k=-1, **common))
        for k in range(RAND_DRAWS):
            items.append(dict(row_kind=f"arm1_rand{k}", k=k, **common))
    for nm in npz_meta:
        for row, (gid, s) in enumerate(zip(nm["gids"], nm["status"])):
            if s != 0:
                continue
            common = dict(battery=nm["battery"], part=nm["part"], concept_idx=nm["ci"],
                          gid=int(gid), axis_idx=nm["axis_idx"], pole_sign=nm["pole_sign"],
                          src=("npz", nm["path"], row))
            items.append(dict(row_kind="concept", k=-1, **common))
            for k in range(RAND_DRAWS):
                items.append(dict(row_kind=f"rand{k}", k=k, **common))
            if gid_in_blur_subset(gid):
                items.append(dict(row_kind="blur_concept", k=-1, **common))
                items.append(dict(row_kind="blur_rand", k=RAND_DRAWS, **common))
    ids = "\n".join(f"{it['row_kind']}|{it['battery']}|{it['part']}|{it['concept_idx']}|{it['gid']}"
                    for it in items)
    return items, hashlib.sha1(ids.encode()).hexdigest()


def _chunks_done(n_items):
    """Rows already embedded = contiguous chunk files (each full CHUNK except a final partial)."""
    import pyarrow.parquet as pq
    total = 0
    files = sorted(glob.glob(os.path.join(CHUNK_DIR, "chunk_*.parquet")))
    for i, fp in enumerate(files):
        if int(os.path.basename(fp)[6:11]) != i:
            raise SystemExit(f"[ws3d] ERROR: non-contiguous chunk files at {fp}")
        nr = pq.ParquetFile(fp).metadata.num_rows
        if nr != CHUNK and total + nr != n_items:
            raise SystemExit(f"[ws3d] ERROR: chunk {fp} has {nr} rows but is not the final chunk")
        total += nr
    if total > n_items:
        raise SystemExit("[ws3d] ERROR: more embedded rows than queue items — stale chunks; "
                         "delete embed_chunks/ + embed_meta.json to restart")
    if total < n_items and total % CHUNK != 0:
        raise SystemExit("[ws3d] ERROR: partial chunk mid-queue — delete the last chunk file")
    return total


def _npz_masks(path, cache):
    if path not in cache:
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))
        z = np.load(path)
        n = len(z["gids"])
        h, w = [int(v) for v in z["mask_shape"]]
        cache[path] = unpack_masks(z["packed"], n, (h, w))
    return cache[path]


def _item_mask(it, npz_cache):
    """Materialize the item's mask -> (mask or None, area_frac, rand_iou, iou_fallback)."""
    src = it["src"]
    if src is None:
        return None, 0.0, np.nan, False
    base = box_to_mask(*src[1:]) if src[0] == "box" else _npz_masks(src[1], npz_cache)[src[2]]
    if it["row_kind"] in ("arm1_region", "concept", "blur_concept"):
        return base, float(base.mean()), np.nan, False
    rng = item_rng(it["part"] or "__arm1__", max(it["concept_idx"], 0), it["gid"], it["k"])
    m, iou, fb = translate_mask(base, rng)
    return m, float(m.mean()), float(iou), bool(fb)


def _crop01_cached(gid, cache, cap=24):
    if gid not in cache:
        if len(cache) >= cap:
            cache.pop(next(iter(cache)))
        cache[gid] = load_crop01(os.path.join(IMG_DIR, f"{gid}.jpg"))
    return cache[gid]


def stage_embed(limit=None, batch=None):
    import gc
    import pandas as pd
    B = int(batch or EMBED_BATCH)
    if not os.path.exists(CONCEPT_PROMPTS):
        raise SystemExit("[ws3d] ERROR: concept_prompts.json missing — run probe-concepts first")
    cp = _read_json(CONCEPT_PROMPTS)
    missing = [f"{e['battery']}__{p}__{c['concept_idx']}.npz"
               for p, e in cp.items() for c in e["concepts"]
               if c.get("status") == "ok"
               and not os.path.exists(os.path.join(
                   MASK_DIR, f"{e['battery']}__{p}__{c['concept_idx']}.npz"))]
    if missing:
        raise SystemExit(f"[ws3d] ERROR: localize incomplete — {len(missing)} mask files "
                         f"missing (e.g. {missing[0]}); run localize to completion first")
    items, fpr = _build_queue()
    n = len(items)
    if os.path.exists(EMBED_META):
        meta = _read_json(EMBED_META)
        if meta["fingerprint"] != fpr or meta["n_items"] != n:
            raise SystemExit("[ws3d] ERROR: embed queue changed since embed_meta.json was "
                             "written (plan/masks modified?) — delete embed_chunks/ + "
                             "embed_meta.json to restart")
    else:
        os.makedirs(CHUNK_DIR, exist_ok=True)
        _atomic_json(dict(n_items=n, fingerprint=fpr, chunk=CHUNK, created=_now()), EMBED_META)
    done = _chunks_done(n)
    if done >= n:
        log(f"embed complete ({n} rows)")
        return
    todo = items[done:done + limit] if limit is not None else items[done:]
    log(f"embed: queue {n} items, resuming at {done}, processing {len(todo)} (batch {B})")
    proj, mu, W, b = _load_axis_ops()
    import torch
    model = _load_dino7b()
    mean_arr = np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)
    std_arr = np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)
    crop_cache, npz_cache = {}, {}
    pending, buf_t, buf_meta = [], [], []
    chunk_idx = done // CHUNK
    pos = done
    t0 = time.time()

    def write_chunk():
        nonlocal chunk_idx
        df = pd.DataFrame(pending[:CHUNK], columns=COLS)
        df["concept_idx"] = df["concept_idx"].astype(np.int16)
        df["gid"] = df["gid"].astype(np.int64)
        df["axis_idx"] = df["axis_idx"].astype(np.int16)
        df["pole_sign"] = df["pole_sign"].astype(np.int8)
        df["iou_fallback"] = df["iou_fallback"].astype(bool)
        for c in ["mask_area_frac", "rand_iou"] + MCOLS + ICOLS:
            df[c] = df[c].astype(np.float32)
        fp = os.path.join(CHUNK_DIR, f"chunk_{chunk_idx:05d}.parquet")
        df.to_parquet(fp + ".tmp", index=False)
        os.replace(fp + ".tmp", fp)
        del pending[:CHUNK]
        chunk_idx += 1

    def flush():
        t = torch.stack(buf_t).to(device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            out = model.forward_features(t)
            e = torch.nn.functional.normalize(out["x_norm_clstoken"].float(), p=2, dim=-1)
        e = e.cpu().numpy().astype(np.float32)
        mc = (e - mu) @ proj
        ic = e @ W + b
        for md, mrow, irow in zip(buf_meta, mc, ic):
            row = dict(md)
            row.update({MCOLS[a]: float(mrow[a]) for a in range(N_AXES)})
            row.update({ICOLS[a]: float(irow[a]) for a in range(N_AXES)})
            pending.append(row)
        buf_t.clear()
        buf_meta.clear()

    try:
        for j, it in enumerate(todo):
            img01 = _crop01_cached(it["gid"], crop_cache)
            mask, frac, iou, fb = _item_mask(it, npz_cache)
            if mask is None:
                x = img01
            elif it["row_kind"].startswith("blur"):
                x = fill_blur(img01, mask)
            else:
                x = fill_mean(img01, mask)
            buf_t.append(torch.from_numpy((x - mean_arr) / std_arr))
            buf_meta.append(dict(row_kind=it["row_kind"], battery=it["battery"],
                                 part=it["part"], concept_idx=it["concept_idx"], gid=it["gid"],
                                 axis_idx=it["axis_idx"], pole_sign=it["pole_sign"],
                                 mask_area_frac=frac, rand_iou=iou, iou_fallback=fb))
            pos += 1
            if len(buf_t) == B:
                flush()
                while len(pending) >= CHUNK:
                    write_chunk()
            if (j + 1) % 500 == 0:
                rate = (j + 1) / (time.time() - t0)
                log(f"embed: {pos}/{n} ({rate:.1f} items/s, chunk {chunk_idx})")
        if buf_t:
            flush()
        while len(pending) >= CHUNK:
            write_chunk()
        if pending:
            if pos == n:
                write_chunk()                                  # final partial chunk
            else:
                log(f"embed: stopped at {pos}/{n} mid-chunk — {len(pending)} rows discarded "
                    "(resume is chunk-aligned; re-run to recompute them)")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log(f"embed: at {min(pos, n)}/{n} rows ({chunk_idx} chunk files)")


# ============================== stats primitives (CPU; also used by selftest) ============
def _paired_greater_p(d):
    """One-sided Wilcoxon signed-rank (median d > 0). Returns (p or None, median d or None)."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None, None
    med = float(np.median(d))
    if np.allclose(d, 0.0):
        return 1.0, med
    try:
        p = float(wilcoxon(d, alternative="greater").pvalue)
    except ValueError:
        p = 1.0
    return p, med


def _concept_effects(sub, dir_sign, col):
    """Rows of one (part, concept) with row_kinds concept|rand{k} -> per-gid paired effects
    d_i = dir x (mean_k s_rand_k,i − s_concept,i) over gids with the COMPLETE variant set.
    Returns (d float64 array, gids int64 array)."""
    empty = (np.array([], np.float64), np.array([], np.int64))
    if len(sub) == 0:
        return empty
    pv = sub.pivot_table(index="gid", columns="row_kind", values=col, aggfunc="first")
    need = ["concept"] + RAND_KINDS
    if not all(c in pv.columns for c in need):
        return empty
    pv = pv.dropna(subset=need)
    if len(pv) == 0:
        return empty
    d = float(dir_sign) * (pv[RAND_KINDS].mean(axis=1) - pv["concept"])
    return d.values.astype(np.float64), pv.index.values.astype(np.int64)


def _apply_bh(tests, confirmed_label, effect_floor):
    """BH-FDR over ONE family = every entry with status ok, a p-value and n >= MIN_N_STAT;
    then assign verdicts in place. effect_floor=None disables the effect gate (arm 1)."""
    from rigor import benjamini_hochberg
    idx = [i for i, t in enumerate(tests)
           if t.get("status", "ok") == "ok" and t.get("p") is not None
           and t.get("n", 0) >= MIN_N_STAT]
    if idx:
        q = benjamini_hochberg(np.array([tests[i]["p"] for i in idx], np.float64))
        for i, qq in zip(idx, q):
            tests[i]["q"] = float(qq)
    for t in tests:
        st = t.get("status", "ok")
        if st != "ok":
            t["verdict"] = st
        elif t.get("n", 0) < MIN_N_STAT:
            t["verdict"] = "UNDERPOWERED"
        else:
            eff_ok = True if effect_floor is None else (
                t.get("effect") is not None and t["effect"] >= effect_floor)
            t["verdict"] = (confirmed_label
                            if t.get("q") is not None and t["q"] <= ALPHA and eff_ok
                            else "NOT_CONFIRMED")
    return tests


def _specificity(concept_rows, clean, cols, axis_idx):
    """median |Delta_concept| on the target axis / median of that over the other 31 axes."""
    cj = concept_rows.drop_duplicates("gid").set_index("gid")
    common = cj.index.intersection(clean.index)
    if len(common) == 0:
        return None
    delta = (cj.loc[common, cols].values.astype(np.float64)
             - clean.loc[common, cols].values.astype(np.float64))
    v = np.median(np.abs(delta), axis=0)
    denom = float(np.median(np.delete(v, axis_idx)))
    return float(v[axis_idx] / denom) if denom > 1e-12 else None


def _sign_calibration(clean, plan2, ica_orient):
    """Empirical axis sign per battery from clean scores: mean(+ pole gids) − mean(− pole gids).
    Expected: mcca -> +1 (poles sampled on raw projector scores); ica -> orientation sign
    (poles sampled on sign-ORIENTED scores, our columns are RAW e@W+b). On mismatch the
    EMPIRICAL sign is trusted and the mismatch recorded loudly."""
    emp, table = {}, []
    for battery, prefix, cols in (("mcca", "axis", MCOLS), ("ica", "ica", ICOLS)):
        for a in range(N_AXES):
            gp = plan2[plan2.part == f"{prefix}{a + 1:02d}+"].gid.unique()
            gm = plan2[plan2.part == f"{prefix}{a + 1:02d}-"].gid.unique()
            vp = clean.loc[clean.index.intersection(gp), cols[a]]
            vm = clean.loc[clean.index.intersection(gm), cols[a]]
            expected = 1 if battery == "mcca" else int(ica_orient[f"ica{a + 1:02d}"]["sign"])
            if len(vp) >= 3 and len(vm) >= 3:
                sign, source = (1 if float(vp.mean()) > float(vm.mean()) else -1), "empirical"
            else:
                sign, source = expected, "fallback"
            mismatch = source == "empirical" and sign != expected
            if mismatch:
                log(f"SIGN MISMATCH {battery} axis {a + 1:02d}: empirical {sign:+d} vs "
                    f"expected {expected:+d} — trusting EMPIRICAL")
            emp[(battery, a)] = sign
            table.append(dict(battery=battery, axis_idx=a, empirical=sign, expected=expected,
                              source=source, mismatch=mismatch,
                              n_plus=int(len(vp)), n_minus=int(len(vm)),
                              mean_plus=round(float(vp.mean()), 5) if len(vp) else None,
                              mean_minus=round(float(vm.mean()), 5) if len(vm) else None))
    return emp, table


# ============================== stats (CPU) ==============================
def stage_stats():
    import pandas as pd
    from scipy.stats import pearsonr
    for p in (SIGMA_JSON, PLAN_ARM1, PLAN_ARM2, PLAN_META, CONCEPT_PROMPTS, EMBED_META):
        if not os.path.exists(p):
            raise SystemExit(f"[ws3d] ERROR: {os.path.basename(p)} missing — run earlier stages")
    files = sorted(glob.glob(os.path.join(CHUNK_DIR, "chunk_*.parquet")))
    if not files:
        raise SystemExit("[ws3d] ERROR: no embed chunks — run embed first")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    emb_meta = _read_json(EMBED_META)
    complete = len(df) == emb_meta["n_items"]
    if not complete:
        log(f"WARNING: embed INCOMPLETE ({len(df)}/{emb_meta['n_items']} rows) — "
            "stats run on partial data; missing tests will read UNDERPOWERED")
    sigma = _read_json(SIGMA_JSON)
    plan1 = pd.read_parquet(PLAN_ARM1)
    plan2 = pd.read_parquet(PLAN_ARM2)
    plan_meta = _read_json(PLAN_META)
    cp = _read_json(CONCEPT_PROMPTS)
    ica_orient = _read_json(ICA_ORIENT_JSON)
    clean = df[df.row_kind == "clean"].drop_duplicates("gid").set_index("gid")
    log(f"stats: {len(df)} rows loaded ({len(clean)} clean gids)")

    emp, sign_table = _sign_calibration(clean, plan2, ica_orient)

    # ---- arm 2/3 concept tests (one BH family across both batteries) ----
    tests = []
    for part in sorted(plan2.part.unique()):
        sub_p = plan2[plan2.part == part]
        battery = str(sub_p.battery.iloc[0])
        axis_idx = int(sub_p.axis_idx.iloc[0])
        pole_sign = int(sub_p.pole_sign.iloc[0])
        dir_sign = pole_sign * emp[(battery, axis_idx)]
        cols = battery_cols(battery)
        col = cols[axis_idx]
        s_axis = float(sigma[battery][axis_idx])
        cents = {int(c["concept_idx"]): c for c in (cp.get(part) or {}).get("concepts", [])}
        for ci in sorted(int(x) for x in sub_p.concept_idx.unique()):
            crow = sub_p[sub_p.concept_idx == ci].iloc[0]
            c = cents.get(ci)
            t = dict(battery=battery, part=part, axis_idx=axis_idx, pole_sign=pole_sign,
                     concept_idx=ci, label=str(crow.concept_label),
                     prompt=(c or {}).get("prompt"), dir=int(dir_sign), n=0, p=None, q=None,
                     median_d=None, effect=None, specificity=None,
                     status=(c or {}).get("status", "NOT_PROBED"))
            if t["status"] == "ok":
                sub = df[(df.part == part) & (df.concept_idx == ci)
                         & df.row_kind.isin(["concept"] + RAND_KINDS)]
                d, gids = _concept_effects(sub, dir_sign, col)
                t["n"] = int(d.size)
                if d.size:
                    p, med = _paired_greater_p(d)
                    t["p"], t["median_d"] = p, med
                    t["effect"] = float(med / s_axis)
                    t["specificity"] = _specificity(sub[sub.row_kind == "concept"],
                                                    clean, cols, axis_idx)
            tests.append(t)
    _apply_bh(tests, "CAUSAL_CONFIRMED", EFFECT_FLOOR)

    # ---- arm 1 saliency tests (BH over the 32 axes) ----
    a1rows = df[df.row_kind.isin(ARM1_KINDS)]
    arm1_tests = []
    for ax in sorted(int(x) for x in plan1.axis_idx.unique()):
        gids = {int(g) for g in plan1[plan1.axis_idx == ax].gid}
        col = MCOLS[ax]
        sub = a1rows[a1rows.gid.isin(gids)]
        t = dict(axis_idx=ax, n=0, p=None, q=None, median_d=None, effect=None, status="ok",
                 n_planned=len(gids))
        if len(sub):
            pv = sub.pivot_table(index="gid", columns="row_kind", values=col, aggfunc="first")
            if all(c in pv.columns for c in ARM1_KINDS):
                pv = pv.dropna(subset=ARM1_KINDS)
                common = pv.index.intersection(clean.index)
                if len(common):
                    cl = clean.loc[common, col].values.astype(np.float64)
                    pvc = pv.loc[common]
                    reg = np.abs(pvc["arm1_region"].values - cl)
                    rnd = np.mean([np.abs(pvc[f"arm1_rand{k}"].values - cl)
                                   for k in range(RAND_DRAWS)], axis=0)
                    d = reg - rnd
                    p, med = _paired_greater_p(d)
                    sa = float(sigma["mcca"][ax])
                    t.update(n=int(d.size), p=p, median_d=med, effect=float(med / sa))
        arm1_tests.append(t)
    _apply_bh(arm1_tests, "SALIENCY_CONFIRMED", None)

    # ---- arm 3: blur-fill operator sensitivity ----
    bl_c = df[df.row_kind == "blur_concept"]
    bl_r = df[df.row_kind == "blur_rand"]
    pairs_fill, pairs_blur, flip_detail = [], [], []
    n_compared = n_flips = 0
    for t in tests:
        if t["status"] != "ok" or t["n"] == 0:
            continue
        part, ci = t["part"], t["concept_idx"]
        col = battery_cols(t["battery"])[t["axis_idx"]]
        c_ = bl_c[(bl_c.part == part) & (bl_c.concept_idx == ci)].set_index("gid")[col]
        r_ = bl_r[(bl_r.part == part) & (bl_r.concept_idx == ci)].set_index("gid")[col]
        g = c_.index.intersection(r_.index)
        if len(g) == 0:
            continue
        d_blur = pd.Series(t["dir"] * (r_.loc[g].values - c_.loc[g].values), index=g)
        sub = df[(df.part == part) & (df.concept_idx == ci)
                 & df.row_kind.isin(["concept"] + RAND_KINDS) & df.gid.isin(set(int(x) for x in g))]
        d_fill_arr, gf = _concept_effects(sub, t["dir"], col)
        j = pd.concat([pd.Series(d_fill_arr, index=gf), d_blur], axis=1, join="inner")
        j.columns = ["fill", "blur"]
        if len(j) == 0:
            continue
        pairs_fill += list(j["fill"])
        pairs_blur += list(j["blur"])
        if len(j) >= 5:
            p_f, _ = _paired_greater_p(j["fill"].values)
            p_b, _ = _paired_greater_p(j["blur"].values)
            n_compared += 1
            if (p_f <= ALPHA) != (p_b <= ALPHA):
                n_flips += 1
                flip_detail.append(dict(part=part, concept_idx=ci, n=int(len(j)),
                                        p_fill=round(p_f, 5), p_blur=round(p_b, 5)))
    r_blur = (float(pearsonr(np.array(pairs_fill), np.array(pairs_blur))[0])
              if len(pairs_fill) >= 3 else None)
    blur = dict(n_pairs=len(pairs_fill), pearson_r=r_blur, concepts_compared=n_compared,
                verdict_flips=n_flips, flip_detail=flip_detail)

    # ---- per-part rollups ----
    parts_out = {"mcca": {}, "ica": {}}
    for part in sorted(plan2.part.unique()):
        ts = [t for t in tests if t["part"] == part]
        battery = ts[0]["battery"]
        n_loc = sum(1 for t in ts if t["status"] == "ok")
        n_tested = sum(1 for t in ts if t["verdict"] in ("CAUSAL_CONFIRMED", "NOT_CONFIRMED"))
        n_conf = sum(1 for t in ts if t["verdict"] == "CAUSAL_CONFIRMED")
        if n_conf:
            pv = "SUPPORTED"
        elif n_tested:
            pv = "NOT_SUPPORTED"
        elif n_loc:
            pv = "UNDERPOWERED"
        else:
            pv = "NOT_LOCALIZABLE"
        parts_out[battery][part] = dict(
            axis_idx=ts[0]["axis_idx"], pole_sign=ts[0]["pole_sign"], part_verdict=pv,
            n_concepts_planned=len(ts), n_localizable=n_loc, n_tested=n_tested,
            n_confirmed=n_conf, concepts=ts)

    out = dict(
        meta=dict(date=_now(), seed=SEED,
                  params=plan_meta.get("params", {}),
                  operator=dict(
                      primary="ImageNet-mean fill in [0,1] (== zeros after normalization)",
                      sensitivity=f"Gaussian-blur fill sigma={BLUR_SIGMA} on the "
                                  f"sha1(gid)%{round(1 / BLUR_FRAC)}==0 subset",
                      random_control=f"same mask np.roll-translated, IoU<={RAND_MAX_IOU}, "
                                     f"{RAND_TRIES} tries then min-IoU fallback, "
                                     f"{RAND_DRAWS} draws/item"),
                  models=dict(embedder=f"{DINO_HUB[1]} bf16 ({os.path.basename(DINO7B_WEIGHTS)})",
                              localizer=SAM3_ID),
                  sigma_source=_read_json(SIGMA_JSON)["sources"],
                  embed_complete=complete, n_embed_rows=int(len(df)),
                  n_embed_items=int(emb_meta["n_items"]),
                  plan_fingerprint=plan_meta.get("fingerprint"),
                  sign_table=sign_table,
                  sign_mismatches=[e for e in sign_table if e["mismatch"]],
                  skipped_parts=plan_meta.get("skipped_parts", [])),
        arm1=dict(per_axis=arm1_tests),
        arm2=parts_out,
        blur=blur)
    _atomic_json(out, CAUSAL_JSON)
    _write_report(out)
    n_conf_all = sum(1 for t in tests if t["verdict"] == "CAUSAL_CONFIRMED")
    n_sal = sum(1 for t in arm1_tests if t["verdict"] == "SALIENCY_CONFIRMED")
    log(f"stats done: arm1 {n_sal}/{len(arm1_tests)} axes saliency-confirmed; "
        f"arm2 {n_conf_all}/{len(tests)} concept tests causal-confirmed; "
        f"blur r={blur['pearson_r']} flips={n_flips}/{n_compared} -> {CAUSAL_JSON}")


def _fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.1e}" if (x != 0 and abs(x) < 10 ** -nd) else f"{x:.{nd}f}"
    return str(x)


def _write_report(out):
    L = []
    m = out["meta"]
    L.append("# WS3d — causal-ablation validation of VLM-derived axis names\n")
    L.append(f"Generated {m['date']} · seed {m['seed']} · embedder {m['models']['embedder']} · "
             f"localizer {m['models']['localizer']}")
    L.append(f"Operator: {m['operator']['primary']}; control: {m['operator']['random_control']}; "
             f"sensitivity: {m['operator']['sensitivity']}")
    L.append(f"Embed rows {m['n_embed_rows']}/{m['n_embed_items']} "
             f"({'complete' if m['embed_complete'] else 'PARTIAL — interpret with caution'})\n")
    L.append("## Sign calibration")
    mm = m["sign_mismatches"]
    if mm:
        L.append(f"**{len(mm)} EMPIRICAL-vs-EXPECTED SIGN MISMATCHES (empirical trusted):**")
        for e in mm:
            L.append(f"- {e['battery']} axis {e['axis_idx'] + 1:02d}: empirical "
                     f"{e['empirical']:+d} vs expected {e['expected']:+d} "
                     f"(n+={e['n_plus']}, n-={e['n_minus']})")
    else:
        L.append("All empirical axis signs consistent with expectation "
                 "(mcca: +1 by construction; ica: orientation json).")
    n_fb = sum(1 for e in m["sign_table"] if e["source"] == "fallback")
    if n_fb:
        L.append(f"{n_fb}/64 axis signs fell back to the expected sign (insufficient clean "
                 "pole coverage).")
    L.append("\n## Arm 1 — Stage B saliency regions (|Δ region| > mean |Δ matched random|)")
    L.append("| axis | n | median d | effect (σ) | p | q | verdict |")
    L.append("|---|---|---|---|---|---|---|")
    for t in out["arm1"]["per_axis"]:
        L.append(f"| {t['axis_idx'] + 1:02d} | {t['n']} | {_fmt(t['median_d'], 4)} | "
                 f"{_fmt(t['effect'])} | {_fmt(t['p'])} | {_fmt(t['q'])} | {t['verdict']} |")
    for battery, title in (("mcca", "MCCA axis poles"), ("ica", "ICA poles")):
        parts = out["arm2"].get(battery, {})
        L.append(f"\n## Arm 2 — {title} ({len(parts)} parts)")
        for part in sorted(parts):
            pe = parts[part]
            L.append(f"\n### {part} (axis {pe['axis_idx'] + 1:02d}, "
                     f"pole {'+' if pe['pole_sign'] > 0 else '−'}) — **{pe['part_verdict']}** "
                     f"({pe['n_confirmed']}/{pe['n_tested']} tested concepts confirmed, "
                     f"{pe['n_localizable']}/{pe['n_concepts_planned']} localizable)")
            L.append("| concept | prompt | n | median d | effect (σ) | q | specificity | verdict |")
            L.append("|---|---|---|---|---|---|---|---|")
            for t in pe["concepts"]:
                L.append(f"| {t['label']} | {t['prompt'] or '—'} | {t['n']} | "
                         f"{_fmt(t['median_d'], 4)} | {_fmt(t['effect'])} | {_fmt(t['q'])} | "
                         f"{_fmt(t['specificity'], 2)} | {t['verdict']} |")
    b = out["blur"]
    L.append("\n## Arm 3 — blur-fill operator sensitivity")
    L.append(f"- fill-d vs blur-d Pearson r = {_fmt(b['pearson_r'])} over {b['n_pairs']} "
             "(concept, gid) pairs")
    L.append(f"- per-concept verdict flips at nominal alpha: {b['verdict_flips']}/"
             f"{b['concepts_compared']} concepts compared (>=5 blur gids)")
    for fl in b["flip_detail"]:
        L.append(f"  - {fl['part']} concept {fl['concept_idx']}: p_fill={fl['p_fill']} "
                 f"p_blur={fl['p_blur']} (n={fl['n']})")
    L.append("\n## Parts skipped at planning")
    if m["skipped_parts"]:
        for s in m["skipped_parts"]:
            L.append(f"- {s['part']}: {s['reason']}")
    else:
        L.append("- none")
    L.append("\nVerdict legend: CAUSAL_CONFIRMED (q<=alpha & effect>=floor) / NOT_CONFIRMED / "
             "UNDERPOWERED (n<min) / NOT_LOCALIZABLE (no accepted SAM3 prompt) / NOT_PROBED "
             "(keep quota reached). Arm 1: SALIENCY_CONFIRMED (q<=alpha).")
    tmp = REPORT_MD + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(tmp, REPORT_MD)
    log(f"report -> {REPORT_MD}")


# ============================== selftest (CPU-only, no models) ==============================
def stage_selftest():
    """Certify the machinery end-to-end with a toy embedder: a colored square at a known
    location linearly drives axis 0 (block-mean features x fixed random projection with a
    planted weight on the square's block). Runs the REAL mask/fill/translate/pack functions
    and the REAL stats functions (_concept_effects, _paired_greater_p, _apply_bh)."""
    import pandas as pd
    results = []

    def check(name, ok, detail=""):
        print(f"[ws3d selftest] {'PASS' if ok else 'FAIL'}  {name}"
              + (f"  ({detail})" if detail else ""), flush=True)
        results.append(bool(ok))

    # --- check 0: box_to_mask grid geometry (518 contract) ---
    m = box_to_mask(0, 0, 1, 1)
    ok0 = m[:16, :16].all() and m.sum() == 256
    m2 = box_to_mask(31, 31, 32, 32)
    ok0 &= m2[496:, 496:].all() and m2.sum() == 22 * 22        # edge 32 extends to 518
    ok0 &= box_to_mask(0, 0, 32, 32).all()
    check("box_to_mask grid->pixel mapping (incl. 6px edge remainder)", ok0)

    # --- toy world ---
    HW, BS = 64, 8
    nb = HW // BS
    F = 3 * nb * nb
    rng_p = np.random.default_rng([SEED, 7])
    P = rng_p.normal(0.0, 0.05, (F, N_AXES))
    blk = 2 * nb + 2                                           # block (2,2)
    P[0 * nb * nb + blk, 0] += 8.0                             # R weight on the square's block
    P[1 * nb * nb + blk, 0] += -2.0
    P[2 * nb * nb + blk, 0] += -2.0

    def toy_scores(img01):
        f = img01.reshape(3, nb, BS, nb, BS).mean(axis=(2, 4)).reshape(-1)
        return f @ P

    rng_i = np.random.default_rng([SEED, 11])
    n_img = 24
    sq = np.zeros((HW, HW), bool)
    sq[16:24, 16:24] = True                                    # the planted square (block 2,2)
    decoy = np.zeros((HW, HW), bool)
    decoy[48:56, 48:56] = True                                 # empty corner (block 6,6)
    imgs_pos, imgs_neg = [], []
    for i in range(n_img):
        base = rng_i.uniform(0.4, 0.6, (3, HW, HW)).astype(np.float32)
        red = base.copy()
        red[0][sq] = 0.9 + 0.1 * rng_i.random()                # red square -> axis0 high
        red[1][sq] = 0.02 * rng_i.random()
        red[2][sq] = 0.02 * rng_i.random()
        imgs_pos.append(red)
        blue = base.copy()
        blue[0][sq] = 0.02 * rng_i.random()                    # blue square -> axis0 low
        blue[1][sq] = 0.02 * rng_i.random()
        blue[2][sq] = 0.9 + 0.1 * rng_i.random()
        imgs_neg.append(blue)
    sigma0 = float(np.std([toy_scores(rng_i.uniform(0.4, 0.6, (3, HW, HW)).astype(np.float32))[0]
                           for _ in range(300)]))

    # --- check 1: mean fill exactness ---
    filled = fill_mean(imgs_pos[0], sq)
    ok1 = all(np.all(filled[c][sq] == np.float32(IMAGENET_MEAN[c])) for c in range(3))
    ok1 &= np.array_equal(filled[:, ~sq], imgs_pos[0][:, ~sq])
    check("fill_mean puts exact ImageNet mean color in the mask, untouched outside", ok1)

    # --- check 2: translated control IoU bound + area + determinism + fallback ---
    ok2, det2 = True, []
    for k in range(RAND_DRAWS):
        t1, iou, fb = translate_mask(sq, item_rng("selftest", 0, 1, k))
        t1b, _, _ = translate_mask(sq, item_rng("selftest", 0, 1, k))
        ok2 &= (iou <= RAND_MAX_IOU) or fb
        ok2 &= int(t1.sum()) == int(sq.sum())
        ok2 &= np.array_equal(t1, t1b)
        det2.append(round(iou, 3))
    giant = np.zeros((HW, HW), bool)
    giant[2:62, 2:62] = True
    g1, giou, gfb = translate_mask(giant, item_rng("selftest", 0, 2, 0))
    ok2 &= gfb and int(g1.sum()) == int(giant.sum()) and giou > RAND_MAX_IOU
    check("translate_mask IoU bound, area preserved, deterministic; min-IoU fallback recorded",
          ok2, f"ious={det2}, giant fallback iou={giou:.3f}")

    # --- check 7: blur fill leaves unmasked pixels untouched, changes masked ---
    bl = fill_blur(imgs_pos[0], sq)
    ok7 = np.array_equal(bl[:, ~sq], imgs_pos[0][:, ~sq]) and not np.allclose(bl[:, sq],
                                                                              imgs_pos[0][:, sq])
    check("fill_blur composite: exact outside mask, changed inside", ok7)

    # --- checks 3-5: end-to-end through the REAL stats functions ---
    def toy_rows(imgs, mask, part, ci, gid0):
        rows = []
        for i, img in enumerate(imgs):
            gid = gid0 + i
            rows.append(dict(gid=gid, row_kind="concept",
                             m00=toy_scores(fill_mean(img, mask))[0]))
            for k in range(RAND_DRAWS):
                tm, _, _ = translate_mask(mask, item_rng(part, ci, gid, k))
                rows.append(dict(gid=gid, row_kind=f"rand{k}",
                                 m00=toy_scores(fill_mean(img, tm))[0]))
        return pd.DataFrame(rows)

    tests = []
    for name, imgs, mask, pole_sign, gid0 in (
            ("planted", imgs_pos, sq, 1, 1000),
            ("decoy", imgs_pos, decoy, 1, 2000),
            ("negpole", imgs_neg, sq, -1, 3000)):
        dir_sign = pole_sign * 1                               # empirical sign +1 in the toy
        d, gids = _concept_effects(toy_rows(imgs, mask, name, 0, gid0), dir_sign, "m00")
        p, med = _paired_greater_p(d)
        tests.append(dict(part=name, status="ok", n=int(d.size), p=p, median_d=med,
                          effect=float(med / sigma0)))
    _apply_bh(tests, "CAUSAL_CONFIRMED", EFFECT_FLOOR)
    tmap = {t["part"]: t for t in tests}
    t = tmap["planted"]
    check("planted concept -> CAUSAL_CONFIRMED with positive effect",
          t["verdict"] == "CAUSAL_CONFIRMED" and t["effect"] > 0,
          f"n={t['n']} effect={t['effect']:.1f} q={t['q']:.2e}")
    t = tmap["decoy"]
    check("decoy region far from the square -> NOT_CONFIRMED",
          t["verdict"] == "NOT_CONFIRMED",
          f"effect={t['effect']:.3f} p={t['p']:.3f}")
    t = tmap["negpole"]
    check("-pole (pole_sign -1) direction handled -> CAUSAL_CONFIRMED",
          t["verdict"] == "CAUSAL_CONFIRMED" and t["effect"] > 0,
          f"effect={t['effect']:.1f} q={t['q']:.2e}")

    # --- check 6: packbits round-trip ---
    stack = np.stack([sq, decoy, giant] + [translate_mask(sq, item_rng("rt", 0, i, 0))[0]
                                           for i in range(5)])
    ok6 = np.array_equal(unpack_masks(pack_masks(stack), stack.shape[0], (HW, HW)), stack)
    check("packbits mask round-trip", ok6)

    n_fail = results.count(False)
    print(f"[ws3d selftest] {'ALL PASS' if n_fail == 0 else f'{n_fail} FAILURES'} "
          f"({len(results)} checks)", flush=True)
    if n_fail:
        raise SystemExit(1)


# ============================== CLI ==============================
def main():
    ap = argparse.ArgumentParser(
        description="WS3d causal-ablation validation of VLM-derived axis names "
                    "(read-only w.r.t. the pipeline; outputs under outputs/ws3d/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="CPU: sigma scales + arm-1 region plan + arm-2 concept plan")
    p.add_argument("--limit", type=int, default=None,
                   help="smoke: cap pole parts (arm2) and per-axis quota (arm1)")
    p = sub.add_parser("probe-concepts", help="GPU vlm_gemma4: SAM3 prompt probing per concept")
    p.add_argument("--limit", type=int, default=None, help="cap parts probed this run")
    p = sub.add_parser("localize", help="GPU vlm_gemma4: SAM3 masks for kept concepts")
    p.add_argument("--limit", type=int, default=None, help="cap (part, concept) tasks this run")
    p = sub.add_parser("embed", help="GPU baukultur_vpr: DINOv3-7b clean/ablated/control forwards")
    p.add_argument("--limit", type=int, default=None, help="cap queue items processed this run")
    p.add_argument("--batch", type=int, default=None, help=f"forward batch (default {EMBED_BATCH})")
    sub.add_parser("stats", help="CPU: Wilcoxon + BH-FDR verdicts -> ws3d_causal.json + report")
    sub.add_parser("selftest", help="CPU-only synthetic end-to-end certification (no models)")
    a = ap.parse_args()
    if a.cmd == "plan":
        stage_plan(a.limit)
    elif a.cmd == "probe-concepts":
        stage_probe_concepts(a.limit)
    elif a.cmd == "localize":
        stage_localize(a.limit)
    elif a.cmd == "embed":
        stage_embed(a.limit, a.batch)
    elif a.cmd == "stats":
        stage_stats()
    elif a.cmd == "selftest":
        stage_selftest()


if __name__ == "__main__":
    main()
