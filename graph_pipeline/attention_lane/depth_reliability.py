#!/usr/bin/env python
"""Depth reliability for the attention graph's spatial index. MoGe-3 ViT-L is the only depth model.

User rulings 2026-09-21 (v2/DECISIONS.md): "do the write-up and reliability test please"; "moge-2 isn't a good basis for
comparison because moge-3 is a high improvement"; "run it next to the aim and vjepa2 fits" (GPU 1 beside the fits); "ok,
get rid of apple depth pro in that case and focus on moge-3"; and for the external check: "when calculating moge-3's
error on the external dataset make sure we are using the same parameters (refinement steps) and that image dimensions
align with our dataset". Design draft: v2/attention_spatial_index_prereg.md (sections 3-6). A LOOK: every number here is
DESCRIBED; nothing is a pass/fail gate, nothing is selected or named.

INFERENCE PARITY (binding for 'ours' and 'public'):
  * ONE MoGe-3 config (MOGE_CFG) for both: the same checkpoint (sha256 checked at load), the same code commit, the same
    precision, batch size 1, and EVERY infer() keyword pinned explicitly. At load the installed infer() signature is
    compared with the pinned set, so nothing relies on a default by omission. fov_x is the only per-call value: the
    crop's horizontal FOV where it is known ('given'), else None ('estimated' = MoGe-3's own estimate).
    sha1(MOGE_CFG), sha1(EVAL_CFG) and the sha1 of this file go into every output json; 'report' shows that both
    subcommands (and every image in them) used identical sha1s.
  * Every image goes through the stream's own decode (extract_vitl_patch_stream._decode: shortest edge -> 518 with PIL
    bicubic, centre crop 518x518), then uint8 -> float32 / 255: MoGe-3 sees a 518x518 input, like the corpus photos.
    For the quick-look photos the stored crop518 is checked against a fresh _decode of the stored JPEG.
  * DIODE ground truth follows the same geometry (quicklook.crop_geometry): depth and validity mask resized to the
    resized size with PIL NEAREST (depth is never interpolated across edges) and the same centre crop; the intrinsics
    are scaled by the resize factors and the principal point shifted by the crop offset; the given fov_x is that crop's
    HFOV. Evaluation on the 518x518 pixels and on the backbone's 33x33 grid with the pooling used for our photos.
  * The token budget is MoGe-3's published setting (resolution_level 9 = 3600 tokens; the 518 crop is resized to 840 px
    inside the model, identically for both subcommands); refine_steps 3 as published. Precision: fp16 autocast (the
    published evaluation ran fp32; fp16 vs fp32 differed by a median |log ratio| of 0.0003-0.0013 on two frames,
    env_smoke/out/smoke_gpu.json). Both subcommands use the same precision.

Subcommands (each resumable per image: a finished json is reused only when its config/eval/code sha1s equal the current
ones, else it is recomputed; --n N or DR_N=N = smoke run on N images into *_smoke dirs):
  geometry  baukultur_vpr env, CPU   per-photo FOV (v2 manifest column `fov`) and crop geometry of the 48 photos
  ours      depth_metric env, GPU 1  the 48 quick-look photos: zones, FOV stability, ground geometry, horizon, parts
  public    depth_metric env, GPU 1  DIODE outdoor validation (446 images): error by TRUE distance, pixels and cells
  report    any env, CPU             parity check (config sha1s) + timing projections -> depth_reliability/summary.json
GPU: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 (the RTX 4090) and --device cuda:0 inside. Never GPU 0.
Driver: scripts/one_off/_run_depth_reliability.sh (launch line in its header).
Outputs: graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability/{ours,public}[_smoke]/ + summary[_smoke].json.
"""
import argparse
import hashlib
import io
import json
import math
import os
import resource
import subprocess
import sys
import time

import numpy as np

# Caches on DISK_2 even when this file is run outside the driver (nothing large on root); the driver sets the same values.
_C = "/media/jubooz/DISK_2/depth_metric_cache"
for _k, _v in (("HF_HOME", "/media/jubooz/DISK_2/hf_cache"), ("HF_HUB_OFFLINE", "1"), ("TORCH_HOME", f"{_C}/torch"),
               ("TMPDIR", "/media/jubooz/DISK_2/tmp"), ("TRITON_CACHE_DIR", f"{_C}/triton"),
               ("TORCHINDUCTOR_CACHE_DIR", f"{_C}/inductor"),
               ("FLEX_GEMM_AUTOTUNE_CACHE_PATH", f"{_C}/flex_gemm/autotune_cache.json")):
    os.environ.setdefault(_k, _v)

HERE = os.path.dirname(os.path.abspath(__file__))
GP = os.path.dirname(HERE)
REPO = os.path.dirname(GP)
QL = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "quicklook")
OUT_ROOT = os.path.join(GP, "outputs_v2_vitl", "attention_lane", "depth_reliability")
MANIFEST = os.path.join(GP, "outputs_v2_vitl", "manifest.parquet")
DIODE_ROOT = "/media/jubooz/DISK_2/datasets/diode"
DIODE_INDEX = os.path.join(HERE, "public_depth", "diode_val_outdoor_index.json")
ENV_SMOKE = os.path.join(HERE, "env_smoke")
UID_SEP = "::"
CROP, G = 518, 33
EDGES = np.round(np.arange(G + 1) * CROP / G).astype(int)          # cell edges in the 518 crop (15 or 16 px cells)
CELL_OF_PX = np.searchsorted(EDGES, np.arange(CROP), side="right") - 1
VRAM_CAP_GB, MIN_FREE_GB, RSS_CAP_GB = 7.0, 10.0, 12.0
GPU_NAMES = {"0": "5090", "1": "4090"}                         # physical index (PCI_BUS_ID order) -> expected card
DR_GPU = os.environ.get("DR_GPU", "1")                        # user 2026-09-21 20:05:59 "use it!" -> GPU 0 allowed
EXPECTED_GPU = GPU_NAMES.get(DR_GPU, "?")
CORPUS_FRAMES = 16_576_564

# ------------------------------------------------------------------------------------------------ the shared config
MOGE_COMMIT = "74fbce054ebed49800de42d0ad0e83495065719a"
FLEXGEMM_COMMIT = "b2fadb29d41846c7981ade6801ffc689fae119cf"
MOGE_CFG = {
    "model": "MoGe-3 ViT-L (moge.model.v3.MoGeModel)",
    "weights": "Ruicheng/moge-3-vitl@184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be",
    "ckpt_sha256": "9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925",
    "code": f"microsoft/MoGe@{MOGE_COMMIT}",
    "refiner_kernels": f"FlexGEMM@{FLEXGEMM_COMMIT} (the refiner's Triton sparse-conv kernels; clean tree checked)",
    "input": ("extract_vitl_patch_stream._decode (shortest edge -> 518, PIL bicubic, centre crop 518x518), "
              "uint8 CHW -> float32 / 255, shape (3, 518, 518)"),
    "input_hw": [CROP, CROP],
    "infer_kwargs": {"num_tokens": 3600, "resolution_level": 9, "refine_steps": 3, "force_projection": True,
                     "apply_mask": True, "return_per_step": False, "use_fp16": True},
    "fov_x": "per call: the crop's HFOV in degrees where known ('given'); None where not, or for the 'estimated' run",
    "batch_size": 1,
    "weights_dtype": "float32 (use_fp16 = torch.autocast fp16 inside infer(), as the official v3 CLI)",
    "not_infer_kwargs": {"forward.refiner_detach_backbone": True, "refiner_depth_resolution": 256,
                         "num_tokens_range": [1200, 3600]},
    "outputs_used": "depth (z along the optical axis, metres, inf where the mask rejects), mask, normal (OpenCV "
                    "camera frame), points, intrinsics (normalised)",
}
# Faster-setting variants (user 2026-09-21 20:37:31, verbatim: "yes, run at the faster settings"). DR_VARIANT=t<tokens>_r<steps>
# overrides ONLY num_tokens and refine_steps, identically for BOTH subcommands (so parity holds within a variant; the
# config sha1 differs from the published setting's), and writes to depth_reliability_<variant>/. resolution_level stays
# in the kwargs but infer() ignores it when num_tokens is given.
DR_VARIANT = os.environ.get("DR_VARIANT", "")
if DR_VARIANT:
    import re as _re
    _m = _re.fullmatch(r"t(\d+)_r(\d+)", DR_VARIANT)
    if not _m or not (1200 <= int(_m[1]) <= 3600):
        sys.exit(f"DR_VARIANT must be t<1200..3600>_r<steps>, got {DR_VARIANT!r}")
    MOGE_CFG["infer_kwargs"].update(num_tokens=int(_m[1]), refine_steps=int(_m[2]))
    MOGE_CFG["variant"] = DR_VARIANT
    OUT_ROOT = OUT_ROOT + "_" + DR_VARIANT
B_M = 30.0
KS = (1.25, 1.5, 2.0)
K0 = 1.25
BIN_EDGES = [0.0, 10.0, 20.0, 24.0, 30.0, 37.5, 45.0, 100.0, 300.0, float("inf")]
BIN_LABELS = ["0-10", "10-20", "20-24", "24-30", "30-37.5", "37.5-45", "45-100", "100-300", ">300"]
UP_DEGS = (20, 30, 40)
UP0 = 30
H_CAMS = (1.6, 2.0, 2.5)
LEVEL_SOURCES = {
    "google": ("fov90 face rendered by reproject_fix.equi_to_pers(yaw, pitch 0, roll 0) from the panorama; "
               "the car's own tilt is not recorded"),
    "apple": ("fov_capped face: the stored face re-projected to an equirectangular frame with Apple's lens cy, then "
              "equi_to_pers(yaw 0, pitch 0, roll 0); rig tilt recorded but not applied"),
    "mapillary_pano": ("fov90 face rendered by equi_to_pers(pitch 0, roll 0); whether the camera levelled its "
                       "panorama is not recorded"),
    "mapillary_pano_ch": ("fov90 face rendered by equi_to_pers(pitch 0, roll 0); whether the camera levelled its "
                          "panorama is not recorded"),
}
MAP_HEIGHT = {"google": 2.5, "apple": 2.5, "mapillary_pano": 2.0, "mapillary_pano_ch": 2.0}   # prereg section 3 table
AR_STEP, AR_N = 0.005, 800                   # |pred - gt| / gt histogram: [0, 4) in 0.005 steps + overflow bin
LR_STEP, LR_LO, LR_N = 0.005, -2.0, 800      # ln(pred / gt) histogram: [-2, 2) in 0.005 steps + under/overflow bins
EVAL_CFG = {
    "grid": G, "crop": CROP, "cell_edges_px": "round(i * 518 / 33), i = 0..33",
    "patch_depth": ("median of MoGe-3-valid pixels in the cell; a cell with < 50 % valid pixels = 'no finite depth', "
                    "counted as far"),
    "gt_cell_depth": "median of GT-valid pixels in the cell; cells with < 50 % GT-valid pixels are not evaluated",
    "gt_validity": "DIODE mask > 0 AND depth > 0 AND finite (after the NEAREST resize and crop)",
    "boundary_m": B_M, "band_factors_k": list(KS), "k_default": K0,
    "three_way_call": "near if d < B/k; far if d > B*k (inf = no finite depth included); boundary otherwise",
    "truth_side": "near if GT < 30 m, far if GT >= 30 m",
    "true_distance_bins_m": BIN_LABELS,
    "relative_error": "|pred - gt| / gt on units where the prediction is finite; pred-invalid units counted apart",
    "pixel_interior": ("SECONDARY level: GT-valid pixels whose 5x5 neighbourhood on the 518 crop is fully valid and "
                       "within a factor 1.25 (public_depth/build_diode_index.interior_mask), i.e. away from laser depth "
                       "edges and thin structures such as branches"),
    "histograms": {"abs_rel": [0.0, 4.0, AR_STEP], "ln_ratio": [LR_LO, -LR_LO, LR_STEP]},
    "diode_intrinsics": ("corrected (diode-devkit issue #20, used by MoGe's authors): fx = 1.2904128 W, "
                         "fy = 1.7210113 H, principal point at the centre; the devkit's 60x45 deg is not used"),
    "pair_order": ("4-neighbour cell pairs, both GT-valid: predicted 'in front' when the predicted depth ratio "
                   "exceeds k, else undetermined; compared with the sign of the laser ratio"),
    "ground": {"cells": "entirely below the horizon row, >= 50 % valid, mean normal within UP deg of camera up",
               "up_within_deg": list(UP_DEGS), "up_default_deg": UP0, "camera_height_m": list(H_CAMS),
               "map_height_m_by_source": MAP_HEIGHT,
               "d_geom": ("h * f / (v - cy) = h / tan(angle below the horizon): the z-depth of level ground seen by a "
                          "level camera (MoGe-3's depth is z as well); v = the cell's centre row, cy = the horizon row"),
               "level_sources": sorted(LEVEL_SOURCES)},
    "horizon": ("MoGe-3's up direction = mean normal of valid pixels below the crop centre row whose normal is within "
                "30 deg of camera up; horizon row at the centre column = cy - f * u_z / u_y with MoGe-3's own f and cy "
                "(its intrinsics of that run)"),
    "angles": ("level sources only: elevation of each pixel's ray above the horizontal plane = atan2(cy - v, "
               "sqrt(f^2 + (u - cx)^2)) (column-aware; atan((cy - v) / f) is only right on the centre column); a part "
               "keeps the median and the min/max over its pixels. Azimuth = atan((u - cx) / f) where the FOV is known; "
               "left/right of centre (sign of the median column offset) for every photo"),
    "z_vs_range": ("SECONDARY: the calls use z (depth along the optical axis, as MoGe-3 and DIODE store it); the same "
                   "three-way call on the straight-line distance |P| (x 1.00-1.73 of z over a 90 deg face) is reported "
                   "beside it as the share of finite cells whose call changes"),
    "resume": "a finished per-image json is reused only when its moge/eval/code sha1s equal the current ones",
    "orientation": ("per valid pixel, the dominant component of MoGe-3's camera-frame normal (x right, y down, "
                    "z forward): up (-y), down (+y), towards the camera (-z), sideways (|x|); a part's class holds "
                    "> 50 % of its valid pixels, else 'mixed'; 'none' when < 50 % of the part is valid (sky)"),
    "parts": ("quicklook graph_groups (nested bipartitions of the last-layer patch graph, depth 3, up to 8 groups); "
              "part depth = median of its MoGe-3-valid pixels (< 50 % valid = no finite depth); neighbours share a "
              "4-neighbour cell edge; in front if the median-depth ratio exceeds k, else undetermined; occlusion layer "
              "= 0 with no neighbour in front, else 1 + the largest layer among neighbours in front; boundary type = "
              "'occludes' when most boundary cell pairs differ by more than k, else 'touching'; above/below from the "
              "parts' row extents, undetermined when they overlap"),
}


def cfg_sha1(c):
    return hashlib.sha1(json.dumps(c, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


MOGE_SHA1, EVAL_SHA1 = cfg_sha1(MOGE_CFG), cfg_sha1(EVAL_CFG)
CODE_SHA1 = hashlib.sha1(open(os.path.abspath(__file__), "rb").read()).hexdigest()    # this file, as run
N_SMOKE = int(os.environ.get("DR_N", "0"))


def log(*a):
    print(f"[depth-reliability {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def out_dir(kind):
    return os.path.join(OUT_ROOT, kind + ("_smoke" if N_SMOKE else ""))


def spread(items, n):
    return items[:: max(1, len(items) // n)][:n] if n else items


def is_done(path):
    """A finished per-image record is reused only when it was made with the current MoGe-3 config, evaluation rules and
    code (the sha1s it carries); otherwise it is recomputed, so a resumed run never mixes configurations."""
    if not os.path.exists(path):
        return False
    try:
        r = json.load(open(path))
    except Exception:                                                        # noqa: BLE001  (truncated / corrupt)
        return False
    return (r.get("moge_cfg_sha1"), r.get("eval_cfg_sha1"), r.get("code_sha1")) == (MOGE_SHA1, EVAL_SHA1, CODE_SHA1)


def timing_block(calls):
    """MoGe-3 call times of one subcommand: the first call of each process (Triton compile) apart, the rest pooled."""
    steady = [c["t_s"] for c in calls if c["call_no_in_process"] > 1]
    q = (lambda p: round(float(np.percentile(steady, p)), 4)) if steady else (lambda p: None)
    return {"n_calls": len(calls), "n_steady_calls": len(steady),
            "moge_call_s_median_excl_first": q(50), "moge_call_s_p10": q(10), "moge_call_s_p90": q(90),
            "moge_call_s_min": round(float(min(steady)), 4) if steady else None,
            "moge_call_s_steady_values": [round(t, 4) for t in steady],
            "moge_call_s_first_calls": [c["t_s"] for c in calls if c["call_no_in_process"] == 1],
            "vram_max_alloc_GB": max(c["vram_max_alloc_GB"] for c in calls)}


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def stream_decode(b):
    """The stream's decoder, imported (not reimplemented)."""
    sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
    import extract_vitl_patch_stream as X
    _, chw = X._decode((0, b))
    assert chw is not None and chw.shape == (3, CROP, CROP), "decode failed"
    return chw


def crop_geometry(w, h):
    sys.path.insert(0, HERE)
    import quicklook
    return quicklook.crop_geometry(w, h)


# ------------------------------------------------------------------------------------------------ shared operators
def pool33(d, valid, invalid_value):
    """Cell depth = median of valid pixels when >= 50 % of the cell is valid, else invalid_value. Also the valid share."""
    out = np.empty((G, G))
    share = np.empty((G, G))
    for i in range(G):
        for j in range(G):
            v = valid[EDGES[i]:EDGES[i + 1], EDGES[j]:EDGES[j + 1]]
            share[i, j] = v.mean()
            out[i, j] = np.median(d[EDGES[i]:EDGES[i + 1], EDGES[j]:EDGES[j + 1]][v]) if share[i, j] >= 0.5 \
                else invalid_value
    return out, share


def pool33_normal(nrm, valid):
    """Mean valid normal per cell, renormalised (zeros where the cell is < 50 % valid)."""
    out = np.zeros((G, G, 3))
    for i in range(G):
        for j in range(G):
            v = valid[EDGES[i]:EDGES[i + 1], EDGES[j]:EDGES[j + 1]]
            if v.mean() >= 0.5:
                m = nrm[EDGES[i]:EDGES[i + 1], EDGES[j]:EDGES[j + 1]][v].mean(0)
                out[i, j] = m / (np.linalg.norm(m) + 1e-12)
    return out


NEAR, BOUND, FAR = 0, 1, 2
ZNAME = {NEAR: "near", BOUND: "boundary", FAR: "far"}


def call3(d, k):
    d = np.asarray(d, dtype=np.float64)
    c = np.full(d.shape, BOUND, np.int8)
    c[d < B_M / k] = NEAR
    c[d > B_M * k] = FAR
    return c


def bin_index(g):
    return np.clip(np.digitize(g, BIN_EDGES[1:-1], right=False), 0, len(BIN_LABELS) - 1)


def hist_absrel(x):
    return np.bincount(np.minimum((x / AR_STEP).astype(np.int64), AR_N), minlength=AR_N + 1)


def hist_lnratio(x):
    idx = np.clip(np.floor((x - LR_LO) / LR_STEP).astype(np.int64) + 1, 0, LR_N + 1)
    return np.bincount(idx, minlength=LR_N + 2)


def hist_median(h, kind):
    tot = int(h.sum())
    if tot == 0:
        return None
    i = int(np.searchsorted(np.cumsum(h), tot / 2.0))
    if kind == "absrel":
        return round((i + 0.5) * AR_STEP, 4) if i < AR_N else ">=4"
    if i == 0:
        return "<-2"
    if i == LR_N + 1:
        return ">=2"
    return round(LR_LO + (i - 0.5) * LR_STEP, 4)


def fov_from_K(K):
    return float(2 * math.degrees(math.atan(0.5 / float(K[0, 0]))))


# ------------------------------------------------------------------------------------------------ GPU + model
def gpu_setup(torch, device):
    if DR_GPU not in GPU_NAMES:
        sys.exit(f"DR_GPU must be one of {sorted(GPU_NAMES)}, got {DR_GPU!r}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != DR_GPU or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        sys.exit(f"GPU {DR_GPU} only: set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={DR_GPU}")
    dev = torch.device(device)
    if dev.type != "cuda" or (dev.index or 0) != 0:
        sys.exit(f"--device must be cuda:0 (= physical GPU {DR_GPU} under CUDA_VISIBLE_DEVICES={DR_GPU}), got {device}")
    name = torch.cuda.get_device_name(dev)
    free, total = torch.cuda.mem_get_info(dev)
    if EXPECTED_GPU not in name:
        sys.exit(f"refusing: visible device is {name!r}, expected the RTX {EXPECTED_GPU}")
    if free / 2**30 < MIN_FREE_GB:
        sys.exit(f"refusing: only {free / 2**30:.1f} GB free on {name} (need {MIN_FREE_GB})")
    torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_CAP_GB * 2**30 / total), dev)
    return dev, {"name": name, "free_GB_at_start": round(free / 2**30, 2), "total_GB": round(total / 2**30, 2),
                 "per_process_cap_GB": VRAM_CAP_GB}


def load_moge(torch, dev):
    import inspect
    sys.path.insert(0, ENV_SMOKE)
    import depth_env_smoke as S                                   # the smoke-tested loader (strict key check)
    rec = {}
    t0 = time.perf_counter()
    h = hashlib.sha256()
    with open(os.path.realpath(S.CKPT), "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    rec["ckpt_sha256"] = h.hexdigest()
    rec["ckpt_sha256_s"] = round(time.perf_counter() - t0, 1)
    if rec["ckpt_sha256"] != MOGE_CFG["ckpt_sha256"]:
        sys.exit(f"checkpoint sha256 {rec['ckpt_sha256']} != pinned {MOGE_CFG['ckpt_sha256']}")
    rec["moge_commit"] = S.git_head(S.MOGE_SRC)
    if rec["moge_commit"] != MOGE_COMMIT:
        sys.exit(f"MoGe code at {rec['moge_commit']} != pinned {MOGE_COMMIT}")
    rec["moge_dirty"] = subprocess.run(["git", "-C", S.MOGE_SRC, "status", "--porcelain", "--", "moge"],
                                       capture_output=True, text=True).stdout.strip()
    rec["flexgemm_commit"] = S.git_head(S.FG_SRC)
    rec["flexgemm_dirty"] = subprocess.run(["git", "-C", S.FG_SRC, "status", "--porcelain", "--", "flex_gemm"],
                                           capture_output=True, text=True).stdout.strip()
    if rec["moge_dirty"] or rec["flexgemm_commit"] != FLEXGEMM_COMMIT or rec["flexgemm_dirty"]:
        sys.exit(f"code differs from the pinned config: MoGe tree {rec['moge_dirty']!r}; FlexGEMM "
                 f"{rec['flexgemm_commit']} (pinned {FLEXGEMM_COMMIT}) tree {rec['flexgemm_dirty']!r}")
    import importlib.metadata as md
    rec["versions"] = {p: md.version(p) for p in ("torch", "triton", "flex_gemm", "moge", "utils3d_moge")}
    rec["flex_gemm_autotune_mode"] = os.environ.get("FLEX_GEMM_AUTOTUNE_MODE", "adaptive (default)")
    model = S.load_model(torch, dev, rec)
    if rec["weights_missing"] or rec["weights_unexpected"]:
        sys.exit(f"weight key mismatch: {rec['weights_missing']} / {rec['weights_unexpected']}")
    params = set(inspect.signature(model.infer).parameters) - {"self"}
    pinned = set(MOGE_CFG["infer_kwargs"]) | {"image", "fov_x"}
    if params != pinned:
        sys.exit(f"infer() signature differs from the pinned keywords: {sorted(params ^ pinned)}")
    rec["infer_signature"] = str(inspect.signature(model.infer))
    rec["num_tokens_range"] = list(model.num_tokens_range)
    rec["refiner_depth_resolution"] = getattr(model, "refiner_depth_resolution", None)
    assert rec["num_tokens_range"] == MOGE_CFG["not_infer_kwargs"]["num_tokens_range"]
    assert rec["refiner_depth_resolution"] == MOGE_CFG["not_infer_kwargs"]["refiner_depth_resolution"]
    return model, rec


CALLS = {"n": 0}


def run_moge(torch, model, dev, chw, fov_x):
    """THE one MoGe-3 call of both subcommands: MOGE_CFG's pinned keywords, fov_x the only per-call value."""
    assert chw.dtype == np.uint8 and chw.shape == (3, CROP, CROP)
    x = torch.from_numpy(np.ascontiguousarray(chw)).to(dev).float().div(255.0)
    kw = dict(MOGE_CFG["infer_kwargs"])
    kw["fov_x"] = None if fov_x is None else float(fov_x)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    out = model.infer(x, **kw)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    CALLS["n"] += 1
    r = {k: out[k].float().cpu().numpy() for k in ("depth", "normal", "points", "intrinsics")}
    r["mask"] = out["mask"].cpu().numpy().astype(bool)
    r["depth"] = np.where(r["mask"], r["depth"], np.inf)
    meta = {"fov_x_in": kw["fov_x"], "fov_x_out_deg": round(fov_from_K(r["intrinsics"]), 3),
            "t_s": round(dt, 4), "call_no_in_process": CALLS["n"],
            "vram_max_alloc_GB": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
            "vram_max_reserved_GB": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3)}
    return r, meta


def common_header(gpu=None, model_rec=None):
    return {"moge_cfg": MOGE_CFG, "moge_cfg_sha1": MOGE_SHA1, "eval_cfg": EVAL_CFG, "eval_cfg_sha1": EVAL_SHA1,
            "code_sha1": CODE_SHA1,
            "gpu": gpu, "model": model_rec, "smoke_n": N_SMOKE}


# ================================================================================================ geometry (CPU)
def cmd_geometry(args):
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from PIL import Image
    od = out_dir("ours")
    os.makedirs(od, exist_ok=True)
    photos = json.load(open(os.path.join(QL, "photos.json")))
    keys = sorted({p["uid"].split(UID_SEP)[0] for p in photos})
    t0 = time.time()
    df = ds.dataset(MANIFEST).to_table(
        columns=["sample_key", "image_type", "source", "fov", "fov_variant", "resolve", "camera_type",
                 "embedding_file"], filter=pc.field("sample_key").isin(keys)).to_pandas()
    log(f"manifest rows for the 48 photos' sample keys: {len(df)} ({time.time() - t0:.0f}s)")
    recs = []
    for n, p in enumerate(photos):
        meta = json.load(open(os.path.join(QL, "maps", f"{n:02d}.json")))
        assert meta["uid"] == p["uid"], (n, meta["uid"], p["uid"])          # photos.json order == map index
        sk, it = p["uid"].split(UID_SEP)
        r = df[(df.sample_key == sk) & (df.image_type == it) & (df.source == p["source"])]
        assert len(r) == 1, (n, p["uid"], len(r))
        r = r.iloc[0]
        z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
        w, h = Image.open(io.BytesIO(z["jpeg"].tobytes())).size
        sx, sy, dx, dy = crop_geometry(w, h)
        w2, h2 = int(round(w * sx)), int(round(h * sy))
        fov = float(r.fov) if r.fov == r.fov else None                      # NaN -> None
        rec = {"n": n, "uid": p["uid"], "stem": p["stem"], "source": p["source"], "manifest_fov_deg": fov,
               "fov_variant": r.fov_variant, "resolve": r.resolve,
               "camera_type": None if r.camera_type != r.camera_type else r.camera_type,
               "embedding_file": r.embedding_file, "stored_wh": [w, h], "resized_wh": [w2, h2], "crop_offset": [dx, dy],
               "cx_crop": w2 / 2 - dx, "cy_crop": h2 / 2 - dy}
        if fov is not None:
            f_crop = (w / 2) / math.tan(math.radians(fov / 2)) * sx
            rec["f_crop_px"] = f_crop
            rec["crop_hfov_deg"] = 2 * math.degrees(math.atan((CROP / 2) / f_crop))  # = 2 atan(tan(HFOV/2) 518 / w2)
        else:
            rec["f_crop_px"] = rec["crop_hfov_deg"] = None
        rec["level_by_construction"] = bool(p["source"] in LEVEL_SOURCES and fov is not None)
        rec["level_note"] = LEVEL_SOURCES.get(p["source"], "not a rendered face: pitch and roll unknown")
        rec["horizon_row_crop"] = rec["cy_crop"] if rec["level_by_construction"] else None
        rec["map_height_m"] = MAP_HEIGHT.get(p["source"])
        recs.append(rec)
    jdump({"built": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest": MANIFEST, "photos": recs},
          os.path.join(od, "photo_geometry.json"))
    log(f"geometry: {sum(r['crop_hfov_deg'] is not None for r in recs)}/48 known FOV, "
        f"{sum(r['level_by_construction'] for r in recs)}/48 level by construction -> {od}/photo_geometry.json")


# ================================================================================================ ours
def zone_shares(c, extra=None):
    """Shares of near / boundary / far; with `extra` (the no-finite-depth cells, already inside 'far') also that subset."""
    n = max(c.size, 1)
    d = {ZNAME[v]: round(float((c == v).sum() / n), 4) for v in (NEAR, BOUND, FAR)}
    if extra is not None:
        d["far_of_which_no_finite_depth"] = round(float(extra.sum() / n), 4)
    return d


def moge_horizon(run):
    """MoGe-3's up direction from its own normals (valid pixels below the crop centre row, within 30 deg of camera
    up), the horizon row it implies at the centre column, its pitch/roll, and the camera height above those points.
    Projection with MoGe-3's own intrinsics of this run (its normals and points live in that camera)."""
    f, cy = float(run["intrinsics"][1, 1]) * CROP, float(run["intrinsics"][1, 2]) * CROP
    rows = (np.arange(CROP) + 0.5)[:, None]
    nrm, P = run["normal"], run["points"]
    sel = run["mask"] & (rows > CROP / 2) & (-nrm[..., 1] >= math.cos(math.radians(30)))
    rec = {"n_px": int(sel.sum())}
    if sel.sum() < 1000:
        rec["horizon_row"] = None
        return rec
    u = nrm[sel].mean(0)
    u /= np.linalg.norm(u)
    rec.update(up_cam=np.round(u, 4).tolist(),
               pitch_down_deg=round(math.degrees(math.atan2(-u[2], -u[1])), 2),
               roll_deg=round(math.degrees(math.atan2(u[0], -u[1])), 2),
               horizon_row=round(float(cy - f * u[2] / u[1]), 2),
               cam_height_m=round(float(np.median(-(P[sel] @ u))), 3))
    return rec


def ground_check(pd, cnorm, f, cy):
    """MoGe-3 cell depth against ground geometry on level ground cells (level sources only)."""
    vc = (EDGES[:-1] + EDGES[1:]) / 2.0
    below = (EDGES[:-1] >= cy)[:, None] & np.ones((1, G), bool)
    has_n = np.linalg.norm(cnorm, axis=-1) > 0.5
    ang_up = np.degrees(np.arccos(np.clip(-cnorm[..., 1], -1, 1)))
    out, maps = {}, {}
    for th in UP_DEGS:
        gmask = below & has_n & (ang_up <= th) & np.isfinite(pd)
        for h in H_CAMS:
            dg = np.where(below, h * f / np.maximum(vc[:, None] - cy, 1e-6), np.nan) * np.ones((1, G))
            key = f"up{th}_h{h}"
            rec = {"n_ground_cells": int(gmask.sum())}
            if gmask.any():
                lr = np.log(pd[gmask] / dg[gmask])
                rec["median_moge_over_geom"] = round(float(np.exp(np.median(lr))), 4)
            for k in KS:
                cm, cg = call3(pd[gmask], k), call3(dg[gmask], k)
                bnd = (cm == BOUND) | (cg == BOUND)
                same = ~bnd & (cm == cg)
                rec[f"k{k}"] = {"same_side": int(same.sum()), "same_near": int((same & (cm == NEAR)).sum()),
                                "same_far": int((same & (cm == FAR)).sum()),
                                "opposite": int((~bnd & (cm != cg)).sum()), "either_boundary": int(bnd.sum())}
                if k == K0:
                    code = np.full((G, G), -1, np.int8)                   # -1 not a ground cell
                    sub = np.full(int(gmask.sum()), 1, np.int8)            # 1 either at boundary
                    sub[same] = 0
                    sub[~bnd & (cm != cg)] = 2
                    code[gmask] = sub
                    maps[key] = code
            out[key] = rec
    return out, maps


ORIENT = ["sideways", "up", "down", "towards"]


def rel_depth(da, db, k):
    if not np.isfinite(da) and not np.isfinite(db):
        return "undetermined"
    if da * k < db:
        return "a_in_front"
    if db * k < da:
        return "b_in_front"
    return "undetermined"


def parts_attrs(groups, run, pd, f, cx, cy, level, known):
    from scipy import ndimage
    groups = groups.astype(int)
    pix = groups[CELL_OF_PX[:, None], CELL_OF_PX[None, :]]
    depth, mask, nrm = run["depth"], run["mask"], run["normal"]
    labs = [int(g) for g in np.unique(groups)]
    pc = np.arange(CROP) + 0.5                                             # pixel centres on the 518 crop
    elev_px = (np.degrees(np.arctan2(cy - pc[:, None], np.sqrt(f ** 2 + (pc[None, :] - cx) ** 2)))
               if level else None)                                         # ray elevation, level camera, column-aware
    parts = {}
    for g in labs:
        pm = pix == g
        v = pm & mask
        vs = float(v.sum() / pm.sum())
        d = float(np.median(depth[v])) if vs >= 0.5 else float("inf")
        rec = {"part": g, "n_cells": int((groups == g).sum()), "valid_share": round(vs, 4),
               "n_components": int(ndimage.label(groups == g)[1]), "median_depth_m": round(d, 3)}
        dv = depth[v]
        for k in KS:
            rec[f"zone_k{k}"] = ZNAME[int(call3(np.array([d]), k)[0])]
            cz = call3(dv, k)
            rec[f"px_share_k{k}"] = {ZNAME[z]: round(float((cz == z).sum() / pm.sum()), 4) for z in (NEAR, BOUND, FAR)}
            rec[f"px_share_k{k}"]["no_depth"] = round(1 - vs, 4)
        if vs >= 0.5:                                  # same rule as the part's depth: < 50 % valid = no surface
            nv = nrm[v]
            cls = np.stack([np.abs(nv[:, 0]), -nv[:, 1], nv[:, 1], -nv[:, 2]], 1).argmax(1)
            sh = np.bincount(cls, minlength=4) / cls.size
            rec["orientation_shares"] = {ORIENT[i]: round(float(sh[i]), 4) for i in range(4)}
            rec["orientation"] = ORIENT[int(sh.argmax())] if sh.max() > 0.5 else "mixed"
        else:
            rec["orientation_shares"], rec["orientation"] = None, "none"
        rr, cc = np.nonzero(pm)
        umed = float(np.median(cc)) + 0.5
        if level:
            ev = elev_px[pm]
            rec["elevation_deg"] = round(float(np.median(ev)), 2)
            rec["elevation_extent_deg"] = [round(float(ev.min()), 2), round(float(ev.max()), 2)]
        else:
            rec["elevation_deg"] = rec["elevation_extent_deg"] = None
        rec["azimuth_deg"] = round(math.degrees(math.atan((umed - cx) / f)), 2) if known else None
        rec["left_right"] = "left" if umed < cx else ("right" if umed > cx else "centre")
        rec["share_left_of_centre"] = round(float((cc + 0.5 < cx).mean()), 4)
        gr = np.nonzero(groups == g)[0]
        rec["_rows"] = (int(gr.min()), int(gr.max()))
        parts[g] = rec
    pairs = {}
    for (a_sl, b_sl) in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                         ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        A, Bv = groups[a_sl], groups[b_sl]
        da, db = pd[a_sl], pd[b_sl]
        for i, j in zip(*np.nonzero(A != Bv)):
            a, b = int(A[i, j]), int(Bv[i, j])
            key = (min(a, b), max(a, b))
            x, y = (da[i, j], db[i, j]) if a < b else (db[i, j], da[i, j])
            pairs.setdefault(key, []).append((x, y))
    edges = []
    for (a, b), cellpairs in sorted(pairs.items()):
        e = {"a": a, "b": b, "n_boundary_cell_pairs": len(cellpairs)}
        ra, rb = parts[a]["_rows"], parts[b]["_rows"]
        e["above_below"] = "a_above" if ra[1] < rb[0] else ("b_above" if rb[1] < ra[0] else "undetermined")
        cp = np.array(cellpairs, dtype=np.float64)
        both_inf = ~np.isfinite(cp).any(1)
        cp = cp[~both_inf]
        for k in KS:
            e[f"depth_rel_k{k}"] = rel_depth(parts[a]["median_depth_m"], parts[b]["median_depth_m"], k)
            if len(cp):
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = np.nanmax(cp, 1) / np.nanmin(cp, 1)
                jump = float((r > k).mean())
                e[f"boundary_k{k}"] = {"type": "occludes" if jump > 0.5 else "touching",
                                       "jump_share": round(jump, 3), "n": int(len(cp))}
            else:
                e[f"boundary_k{k}"] = {"type": "undetermined", "jump_share": None, "n": 0}
        edges.append(e)
    for k in KS:
        front = {g: [] for g in labs}
        for e in edges:
            rel = e[f"depth_rel_k{k}"]
            if rel == "a_in_front":
                front[e["b"]].append(e["a"])
            elif rel == "b_in_front":
                front[e["a"]].append(e["b"])
        layer = {}
        for g in sorted(labs, key=lambda q: parts[q]["median_depth_m"]):
            layer[g] = 0 if not front[g] else 1 + max(layer[q] for q in front[g])
        for g in labs:
            parts[g][f"occlusion_layer_k{k}"] = layer[g]
            parts[g][f"n_neighbours_in_front_k{k}"] = len(front[g])
            parts[g][f"n_neighbours_k{k}"] = sum(1 for e in edges if g in (e["a"], e["b"]))
    for g in labs:
        del parts[g]["_rows"]
    return [parts[g] for g in labs], edges


def process_photo(torch, model, dev, n, geo, od):
    t0 = time.perf_counter()
    z = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))
    meta = json.load(open(os.path.join(QL, "maps", f"{n:02d}.json")))
    assert meta["uid"] == geo["uid"]
    chw = np.ascontiguousarray(z["crop518"].transpose(2, 0, 1))
    chw_stream = stream_decode(z["jpeg"].tobytes())
    rec = {"n": n, "uid": geo["uid"], "source": geo["source"], "stem": geo["stem"], "geometry": geo,
           "crop518_vs_stream_decode_maxabs": int(np.abs(chw_stream.astype(np.int16) - chw.astype(np.int16)).max()),
           "moge_cfg_sha1": MOGE_SHA1, "eval_cfg_sha1": EVAL_SHA1, "code_sha1": CODE_SHA1}
    known, level = geo["crop_hfov_deg"] is not None, geo["level_by_construction"]
    runs = {}
    runs["est"], rec_est = run_moge(torch, model, dev, chw, None)
    rec["runs"] = {"est": rec_est}
    if known:
        runs["given"], rec["runs"]["given"] = run_moge(torch, model, dev, chw, geo["crop_hfov_deg"])
        rec["fov_est_error_deg"] = round(rec_est["fov_x_out_deg"] - geo["crop_hfov_deg"], 3)
    primary = "given" if known else "est"
    rec["primary_run"] = primary
    arrs = {}
    pds = {}
    for name, r in runs.items():
        pd, vshare = pool33(r["depth"], r["mask"], np.inf)
        pds[name] = pd
        nofin = ~np.isfinite(pd)
        dv = r["depth"][r["mask"]]
        s = {"mask_invalid_share": round(float(1 - r["mask"].mean()), 4),
             "depth_valid_m": {q: round(float(np.percentile(dv, p)), 3) for q, p in
                               (("p05", 5), ("p50", 50), ("p95", 95))} if dv.size else None,
             "f_px": round(float(r["intrinsics"][0, 0]) * CROP, 3)}
        for k in KS:
            s[f"patch_k{k}"] = zone_shares(call3(pd, k), nofin)
            s[f"pixel_valid_k{k}"] = zone_shares(call3(dv, k))
        rec["runs"][name].update(s)
        arrs[f"depth_{name}"] = r["depth"].astype(np.float32)
        arrs[f"patch_{name}"] = pd.astype(np.float32)
        arrs[f"call_k1.25_{name}"] = call3(pd, K0)
    if known:
        rec["stability"] = {}
        both = runs["est"]["mask"] & runs["given"]["mask"]
        fin2 = np.isfinite(pds["est"]) & np.isfinite(pds["given"])            # cells with depth in both runs
        for k in KS:
            ce, cg = call3(pds["est"], k), call3(pds["given"], k)
            pe, pg = call3(runs["est"]["depth"][both], k), call3(runs["given"]["depth"][both], k)
            rec["stability"][f"k{k}"] = {"patch_call_changed": round(float((ce != cg).mean()), 4),
                                         "patch_call_changed_finite_cells": round(float((ce != cg)[fin2].mean()), 4)
                                         if fin2.any() else None, "n_finite_cells": int(fin2.sum()),
                                         "pixel_call_changed_both_valid": round(float((pe != pg).mean()), 4)}
        rec["stability"]["median_depth_ratio_given_over_est"] = round(float(np.exp(np.median(
            np.log(runs["given"]["depth"][both] / runs["est"]["depth"][both])))), 4)
    P = runs[primary]
    f = geo["f_crop_px"] if known else float(P["intrinsics"][0, 0]) * CROP
    cx, cy = geo["cx_crop"], geo["cy_crop"]
    rng, _ = pool33(np.linalg.norm(P["points"], axis=-1), P["mask"], np.inf)   # SECONDARY: straight-line distance
    fin = np.isfinite(pds[primary])
    rec["z_vs_range"] = {"n_finite_cells": int(fin.sum()),
                         "median_range_over_z_cells": round(float(np.median(rng[fin] / pds[primary][fin])), 4)
                         if fin.any() else None}
    for k in KS:
        cz, cr = call3(pds[primary], k), call3(rng, k)
        rec["z_vs_range"][f"k{k}"] = {"call_changed_finite_cells": round(float((cz != cr)[fin].mean()), 4)
                                      if fin.any() else None,
                                      "near_by_z_not_near_by_range": int(((cz == NEAR) & (cr != NEAR))[fin].sum())}
    rec["horizon"] = moge_horizon(P)
    if level and rec["horizon"].get("horizon_row") is not None:
        rec["horizon"]["offset_from_crop_centre_px"] = round(rec["horizon"]["horizon_row"] - cy, 2)
        rec["horizon"]["offset_from_crop_centre_deg"] = round(-rec["horizon"]["pitch_down_deg"], 2)
    cnorm = pool33_normal(P["normal"], P["mask"])
    if level:
        rec["ground"], gmaps = ground_check(pds[primary], cnorm, f, cy)
        hm = MAP_HEIGHT[geo["source"]]
        arrs["geom_map"] = gmaps[f"up{UP0}_h{hm}"]
        rec["ground_map_key"] = f"up{UP0}_h{hm}"
    parts, edges = parts_attrs(z["graph_groups"], P, pds[primary], f, cx, cy, level, known)
    rec["parts"], rec["edges"] = parts, edges
    if known:
        pe, ee = parts_attrs(z["graph_groups"], runs["est"], pds["est"], f, cx, cy, level, known)
        rec["parts_stability"] = {}
        for k in KS:
            rec["parts_stability"][f"k{k}"] = {
                "zone_changed": round(float(np.mean([a[f"zone_k{k}"] != b[f"zone_k{k}"] for a, b in zip(parts, pe)])), 4),
                "edge_depth_rel_changed": round(float(np.mean([a[f"depth_rel_k{k}"] != b[f"depth_rel_k{k}"]
                                                               for a, b in zip(edges, ee)])), 4) if edges else None,
                "occlusion_layer_changed": round(float(np.mean([a[f"occlusion_layer_k{k}"] != b[f"occlusion_layer_k{k}"]
                                                                for a, b in zip(parts, pe)])), 4)}
    arrs["mask_primary"] = P["mask"]
    arrs["normal_primary"] = P["normal"].astype(np.float16)
    arrs["cell_normal_primary"] = cnorm.astype(np.float32)
    arrs["graph_groups"] = z["graph_groups"]
    rec["t_photo_s"] = round(time.perf_counter() - t0, 3)
    rec["t_moge_s"] = round(sum(v["t_s"] for v in rec["runs"].values()), 4)
    np.savez_compressed(os.path.join(od, f"{n:02d}.npz"), **arrs)
    jdump(rec, os.path.join(od, f"{n:02d}.json"))
    return rec


def cmd_ours(args):
    import torch
    torch.set_num_threads(args.threads)
    od = out_dir("ours")
    os.makedirs(od, exist_ok=True)
    gfile = os.path.join(od, "photo_geometry.json")
    if not os.path.exists(gfile):
        sys.exit(f"missing {gfile}: run the 'geometry' subcommand first (baukultur_vpr env)")
    geos = json.load(open(gfile))["photos"]
    todo = spread(list(range(len(geos))), N_SMOKE)
    pending = [n for n in todo if not is_done(os.path.join(od, f"{n:02d}.json"))]
    stale = sum(os.path.exists(os.path.join(od, f"{n:02d}.json")) for n in pending)
    log(f"ours: {len(todo)} photos, {len(pending)} pending ({stale} of them stale: other config/code sha1) -> {od}")
    if pending:
        sys.path.insert(0, ENV_SMOKE)
        import depth_env_smoke as S
        S.rss_watchdog(RSS_CAP_GB)
        dev, gpu = gpu_setup(torch, args.device)
        model, mrec = load_moge(torch, dev)
        jdump(common_header(gpu, mrec) | {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "nvidia_smi_1": S.nvsmi("1")},
              os.path.join(od, f"process_{time.strftime('%Y%m%d_%H%M%S')}.json"))
        for n in pending:
            r = process_photo(torch, model, dev, n, geos[n], od)
            log(f"ours {n:02d} {r['source']:<20} runs={list(r['runs'])} "
                f"fov_err={r.get('fov_est_error_deg')} t_moge={r['t_moge_s']:.2f}s t_photo={r['t_photo_s']:.2f}s "
                f"vram={max(v['vram_max_alloc_GB'] for v in r['runs'].values()):.2f}GB rss={rss_gb():.1f}GB")
        del model
        torch.cuda.empty_cache()
    summarize_ours(od, todo)
    render_ours(od, todo)


def summarize_ours(od, todo):
    import collections
    recs = [json.load(open(os.path.join(od, f"{n:02d}.json"))) for n in todo]
    by = collections.defaultdict(list)
    for r in recs:
        by[r["source"]].append(r)
    by["ALL"] = recs

    def agg(rs):
        out = {"n_photos": len(rs), "n_known_fov": sum("given" in r["runs"] for r in rs),
               "n_level": sum(r["geometry"]["level_by_construction"] for r in rs)}
        errs = [r["fov_est_error_deg"] for r in rs if "fov_est_error_deg" in r]
        out["fov_est_error_deg"] = {"median": round(float(np.median(errs)), 3),
                                    "median_abs": round(float(np.median(np.abs(errs))), 3),
                                    "values": errs} if errs else None
        for k in KS:
            for lev in ("patch", "pixel_valid"):
                keys = ["near", "boundary", "far"] + (["far_of_which_no_finite_depth"] if lev == "patch" else [])
                out[f"{lev}_k{k}_primary"] = {q: round(float(np.mean([r["runs"][r["primary_run"]][f"{lev}_k{k}"][q]
                                                                      for r in rs])), 4) for q in keys}
            st = [r["stability"][f"k{k}"]["patch_call_changed"] for r in rs if "stability" in r]
            out[f"stability_k{k}_patch_call_changed_mean"] = round(float(np.mean(st)), 4) if st else None
            stf = [r["stability"][f"k{k}"]["patch_call_changed_finite_cells"] for r in rs if "stability" in r
                   and r["stability"][f"k{k}"]["patch_call_changed_finite_cells"] is not None]
            out[f"stability_k{k}_patch_call_changed_finite_cells_mean"] = round(float(np.mean(stf)), 4) if stf else None
            zr = [r["z_vs_range"][f"k{k}"]["call_changed_finite_cells"] for r in rs
                  if r["z_vs_range"][f"k{k}"]["call_changed_finite_cells"] is not None]
            out[f"z_vs_range_k{k}_call_changed_finite_cells_mean"] = round(float(np.mean(zr)), 4) if zr else None
            ps = [r["parts_stability"][f"k{k}"] for r in rs if "parts_stability" in r]
            out[f"parts_stability_k{k}"] = {q: round(float(np.mean([p[q] for p in ps if p[q] is not None])), 4)
                                           for q in ("zone_changed", "edge_depth_rel_changed",
                                                     "occlusion_layer_changed")} if ps else None
        gr = [r for r in rs if "ground" in r]
        if gr:
            g = {}
            for key in gr[0]["ground"]:
                gg = {"n_ground_cells": sum(r["ground"][key]["n_ground_cells"] for r in gr),
                      "median_moge_over_geom_per_photo": [r["ground"][key].get("median_moge_over_geom") for r in gr]}
                for k in KS:
                    c = {q: sum(r["ground"][key][f"k{k}"][q] for r in gr) for q in
                         ("same_side", "same_near", "same_far", "opposite", "either_boundary")}
                    tot = max(1, gg["n_ground_cells"])
                    gg[f"k{k}"] = c | {f"{q}_share": round(c[q] / tot, 4) for q in
                                       ("same_side", "opposite", "either_boundary")}
                g[key] = gg
            out["ground"] = g
        hz = [r["horizon"] for r in rs if r["geometry"]["level_by_construction"] and r["horizon"].get("horizon_row")
              is not None]
        out["horizon_level_sources"] = {
            "n": len(hz), "offset_px_values": [h["offset_from_crop_centre_px"] for h in hz],
            "offset_px_median": round(float(np.median([h["offset_from_crop_centre_px"] for h in hz])), 2),
            "pitch_down_deg_median": round(float(np.median([h["pitch_down_deg"] for h in hz])), 2),
            "roll_deg_median": round(float(np.median([h["roll_deg"] for h in hz])), 2),
            "cam_height_m_values": [h["cam_height_m"] for h in hz]} if hz else None
        parts = [p for r in rs for p in r["parts"]]
        edges = [e for r in rs for e in r["edges"]]
        pa = {"n_parts": len(parts), "n_edges": len(edges)}
        for k in KS:
            pa[f"zone_k{k}"] = dict(collections.Counter(p[f"zone_k{k}"] for p in parts))
            pa[f"occlusion_layer_k{k}"] = dict(sorted(collections.Counter(p[f"occlusion_layer_k{k}"]
                                                                          for p in parts).items()))
            pa[f"edge_depth_rel_k{k}"] = dict(collections.Counter(
                "determined" if e[f"depth_rel_k{k}"] != "undetermined" else "undetermined" for e in edges))
            pa[f"edge_boundary_k{k}"] = dict(collections.Counter(e[f"boundary_k{k}"]["type"] for e in edges))
        pa["orientation"] = dict(collections.Counter(p["orientation"] for p in parts))
        pa["edge_above_below"] = dict(collections.Counter(
            "determined" if e["above_below"] != "undetermined" else "undetermined" for e in edges))
        pa["n_components_per_part_median"] = float(np.median([p["n_components"] for p in parts])) if parts else None
        out["parts"] = pa
        calls = [v for r in rs for v in r["runs"].values()]
        out["timing"] = timing_block(calls) | {
            "photo_wall_s_median": round(float(np.median([r["t_photo_s"] for r in rs])), 3),
            "cpu_overhead_s_median": round(float(np.median([r["t_photo_s"] - r["t_moge_s"] for r in rs])), 3)}
        return out

    summ = common_header() | {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "n_photos": len(recs),
                              "decode_parity_max_abs_diff": max(r["crop518_vs_stream_decode_maxabs"] for r in recs),
                              "config_sha1_all_photos": sorted({(r["moge_cfg_sha1"], r["eval_cfg_sha1"], r["code_sha1"])
                                                                for r in recs}),
                              "by_source": {s: agg(rs) for s, rs in sorted(by.items())},
                              "photos": [{"n": r["n"], "source": r["source"], "uid": r["uid"],
                                          "fov_est_error_deg": r.get("fov_est_error_deg"),
                                          "patch_k1.25_primary": r["runs"][r["primary_run"]]["patch_k1.25"],
                                          "stability_k1.25": (r.get("stability") or {}).get("k1.25"),
                                          "horizon": r["horizon"], "t_photo_s": r["t_photo_s"]} for r in recs]}
    jdump(summ, os.path.join(od, "summary.json"))
    log("ours summary: " + json.dumps({"n": len(recs), "ALL_timing": summ["by_source"]["ALL"]["timing"]}))


ZCOL = {"near": "#eb6834", "boundary": "#d9d8d4", "far": "#2a78d6", "nofin": "#0d366b"}
GCOL = {0: "#1baf7a", 1: "#d9d8d4", 2: "#e34948"}


def render_ours(od, todo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    os.makedirs(os.path.join(od, "sheets"), exist_ok=True)
    zc = ListedColormap([ZCOL["near"], ZCOL["boundary"], ZCOL["far"], ZCOL["nofin"]])
    gc = ListedColormap([GCOL[0], GCOL[1], GCOL[2]])
    ext = (0, CROP, CROP, 0)
    letter = {"up": "U", "towards": "T", "sideways": "S", "down": "D", "mixed": "M", "none": "-"}
    for si in range(0, len(todo), 8):
        rows = todo[si:si + 8]
        fig, axs = plt.subplots(len(rows), 5, figsize=(19, 3.9 * len(rows)), squeeze=False)
        for r, n in enumerate(rows):
            rec = json.load(open(os.path.join(od, f"{n:02d}.json")))
            a = np.load(os.path.join(od, f"{n:02d}.npz"))
            crop = np.load(os.path.join(QL, "maps", f"{n:02d}.npz"))["crop518"]
            pr = rec["primary_run"]
            geo = rec["geometry"]
            ax = axs[r]
            ax[0].imshow(crop)
            fov_txt = (f"FOV given {geo['crop_hfov_deg']:.1f}, est {rec['runs']['est']['fov_x_out_deg']:.1f}"
                       if geo["crop_hfov_deg"] is not None else f"FOV est {rec['runs']['est']['fov_x_out_deg']:.1f}")
            ax[0].set_title(f"#{n:02d} {rec['source']}\n{fov_txt} deg", fontsize=8)
            d = a[f"depth_{pr}"]
            im = ax[1].imshow(np.log10(np.where(np.isfinite(d), d, np.nan)), cmap="viridis", vmin=0, vmax=3)
            fig.colorbar(im, ax=ax[1], fraction=0.046, label="log10 depth (m)")
            ax[1].set_title(f"MoGe-3 depth ({pr} FOV); white = no depth "
                            f"({rec['runs'][pr]['mask_invalid_share']:.0%})", fontsize=8)
            pdp = a[f"patch_{pr}"]
            code = a[f"call_k1.25_{pr}"].astype(float)
            code[~np.isfinite(pdp)] = 3
            ax[2].imshow(code, cmap=zc, vmin=-0.5, vmax=3.5, extent=ext, interpolation="nearest")
            ax[2].set_title("33x33 call at 30 m, k=1.25 (24-37.5 m)\norange near, grey boundary, blue far, "
                            "navy no depth", fontsize=8)
            if "geom_map" in a:
                ax[3].imshow(crop, alpha=0.45)
                gm = np.ma.masked_less(a["geom_map"].astype(float), 0)
                ax[3].imshow(gm, cmap=gc, vmin=-0.5, vmax=2.5, extent=ext, interpolation="nearest", alpha=0.85)
                if rec["horizon"].get("horizon_row") is not None:
                    ax[3].axhline(rec["horizon"]["horizon_row"], color="#e87ba4", lw=1.2, ls="--")
                ax[3].axhline(geo["cy_crop"], color="white", lw=0.8, ls=":")
                gk = rec["ground"][rec["ground_map_key"]]["k1.25"]
                ax[3].set_title(f"ground check ({rec['ground_map_key']}): same {gk['same_side']}, boundary "
                                f"{gk['either_boundary']}, opposite {gk['opposite']}\nwhite dots = centre row, pink "
                                f"dashes = MoGe-3 horizon", fontsize=8)
            else:
                ax[3].text(0.5, 0.5, "no ground check\n(horizon unknown for this source)", ha="center",
                           va="center", fontsize=9, transform=ax[3].transAxes)
            grp = a["graph_groups"].astype(int)
            pz = np.zeros((G, G))
            zi = {"near": 0, "boundary": 1, "far": 2}
            for p in rec["parts"]:
                pz[grp == p["part"]] = 3 if not np.isfinite(p["median_depth_m"]) else zi[p["zone_k1.25"]]
            ax[4].imshow(pz, cmap=zc, vmin=-0.5, vmax=3.5, extent=ext, interpolation="nearest")
            ax[4].contour((np.arange(G) + 0.5) * CROP / G, (np.arange(G) + 0.5) * CROP / G, grp,
                          levels=np.arange(grp.min(), grp.max()) + 0.5, colors="white", linewidths=0.6)
            for p in rec["parts"]:
                rr, cc = np.nonzero(grp == p["part"])
                k = int(np.argmin((rr - np.median(rr)) ** 2 + (cc - np.median(cc)) ** 2))
                ax[4].text((cc[k] + 0.5) * CROP / G, (rr[k] + 0.5) * CROP / G,
                           f"{letter[p['orientation']]}{p['occlusion_layer_k1.25']}", color="black", fontsize=7,
                           ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                                                               alpha=0.8))
            ax[4].set_title("backbone parts (L24 groups) by zone, k=1.25\nU/T/S/D/M surface (- none) + "
                            "occlusion layer", fontsize=8)
            for x in ax:
                x.set_xticks([])
                x.set_yticks([])
        handles = [Patch(color=ZCOL["near"], label="near (< 24 m)"), Patch(color=ZCOL["boundary"], label="boundary"),
                   Patch(color=ZCOL["far"], label="far (> 37.5 m)"), Patch(color=ZCOL["nofin"], label="no finite depth"),
                   Patch(color=GCOL[0], label="ground check: same side"),
                   Patch(color=GCOL[2], label="ground check: opposite side")]
        fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(os.path.join(od, "sheets", f"sheet_{si // 8 + 1}.png"), dpi=62)
        plt.close(fig)
    log(f"ours sheets -> {od}/sheets")


# ================================================================================================ public (DIODE)
def diode_rows():
    idx = json.load(open(DIODE_INDEX))
    rows = idx["images"]
    if N_SMOKE:        # smoke: spread over images with >= 10 % valid pixels on each side of 30 m
        rows = spread([r for r in rows if r["min_side_share"] >= 0.10], N_SMOKE)
    return idx["meta"], rows


def gt_to_crop(depth2d, mask2d, geo):
    """GT through our geometry: NEAREST resize to the resized size, the same centre crop."""
    from PIL import Image
    sx, sy, dx, dy = geo
    H0, W0 = depth2d.shape
    w2, h2 = int(round(W0 * sx)), int(round(H0 * sy))
    out = []
    for a in (depth2d, mask2d):
        im = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32))
        assert im.mode == "F"
        out.append(np.asarray(im.resize((w2, h2), Image.NEAREST))[dy:dy + CROP, dx:dx + CROP])
    d, m = out
    return d, (m > 0) & (d > 0) & np.isfinite(d)


def interior_mask(d, valid):
    """The index's own 'away from depth edges' rule, imported (not reimplemented)."""
    sys.path.insert(0, os.path.join(HERE, "public_depth"))
    import build_diode_index as BDI
    return BDI.interior_mask(d, valid)


def eval_units(g, p):
    """g: true depth (finite, > 0); p: predicted depth (inf = MoGe-3 gave no depth). Counts by TRUE distance bin."""
    nb = len(BIN_LABELS)
    bi = bin_index(g)
    fin = np.isfinite(p)
    bc = lambda m: np.bincount(bi[m], minlength=nb)                       # noqa: E731
    out = {"n": bc(np.ones_like(fin)), "pred_invalid": bc(~fin)}
    truth_far = g >= B_M
    for k in KS:
        c = call3(p, k)
        out[f"k{k}"] = {"correct": bc(((c == NEAR) & ~truth_far) | ((c == FAR) & truth_far)),
                        "wrong": bc(((c == NEAR) & truth_far) | ((c == FAR) & ~truth_far)),
                        "boundary": bc(c == BOUND)}
    gf, pf, bf = g[fin], p[fin], bi[fin]
    ar = np.abs(pf - gf) / gf
    lr = np.log(pf / gf)
    out["delta1"] = np.bincount(bf[np.abs(lr) < math.log(1.25)], minlength=nb)
    out["absrel_sum"] = np.bincount(bf, weights=ar, minlength=nb)
    h_ar = np.zeros((nb, AR_N + 1), np.int64)
    h_lr = np.zeros((nb, LR_N + 2), np.int64)
    for b in np.unique(bf):
        h_ar[b] = hist_absrel(ar[bf == b])
        h_lr[b] = hist_lnratio(lr[bf == b])
    return out, h_ar, h_lr


def pair_order(gc, pc):
    """4-neighbour cell pairs, both GT-valid: predicted in-front sign vs the laser's."""
    res = {}
    lg, lp = [], []
    for sl_a, sl_b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        ga, gb, pa, pb = gc[sl_a], gc[sl_b], pc[sl_a], pc[sl_b]
        ok = np.isfinite(ga) & np.isfinite(gb)
        lg.append(np.log(ga[ok] / gb[ok]))
        with np.errstate(invalid="ignore", divide="ignore"):          # finite next to no depth -> +-inf (determined)
            r = np.log(pa[ok] / pb[ok])
        lp.append(np.where(np.isnan(r), 0.0, r))                            # both no depth -> undetermined
    lg, lp = np.concatenate(lg), np.concatenate(lp)
    for k in KS:
        t = math.log(k)
        det = np.abs(lp) > t
        match = det & (np.sign(lp) == np.sign(lg))
        sep = np.abs(lg) > t
        res[f"k{k}"] = {cls: {"match": int((match & m).sum()), "opposite": int((det & ~match & m).sum()),
                              "undetermined": int((~det & m).sum())}
                        for cls, m in (("laser_separated", sep), ("laser_within_k", ~sep))}
    res["n_pairs"] = int(lg.size)
    return res


def cmd_public(args):
    import torch
    torch.set_num_threads(args.threads)
    od = out_dir("public")
    os.makedirs(od, exist_ok=True)
    meta, rows = diode_rows()
    ci = meta["intrinsics"]["corrected"]["normalized"]
    pending = [r for r in rows if not is_done(os.path.join(od, f"{r['id']}.json"))]
    stale = sum(os.path.exists(os.path.join(od, f"{r['id']}.json")) for r in pending)
    log(f"public: {len(rows)} DIODE outdoor images, {len(pending)} pending ({stale} of them stale: other config/code "
        f"sha1) -> {od}")
    example_ids = {r["id"] for r in spread(rows, 8)}                       # spread over scans, not the first 8
    if pending:
        sys.path.insert(0, ENV_SMOKE)
        import depth_env_smoke as S
        S.rss_watchdog(RSS_CAP_GB)
        dev, gpu = gpu_setup(torch, args.device)
        model, mrec = load_moge(torch, dev)
        jdump(common_header(gpu, mrec) | {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "nvidia_smi_1": S.nvsmi("1")},
              os.path.join(od, f"process_{time.strftime('%Y%m%d_%H%M%S')}.json"))
        for row in pending:
            t0 = time.perf_counter()
            png = open(os.path.join(DIODE_ROOT, row["image"]), "rb").read()
            chw = stream_decode(png)
            d0 = np.load(os.path.join(DIODE_ROOT, row["depth"]))[..., 0]
            m0 = np.load(os.path.join(DIODE_ROOT, row["mask"]))
            H0, W0 = d0.shape
            geo = crop_geometry(W0, H0)
            sx, sy, dx, dy = geo
            g518, gvalid = gt_to_crop(d0, m0, geo)
            fx, fy = ci[0][0] * W0 * sx, ci[1][1] * H0 * sy
            cx, cy = ci[0][2] * W0 * sx - dx, ci[1][2] * H0 * sy - dy
            hfov = 2 * math.degrees(math.atan((CROP / 2) / fx))
            rec = {"id": row["id"], "scene": row["scene"], "scan": row["scan"],
                   "elevation_token": row["elevation_token"], "moge_cfg_sha1": MOGE_SHA1, "eval_cfg_sha1": EVAL_SHA1,
                   "code_sha1": CODE_SHA1,
                   "geometry": {"orig_wh": [W0, H0], "resized_wh": [int(round(W0 * sx)), int(round(H0 * sy))],
                                "crop_offset": [dx, dy], "fx": round(fx, 3), "fy": round(fy, 3), "cx": round(cx, 3),
                                "cy": round(cy, 3), "given_fov_x_deg": round(hfov, 4),
                                "devkit_intrinsics_crop_hfov_deg": round(2 * math.degrees(math.atan(
                                    (CROP / 2) / (meta["intrinsics"]["devkit"]["fx"] * sx))), 3)},
                   "gt_valid_share": round(float(gvalid.mean()), 4), "runs": {}}
            if row is pending[0]:                                          # parity self-check, once per process
                from PIL import Image
                im = Image.open(io.BytesIO(png)).convert("RGB")
                im = im.resize(rec["geometry"]["resized_wh"], Image.BICUBIC).crop((dx, dy, dx + CROP, dy + CROP))
                rec["decode_vs_geometry_maxabs"] = int(np.abs(np.asarray(im).transpose(2, 0, 1).astype(np.int16)
                                                              - chw.astype(np.int16)).max())
            gcell, _ = pool33(g518, gvalid, np.nan)
            gpx = g518[gvalid]
            ginner = interior_mask(np.where(gvalid, g518, 0.0), gvalid)
            rec["gt_interior_share_of_valid"] = round(float(ginner.sum() / max(gvalid.sum(), 1)), 4)
            hists, arrs = {}, {"gt_cell": gcell.astype(np.float32)}
            for name, fovx in (("given", hfov), ("est", None)):
                r, m = run_moge(torch, model, dev, chw, fovx)
                pcell, _ = pool33(r["depth"], r["mask"], np.inf)
                okc = np.isfinite(gcell)
                pix, ha_p, hl_p = eval_units(gpx, r["depth"][gvalid])
                pin, ha_i, hl_i = eval_units(g518[ginner], r["depth"][ginner])
                cel, ha_c, hl_c = eval_units(gcell[okc], pcell[okc])
                m.update(fov_est_error_deg=round(m["fov_x_out_deg"] - hfov, 3) if fovx is None else None,
                         mask_invalid_share=round(float(1 - r["mask"].mean()), 4),
                         pred_invalid_on_gt_valid_px=round(float((~r["mask"][gvalid]).mean()), 4),
                         pixel=pix, pixel_interior=pin, cell=cel, pair_order_cells=pair_order(gcell, pcell))
                rec["runs"][name] = m
                hists[f"{name}_pixel_absrel"], hists[f"{name}_pixel_lnratio"] = ha_p, hl_p
                hists[f"{name}_cell_absrel"], hists[f"{name}_cell_lnratio"] = ha_c, hl_c
                hists[f"{name}_pixel_interior_absrel"], hists[f"{name}_pixel_interior_lnratio"] = ha_i, hl_i
                arrs[f"pred_cell_{name}"] = pcell.astype(np.float32)
                if row["id"] in example_ids:
                    arrs[f"pred_depth_{name}"] = r["depth"].astype(np.float16)
            if row["id"] in example_ids:
                arrs["gt_depth"] = np.where(gvalid, g518, np.nan).astype(np.float16)
                arrs["image"] = chw.transpose(1, 2, 0)
            rec["t_image_s"] = round(time.perf_counter() - t0, 3)
            rec["t_moge_s"] = round(sum(v["t_s"] for v in rec["runs"].values()), 4)
            np.savez_compressed(os.path.join(od, f"{row['id']}.npz"), **hists, **arrs)
            jdump(rec, os.path.join(od, f"{row['id']}.json"))
            g = rec["runs"]["given"]["pixel"]
            wrong = int(sum(g["k1.25"]["wrong"]))
            log(f"public {row['id']} gt_valid={rec['gt_valid_share']:.2f} fov_est={rec['runs']['est']['fov_x_out_deg']:.1f} "
                f"(given {hfov:.2f}) wrong-side px k1.25 given={wrong / max(1, int(sum(g['n']))):.3f} "
                f"t_moge={rec['t_moge_s']:.2f}s t_image={rec['t_image_s']:.2f}s rss={rss_gb():.1f}GB")
        del model
        torch.cuda.empty_cache()
    summarize_public(od, rows)
    render_public(od, rows)


def _sum_counts(dicts):
    out = {}
    for key in dicts[0]:
        if isinstance(dicts[0][key], dict):
            out[key] = _sum_counts([d[key] for d in dicts])
        else:
            out[key] = np.sum([np.asarray(d[key], dtype=np.float64) for d in dicts], axis=0)
    return out


def _shares(c):
    n = np.maximum(c["n"], 1)
    res = {"n": c["n"].astype(int).tolist(), "pred_invalid_share": np.round(c["pred_invalid"] / n, 4).tolist(),
           "delta1_share_of_finite": np.round(c["delta1"] / np.maximum(c["n"] - c["pred_invalid"], 1), 4).tolist(),
           "mean_abs_rel_of_finite": np.round(c["absrel_sum"] / np.maximum(c["n"] - c["pred_invalid"], 1), 4).tolist()}
    for k in KS:
        res[f"k{k}"] = {q: np.round(c[f"k{k}"][q] / n, 4).tolist() for q in ("correct", "wrong", "boundary")}
    tot = c["n"].sum()
    fin = tot - c["pred_invalid"].sum()
    res["overall"] = {"n": int(tot), "pred_invalid_share": round(float(c["pred_invalid"].sum() / max(tot, 1)), 4),
                      "delta1_share_of_finite": round(float(c["delta1"].sum() / max(fin, 1)), 4),
                      "mean_abs_rel_of_finite": round(float(c["absrel_sum"].sum() / max(fin, 1)), 4)}
    for k in KS:
        res["overall"][f"k{k}"] = {q: round(float(c[f"k{k}"][q].sum() / max(tot, 1)), 4)
                                   for q in ("correct", "wrong", "boundary")}
    return res


def summarize_public(od, rows):
    import collections
    recs = [json.load(open(os.path.join(od, f"{r['id']}.json"))) for r in rows]
    hs = collections.defaultdict(lambda: 0)
    for r in rows:
        z = np.load(os.path.join(od, f"{r['id']}.npz"))
        for key in z.files:
            if key.endswith(("absrel", "lnratio")):
                hs[key] = hs[key] + z[key]
    out = common_header() | {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "n_images": len(recs),
                             "n_scans": len({r["scan"] for r in recs}),
                             "config_sha1_all_images": sorted({(r["moge_cfg_sha1"], r["eval_cfg_sha1"], r["code_sha1"])
                                                                     for r in recs}),
                             "bins_m": BIN_LABELS,
                             "decode_parity_checks": [r["decode_vs_geometry_maxabs"] for r in recs
                                                      if "decode_vs_geometry_maxabs" in r],
                             "given_fov_x_deg": sorted({r["geometry"]["given_fov_x_deg"] for r in recs}),
                             "caveats": ["3 scenes / 10 scanner positions: images are strongly correlated",
                                         "narrow camera (about 32 deg across the square crop) vs our 39-90 deg faces",
                                         "not Swiss, not car-mounted; tripod scanner heights about 1-1.8 m",
                                         "the 518 centre crop and fp16 differ from the paper's DIODE protocol "
                                         "(1024x768, fp32), so these are not the paper's numbers",
                                         "the paper's evaluation calls infer(apply_mask=False), so every laser pixel "
                                         "gets a depth; here apply_mask=True as on our photos, so laser-valid pixels "
                                         "that MoGe-3 rejects count as far and are reported apart (pred_invalid)",
                                         "depth is z (along the optical axis) on both sides, as DIODE stores it; the "
                                         "straight-line distance is x 1.00-1.08 of z over this 32 deg crop"],
                             "runs": {}}
    for name in ("given", "est"):
        rr = {}
        for lev in ("pixel", "cell", "pixel_interior"):
            c = _sum_counts([r["runs"][name][lev] for r in recs])
            s = _shares(c)
            s["median_abs_rel_of_finite"] = [hist_median(hs[f"{name}_{lev}_absrel"][b], "absrel")
                                             for b in range(len(BIN_LABELS))]
            s["median_ln_ratio_of_finite"] = [hist_median(hs[f"{name}_{lev}_lnratio"][b], "ln")
                                              for b in range(len(BIN_LABELS))]
            s["overall"]["median_abs_rel_of_finite"] = hist_median(hs[f"{name}_{lev}_absrel"].sum(0), "absrel")
            per_scan = {}
            for scan in sorted({r["scan"] for r in recs}):
                cs = _sum_counts([r["runs"][name][lev] for r in recs if r["scan"] == scan])
                ss = _shares(cs)
                per_scan[scan] = {"n": ss["n"], "wrong_k1.25": ss["k1.25"]["wrong"],
                                  "boundary_k1.25": ss["k1.25"]["boundary"]}
            s["per_scan"] = per_scan
            rr[lev] = s
        po = _sum_counts([r["runs"][name]["pair_order_cells"] for r in recs])
        rr["pair_order_cells"] = {k: ({c: {q: int(v) for q, v in d.items()} for c, d in po[k].items()}
                                      if isinstance(po[k], dict) else int(po[k])) for k in po}
        errs = [r["runs"][name]["fov_est_error_deg"] for r in recs if r["runs"][name]["fov_est_error_deg"] is not None]
        rr["fov_est_error_deg"] = {"median": round(float(np.median(errs)), 3),
                                   "p10_p90": [round(float(q), 3) for q in np.percentile(errs, [10, 90])]} if errs else None
        rr["pred_invalid_on_gt_valid_px_median"] = round(float(np.median(
            [r["runs"][name]["pred_invalid_on_gt_valid_px"] for r in recs])), 4)
        out["runs"][name] = rr
    calls = [v for r in recs for v in r["runs"].values()]
    out["timing"] = timing_block(calls) | {
        "image_wall_s_median": round(float(np.median([r["t_image_s"] for r in recs])), 3),
        "cpu_overhead_s_median": round(float(np.median([r["t_image_s"] - r["t_moge_s"] for r in recs])), 3)}
    jdump(out, os.path.join(od, "summary.json"))
    log("public summary: " + json.dumps({n: {"pixel_overall": out["runs"][n]["pixel"]["overall"],
                                             "cell_overall": out["runs"][n]["cell"]["overall"]} for n in out["runs"]}))


def render_public(od, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    s = json.load(open(os.path.join(od, "summary.json")))
    col = {"est": "#2a78d6", "given": "#eb6834"}
    lab = {"est": "FOV estimated by MoGe-3", "given": "FOV given (corrected intrinsics)"}
    ls = {1.25: "-", 1.5: "--", 2.0: ":"}
    x = np.arange(len(BIN_LABELS))
    LEVNAME = {"pixel": "518x518 pixels", "cell": "33x33 cells",
               "pixel_interior": "SECONDARY: pixels away from laser depth edges"}
    levels = ("pixel", "cell", "pixel_interior")
    fig, axs = plt.subplots(1, 3, figsize=(20, 4.8), sharey=True)
    for ax, lev in zip(axs, levels):
        for name in ("given", "est"):
            r = s["runs"][name][lev]
            n = np.array(r["n"])
            for k in KS:
                y = np.array(r[f"k{k}"]["wrong"], dtype=float)
                y[n == 0] = np.nan
                ax.plot(x, y, color=col[name], ls=ls[k], lw=2, marker="o", ms=4,
                        label=f"{lab[name]}, band x{k}")
        ax.axvline(3.5, color="#898781", lw=0.8)
        ax.text(3.55, ax.get_ylim()[1] * 0.02 if ax.get_ylim()[1] > 0 else 0.0, "30 m", color="#52514e", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\nn={v:,}" for b, v in zip(BIN_LABELS, r["n"])], fontsize=7)
        ax.set_xlabel("true distance (m), laser", fontsize=9)
        ax.set_title(f"{LEVNAME[lev]}:\nshare called on the WRONG side of 30 m",
                     fontsize=9)
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("share of evaluated units", fontsize=9)
    axs[-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"MoGe-3 ViT-L on DIODE outdoor val ({s['n_images']} images, {s['n_scans']} scanner positions), "
                 "our 518 centre crop, 3600 tokens, 3 refinement steps, fp16", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(od, "wrong_side_by_true_distance.png"), dpi=90)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(20, 4.8), sharey=True)
    for ax, lev in zip(axs, levels):
        for name in ("given", "est"):
            r = s["runs"][name][lev]
            y = np.array([v if isinstance(v, (int, float)) else np.nan for v in r["median_abs_rel_of_finite"]],
                         dtype=float)
            ax.plot(x, y, color=col[name], lw=2, marker="o", ms=4, label=f"{lab[name]}: median |error| / true")
            lr = np.array([v if isinstance(v, (int, float)) else np.nan for v in r["median_ln_ratio_of_finite"]],
                          dtype=float)
            ax.plot(x, np.abs(np.exp(lr) - 1), color=col[name], lw=1.2, ls="--", marker="s", ms=3,
                    label=f"{lab[name]}: |median bias| (|exp median ln(pred/true) - 1|)")
        ax.axhline(0.25, color="#898781", lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS, fontsize=7)
        ax.set_xlabel("true distance (m), laser", fontsize=9)
        ax.set_title(f"{LEVNAME[lev]}:\nrelative error by true distance (finite predictions)", fontsize=9)
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("relative error (dotted line = 0.25)", fontsize=9)
    axs[-1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(od, "relative_error_by_true_distance.png"), dpi=90)
    plt.close(fig)
    ex = [r for r in spread(rows, 8) if "gt_depth" in np.load(os.path.join(od, f"{r['id']}.npz")).files]
    if ex:
        fig, axs = plt.subplots(len(ex), 4, figsize=(15, 3.7 * len(ex)), squeeze=False)
        for i, r in enumerate(ex):
            z = np.load(os.path.join(od, f"{r['id']}.npz"))
            g = z["gt_depth"].astype(np.float32)
            p = z["pred_depth_given"].astype(np.float32)
            axs[i, 0].imshow(z["image"])
            axs[i, 0].set_title(f"{r['id']} (518 crop)", fontsize=8)
            for j, (a, t) in enumerate(((g, "laser depth (log10 m)"), (p, "MoGe-3 depth, FOV given (log10 m)"))):
                axs[i, 1 + j].imshow(np.log10(np.where(np.isfinite(a) & (a > 0), a, np.nan)), cmap="viridis",
                                     vmin=0, vmax=2.5)
                axs[i, 1 + j].set_title(t, fontsize=8)
            ok = np.isfinite(g) & (g > 0)
            c = call3(np.where(np.isfinite(p), p, np.inf), K0)
            code = np.full(g.shape, np.nan)
            tf = g >= B_M
            code[ok & (((c == NEAR) & ~tf) | ((c == FAR) & tf))] = 0
            code[ok & (c == BOUND)] = 1
            code[ok & (((c == NEAR) & tf) | ((c == FAR) & ~tf))] = 2
            axs[i, 3].imshow(code, cmap=ListedColormap([GCOL[0], GCOL[1], GCOL[2]]), vmin=-0.5, vmax=2.5,
                             interpolation="nearest")
            axs[i, 3].set_title("side of 30 m, k=1.25: aqua correct, grey boundary, red wrong", fontsize=8)
            for a in axs[i]:
                a.set_xticks([])
                a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(od, "examples.png"), dpi=60)
        plt.close(fig)
    log(f"public plots -> {od}")


# ================================================================================================ report
def cmd_report(args):
    so, sp = (os.path.join(out_dir(k), "summary.json") for k in ("ours", "public"))
    have = {k: json.load(open(p)) for k, p in (("ours", so), ("public", sp)) if os.path.exists(p)}
    rep = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke_n": N_SMOKE, "moge_cfg": MOGE_CFG,
           "eval_cfg": EVAL_CFG, "config_sha1": {}}
    for k, s in have.items():
        rep["config_sha1"][k] = {"moge_cfg_sha1": s["moge_cfg_sha1"], "eval_cfg_sha1": s["eval_cfg_sha1"],
                                 "code_sha1": s["code_sha1"],
                                 "per_image_sha1_pairs": s.get("config_sha1_all_photos") or s.get("config_sha1_all_images")}
    pairs = {(v["moge_cfg_sha1"], v["eval_cfg_sha1"], v["code_sha1"]) for v in rep["config_sha1"].values()}
    pairs |= {tuple(p) for v in rep["config_sha1"].values() for p in v["per_image_sha1_pairs"]}
    rep["config_sha1_identical_across_subcommands"] = (len(pairs) == 1 and len(have) == 2)
    tim = {}
    if "ours" in have:
        t = have["ours"]["by_source"]["ALL"]["timing"]
        tim["ours"] = t
    if "public" in have:
        tim["public"] = have["public"]["timing"]
    steady = [x for t in tim.values() for x in t.get("moge_call_s_steady_values", [])]   # pooled over both
    rep["timing"] = tim
    if steady:
        call, p10, cmin = (float(np.median(steady)), float(np.percentile(steady, 10)), float(min(steady)))
        geos = json.load(open(os.path.join(out_dir("ours"), "photo_geometry.json")))["photos"] \
            if os.path.exists(os.path.join(out_dir("ours"), "photo_geometry.json")) else []
        n_calls_ours = sum(2 if g["crop_hfov_deg"] is not None else 1 for g in geos) or 72
        ov_o = tim.get("ours", {}).get("cpu_overhead_s_median") or 0.0
        ov_p = tim.get("public", {}).get("cpu_overhead_s_median") or 0.0
        n_diode = len(json.load(open(DIODE_INDEX))["images"])
        import glob
        gpu_seen = {k: [json.load(open(p)).get("nvidia_smi_1") for p in
                        sorted(glob.glob(os.path.join(out_dir(k), "process_*.json")))] for k in ("ours", "public")}
        rep["projection"] = {
            "gpu1_at_process_start": gpu_seen,
            "n_steady_calls_pooled": len(steady),
            "moge_call_s_median": round(call, 4), "moge_call_s_p10": round(p10, 4), "moge_call_s_min": round(cmin, 4),
            "ours_48_photos_min": round((n_calls_ours * call + 48 * ov_o) / 60, 1),
            "ours_n_calls": n_calls_ours,
            "public_all_diode_outdoor_min": round((n_diode * 2 * call + n_diode * ov_p) / 60, 1),
            "public_n_images": n_diode,
            "corpus_one_call_per_frame_days_gpu_only_at_median": round(CORPUS_FRAMES * call / 86400, 1),
            "corpus_one_call_per_frame_days_gpu_only_at_p10": round(CORPUS_FRAMES * p10 / 86400, 1),
            "corpus_frames": CORPUS_FRAMES,
            "note": (f"one RTX {EXPECTED_GPU} (GPU {DR_GPU}), batch 1, 3600 tokens, 3 refinement steps, fp16; the times depend on what "
                     "else runs on the card (gpu1_at_process_start: name, memory used incl. this process, total, "
                     "utilisation, when each process started; the refinement is the contention-sensitive part); model "
                     "load (sha256 + weights) and the first call (Triton compile) add about 10-20 s per process; the "
                     "corpus figure is the MoGe-3 call alone (no JPEG decode, I/O or post-processing)")}
    jdump(rep, os.path.join(OUT_ROOT, f"summary{'_smoke' if N_SMOKE else ''}.json"))
    log("report: " + json.dumps({"sha1": rep["config_sha1"], "identical": rep["config_sha1_identical_across_subcommands"],
                                 "projection": rep.get("projection")}, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["geometry", "ours", "public", "report"])
    ap.add_argument("--n", type=int, default=None, help="smoke: N images per subcommand into *_smoke dirs (= DR_N)")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 under CUDA_VISIBLE_DEVICES=1 (physical GPU 1)")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.n is not None:
        N_SMOKE = a.n
        os.environ["DR_N"] = str(a.n)
    if a.threads > 8:
        sys.exit("<= 8 threads")
    {"geometry": cmd_geometry, "ours": cmd_ours, "public": cmd_public, "report": cmd_report}[a.cmd](a)
