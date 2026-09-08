#!/usr/bin/env python
"""s38_environment_axes — legible environment axes (prereg
`v2/environment_axes_prereg.md`, REGISTERED 2026-09-03). Ø prompts, Ø invented names.

Two frames, neither promoted:  F3 = the registered three-family CLS frame (7B / AIM /
V-JEPA2) with the s32 instrument UNCHANGED and the count carried to the instrument's floor
(max_k 128; identity gate: components 1–30 must reproduce the registered axes);
FD = the DINO-family frame (7B × ViT-L raw CLS), every axis tagged family-general /
DINO-specific by containment in the extended F3 span.
Per axis: attribution (within-100 m capture R² + environment share of the pole terms,
s37 channel A verbatim), extent (matched-n per joint zone: cross-view agreement + spread;
variogram range), names (measured terms verbatim, channel A + the caption→concept chain).
Battery (6 arms) FIRST; `derive`/`attribute`/`extent`/`names` REFUSE without the marker.
CLI:  battery | gather-vitl | derive --frame F3|FD | attribute --frame | extent --frame |
      names --frame | report --frame
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "interrogation"))
import s32_axis_discovery as S32          # noqa: E402  (certified instrument, imported verbatim)
import s34_local_axes as S34              # noqa: E402  (zones, matched draws)
import s37_region_terms as S37            # noqa: E402  (channel A statistic, Ø audit)

FRAMES = {"F3": ["7b_v2", "aim_v2", "vjepa2_v2"], "FD": ["7b_v2", "vitl_v2"],
          "FDt": ["7b_v2", "vitl_global_v2"]}     # Amendment 3: ViT-L DINO.txt global (2048-d)
VITL_FIELDS = {"vitl_v2": ("cls_raw", 1024, "cls_raw_by_7b_row.f16.mmap", "present.npy", "gather_report.json"),
               "vitl_global_v2": ("global", 2048, "global_by_7b_row.f16.mmap", "present_global.npy",
                                  "gather_report_global.json")}
ANCHOR = "7b_v2"
SEED_DISC = 20260824            # the registered discovery seed (identity gate depends on it)
SEED = 20260903
MAX_K, RANKS, N_PERM = 128, (128, 256, 512), 100
COS_BAR, PAIR_FLOOR = 0.8, 0.3
K_REG, IDENTITY_COS, FAMILY_COS = 30, 0.999, 0.8
CELL_M, CAPTURE_BAR, CONTENT_BAR = 100.0, 0.10, 0.5
COVARS = ("source", "image_type", "fov_variant", "suffix", "is_ugc", "camera_type", "month")
LEGIBLE_R, VARY_RHO, EXTENT_LO, EXTENT_HI = 0.3, 0.5, 0.2, 0.8
POLE_Q, POLE_MIN, N_PERM_TERMS = 0.10, 200, 199
VG_MAX_M, VG_MIN_M, VG_NLAG, VG_NUGGET_M, VG_N, VG_SEEDS = 10000.0, 25.0, 20, 50.0, 200000, 20000
VITL_DIR = "/media/jubooz/DISK_1/v2_patch_vitl"
VITL_ROOTS = (VITL_DIR, "/media/jubooz/EXTERNAL_4/v2_patch_vitl")
VITL_OUT = os.path.join(HERE, "outputs_v2_vitl")
VITL_GATHER = os.path.join(VITL_OUT, "cls_gather")
STREAM_MARKER = os.path.join(VITL_OUT, "PATCH_STREAM_CERTIFIED.marker")
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "env_axes_battery")
MARKER = os.path.join(BATTERY_DIR, "ENV_AXES_BATTERY_CERTIFIED.marker")
# closed apparatus / artifact list (prereg §4c, §9.1 — DRAFT until the user approves; the
# partition is applied to the measured vocabulary by whole-word match, never to captions)
CAPTURE_SEED_TERMS = [
    "car", "vehicle", "hood", "bonnet", "dashboard", "windshield", "windscreen", "wiper",
    "mirror", "rearview", "steering", "interior", "cabin", "seat", "seatbelt", "camera",
    "lens", "blur", "blurry", "blurred", "glare", "flare", "vignette", "vignetting",
    "reflection", "watermark", "timestamp", "overlay", "logo", "caption", "border",
    "distortion", "distorted", "fisheye", "noise", "grain", "grainy", "pixelated",
    "overexposed", "underexposed", "artifact", "artefact", "photo", "photograph", "image",
    "picture", "frame", "snapshot", "screenshot", "video", "gopro", "dashcam", "lowres",
    "motion", "smear", "smudge", "raindrop", "droplet", "dirt", "scratch", "crack", "glass",
    # source / platform names emitted by the caption models (Amendment 1, 2026-09-03)
    "google", "mapillary", "apple", "streetview", "dash", "webcam",
]
APPARATUS_COVARS = ("source", "image_type", "fov_variant", "suffix", "is_ugc", "camera_type")
SEASON_COVARS = ("month",)
SRC_MIN_N = 20000               # source-invariance: matched n per source (Amendment 1)
S32_DEVICE = os.environ.get("S32_DEVICE", "cpu")


def log(m):
    print(f"[s38] {m}", flush=True)


def _sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def module_shas():
    """Pins: this module, s32 and s34 whole; for the peer-owned s37 only the SOURCE of the
    primitives actually used (channel_a_one, fw_matrix, block_null_max, o_audit), so unrelated
    edits to s37 do not invalidate the marker (2026-09-05: two refusals from peer edits)."""
    import inspect
    src = "".join(inspect.getsource(f) for f in (S37.channel_a_one, S37.fw_matrix, S37.block_null_max, S37.o_audit))
    return {"s38": _sha(__file__), "s32": _sha(S32.__file__), "s34": _sha(S34.__file__),
            "s37": hashlib.sha1(src.encode()).hexdigest()}


def out_root():
    from interrogation import io as iio
    return os.path.join(iio.out_dir(ANCHOR), "env_axes")


def frame_dir(frame):
    d = os.path.join(out_root(), frame)
    os.makedirs(d, exist_ok=True)
    return d


def orth(A):
    return np.linalg.qr(np.asarray(A, np.float64))[0]


def containment(a, Q):
    """|Q^T a| / |a| — cosine between a vector and its projection on span(Q)."""
    a = np.asarray(a, np.float64)
    return float(np.linalg.norm(Q.T @ a) / max(np.linalg.norm(a), 1e-12))


# =============================================================================
# GPU evaluation of the s32 deflated null (Amendment 1, 2026-09-03). Same permutation
# stream (S32._block_perm on the same rng), same statistic (cross blocks of the whitened
# views → top eigenvalue of the concat correlation matrix in float64); only the
# (n × r)ᵀ(n × r) products run on the GPU in strict fp32 (TF32 OFF). s32 on disk is untouched;
# the patch is applied at run time and certified by battery arm 7 (per-perm agreement).
# =============================================================================
def deflated_null_gpu(Zd, blocks, n_perm, rng, device=None):
    import torch
    device = device or S32_DEVICE
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    order_of, by_size = S32._blocks_index(blocks)
    n = len(blocks)
    m = len(Zd)
    # footprint: only view 0 stays resident; each permuted view is gathered on the CPU and
    # uploaded per permutation (≈ 2 GB/view at 1M × 512) — peak VRAM ≈ (m) × n × r × 4 B
    Z0 = [np.ascontiguousarray(Z, dtype=np.float32) for Z in Zd]
    G0 = torch.from_numpy(Z0[0]).to(device)
    dims = [Z.shape[1] for Z in Zd]
    off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    tops = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        Zp = [G0] + [torch.from_numpy(Z0[v][S32._block_perm(order_of, by_size, rng, n)]).to(device)
                     for v in range(1, m)]
        M = np.eye(off[-1], dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                Rij = (Zp[i].T @ Zp[j]).double().cpu().numpy() / (n - 1)
                M[off[i]:off[i + 1], off[j]:off[j + 1]] = Rij
                M[off[j]:off[j + 1], off[i]:off[i + 1]] = Rij.T
        tops[p] = float(np.linalg.eigvalsh(M)[-1])
    del G0, Zp
    torch.cuda.empty_cache()
    return tops


_CPU_NULL = S32.deflated_null


def use_gpu_null(on):
    S32.deflated_null = deflated_null_gpu if on else _CPU_NULL


# =============================================================================
# Views (real data)
# =============================================================================
def vitl_paths(variant="vitl_v2"):
    _, _, mm, pr, rp = VITL_FIELDS[variant]
    return (os.path.join(VITL_GATHER, mm), os.path.join(VITL_GATHER, pr), os.path.join(VITL_GATHER, rp))


def load_view(v, ridx):
    """Rows of variant v (float32, L2-normed); ridx in v's own row order."""
    from interrogation import io as iio
    srt = np.argsort(ridx)
    inv = np.empty_like(srt); inv[srt] = np.arange(len(srt))
    if v in VITL_FIELDS:
        mp, pp, _ = vitl_paths(v)
        N = len(np.load(pp, mmap_mode="r"))
        mm = np.memmap(mp, np.float16, "r", shape=(N, VITL_FIELDS[v][1]))
        X = np.asarray(mm[ridx[srt]], np.float32)[inv]
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        return X
    return iio.load_rows(v, ridx[srt])[inv]


def partners(variants):
    """7B row -> partner row per variant (-1 where absent); uid-joined, never positional."""
    import pandas as pd
    from interrogation import io as iio
    N = iio.manifest_len(ANCHOR)
    out = {ANCHOR: np.arange(N, dtype=np.int64)}
    need = [v for v in variants if v not in (ANCHOR,) and v not in VITL_FIELDS]
    if need:
        al = pd.read_parquet(os.path.join(iio.out_dir(ANCHOR), "cross_variant_alignment.parquet"),
                             columns=[f"global_index_{v}" for v in [ANCHOR] + need] + ["confident"])
        al = al[al.confident.to_numpy()]
        g7 = al[f"global_index_{ANCHOR}"].to_numpy(np.int64)
        for v in need:
            p = np.full(N, -1, np.int64)
            p[g7] = al[f"global_index_{v}"].to_numpy(np.int64)
            out[v] = p
    for v in variants:
        if v in VITL_FIELDS:
            _, pp, _ = vitl_paths(v)
            pres = np.load(pp)
            out[v] = np.where(pres, np.arange(N, dtype=np.int64), -1)
    return out


def blocks5(xy):
    return ((np.floor(xy[:, 0] / 5000).astype(np.int64) << 32)
            | (np.floor(xy[:, 1] / 5000).astype(np.int64) & 0xFFFFFFFF))


# =============================================================================
# Statistics (shared by battery and real data)
# =============================================================================
def scores_of(X, A, mu=None):
    mu = X.mean(0, dtype=np.float64) if mu is None else mu
    return ((X - mu) @ A).astype(np.float32)


def _demean_by(S, g):
    """Subtract group means (g integer codes); returns residual and between-group SS."""
    S = np.asarray(S, np.float64)
    ng = g.max() + 1
    cnt = np.bincount(g, minlength=ng).astype(np.float64)
    res = np.empty_like(S)
    bss = np.zeros(S.shape[1])
    for k in range(S.shape[1]):
        m = np.bincount(g, weights=S[:, k], minlength=ng) / np.maximum(cnt, 1)
        res[:, k] = S[:, k] - m[g]
        bss[k] = float((cnt * (m - S[:, k].mean()) ** 2).sum())
    return res, bss


def capture_share(S, cell, covs):
    """S (n, K) scores; cell (n,) codes; covs {name: (n,) integer codes}. Per axis:
    within-cell joint R² of the capture covariates (cell fixed effects removed from both
    sides), one-way within η² per covariate, and the between-cell (place) share."""
    S = np.asarray(S, np.float64)
    cnt = np.bincount(cell)
    keep = cnt[cell] >= 2
    S, cell = S[keep], cell[keep]
    cell = np.unique(cell, return_inverse=True)[1]
    covs = {k: np.unique(v[keep], return_inverse=True)[1] for k, v in covs.items()}
    tss = ((S - S.mean(0)) ** 2).sum(0)
    Sw, bss_cell = _demean_by(S, cell)
    tss_w = (Sw ** 2).sum(0)
    cols = []
    for k, g in covs.items():
        ng = g.max() + 1
        if ng < 2:
            continue
        D = np.zeros((len(g), ng - 1), np.float64)
        D[np.arange(len(g)), np.minimum(g, ng - 2)] = 1.0
        D[g == ng - 1] = 0.0
        cols.append(D)
    if cols:
        D = np.hstack(cols)
        Dw, _ = _demean_by(D, cell)
        G = Dw.T @ Dw
        beta = np.linalg.lstsq(G + 1e-9 * np.eye(len(G)), Dw.T @ Sw, rcond=None)[0]
        rss = ((Sw - Dw @ beta) ** 2).sum(0)
        r2 = 1.0 - rss / np.maximum(tss_w, 1e-12)
    else:
        r2 = np.zeros(S.shape[1])
    eta = {}
    for k, g in covs.items():
        _, bss = _demean_by(Sw, g)
        eta[k] = bss / np.maximum(tss_w, 1e-12)
    return {"r2_within": r2, "eta2": eta, "place_share": bss_cell / np.maximum(tss, 1e-12),
            "n": int(len(S)), "n_cells": int(cell.max() + 1)}


def zone_profile(T, zone, sd_corpus, zones=None):
    """T: list of (n, K) view projections on the SAME axes; per (zone, axis): r_min (min
    pairwise |corr| of the views) and rho (SD of view 0 / corpus SD)."""
    zones = np.unique(zone) if zones is None else zones
    recs = []
    m = len(T)
    for z in zones:
        idx = zone == z
        if idx.sum() < 3:
            continue
        for k in range(T[0].shape[1]):
            cs = []
            for i in range(m):
                for j in range(i + 1, m):
                    a, b = T[i][idx, k], T[j][idx, k]
                    if a.std() < 1e-9 or b.std() < 1e-9:
                        cs.append(0.0)
                    else:
                        cs.append(abs(float(np.corrcoef(a, b)[0, 1])))
            rmin = min(cs) if cs else 1.0
            rho = float(T[0][idx, k].std() / max(sd_corpus[k], 1e-9))
            recs.append({"zone": int(z), "axis": int(k), "n": int(idx.sum()),
                         "r_min": rmin, "rho": rho,
                         "legible": bool(rmin >= LEGIBLE_R), "varying": bool(rho >= VARY_RHO)})
    return recs


def source_invariance(T, src, min_n=SRC_MIN_N, rng=None):
    """Per axis: min over sources (with ≥ min_n frames; matched n = min_n drawn per source) of
    the min pairwise cross-view |corr| INSIDE the source. An axis that agrees across backbones
    only when sources are mixed is a source axis; one that agrees within every source is
    source-invariant."""
    rng = rng or np.random.default_rng(SEED)
    K = T[0].shape[1]
    m = len(T)
    per_src = {}
    for sname in np.unique(src):
        idx = np.flatnonzero(src == sname)
        if len(idx) < min_n:
            continue
        idx = rng.choice(idx, size=min_n, replace=False)
        r = np.empty(K)
        for k in range(K):
            cs = [abs(float(np.corrcoef(T[i][idx, k], T[j][idx, k])[0, 1]))
                  for i in range(m) for j in range(i + 1, m)]
            r[k] = min(cs)
        per_src[str(sname)] = r
    if not per_src:
        return {}, np.full(K, np.nan)
    return per_src, np.min(np.stack(list(per_src.values())), 0)


def extent_fraction(recs, weights):
    """Frame-weighted fraction of scored zones where the axis is legible AND varying."""
    import pandas as pd
    df = pd.DataFrame(recs)
    if not len(df):
        return {}
    df["w"] = df.zone.map(weights).astype(float)
    df["lv"] = df.legible & df.varying
    out = {}
    for k, g in df.groupby("axis"):
        out[int(k)] = {"f": float((g.w * g.lv).sum() / max(g.w.sum(), 1e-12)),
                       "n_zones": int(len(g)), "n_lv": int(g.lv.sum())}
    return out


def extent_badge(f):
    return "place-specific" if f < EXTENT_LO else ("regional" if f < EXTENT_HI else "national")


def variogram(xy, S, rng, n_seeds=VG_SEEDS, max_m=VG_MAX_M, min_m=VG_MIN_M, nlag=VG_NLAG):
    """Empirical semivariogram per column of S from seed points' neighbours within max_m;
    log-spaced lags. Returns (lag centers (m), gamma (nlag, K), counts)."""
    from scipy.spatial import cKDTree
    edges = np.geomspace(min_m, max_m, nlag + 1)
    tree = cKDTree(xy)
    seeds = rng.choice(len(xy), size=min(n_seeds, len(xy)), replace=False)
    K = S.shape[1]
    acc = np.zeros((nlag, K)); cnt = np.zeros(nlag)
    for s in range(0, len(seeds), 500):
        sd = seeds[s:s + 500]
        nb = tree.query_ball_point(xy[sd], r=max_m)
        ii = np.repeat(sd, [len(n) for n in nb])
        jj = np.concatenate([np.asarray(n) for n in nb]) if len(ii) else np.zeros(0, int)
        keep = jj > ii
        ii, jj = ii[keep], jj[keep]
        if not len(ii):
            continue
        d = np.linalg.norm(xy[ii] - xy[jj], axis=1)
        b = np.searchsorted(edges, d, side="right") - 1
        ok = (b >= 0) & (b < nlag)
        ii, jj, b = ii[ok], jj[ok], b[ok]
        dS = (S[ii].astype(np.float64) - S[jj]) ** 2
        for k in range(K):
            acc[:, k] += np.bincount(b, weights=dS[:, k], minlength=nlag)
        cnt += np.bincount(b, minlength=nlag)
    gamma = 0.5 * acc / np.maximum(cnt, 1)[:, None]
    centers = np.sqrt(edges[:-1] * edges[1:])
    return centers, gamma, cnt


def fit_exponential(h, g, w):
    """gamma(h) = c0 + c1 (1 - exp(-h/a)); returns practical range 3a (m), nugget share."""
    from scipy.optimize import curve_fit
    ok = w > 0
    h, g, w = h[ok], g[ok], w[ok]
    if len(h) < 4 or g.max() <= 0:
        return float("nan"), float("nan")
    f = lambda x, c0, c1, a: c0 + c1 * (1 - np.exp(-x / a))   # noqa: E731
    try:
        p, _ = curve_fit(f, h, g, p0=[g[0], g.max() - g[0] + 1e-9, h[len(h) // 2]],
                         bounds=([0, 0, h.min() / 3], [g.max() * 2 + 1e-9, g.max() * 2 + 1e-9, h.max() * 10]),
                         sigma=1 / np.sqrt(w), maxfev=20000)
    except Exception:
        return float("nan"), float("nan")
    c0, c1, a = p
    return float(3 * a), float(c0 / max(c0 + c1, 1e-12))


def capture_partition(vocab_terms, capture_list):
    """Whole-word match of the closed list against each measured term (multi-word terms
    are capture iff ANY word matches)."""
    cap = set(capture_list)
    return np.array([any(w in cap for w in str(t).lower().split()) for t in vocab_terms])


def pole_terms_channel_a(P, scores, blocks, prior_p, rng, k_pole, n_perm=N_PERM_TERMS, top=20,
                         vocab=None, is_capture=None):
    """Per pole: FW z of term presence vs the rest, block-permutation maxT p; environment
    share of the significant terms."""
    out = {}
    order = np.argsort(scores)
    for name, idx in (("neg", order[:k_pole]), ("pos", order[-k_pole:])):
        on = np.zeros(len(scores)); on[idx] = 1.0
        z, pv, sig = S37.channel_a_one(P, on, prior_p, blocks, n_perm, rng)
        rank = np.argsort(-z)
        top_ids = [int(i) for i in rank[:top]]
        rec = {"n_sig": int(sig.sum()), "top": [], "env_share": None}
        for i in top_ids:
            rec["top"].append({"term": str(vocab[i]) if vocab is not None else int(i),
                               "z": round(float(z[i]), 3), "p": round(float(pv[i]), 4),
                               "sig": bool(sig[i]),
                               "class": ("capture" if (is_capture is not None and is_capture[i])
                                         else "environment")})
        if is_capture is not None and sig.sum():
            rec["env_share"] = float(1.0 - is_capture[sig].mean())
        rec["_full"] = (z.astype(np.float32), pv.astype(np.float32))   # all terms (stripped from JSON)
        out[name] = rec
    return out


# =============================================================================
# Battery
# =============================================================================
def _gen_capture_field(n_cells=400, per_cell=50, seed=0):
    rng = np.random.default_rng(seed)
    n = n_cells * per_cell
    cell = np.repeat(np.arange(n_cells), per_cell)
    cx, cy = np.meshgrid(np.arange(20), np.arange(20))
    place = np.sin(cx.ravel() / 3.0) + np.cos(cy.ravel() / 4.0)        # smooth over cells
    src = rng.integers(0, 3, n)
    month = rng.integers(0, 12, n)
    s_env = place[cell] + 0.3 * rng.standard_normal(n)
    s_cap = np.array([-1.0, 0.0, 1.2])[src] + 0.3 * rng.standard_normal(n)
    return np.stack([s_env, s_cap], 1), cell, {"source": src, "month": month}


def _gen_extent_field(n_zones=20, blocks_per_zone=60, B=10, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    n = n_zones * blocks_per_zone * B
    zone = np.repeat(np.arange(n_zones), blocks_per_zone * B)
    lat = np.zeros((n, 3))
    lat[:, 0] = rng.standard_normal(n)                                    # national
    reg = zone < 10; lat[reg, 1] = rng.standard_normal(reg.sum())         # regional (10/20)
    loc = zone < 3; lat[loc, 2] = rng.standard_normal(loc.sum())          # place-specific (3/20)
    lat += 0.05 * rng.standard_normal(lat.shape)
    T = [lat + noise * rng.standard_normal(lat.shape) for _ in range(2)]
    return T, zone


def _gen_gaussian_field(n=3000, side_m=30000.0, range_m=2000.0, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, side_m, (n, 2))
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    C = np.exp(-D / range_m) + 1e-6 * np.eye(n)
    L = np.linalg.cholesky(C)
    s = L @ rng.standard_normal(n)
    return xy, s[:, None]


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    t0 = time.time()
    rep = {"arms": {}, "gates": {}}
    disc = dict(ranks=(48,), n_perm=100, cos_bar=COS_BAR, pair_floor=PAIR_FLOOR,
                holdout_frac=0.2, stab_margin=3)

    # arm 1 — uncensored count
    views, M = S32.gen_three_views(n=6000, k_shared=12, n_private=6, seed=1)
    blocks = np.arange(6000) // 20
    K1, ax1, r1 = S32.discover(views, blocks, seed=11, max_k=32, **disc)
    curve = [r1["K_curve"][str(b)] for b in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)]
    mono = all(curve[i] <= curve[i + 1] for i in range(len(curve) - 1))
    views40, _ = S32.gen_three_views(n=6000, k_shared=40, n_private=6, seed=2,
                                     scales=0.9 ** np.arange(40) * 2.0)
    K40, _, r40 = S32.discover(views40, blocks, seed=12, max_k=64, **{**disc, "ranks": (64,)})
    rep["arms"]["1_uncensored"] = {"K": K1, "curve": curve, "monotone": mono,
                                   "ceiling_reached": r1["ceiling_reached"],
                                   "decaying40_K": K40, "decaying40_ceiling": r40["ceiling_reached"],
                                   "decaying40_curve": r40["K_curve"]}
    rep["gates"]["count_exact"] = K1 == 12
    rep["gates"]["curve_monotone"] = bool(mono)
    rep["gates"]["no_ceiling"] = (not r1["ceiling_reached"]) and (not r40["ceiling_reached"])
    log(f"arm1: K={K1} (planted 12), curve {curve}, decaying-40 K={K40} ceiling {r40['ceiling_reached']}")

    # arm 2 — identity under a raised max_k
    K2a, ax2a, _ = S32.discover(views, blocks, seed=11, max_k=8, **disc)
    K2b, ax2b, _ = S32.discover(views, blocks, seed=11, max_k=16, **disc)
    kk = min(K2a, K2b, 8)
    cos_id = min(abs(float(np.dot(ax2a[v][:, k], ax2b[v][:, k]))
                     / (np.linalg.norm(ax2a[v][:, k]) * np.linalg.norm(ax2b[v][:, k])))
                 for v in range(3) for k in range(kk))
    rep["arms"]["2_identity"] = {"K_maxk8": K2a, "K_maxk16": K2b, "min_cos_first8": cos_id}
    rep["gates"]["identity"] = cos_id >= IDENTITY_COS and K2b == 12
    log(f"arm2: identity min cos {cos_id:.4f} (K {K2a} vs {K2b})")

    # arm 3 — attribution
    S3, cell, covs = _gen_capture_field()
    cs = capture_share(S3, cell, covs)
    rep["arms"]["3_attribution"] = {"r2_within": cs["r2_within"].tolist(),
                                    "place_share": cs["place_share"].tolist(),
                                    "eta2_source": cs["eta2"]["source"].tolist()}
    rep["gates"]["attribution"] = bool(cs["r2_within"][1] >= 0.5 and cs["r2_within"][0] <= 0.05
                                       and cs["place_share"][0] > cs["place_share"][1])
    log(f"arm3: within R² env {cs['r2_within'][0]:.3f} cap {cs['r2_within'][1]:.3f}; "
        f"place share {cs['place_share'].round(3).tolist()}")

    # arm 4 — extent + variogram range
    T, zone = _gen_extent_field()
    sd = T[0].std(0)
    recs = zone_profile(T, zone, sd)
    w = {int(z): 1.0 for z in np.unique(zone)}
    fr = extent_fraction(recs, w)
    f_nat, f_reg, f_loc = fr[0]["f"], fr[1]["f"], fr[2]["f"]
    xy, s = _gen_gaussian_field()
    rng = np.random.default_rng(4)
    h, g, c = variogram(xy, s, rng, n_seeds=3000, max_m=15000.0, min_m=100.0, nlag=15)
    rng_m, nug = fit_exponential(h, g[:, 0], c)
    rep["arms"]["4_extent"] = {"f_national": f_nat, "f_regional": f_reg, "f_local": f_loc,
                               "badges": [extent_badge(x) for x in (f_nat, f_reg, f_loc)],
                               "variogram_range_m": rng_m, "planted_practical_range_m": 6000.0,
                               "nugget_share": nug}
    rep["gates"]["extent"] = bool(f_nat >= EXTENT_HI and f_loc <= EXTENT_LO and EXTENT_LO < f_reg < EXTENT_HI)
    rep["gates"]["variogram_range"] = bool(np.isfinite(rng_m) and 3000.0 <= rng_m <= 12000.0)
    log(f"arm4: f nat {f_nat:.2f} reg {f_reg:.2f} loc {f_loc:.2f}; range {rng_m:.0f} m (planted 6000)")

    # arm 5 — family tag
    rng5 = np.random.default_rng(5)
    n = 6000
    L = rng5.standard_normal((n, 10)) / np.sqrt(np.arange(1, 11))
    Lb = rng5.standard_normal((n, 3)) * 0.7
    v5 = []
    for vi, d in enumerate((96, 96, 64)):
        O = np.linalg.qr(rng5.standard_normal((d, d)))[0]
        X = L @ O[:, :10].T + 0.8 * rng5.standard_normal((n, 6)) @ O[:, 13:19].T
        if vi < 2:
            X += Lb @ O[:, 10:13].T
        v5.append((X + 0.1 * rng5.standard_normal((n, d))).astype(np.float32))
    K5f, ax5f, _ = S32.discover(v5, blocks, seed=51, max_k=24, **disc)
    K5d, ax5d, _ = S32.discover(v5[:2], blocks, seed=52, max_k=24, **disc)
    Q = orth(ax5f[0][:, :K5f])
    tags = ["family-general" if containment(ax5d[0][:, k], Q) >= FAMILY_COS else "DINO-specific"
            for k in range(K5d)]
    rep["arms"]["5_family_tag"] = {"K_F3": K5f, "K_FD": K5d, "tags": tags}
    rep["gates"]["family_tag"] = (K5f == 10 and K5d == 13 and tags.count("family-general") == 10
                                  and tags.count("DINO-specific") == 3)
    log(f"arm5: K_F3 {K5f} K_FD {K5d}; tags {tags.count('family-general')} general / "
        f"{tags.count('DINO-specific')} specific")

    # arm 6 — subsumption of the s34 shared-local (global-missed) axes
    views6, zone6, blocks6, frames6 = S34.gen_local_field(k_extra=1, seed=6)
    K6, ax6, _ = S32.discover(views6, blocks6, seed=61, max_k=16, **disc)
    per_zone, A6, owner, frac, cls, _ = S34._battery_field(views6, zone6, blocks6, frames6, "B",
                                                            seed=62, tag="arm6")
    cons = []
    for v in range(3):
        Qv = orth(ax6[v][:, :K6])
        for j, c in enumerate(cls):
            if c == "global-missed":
                cons.append(containment(A6[v][:, j], Qv))
    sub = float(np.mean(np.asarray(cons) >= FAMILY_COS)) if cons else float("nan")
    rep["arms"]["6_subsumption"] = {"K_extended": K6, "n_global_missed": len(cons) // 3 if cons else 0,
                                    "containment_min": float(min(cons)) if cons else None,
                                    "subsumed_fraction": sub}
    rep["gates"]["subsumption"] = bool(K6 >= 9 and cons and sub >= 0.9)
    log(f"arm6: K_ext {K6}; {len(cons)} global-missed axis×view pairs; subsumed {sub}")

    # arm 7 — GPU null equivalence (same rng stream ⇒ per-perm agreement)
    gpu_ok = None
    try:
        import torch
        gpu_ok = torch.cuda.is_available()
    except Exception:
        gpu_ok = False
    if gpu_ok:
        Zs_ = S32.mcca(views, 48, n_comp=16)[3]
        Zd_ = S32.deflate_whiten(Zs_, S32.mcca(views, 48, n_comp=16)[1], 3)
        tc = _CPU_NULL(Zd_, blocks, 30, np.random.default_rng(77))
        tg = deflated_null_gpu(Zd_, blocks, 30, np.random.default_rng(77), device="cuda")
        rel = float(np.max(np.abs(tc - tg) / np.maximum(np.abs(tc), 1e-9)))
        rep["arms"]["7_gpu_null"] = {"max_rel_diff": rel, "n_perm": 30, "cpu_null95": float(np.percentile(tc, 95)),
                                     "gpu_null95": float(np.percentile(tg, 95))}
        rep["gates"]["gpu_null_equivalent"] = rel < 1e-3
        log(f"arm7: GPU null max rel diff {rel:.2e}")
    else:
        rep["arms"]["7_gpu_null"] = {"skipped": "no CUDA device at battery time"}
        log("arm7: SKIPPED (no CUDA) — derive with S32_DEVICE=cuda will refuse")
    # arm 8 — source invariance: a source-bound latent vs a source-invariant one
    rng8 = np.random.default_rng(8)
    n8 = 60000
    src8 = rng8.integers(0, 3, n8)
    lat_inv = rng8.standard_normal(n8)
    lat_src = np.array([-1.0, 0.0, 1.0])[src8] + 0.15 * rng8.standard_normal(n8)
    T8 = [np.stack([lat_inv, lat_src], 1) + 0.3 * rng8.standard_normal((n8, 2)) for _ in range(2)]
    _, rmin8 = source_invariance(T8, src8, min_n=15000, rng=rng8)
    rep["arms"]["8_source_invariance"] = {"r_min_invariant": float(rmin8[0]), "r_min_source_bound": float(rmin8[1])}
    rep["gates"]["source_invariance"] = bool(rmin8[0] >= LEGIBLE_R and rmin8[1] < LEGIBLE_R)
    log(f"arm8: within-source r_min invariant {rmin8[0]:.2f} / source-bound {rmin8[1]:.2f}")
    rep["gpu_certified"] = bool(gpu_ok and rep["gates"].get("gpu_null_equivalent", False))
    rep["verdict"] = "PASS" if all(rep["gates"].values()) else "FAIL"
    rep["seconds"] = time.time() - t0
    rep["shas"] = module_shas()
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    for k, v in rep["gates"].items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {rep['verdict']} ({rep['seconds']:.0f}s)")
    if rep["verdict"] == "PASS":
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", **rep["shas"], "gpu_certified": rep["gpu_certified"],
                       "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
        log(f"marker written: {MARKER}")
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    mk = json.load(open(MARKER))
    return mk.get("verdict") == "PASS" and all(mk.get(k) == v for k, v in module_shas().items())


def _refuse():
    if not marker_valid():
        log("REFUSED: battery marker missing/stale — run `battery` first")
        return True
    return False


# =============================================================================
# gather-vitl — ViT-L raw CLS sidecars → 7B row order (uid-checked, never positional across files)
# =============================================================================
def cmd_gather_vitl(a):
    import torch
    from interrogation import io as iio
    os.makedirs(VITL_GATHER, exist_ok=True)
    variant = {"cls_raw": "vitl_v2", "global": "vitl_global_v2"}[a.field]
    field, dim = VITL_FIELDS[variant][0], VITL_FIELDS[variant][1]
    mp, pp, rp = vitl_paths(variant)
    man = iio.manifest_cols(("embedding_file", "row_index_in_file", "sample_key", "image_type"), ANCHOR)
    N = len(man)
    mm = np.memmap(mp, np.float16, "r+" if os.path.exists(mp) else "w+", shape=(N, dim))
    present = np.load(pp) if os.path.exists(pp) else np.zeros(N, bool)
    idx_p = os.path.join(VITL_OUT, "patch_stream_index.json")
    index = json.load(open(idx_p)) if os.path.exists(idx_p) else {}
    files = man.embedding_file.to_numpy()
    order = np.argsort(files, kind="stable")
    uf, start = np.unique(files[order], return_index=True)
    end = np.r_[start[1:], len(order)]
    missing, mism, done = [], [], 0
    t0 = time.time()
    for i, (f, s, e) in enumerate(zip(uf, start, end)):
        rows = order[s:e]
        if present[rows].all():
            continue
        stem = f[:-3] if f.endswith(".pt") else f
        # sidecar location from the stream index (stem -> dir; the stream moved from DISK_1 to
        # EXTERNAL_4 after the 2026-09-03 reboot), falling back to the known roots
        cands = [os.path.join(idx_dir, stem + ".vitl.cls.pt")] if (idx_dir := index.get(stem)) else []
        cands += [os.path.join(r_, stem + ".vitl.cls.pt") for r_ in VITL_ROOTS]
        p = next((c for c in cands if os.path.exists(c)), None)
        if p is None:
            missing.append(stem); continue
        t = torch.load(p, map_location="cpu", weights_only=False)
        cls = t[field].numpy()
        rif = man.row_index_in_file.to_numpy()[rows]
        sk = man.sample_key.to_numpy()[rows]
        it = man.image_type.to_numpy()[rows]
        ok = rif < len(cls)
        keys_ok = np.array([t["sample_keys"][r] == k and t["image_type"][r] == y
                            for r, k, y in zip(rif[ok], sk[ok], it[ok])])
        if not keys_ok.all():
            mism.append({"stem": stem, "n_bad": int((~keys_ok).sum())}); continue
        mm[rows[ok]] = cls[rif[ok]]
        present[rows[ok]] = True
        done += 1
        if done % 100 == 0:
            mm.flush(); np.save(pp, present)
            log(f"gathered {done} shards ({present.sum():,} rows) {time.time() - t0:.0f}s")
    mm.flush(); np.save(pp, present)
    rep = {"field": field, "dim": dim, "n_files": int(len(uf)), "n_gathered_now": done, "n_rows_present": int(present.sum()),
           "n_rows": int(N), "missing_shards": missing, "key_mismatch_shards": mism,
           "complete": bool(present.sum() == N), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(rep, open(rp, "w"), indent=1)
    log(f"gather: {present.sum():,}/{N:,} rows present; {len(missing)} shards missing; "
        f"{len(mism)} key-mismatch shards")
    return 0 if not mism else 3


# =============================================================================
# bootstrap-f3 — provisional F3 frame from the REGISTERED 30 axes (identical to the first
# 30 components of the extension by the identity gate), so attribution / extent / names run
# now; `derive` replaces it (a provisional report never blocks the extension).
# =============================================================================
def cmd_bootstrap_f3(a):
    from interrogation import io as iio
    if _refuse():
        return 2
    d = frame_dir("F3")
    rep_p = os.path.join(d, "discovery_report.json")
    if os.path.exists(rep_p):
        if not json.load(open(rep_p)).get("provisional"):
            log("F3 already derived (not provisional) — nothing to bootstrap"); return 0
        if all(os.path.exists(os.path.join(d, f)) for f in
               ["rows_7b.npy", "score_sd_7b.npy"] + [f"mu_{v}.npy" for v in FRAMES["F3"]]):
            log("provisional F3 bootstrap already on disk — skip"); return 0
    ax_dir = os.path.join(iio.out_dir(ANCHOR), "axis_discovery")
    reg = json.load(open(os.path.join(ax_dir, "discovery_report.json")))
    variants = FRAMES["F3"]
    rows = np.load(os.path.join(ax_dir, "sample_rows_anchor.npy"))
    part = partners(variants)
    okr = np.ones(len(rows), bool)
    for v in variants:
        okr &= part[v][rows] >= 0
    rows = rows[okr]
    np.save(os.path.join(d, "rows_7b.npy"), rows)
    for v in variants:
        ax = np.load(os.path.join(ax_dir, f"axes_{v}.npy"))[:, :K_REG]
        np.save(os.path.join(d, f"axes_{v}.npy"), ax)
        t0 = time.time()
        X = load_view(v, part[v][rows])
        np.save(os.path.join(d, f"mu_{v}.npy"), X.mean(0, dtype=np.float64))
        if v == ANCHOR:
            np.save(os.path.join(d, "score_sd_7b.npy"), scores_of(X, ax).std(0))
        del X
        log(f"bootstrap: {v} mean over {len(rows):,} rows ({time.time() - t0:.0f}s)")
    rep = {k: reg[k] for k in ("per_component", "K", "K_at_cos07", "K_curve", "rank_selected",
                              "rank_sweep", "n_perm", "cos_bar", "pair_floor", "n") if k in reg}
    rep.update({"frame": "F3", "variants": variants, "seed": reg.get("seed"),
                "provisional": True, "source": "registered axis_discovery (K=30; extension pending)",
                "ceiling_reached": False, "shas": module_shas(), "gates": {},
                "n_rows_dropped": int((~okr).sum())})
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=1, default=float)
    log(f"bootstrap F3 (provisional, K={rep['K']}) → {d}")
    return 0


# =============================================================================
# derive
# =============================================================================
def cmd_derive(a):
    import pandas as pd
    from interrogation import io as iio
    if _refuse():
        return 2
    frame = a.frame
    variants = FRAMES[frame]
    d = frame_dir(frame)
    rep_p = os.path.join(d, "discovery_report.json")
    ax_dir = os.path.join(iio.out_dir(ANCHOR), "axis_discovery")
    if frame in ("FD", "FDt"):
        if not os.path.exists(STREAM_MARKER):
            log("REFUSED: FD needs PATCH_STREAM_CERTIFIED.marker"); return 2
        g = json.load(open(vitl_paths(variants[1])[2]))
        if not g["complete"]:
            log(f"REFUSED: ViT-L CLS gather incomplete ({g['n_rows_present']:,}/{g['n_rows']:,})"); return 2
        if not os.path.exists(os.path.join(out_root(), "F3", "discovery_report.json")):
            log("REFUSED: FD family tags need the F3 extended frame first"); return 2
    if S32_DEVICE != "cpu":
        if not json.load(open(MARKER)).get("gpu_certified"):
            log("REFUSED: S32_DEVICE=cuda but the battery did not certify the GPU null (arm 7)"); return 2
        use_gpu_null(True)
        log(f"deflated null on {S32_DEVICE} (arm-7 certified; strict fp32, same permutation stream)")
    rows = np.load(os.path.join(ax_dir, "sample_rows_anchor.npy"))
    part = partners(variants)
    okr = np.ones(len(rows), bool)
    for v in variants:
        okr &= part[v][rows] >= 0
    if not okr.all():
        log(f"{(~okr).sum():,} anchor rows lack a partner in {frame} — dropped (reported)")
    rows = rows[okr]
    t0 = time.time()
    views = [load_view(v, part[v][rows]) for v in variants]
    log(f"views loaded: {[tuple(X.shape) for X in views]} ({time.time() - t0:.0f}s)")
    xy = iio.lv95(ANCHOR)[rows]
    blocks = blocks5(xy)
    if os.path.exists(rep_p) and not json.load(open(rep_p)).get("provisional"):
        rep = json.load(open(rep_p))
        axes = [np.load(os.path.join(d, f"axes_{v}.npy")) for v in variants]
        K = rep["K"]
        log(f"{frame}: discovery already on disk (K={K}); skipping to gates")
    else:
        K, axes, rep = S32.discover(views, blocks, ranks=RANKS, n_perm=N_PERM, cos_bar=COS_BAR,
                                    pair_floor=PAIR_FLOOR, seed=SEED_DISC, max_k=a.max_k,
                                    progress=True)
        rep.update({"frame": frame, "variants": variants, "seed": SEED_DISC, "max_k": a.max_k,
                    "null_device": S32_DEVICE,
                    "n_rows_dropped": int((~okr).sum()), "shas": module_shas(),
                    "pair_names": {f"{i}-{j}": f"{variants[i]}~{variants[j]}"
                                   for i in range(len(variants)) for j in range(i + 1, len(variants))}})
        for v, ax in zip(variants, axes):
            np.save(os.path.join(d, f"axes_{v}.npy"), ax)
        np.save(os.path.join(d, "rows_7b.npy"), rows)
        for v, X in zip(variants, views):
            np.save(os.path.join(d, f"mu_{v}.npy"), X.mean(0, dtype=np.float64))
        S = scores_of(views[0], axes[0])                 # SD for every component (to the floor)
        np.save(os.path.join(d, "score_sd_7b.npy"), S.std(0))
        with open(rep_p, "w") as f:
            json.dump(rep, f, indent=1, default=float)
        log(f"{frame}: K@0.8 = {K}, curve {rep['K_curve']}, ceiling {rep['ceiling_reached']}")
    if rep["ceiling_reached"]:
        log(f"{frame}: CEILING REACHED at max_k {a.max_k} — raise max_k (recorded amendment) and re-run")
    # identity gate (F3): components 1..30 reproduce the registered axes on every view
    gates = {}
    if frame == "F3":
        cos = []
        for v, ax in zip(variants, axes):
            regd = np.load(os.path.join(ax_dir, f"axes_{v}.npy"))[:, :K_REG]
            for k in range(K_REG):
                a_, b_ = ax[:, k], regd[:, k]
                cos.append(abs(float(a_ @ b_)) / (np.linalg.norm(a_) * np.linalg.norm(b_)))
        gates["identity_min_cos"] = float(min(cos))
        gates["identity_ok"] = bool(min(cos) >= IDENTITY_COS)
        log(f"identity gate: min |cos| over 30×{len(variants)} = {min(cos):.5f} → "
            f"{'OK' if gates['identity_ok'] else 'FAIL'}")
        if not gates["identity_ok"]:
            void = os.path.join(out_root(), f"VOID_F3_identity_{time.strftime('%Y-%m-%d_%H%M')}")
            os.rename(d, void)
            log(f"F3 VOIDED → {void}; discrepancy reported, nothing re-derived")
            return 5
        # subsumption of the s34 shipped local axes in the extended span (per view)
        sm_p = os.path.join(iio.out_dir(ANCHOR), "local_axes", "local_axes_summary.parquet")
        if os.path.exists(sm_p):
            sm = pd.read_parquet(sm_p)
            cl = pd.read_parquet(os.path.join(iio.out_dir(ANCHOR), "local_axes", "axis_classes.parquet"))
            Q = {v: orth(ax[:, :K]) for v, ax in zip(variants, axes)}
            Qall = {v: orth(ax[:, :rep["K_curve"]["0.5"]]) for v, ax in zip(variants, axes)}
            recs = []
            for r_ in sm[sm.shipped].itertuples():
                zd = os.path.join(iio.out_dir(ANCHOR), "local_axes", f"zone_{int(r_.zone):02d}", f"rung_{r_.rung}")
                Kl = int(r_.K)
                for v in variants:
                    Al = np.load(os.path.join(zd, f"axes_{v}.npy"))[:, :Kl]
                    for k in range(Kl):
                        c_ = cl[(cl.zone == r_.zone) & (cl.rung == r_.rung) & (cl.k == k)]
                        recs.append({"zone": int(r_.zone), "rung": r_.rung, "k": k, "view": v,
                                     "s34_class": c_["class"].iloc[0] if len(c_) else None,
                                     "cos_K08": containment(Al[:, k], Q[v]),
                                     "cos_K05": containment(Al[:, k], Qall[v])})
            sub = pd.DataFrame(recs)
            sub.to_parquet(os.path.join(d, "s34_subsumption.parquet"), index=False)
            gm = sub[sub.s34_class == "global-missed"]
            gates["s34_global_missed_subsumed_frac_K08"] = float((gm.cos_K08 >= FAMILY_COS).mean()) if len(gm) else None
            gates["s34_global_missed_subsumed_frac_K05"] = float((gm.cos_K05 >= FAMILY_COS).mean()) if len(gm) else None
            gates["s34_subsumed"] = bool(len(gm) and (gm.cos_K08 >= FAMILY_COS).mean() >= 0.9)
            log(f"s34 subsumption: {gates['s34_global_missed_subsumed_frac_K08']} of global-missed "
                f"axis×view pairs at cos ≥ {FAMILY_COS} in the K@0.8 span "
                f"({gates['s34_global_missed_subsumed_frac_K05']} in the K@0.5 span)")
    else:
        f3 = json.load(open(os.path.join(out_root(), "F3", "discovery_report.json")))
        A3 = np.load(os.path.join(out_root(), "F3", f"axes_{ANCHOR}.npy"))
        Q = orth(A3[:, :f3["K"]])
        Q5 = orth(A3[:, :f3["K_curve"]["0.5"]])
        recs = [{"axis": k, "cos_F3_K08": containment(axes[0][:, k], Q),
                 "cos_F3_K05": containment(axes[0][:, k], Q5)} for k in range(K)]
        for r_ in recs:
            r_["family_tag"] = "family-general" if r_["cos_F3_K08"] >= FAMILY_COS else "DINO-specific"
        pd.DataFrame(recs).to_parquet(os.path.join(d, "family_tags.parquet"), index=False)
        gates["n_family_general"] = sum(r_["family_tag"] == "family-general" for r_ in recs)
        gates["n_dino_specific"] = K - gates["n_family_general"]
        log(f"family tags: {gates['n_family_general']} general / {gates['n_dino_specific']} DINO-specific")
    rep["gates"] = gates
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=1, default=float)
    # human table
    lines = [f"# {frame} extended discovery", f"\nvariants {variants}; n {rep['n']:,}; rank {rep['rank_selected']}; "
             f"K@0.8 = {K}; curve {rep['K_curve']}; ceiling {rep['ceiling_reached']}; gates {gates}",
             "\n| k | lambda | defl/null95 | cos h/f | min pair | holdout | verdict |", "|---|---|---|---|---|---|---|"]
    for c in rep["per_component"]:
        ok = c["null_ok"] and c["stable"] and c["pair_ok"] and c["holdout_ok"]
        lines.append(f"| {c['k']} | {c['lambda']:.3f} | {c['deflated_obs']:.3f}/{c['deflated_null95']:.3f} | "
                     f"{c['halffull_subspace_cos']:.3f} | {c['min_pairwise_corr']:.3f} | "
                     f"{c['min_pairwise_holdout']:.3f} | {'AXIS' if ok else 'stop'} |")
    open(os.path.join(d, "discovery_report.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE derive {frame} → {d}")
    return 0


# =============================================================================
# attribute
# =============================================================================
def axis_bar(rep, k):
    """Highest containment bar at which axis k is inside the discovered prefix."""
    for b in ("0.95", "0.9", "0.85", "0.8", "0.75", "0.7", "0.65", "0.6", "0.55", "0.5"):
        if k < int(rep["K_curve"].get(b, 0)):
            return float(b)
    return float("nan")


def _load_frame(frame):
    """All axes down to the floor bar 0.5 (user mandate 2026-09-03: recover as many axes as
    possible); K@0.8 stays the operating convention and every axis carries its `bar`."""
    d = frame_dir(frame)
    rep = json.load(open(os.path.join(d, "discovery_report.json")))
    K = int(rep.get("K_curve", {}).get("0.5", rep["K"]))
    variants = rep["variants"]
    axes = {v: np.load(os.path.join(d, f"axes_{v}.npy"))[:, :K] for v in variants}
    mu = {v: np.load(os.path.join(d, f"mu_{v}.npy")) for v in variants}
    sd = np.load(os.path.join(d, "score_sd_7b.npy"))
    if len(sd) < K:                                   # frame derived before the to-the-floor rule
        rows = np.load(os.path.join(d, "rows_7b.npy"))
        X = load_view(ANCHOR, rows)
        sd = scores_of(X, np.load(os.path.join(d, f"axes_{ANCHOR}.npy")), mu[ANCHOR]).std(0)
        del X
        np.save(os.path.join(d, "score_sd_7b.npy"), sd)
        log(f"score SD recomputed for all {len(sd)} components")
    sd = sd[:K]
    return d, rep, K, variants, axes, mu, sd


def _capture_list():
    """Approved list if present, else the DRAFT (written once from the seed terms)."""
    root = out_root(); os.makedirs(root, exist_ok=True)
    appr = os.path.join(root, "capture_terms.txt")
    draft = os.path.join(root, "capture_terms_DRAFT.txt")
    if os.path.exists(appr):
        return [l.strip().lower() for l in open(appr) if l.strip()], "approved"
    if not os.path.exists(draft):
        open(draft, "w").write("\n".join(sorted(set(CAPTURE_SEED_TERMS))) + "\n")
    return [l.strip().lower() for l in open(draft) if l.strip()], "DRAFT"


def cmd_attribute(a):
    import pandas as pd
    from scipy import sparse
    from interrogation import io as iio
    if _refuse():
        return 2
    d, rep, K, variants, axes, mu, sd = _load_frame(a.frame)
    rows = np.load(os.path.join(d, "rows_7b.npy"))
    A7 = axes[ANCHOR]
    t0 = time.time()
    X = load_view(ANCHOR, rows)
    S = scores_of(X, A7, mu[ANCHOR]); del X
    log(f"scores {S.shape} ({time.time() - t0:.0f}s)")
    # 4a capture share within 100 m cells
    man = iio.manifest_cols(("lv95_easting", "lv95_northing", "source", "image_type", "fov_variant",
                             "suffix", "is_ugc", "camera_type", "capture_date"), ANCHOR).iloc[rows]
    cell = (np.floor(man.lv95_easting.to_numpy() / CELL_M).astype(np.int64) * 1000000
            + np.floor(man.lv95_northing.to_numpy() / CELL_M).astype(np.int64))
    cell = np.unique(cell, return_inverse=True)[1]
    covs = {}
    for c in COVARS:
        if c == "month":
            v = man.capture_date.fillna("").astype(str).str.slice(5, 7).replace("", "_na").to_numpy()
        else:
            v = man[c].fillna("_na").astype(str).to_numpy()
        covs[c] = np.unique(v, return_inverse=True)[1]
    cs = capture_share(S, cell, covs)                                   # registered joint (all)
    cs_app = capture_share(S, cell, {c: covs[c] for c in APPARATUS_COVARS})   # Amendment 1: badge basis
    cs_sea = capture_share(S, cell, {c: covs[c] for c in SEASON_COVARS})
    log(f"capture share: n {cs['n']:,} in {cs['n_cells']:,} cells; within R² joint median "
        f"{np.median(cs['r2_within']):.3f} / apparatus median {np.median(cs_app['r2_within']):.3f} "
        f"(max {cs_app['r2_within'].max():.3f}) / season median {np.median(cs_sea['r2_within']):.3f}")
    # source invariance (Amendment 1): agreement of the views INSIDE each source at matched n
    T = []
    for v in variants:
        Xv = load_view(v, partners(variants)[v][rows]) if v != ANCHOR else None
        T.append(S if v == ANCHOR else scores_of(Xv, axes[v], mu[v]))
        del Xv
    per_src, rmin_src = source_invariance(T, man.source.fillna("_na").astype(str).to_numpy())
    del T
    log(f"source invariance over {list(per_src)}: r_min median {np.nanmedian(rmin_src):.2f}, "
        f"min {np.nanmin(rmin_src):.2f}")
    # 4b channel A on the caption frames + 4c environment share
    voc = pd.read_parquet(os.path.join(S37.OUT, "vocabulary.parquet"))
    meta = json.load(open(os.path.join(S37.OUT, "vocabulary_meta.json")))
    P = sparse.load_npz(os.path.join(S37.OUT, "presence.npz")).tocsr()
    uids = iio.manifest_cols(("image_uid",), ANCHOR)["image_uid"].to_numpy()
    ridx = pd.Index(uids).get_indexer(pd.Index(meta["uids"]))
    ok = ridx >= 0
    P = P[np.flatnonzero(ok)].toarray().astype(np.float32)   # dense: s37's fw_matrix sums rows
    ridx = ridx[ok]
    Xc = load_view(ANCHOR, ridx)
    Sc = scores_of(Xc, A7, mu[ANCHOR]); del Xc
    xy = iio.lv95(ANCHOR)[ridx]
    blocks = blocks5(xy)
    prior_p = np.maximum(np.asarray(P.mean(0)).ravel(), 1e-5); prior_p /= prior_p.sum()
    cap_list, cap_status = _capture_list()
    is_cap = capture_partition(voc.term.to_numpy(), cap_list)
    k_pole = max(POLE_MIN, int(POLE_Q * len(ridx)))
    rng = np.random.default_rng(SEED)
    poles = {}
    pt_p = os.path.join(d, "pole_terms.json")
    if os.path.exists(pt_p) and json.load(open(pt_p)).get("K", 0) <= K and not a.recompute_terms:
        old = json.load(open(pt_p))["poles"]
        poles = {int(k): v for k, v in old.items()}
        for k in poles:                       # re-classify against the current capture list
            for pole in poles[k].values():
                for x in pole["top"]:
                    x["class"] = "capture" if capture_partition([x["term"]], cap_list)[0] else "environment"
                sig = [x for x in pole["top"] if x["sig"]]
                pole["env_share"] = (float(np.mean([x["class"] == "environment" for x in sig]))
                                     if sig and pole["n_sig"] <= len(pole["top"]) else pole["env_share"])
        log(f"channel A: reused {len(poles)} axes' pole terms from disk (re-classified)")
    t0 = time.time()
    for k in range(K):
        if k in poles:
            continue
        poles[k] = pole_terms_channel_a(P, Sc[:, k], blocks, prior_p, rng, k_pole,
                                        vocab=voc.term.to_numpy(), is_capture=is_cap)
        if (k + 1) % 10 == 0:
            log(f"  channel A: {k + 1}/{K} axes ({time.time() - t0:.0f}s)")
    # full per-pole vectors over the whole vocabulary (user 2026-09-08: "more than top-20") —
    # only for poles computed in this run (reused poles carry no vectors)
    fullz = np.full((K, 2, P.shape[1]), np.nan, np.float32); fullp = np.full((K, 2, P.shape[1]), np.nan, np.float32)
    for k in range(K):
        for j, name in enumerate(("pos", "neg")):
            f = poles[k][name].pop("_full", None)
            if f is not None:
                fullz[k, j], fullp[k, j] = f
    np.savez_compressed(os.path.join(d, "channel_a_full.npz"), z=fullz, p=fullp,
                        poles=np.array(["pos", "neg"]), terms=voc.term.to_numpy().astype(str))
    recs = []
    for k in range(K):
        pp, nn = poles[k]["pos"], poles[k]["neg"]
        es = [x for x in (pp["env_share"], nn["env_share"]) if x is not None]
        recs.append({"axis": k, "bar": axis_bar(rep, k), "r2_within": float(cs["r2_within"][k]),
                     "r2_apparatus": float(cs_app["r2_within"][k]),
                     "r2_season": float(cs_sea["r2_within"][k]),
                     **{f"eta2_{c}": float(cs["eta2"][c][k]) for c in cs["eta2"]},
                     "place_share": float(cs["place_share"][k]),
                     "capture_suspect": bool(cs_app["r2_within"][k] >= CAPTURE_BAR),
                     "seasonal": bool(cs_sea["r2_within"][k] >= CAPTURE_BAR),
                     "r_min_within_source": float(rmin_src[k]),
                     **{f"r_min_src_{sname}": float(v[k]) for sname, v in per_src.items()},
                     "source_bound": bool(np.isfinite(rmin_src[k]) and rmin_src[k] < LEGIBLE_R),
                     "n_sig_pos": pp["n_sig"], "n_sig_neg": nn["n_sig"],
                     "env_share_pos": pp["env_share"], "env_share_neg": nn["env_share"],
                     "capture_content": bool(len(es) == 2 and max(es) < CONTENT_BAR),
                     "capture_list_status": cap_status})
    pd.DataFrame(recs).to_parquet(os.path.join(d, "attribution.parquet"), index=False)
    emitted = [x["term"] for k in poles for pole in poles[k].values() for x in pole["top"]]
    aud = S37.o_audit(__file__, emitted, set(voc.term))
    json.dump({"frame": a.frame, "K": K, "k_pole": k_pole, "n_caption_frames": int(len(ridx)),
               "n_perm": N_PERM_TERMS, "capture_list_status": cap_status,
               "n_capture_terms_in_vocab": int(is_cap.sum()), "o_audit": aud,
               "poles": {str(k): poles[k] for k in poles},
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(d, "pole_terms.json"), "w"), indent=1)
    n_cs = sum(r["capture_suspect"] for r in recs); n_cc = sum(r["capture_content"] for r in recs)
    log(f"seasonal {sum(r['seasonal'] for r in recs)}/{K}; source-bound {sum(r['source_bound'] for r in recs)}/{K}")
    log(f"DONE attribute {a.frame}: {n_cs}/{K} capture-suspect (apparatus R²≥{CAPTURE_BAR}), "
        f"{n_cc}/{K} capture-content (env share<{CONTENT_BAR} both poles); Ø audit {aud}; "
        f"capture list {cap_status}")
    return 0


# =============================================================================
# extent
# =============================================================================
def cmd_extent(a):
    import pandas as pd
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    if _refuse():
        return 2
    d, rep, K, variants, axes, mu, sd = _load_frame(a.frame)
    vf_dir = os.path.join(iio.out_dir(ANCHOR), "variety_field", iio.native_tag(ANCHOR))
    Z = pd.read_parquet(os.path.join(vf_dir, "dimzones_assignment.parquet"))
    part = partners(variants)
    mask, prov = FP.train_selector(ANCHOR)
    keep = mask.copy()
    for v in variants:
        keep &= part[v] >= 0
    rows = np.flatnonzero(keep)
    xy = iio.lv95(ANCHOR)[rows]
    e0, n0 = S34._zone_lattice(Z)
    gx = np.round((xy[:, 0] - e0) / S34.SITE_M).astype(np.int64)
    gy = np.round((xy[:, 1] - n0) / S34.SITE_M).astype(np.int64)
    zmap = pd.Series(Z.zone_z_joint_k48.to_numpy(), index=S34._site_key(Z.gx.to_numpy(), Z.gy.to_numpy()))
    zone = zmap.reindex(S34._site_key(gx, gy)).to_numpy()
    okz = np.isfinite(zone)
    rows, xy, zone = rows[okz], xy[okz], zone[okz].astype(np.int64)
    blk = (np.floor(xy[:, 0] / S34.BLOCK_M).astype(np.int64) * 1000000
           + np.floor(xy[:, 1] / S34.BLOCK_M).astype(np.int64))
    ctx = {"rows": rows, "zone": zone, "blk": blk}
    weights = {int(z): int(c) for z, c in zip(*np.unique(zone, return_counts=True))}
    log(f"extent: {len(rows):,} kept+partnered+assigned rows over {len(weights)} zones")
    recs, excluded = [], []
    t0 = time.time()
    for z in sorted(weights):
        rung, drawn = None, None
        for r_ in ("B", "A"):
            rng = np.random.default_rng(SEED + 1000 * z + ord(r_))
            drawn, n_el = S34.draw_zone(ctx, z, r_, rng)
            if drawn is not None:
                rung = r_; break
        if drawn is None:
            excluded.append({"zone": int(z), "n_blocks_available": n_el}); continue
        rows7, _ = drawn
        T = []
        for v in variants:
            Xv = load_view(v, part[v][rows7])
            T.append(scores_of(Xv, axes[v], mu[v]))
        zr = zone_profile(T, np.full(len(rows7), z), sd, zones=[z])
        for r2 in zr:
            r2["rung"] = rung; r2["small_n"] = rung == "A"
        recs += zr
    log(f"profiles for {len(weights) - len(excluded)} zones ({len(excluded)} excluded) ({time.time() - t0:.0f}s)")
    prof = pd.DataFrame(recs)
    prof.to_parquet(os.path.join(d, "extent_profile.parquet"), index=False)
    fr = extent_fraction(recs, weights)
    # variogram on the anchor rows
    arows = np.load(os.path.join(d, "rows_7b.npy"))
    rng = np.random.default_rng(SEED)
    sub = np.sort(rng.choice(arows, size=min(VG_N, len(arows)), replace=False))
    Xs = load_view(ANCHOR, sub)
    Ss = scores_of(Xs, axes[ANCHOR], mu[ANCHOR]); del Xs
    xys = iio.lv95(ANCHOR)[sub]
    t0 = time.time()
    h, g, c = variogram(xys, Ss, rng)
    log(f"variogram: {int(c.sum()):,} pairs in {VG_NLAG} lags ({time.time() - t0:.0f}s)")
    np.savez(os.path.join(d, "variogram.npz"), lag_m=h, gamma=g, count=c)
    srecs = []
    for k in range(K):
        rng_m, nug = fit_exponential(h, g[:, k], c)
        f = fr.get(k, {"f": float("nan"), "n_zones": 0, "n_lv": 0})
        srecs.append({"axis": k, "f_legible_varying": f["f"], "n_zones_scored": f["n_zones"],
                      "n_zones_legible_varying": f["n_lv"], "range_km": rng_m / 1000.0,
                      "nugget_share": nug, "extent_badge": extent_badge(f["f"]) if np.isfinite(f["f"]) else None})
    pd.DataFrame(srecs).to_parquet(os.path.join(d, "extent_summary.parquet"), index=False)
    json.dump({"excluded_zones": excluded, "n_zones_scored": len(weights) - len(excluded),
               "selector": {k: prov[k] for k in ("n_kept", "n_manifest") if k in prov}},
              open(os.path.join(d, "extent_meta.json"), "w"), indent=1)
    bd = pd.Series([r_["extent_badge"] for r_ in srecs]).value_counts().to_dict()
    log(f"DONE extent {a.frame}: badges {bd}; median range {np.nanmedian([r_['range_km'] for r_ in srecs]):.1f} km")
    return 0


# =============================================================================
# names + report
# =============================================================================
def cmd_names(a):
    import pandas as pd
    if _refuse():
        return 2
    d, rep, K, variants, axes, mu, sd = _load_frame(a.frame)
    poles = json.load(open(os.path.join(d, "pole_terms.json")))["poles"]
    # caption→concept chain on this frame's axes (env overrides; the chain's own marker gates it)
    cc_out = os.path.join(d, "axis_concepts")
    env = {**os.environ, "LEGC_AX_DIR": d, "LEGC_OUT": cc_out}
    rc = subprocess.call([sys.executable, os.path.join(HERE, "legc_axis_concepts.py")], env=env,
                         cwd=HERE)
    log(f"caption→concept chain rc={rc}")
    concepts = {}
    if rc == 0 and os.path.exists(os.path.join(cc_out, "axis_concepts.json")):
        cj = json.load(open(os.path.join(cc_out, "axis_concepts.json")))
        concepts = {str(i): ax for i, ax in enumerate(cj["axes"])} if isinstance(cj["axes"], list) else cj["axes"]
    names = {}
    for k in range(K):
        p = poles[str(k)]
        names[k] = {"pos_terms": [x["term"] for x in p["pos"]["top"][:5]],
                    "neg_terms": [x["term"] for x in p["neg"]["top"][:5]],
                    "pos_z": [x["z"] for x in p["pos"]["top"][:5]],
                    "neg_z": [x["z"] for x in p["neg"]["top"][:5]],
                    "concepts": concepts.get(str(k))}
    voc = set(pd.read_parquet(os.path.join(S37.OUT, "vocabulary.parquet")).term)
    emitted = [t for n in names.values() for t in n["pos_terms"] + n["neg_terms"]]
    aud = S37.o_audit(__file__, emitted, voc)
    json.dump({"frame": a.frame, "K": K, "names": {str(k): v for k, v in names.items()},
               "o_audit": aud, "status": "AWAITING USER APPROVAL (prereg §9.3)",
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(d, "names.json"), "w"), indent=1)
    log(f"DONE names {a.frame}: {K} axes; Ø audit {aud}")
    return 0


def cmd_report(a):
    import pandas as pd
    d, rep, K, variants, axes, mu, sd = _load_frame(a.frame)
    pc = {c["k"]: c for c in rep["per_component"]}
    att = pd.read_parquet(os.path.join(d, "attribution.parquet")).set_index("axis") if os.path.exists(
        os.path.join(d, "attribution.parquet")) else None
    ext = pd.read_parquet(os.path.join(d, "extent_summary.parquet")).set_index("axis") if os.path.exists(
        os.path.join(d, "extent_summary.parquet")) else None
    fam = pd.read_parquet(os.path.join(d, "family_tags.parquet")).set_index("axis") if os.path.exists(
        os.path.join(d, "family_tags.parquet")) else None
    if fam is not None and len(fam) < K:          # tags were written for K@0.8 only — extend to the floor
        f3 = json.load(open(os.path.join(out_root(), "F3", "discovery_report.json")))
        A3 = np.load(os.path.join(out_root(), "F3", f"axes_{ANCHOR}.npy"))
        Q8, Q5 = orth(A3[:, :f3["K"]]), orth(A3[:, :f3["K_curve"]["0.5"]])
        A = np.load(os.path.join(d, f"axes_{ANCHOR}.npy"))
        recs = [{"axis": k, "cos_F3_K08": containment(A[:, k], Q8), "cos_F3_K05": containment(A[:, k], Q5)} for k in range(K)]
        for r_ in recs:
            r_["family_tag"] = "family-general" if r_["cos_F3_K08"] >= FAMILY_COS else "DINO-specific"
        fam = pd.DataFrame(recs); fam.to_parquet(os.path.join(d, "family_tags.parquet"), index=False)
        fam = fam.set_index("axis")
        log(f"family tags extended to all {K} axes")
    names = json.load(open(os.path.join(d, "names.json")))["names"] if os.path.exists(
        os.path.join(d, "names.json")) else {}
    rows = []
    for k in range(K):
        c = pc.get(k, {})
        gate = ("containment" if not c.get("stable", True) else "pair" if not c.get("pair_ok", True)
                else "holdout" if not c.get("holdout_ok", True) else "null" if not c.get("null_ok", True) else "")
        r_ = {"axis": k, "bar": axis_bar(rep, k), "lambda": c.get("lambda"), "cos_hf": c.get("halffull_subspace_cos"),
              "min_pair": c.get("min_pairwise_corr"), "binding_gate": gate,
              "family_tag": fam.family_tag[k] if fam is not None else "F3",
              "capture_suspect": bool(att.capture_suspect[k]) if att is not None else None,
              "r2_within": float(att.r2_within[k]) if att is not None else None,
              "capture_content": bool(att.capture_content[k]) if att is not None else None,
              "seasonal": bool(att.seasonal[k]) if att is not None and "seasonal" in att else None,
              "source_bound": bool(att.source_bound[k]) if att is not None and "source_bound" in att else None,
              "r_min_within_source": float(att.r_min_within_source[k]) if att is not None and "r_min_within_source" in att else None,
              "env_share": (min(x for x in (att.env_share_pos[k], att.env_share_neg[k]) if x is not None)
                            if att is not None and (att.env_share_pos[k] is not None or att.env_share_neg[k] is not None) else None),
              "extent_badge": ext.extent_badge[k] if ext is not None else None,
              "f_lv": float(ext.f_legible_varying[k]) if ext is not None else None,
              "range_km": float(ext.range_km[k]) if ext is not None else None,
              "pos_terms": " · ".join(names.get(str(k), {}).get("pos_terms", [])),
              "neg_terms": " · ".join(names.get(str(k), {}).get("neg_terms", []))}
        rows.append(r_)
    tab = pd.DataFrame(rows)
    tab.to_parquet(os.path.join(d, "env_axes_table.parquet"), index=False)
    summ = {"frame": a.frame, "K_at_08": int(rep["K"]), "K_reported_to_floor": K, "K_curve": rep["K_curve"], "gates": rep.get("gates"),
            "provisional": bool(rep.get("provisional", False)),
            "n_capture_suspect": int(tab.capture_suspect.sum()) if att is not None else None,
            "n_capture_content": int(tab.capture_content.sum()) if att is not None else None,
            "extent_badges": tab.extent_badge.value_counts().to_dict() if ext is not None else None,
            "family_tags": tab.family_tag.value_counts().to_dict() if fam is not None else None,
            "n_seasonal": int(tab.seasonal.fillna(False).sum()) if att is not None else None,
            "n_source_bound": int(tab.source_bound.fillna(False).sum()) if att is not None else None,
            "environment_axes": int(((~tab.capture_suspect.fillna(False)) & (~tab.capture_content.fillna(False))
                                     & (~tab.source_bound.fillna(False))).sum()) if att is not None else None,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(summ, open(os.path.join(d, "env_axes_report.json"), "w"), indent=1, default=float)
    lines = [f"# {a.frame} legible environment axes — report", f"\n{json.dumps(summ, default=float)}",
             "\n| axis | bar | gate | family | apparatus R² | season R² | src r_min | env share | extent | f | range km | + terms | − terms |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def fmt(x, spec):
        return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)
    for r_ in rows:
        r2a = att.r2_apparatus[r_["axis"]] if att is not None and "r2_apparatus" in att else r_["r2_within"]
        r2s = att.r2_season[r_["axis"]] if att is not None and "r2_season" in att else None
        lines.append("| %d | %s | %s | %s | %s%s | %s%s | %s%s | %s%s | %s | %s | %s | %s | %s |" % (
            r_["axis"], fmt(r_["bar"], ".2f"), r_["binding_gate"], r_["family_tag"],
            fmt(None if r2a is None else float(r2a), ".2f"), " ⚑" if r_["capture_suspect"] else "",
            fmt(None if r2s is None else float(r2s), ".2f"), " ❄" if r_["seasonal"] else "",
            fmt(r_["r_min_within_source"], ".2f"), " ⚑" if r_["source_bound"] else "",
            fmt(r_["env_share"], ".2f"), " ⚑" if r_["capture_content"] else "",
            r_["extent_badge"] or "", fmt(r_["f_lv"], ".2f"), fmt(r_["range_km"], ".1f"),
            r_["pos_terms"], r_["neg_terms"]))
    open(os.path.join(d, "env_axes_report.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE report {a.frame}: {summ}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "gather-vitl", "bootstrap-f3", "derive", "attribute",
                                    "extent", "names", "report"])
    ap.add_argument("--frame", choices=list(FRAMES), default="F3")
    ap.add_argument("--max-k", type=int, default=MAX_K)
    ap.add_argument("--recompute-terms", action="store_true")
    ap.add_argument("--field", choices=["cls_raw", "global"], default="cls_raw")
    a = ap.parse_args()
    return {"battery": lambda a: run_battery(), "gather-vitl": cmd_gather_vitl,
            "bootstrap-f3": cmd_bootstrap_f3,
            "derive": cmd_derive, "attribute": cmd_attribute, "extent": cmd_extent,
            "names": cmd_names, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
