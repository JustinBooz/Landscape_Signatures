"""
Image-QC instrument for the VLM characterization (2026-07-02).
==============================================================
The v1 labels were contaminated by capture artifacts: axis08's +pole was named
"Abstraction" from low-quality tunnel/corrupt frames, axis15's +pole "Natural
Openness" from poorly cropped Apple cubemap faces, and tunnel-interior
communities carried landscape-style names. This module measures per-image
quality, learns an embedding-space artifact field over ALL 7.2M rows, and
annotates axes/communities/archetypes with artifact composition.

CONTRACT (spec-conformant):
- Exclusion happens ONLY at sampling, and ONLY for constructed-extreme kinds
  (MCCA poles / ICA poles / AA archetypes). Communities and modes are NEVER
  filtered — they are flagged/badged (a 90%-tunnel community must be described
  honestly as one). Captioning handling never varies by quality (the
  consistency contract; sharpness stays an audited covariate).
- Precision-first: the classifier threshold tau is picked at held-out
  precision >= 0.98 so genuine-but-dark scenes are almost never excluded; a
  dark-forest guard set (axis02+ "Forest enclosure" members) is held in the
  negatives to keep them in-distribution.

Subcommands (CPU-only; thread-capped by the caller):
  selftest    synthetic images: dark-junk/seam/flat must flag; textured-dark must pass
  metrics     per cached jpg -> outputs/qc/archetype_qc.parquet (resumable, additive)
  montages    audit grids -> outputs/qc/montages/ (--mode metric before training,
              --mode model after score-full)
  train       logistic regression on embeddings; tau @ precision>=0.98 ->
              outputs/qc/qc_lr_model.npz (+ gates: recall>=0.5, guard FP<2%)
  score-full  stream all 7.2M -> outputs/qc/qc_artifact_scores.npy (fp16)
  annotate    per-axis band artifact fractions (MCCA 32 + ICA 32; >0.35 =>
              nuisance_flag) into axes.json / axes_extra/ica_qc.json (+ owns
              axes_extra/ica_orientation.json: +pole = heavy tail by skewness);
              per-community fractions x s11b cross-check -> outputs/qc/community_qc.json;
              per-AA-archetype fractions -> outputs/qc/aa_qc.json
  report      outputs/qc/qc_artifact_report.md

Thresholds live in outputs/qc/qc_thresholds.json (defaults written on first
use; pinned after the montage review). Metrics parquet stores RAW metrics only;
rules/flags are always recomputed from the current thresholds.
"""
from __future__ import annotations

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import interp_common  # noqa: E402
from caption_archetypes import center_crop_518  # the identical 518 operation

# Generation-scoped anchor routing (WSF B21/B22): all qc artifacts live in the
# anchor dir; a v2 run must never score/overwrite the registered v1 qc set.
interp_common.require_anchor_variant("qc_archetype_images")
OUT7 = interp_common.anchor_dir()
IMG_DIR = os.path.join(OUT7, "archetype_images")
QC_DIR = os.path.join(OUT7, "qc")
QC_PARQUET = os.path.join(QC_DIR, "archetype_qc.parquet")
THRESHOLDS = os.path.join(QC_DIR, "qc_thresholds.json")
MODEL_NPZ = os.path.join(QC_DIR, "qc_lr_model.npz")
SCORES_NPY = os.path.join(QC_DIR, "qc_artifact_scores.npy")
COMMUNITY_QC = os.path.join(QC_DIR, "community_qc.json")
AA_QC = os.path.join(QC_DIR, "aa_qc.json")
MONTAGE_DIR = os.path.join(QC_DIR, "montages")
REPORT_MD = os.path.join(QC_DIR, "qc_artifact_report.md")

MANIFEST = os.path.join(OUT7, "manifest.parquet")
EMB = os.path.join(OUT7, "embeddings_normed.mmap")
SAMPLES = os.path.join(OUT7, "archetype_samples.parquet")
AXES_JSON = os.path.join(OUT7, "axis_atlas", "axes.json")
AXIS_SCORES = os.path.join(OUT7, "axis_atlas", "axis_scores.parquet")
ICA_SCORES = os.path.join(OUT7, "axes_extra", "axes_extra_scores_full.npy")
ICA_ORIENT = os.path.join(OUT7, "axes_extra", "ica_orientation.json")
ICA_QC = os.path.join(OUT7, "axes_extra", "ica_qc.json")
AA_MIX = os.path.join(OUT7, "archetypes", "archetype_mixture_full.npy")
LEIDEN = interp_common.leiden_ref_path(
    OUT7, interp_common.trio_entry(interp_common.anchor_variant())[2])
S11B = os.path.join(OUT7, "cluster_nuisance_control.parquet")
SEED_PARTS_JSON = os.path.join(QC_DIR, "qc_seed_parts.json")

# N/DIM from the shape sidecar, lazily (selftest must run without data) —
# a hardcoded 7_215_142 would prefix-read a 13.8M v2 mmap silently (WSF B21)
N_ROWS = DIM = None


def _resolve_shape():
    global N_ROWS, DIM
    if N_ROWS is None:
        N_ROWS, DIM, _dt = interp_common.n_rows_dim(OUT7)
    return N_ROWS, DIM
BAND_FRAC = 0.02          # extreme-band fraction (matches the pole sampler)
NUISANCE_BAND_FRAC = 0.35  # band artifact fraction above this => nuisance_flag
SEED = 0

# Known-contaminated v1 pole sets (positives) and clean/guard sets (negatives).
# Montage-verified 2026-07-02: axis08+ = GOOGLE tunnel frames with a corrupt
# magenta cast + banding + rainbow pixel noise (bright and sharp — NOT dark);
# axis15+ = BING Streetside mis-projected composites (huge skewed sky polygon
# + dark padding wedges + slanted seams). Detection is VISUAL, never
# source-gated. Genuine degenerate captures (near-black tunnel interiors,
# alpine whiteouts) are REAL scenes: whiteouts must PASS (the VLM's ILLEGIBLE
# verdict handles uninformative frames); only unrecoverable black is excluded.
#
# GENERATION SCOPE (WSF §2 major): these constants are the *v1* seed sets —
# they name v1 axes on v1 images and are INVALID for v2 (v2 axes are new axes;
# bing is gone). Under *_v2 the seeds MUST come from qc/qc_seed_parts.json,
# written after the HUMAN montage review of the v2 cache (`recalibrate`
# subcommand scaffolds it). Pixel detectors/thresholds remain valid across
# generations; only the LR seed sets are generation-bound.
POS_PARTS = ("axis08+", "axis15+", "axis16-")   # axis16- verified 2026-07-02:
                                                # same bing-composite family
NEG_PARTS = ("axis01+", "axis01-")
GUARD_PARTS = ("axis02+", "axis10+")  # dark-forest + snow-whiteout guards


def seed_part_sets():
    """(pos_parts, neg_parts, guard_parts) for THIS generation.

    v1: the montage-verified constants above (qc_seed_parts.json may override).
    *_v2: qc/qc_seed_parts.json is REQUIRED — the v1 constants are refused
    loudly (human-gated recalibration, WSF qc major)."""
    if os.path.exists(SEED_PARTS_JSON):
        cfg = json.load(open(SEED_PARTS_JSON))
        pos = tuple(cfg.get("pos_parts", ()))
        neg = tuple(cfg.get("neg_parts", ()))
        guard = tuple(cfg.get("guard_parts", ()))
        if not (pos and neg):
            raise SystemExit(
                f"[qc] {SEED_PARTS_JSON} exists but pos_parts/neg_parts are "
                f"empty — finish the HUMAN montage review and fill it in "
                f"before training (see `recalibrate`).")
        return pos, neg, guard
    if interp_common.is_v2():
        raise SystemExit(
            f"[qc] {SEED_PARTS_JSON} missing under LANDSCAPE_VARIANT="
            f"{interp_common.anchor_variant()} — the hardcoded v1 seed parts "
            f"(axis08+/axis15+/axis16-, ...) name V1 axes and are INVALID for "
            f"v2. Run `qc_archetype_images.py recalibrate` to scaffold the "
            f"seed config, review the v2 montages (HUMAN GATE), fill the "
            f"json, then train.")
    return POS_PARTS, NEG_PARTS, GUARD_PARTS

DEFAULT_THRESHOLDS = {
    # informational rules (reported, never excluding on their own)
    "dark_lum_mean": 0.08,      # rule: lum_mean < this
    "dark_frac": 0.85,          # rule: frac_dark > this
    "blur_varlap": 15.0,        # rule: sharpness varlap < this
    "uniform_frac": 0.60,       # rule: fraction of flat 16px blocks > this
    "entropy_bits": 3.0,        # rule: gray entropy < this
    "seam_score": 0.25,         # rule: max column/row step > this (of 1.0)
    "edge_density": 0.010,      # rule: gradient-edge fraction < this
    "min_rules": 2,             # metric_flag: >= this many rules fire
    # excluding artifact modes (probe-calibrated 2026-07-02 on the real seed
    # sets; see qc_artifact_report.md for the separations)
    "magenta_frac": 0.30,       # glitch: unnatural magenta-band share > this
                                #   (bad 0.46-0.69 vs genuine <=0.063 p90)
    "sky_frac": 0.12,           # composite: sky share > this ...
    "sky_bottom_frac": 0.08,    # ... with sky reaching the bottom third
                                #   (bing 0.35 med vs genuine streets ~0) ...
    "dark_flat_maxcomp": 0.035,  # ... and one big flat-dark wedge/blob
                                #   (bing p10 0.04 vs scattered shadows <0.03)
    "black_lum": 0.05,          # black: lum_mean < this ...
    "black_edge": 0.005,        # ... and edge_density < this
    "tau": None,                # classifier threshold; set by `train`
}


def log(m):
    print(f"[qc] {m}", flush=True)


def _ensure_dirs():
    os.makedirs(QC_DIR, exist_ok=True)
    os.makedirs(MONTAGE_DIR, exist_ok=True)


def load_thresholds():
    _ensure_dirs()
    if not os.path.exists(THRESHOLDS):
        json.dump(DEFAULT_THRESHOLDS, open(THRESHOLDS, "w"), indent=2)
        log(f"wrote default thresholds -> {THRESHOLDS} (pin after montage review)")
    thr = dict(DEFAULT_THRESHOLDS)
    thr.update(json.load(open(THRESHOLDS)))
    return thr


# ------------------------------ metrics ------------------------------------ #
def crop_metrics(pil518):
    """Raw quality metrics on the 518 center-crop (the exact pixels the VLMs
    and backbones see). Returns plain floats; no thresholds applied here."""
    rgb = np.asarray(pil518.convert("RGB"), np.float32)
    g = rgb.mean(axis=2)                                   # gray [0,255]
    lum_mean = float(g.mean() / 255.0)
    frac_dark = float((g < 0.12 * 255).mean())
    lap = (-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0)
           + np.roll(g, 1, 1) + np.roll(g, -1, 1))
    varlap = float(lap.var())
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    sat_mean = float(sat.mean())
    hist, _ = np.histogram(g, bins=256, range=(0, 255))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    gray_entropy = float(-(p * np.log2(p)).sum())
    B = 16
    H, W = g.shape
    gh, gw = H // B, W // B
    blocks = g[:gh * B, :gw * B].reshape(gh, B, gw, B).std(axis=(1, 3))
    uniform_frac = float((blocks < 2.0).mean())
    gy, gx = np.gradient(g)
    edge_density = float((np.hypot(gx, gy) > 10.0).mean())
    col = g.mean(axis=0) / 255.0
    row = g.mean(axis=1) / 255.0
    seam_score = float(max(np.abs(np.diff(col)).max(),
                           np.abs(np.diff(row)).max()))
    # GLITCH signature (probe-verified on the axis08+ google tunnel frames):
    # fraction of saturated pixels in the UNNATURAL magenta/purple hue band —
    # 0.46-0.69 on the glitch set vs <=0.063 (p90) on every genuine set,
    # including all-green forest walls. Hue is opponent-space:
    # 0=red, 120=green, 240=blue, ~300=magenta.
    R, G, Bc = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (G - Bc), 2 * R - G - Bc)) % 360
    hmask = (sat > 0.15) & (g > 12) & (g < 250)
    magenta_frac = float(((hue >= 270) & (hue <= 345) & hmask).mean())
    if hmask.sum() > 500:
        hh, _ = np.histogram(hue[hmask], bins=36, range=(0, 360))
        hp = hh / max(hh.sum(), 1)
        cast_frac = float(hp.max())                            # informational
        hp = hp[hp > 0]
        hue_entropy = float(-(hp * np.log2(hp)).sum())
    else:
        cast_frac, hue_entropy = 0.0, 5.0
    # COMPOSITE / OCCLUDER signature (montage-verified on axis15+/axis16-
    # bing paste-ups + ski-mount blobs): sky-like content reaching the BOTTOM
    # of the frame (genuine street scenes keep sky at the top) co-occurring
    # with ONE LARGE flat-dark component (padding wedge / equipment blob —
    # scattered genuine shadows stay small and sky-free at the bottom).
    sky = (((Bc > R + 8) & (Bc > G + 4) & (g > 90))
           | ((g > 200) & (sat < 0.15)))
    sky_frac = float(sky.mean())
    sky_bottom_frac = float(sky[int(sky.shape[0] * 2 / 3):, :].mean())
    B8 = 8
    H8, W8 = (g.shape[0] // B8) * B8, (g.shape[1] // B8) * B8
    gb = g[:H8, :W8].reshape(H8 // B8, B8, W8 // B8, B8)
    bstd = gb.std(axis=(1, 3))
    bmean = gb.mean(axis=(1, 3))
    dfg = (bmean < 35) & (bstd < 3.0)
    dark_flat_frac = float(dfg.mean())
    if dfg.any():
        from scipy.ndimage import label as _cclabel
        lab, k = _cclabel(dfg)
        dark_flat_maxcomp = float(np.bincount(lab.ravel())[1:].max()
                                  / lab.size)
    else:
        dark_flat_maxcomp = 0.0
    return dict(lum_mean=lum_mean, frac_dark=frac_dark, varlap=varlap,
                sat_mean=sat_mean, gray_entropy=gray_entropy,
                uniform_frac=uniform_frac, edge_density=edge_density,
                seam_score=seam_score, magenta_frac=magenta_frac,
                cast_frac=cast_frac, hue_entropy=hue_entropy,
                sky_frac=sky_frac, sky_bottom_frac=sky_bottom_frac,
                dark_flat_frac=dark_flat_frac,
                dark_flat_maxcomp=dark_flat_maxcomp)


RULE_NAMES = ("dark", "blur", "uniform", "entropy", "seam", "edge")


def rule_matrix(df, thr):
    """(n, 6) bool rule hits from RAW metrics + current thresholds."""
    dark = ((df.lum_mean < thr["dark_lum_mean"])
            | (df.frac_dark > thr["dark_frac"]))
    return np.stack([
        dark.to_numpy(),
        (df.varlap < thr["blur_varlap"]).to_numpy(),
        (df.uniform_frac > thr["uniform_frac"]).to_numpy(),
        (df.gray_entropy < thr["entropy_bits"]).to_numpy(),
        (df.seam_score > thr["seam_score"]).to_numpy(),
        (df.edge_density < thr["edge_density"]).to_numpy(),
    ], axis=1)


def apply_rules(df, thr):
    """Adds flag columns (computed, never stored — thresholds are the single
    knob). qc_fail = the montage-verified ARTIFACT modes only:
      glitch    corrupt color cast + banding/noise (axis08+ google tunnels)
      composite mis-projected cubemap paste: big sky + dark voids (axis15+ bing)
      black     unrecoverably black frame (nothing visible)
    The generic capture rules (dark/blur/uniform/...) stay INFORMATIONAL
    (n_rules/metric_flag) — genuine whiteouts and dark scenes must pass."""
    R = rule_matrix(df, thr)
    df = df.copy()
    df["n_rules"] = R.sum(axis=1)
    df["rules"] = [",".join(n for n, h in zip(RULE_NAMES, r) if h) for r in R]
    df["metric_flag"] = df.n_rules >= int(thr["min_rules"])
    df["glitch_flag"] = df.magenta_frac > thr["magenta_frac"]
    df["composite_flag"] = ((df.sky_frac > thr["sky_frac"])
                            & (df.sky_bottom_frac > thr["sky_bottom_frac"])
                            & (df.dark_flat_maxcomp
                               > thr["dark_flat_maxcomp"]))
    df["black_flag"] = ((df.lum_mean < thr["black_lum"])
                        & (df.edge_density < thr["black_edge"]))
    df["qc_fail"] = df.glitch_flag | df.composite_flag | df.black_flag
    return df


def _metric_one(args):
    gid, path = args
    from PIL import Image
    try:
        m = crop_metrics(center_crop_518(Image.open(path).convert("RGB")))
        m["gid"] = gid
        return m
    except Exception as e:
        return {"gid": gid, "error": str(e)[:120]}


def cmd_metrics(a):
    from concurrent.futures import ThreadPoolExecutor
    _ensure_dirs()
    have = pd.read_parquet(QC_PARQUET) if os.path.exists(QC_PARQUET) else None
    done = set(have.gid.astype(np.int64)) if have is not None else set()
    jobs = []
    for p in glob.glob(os.path.join(IMG_DIR, "*.jpg")):
        stem = os.path.basename(p)[:-4]
        if stem.endswith("_pair") or not stem.isdigit():
            continue
        gid = int(stem)
        if gid not in done:
            jobs.append((gid, p))
    if a.limit:
        jobs = jobs[:a.limit]
    log(f"metrics: {len(done):,} cached, {len(jobs):,} new jpgs to measure")
    rows = []
    if jobs:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, m in enumerate(ex.map(_metric_one, jobs)):
                if "error" in m:
                    log(f"  gid {m['gid']}: {m['error']}")
                    continue
                rows.append(m)
                if (i + 1) % 2000 == 0:
                    log(f"  metrics {i + 1}/{len(jobs)}")
    new = pd.DataFrame(rows)
    if not new.empty:
        man = pd.read_parquet(
            MANIFEST, columns=["source_dataset", "source", "image_type"])
        gid_arr = new.gid.to_numpy(np.int64)
        new["source_dataset"] = man.source_dataset.to_numpy()[gid_arr]
        new["source"] = man.source.to_numpy()[gid_arr]
        new["image_type"] = man.image_type.to_numpy()[gid_arr]
        out = pd.concat([have, new], ignore_index=True) if have is not None else new
    else:
        out = have if have is not None else pd.DataFrame()
    if out.empty:
        log("metrics: nothing measured (no cached jpgs?)")
        return
    tmp = QC_PARQUET + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, QC_PARQUET)
    thr = load_thresholds()
    flg = apply_rules(out, thr)
    log(f"metrics: {len(out):,} rows -> {QC_PARQUET} | glitch "
        f"{int(flg.glitch_flag.sum()):,}, composite "
        f"{int(flg.composite_flag.sum()):,}, black "
        f"{int(flg.black_flag.sum()):,} => qc_fail "
        f"{int(flg.qc_fail.sum()):,} (metric_flag informational "
        f"{int(flg.metric_flag.sum()):,})")


# ------------------------------ seed sets ---------------------------------- #
def seed_gids(qc):
    """(pos, neg, guard) gid arrays from the v1 pole sets + metric consensus.
    Uses whichever samples parquet is live (axis poles 1-16 are identical
    across the Jun-15 rebuild and the v1 set)."""
    sp = SAMPLES if os.path.exists(SAMPLES) else os.path.join(
        OUT7, "archetype_samples.persistence36.bak.parquet")
    s = pd.read_parquet(sp, columns=["archetype_id", "global_index", "frame"])
    s = s[s.frame == "7b"]
    by = {aid: g.global_index.to_numpy(np.int64)
          for aid, g in s.groupby("archetype_id")}
    have = set(qc.gid.astype(np.int64))
    pos_parts, neg_parts, guard_parts = seed_part_sets()
    pick = lambda parts: np.array(sorted(
        {g for p in parts for g in by.get(p, []) if g in have}), np.int64)
    pos_seed = pick(pos_parts)
    thr = load_thresholds()
    flg = apply_rules(qc, thr)
    pos_metric = flg.loc[flg.qc_fail, "gid"].to_numpy(np.int64)
    pos = np.unique(np.concatenate([pos_seed, pos_metric]))
    guard = pick(guard_parts)
    clean = flg.loc[~flg.qc_fail & (flg.n_rules == 0),
                    "gid"].to_numpy(np.int64)
    rng = np.random.default_rng(SEED)
    rand_clean = rng.choice(clean, min(4000, len(clean)), replace=False)
    neg = np.unique(np.concatenate([pick(neg_parts), guard, rand_clean]))
    # a bad-pole member the rules missed is still contaminated — keep every
    # pos-part member out of the negative pool, flagged or not
    neg = np.setdiff1d(neg, np.concatenate([pos, pick(pos_parts)]))
    guard = np.setdiff1d(guard, pos)
    log(f"seeds: pos {len(pos):,} (pole-seed {len(pos_seed):,} + metric "
        f"{len(pos_metric):,}), neg {len(neg):,} (guard {len(guard):,})")
    return pos, neg, guard


def _emb_rows(gids):
    _resolve_shape()
    mm = interp_common.open_normed_mmap(OUT7)
    return np.asarray(mm[np.sort(gids)], np.float32), np.sort(gids)


# ------------------------------ train -------------------------------------- #
def cmd_train(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    qc = pd.read_parquet(QC_PARQUET)
    pos, neg, guard = seed_gids(qc)
    gids = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    X, sorted_gids = _emb_rows(gids)
    order = np.argsort(gids)
    y = y[order]                                  # align y with sorted rows
    guard_mask = np.isin(sorted_gids, guard)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(y))
    n_te = max(200, int(0.2 * len(y)))
    te, tr = idx[:n_te], idx[n_te:]
    clf = LogisticRegression(C=1.0, max_iter=3000)
    clf.fit(X[tr], y[tr])
    p_te = clf.predict_proba(X[te])[:, 1]
    auc = float(roc_auc_score(y[te], p_te))
    # precision-first tau sweep on held-out
    ths = np.unique(np.round(p_te, 4))
    tau, prec_at, rec_at = None, None, None
    for t in ths:
        pred = p_te >= t
        tp = int((pred & (y[te] == 1)).sum())
        fp = int((pred & (y[te] == 0)).sum())
        fn = int((~pred & (y[te] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        if prec >= 0.98:
            tau, prec_at, rec_at = float(t), float(prec), float(rec)
            break
    p_guard = clf.predict_proba(X[guard_mask])[:, 1] if guard_mask.any() else np.array([])
    guard_fp = float((p_guard >= (tau or 1.0)).mean()) if len(p_guard) else 0.0
    ok = (tau is not None) and (rec_at or 0) >= 0.5 and guard_fp < 0.02
    log(f"train: n={len(y):,} (pos {int(y.sum()):,}) AUC {auc:.4f} | "
        f"tau {tau} -> precision {prec_at} recall {rec_at} | "
        f"dark-forest guard FP {guard_fp:.4f} | {'PASS' if ok else 'FAIL'}")
    np.savez(MODEL_NPZ, w=clf.coef_[0].astype(np.float32),
             b=np.float32(clf.intercept_[0]),
             tau=np.float32(tau if tau is not None else np.nan),
             auc=np.float32(auc),
             precision=np.float32(prec_at or np.nan),
             recall=np.float32(rec_at or np.nan),
             guard_fp=np.float32(guard_fp),
             n_pos=np.int64(y.sum()), n_neg=np.int64((y == 0).sum()))
    thr = load_thresholds()
    thr["tau"] = tau
    json.dump(thr, open(THRESHOLDS, "w"), indent=2)
    if not ok:
        sys.exit(1)


# ------------------------------ recalibrate -------------------------------- #
def cmd_recalibrate(a):
    """v2 QC re-calibration scaffolding (WSF qc major; human-gated).

    Flow: metrics + montages on the fresh generation cache -> HUMAN montage
    review picks the seed parts -> fill qc/qc_seed_parts.json -> this command
    re-runs `train` with those seeds (precision>=0.98 + guard-FP<2% gates
    unchanged). Pixel-detector thresholds stay pinned (they are
    generation-valid); ONLY the LR seed sets are re-picked."""
    _ensure_dirs()
    if not os.path.exists(SEED_PARTS_JSON):
        json.dump({
            "_instructions": (
                "HUMAN GATE: review the montages under qc/montages/ for THIS "
                "generation's cache, then fill pos_parts (montage-verified "
                "contaminated pole/archetype ids), neg_parts (verified-clean "
                "poles) and guard_parts (genuine-but-extreme guard sets, e.g. "
                "dark forest / whiteout). Then re-run `recalibrate`."),
            "generation": interp_common.generation(),
            "pos_parts": [], "neg_parts": [], "guard_parts": []},
            open(SEED_PARTS_JSON, "w"), indent=2)
        raise SystemExit(
            f"[qc] scaffolded {SEED_PARTS_JSON} — run `metrics` + `montages "
            f"--mode metric` first if not done, complete the HUMAN montage "
            f"review, fill the seed parts, then re-run `recalibrate`.")
    seed_part_sets()          # validates the json (raises when unfilled)
    log(f"recalibrate: seed config OK ({SEED_PARTS_JSON}) — training LR on "
        f"the {interp_common.generation()} embeddings (gates unchanged)")
    cmd_train(a)


# ------------------------------ score-full --------------------------------- #
def cmd_score_full(a):
    _resolve_shape()
    d = np.load(MODEL_NPZ)
    w, b = d["w"].astype(np.float32), float(d["b"])
    if len(d["w"]) != DIM:
        raise SystemExit(f"score-full: LR weight dim {len(d['w'])} != mmap dim "
                         f"{DIM} — model trained on a different generation?")
    mm = interp_common.open_normed_mmap(OUT7)
    out = np.lib.format.open_memmap(SCORES_NPY, mode="w+", dtype=np.float16,
                                    shape=(N_ROWS,))
    CH = 100_000
    for s in range(0, N_ROWS, CH):
        e = min(s + CH, N_ROWS)
        z = np.clip(np.asarray(mm[s:e], np.float32) @ w + b, -30, 30)
        out[s:e] = (1.0 / (1.0 + np.exp(-z))).astype(np.float16)
        if (s // CH) % 5 == 0:
            log(f"score-full: {e:,}/{N_ROWS:,}")
    out.flush()
    p = np.asarray(out, np.float32)
    tau = float(np.load(MODEL_NPZ)["tau"])
    log(f"score-full: wrote {SCORES_NPY} | mean {p.mean():.4f}, "
        f"frac>=tau({tau:.3f}) {float((p >= tau).mean()):.4f}")


# ------------------------------ annotate ----------------------------------- #
def _band_frac(scores_col, p, tau, sign):
    v = scores_col * sign
    thr = np.quantile(v, 1.0 - BAND_FRAC)
    band = v >= thr
    return float((p[band] >= tau).mean()), int(band.sum())


def cmd_annotate(a):
    # GENERATION ASSERT (WSF qc major): every full-corpus artifact consumed
    # here must have exactly this generation's row count — a v1 leftover
    # (7.2M) inside a v2 dir would silently mis-annotate.
    _resolve_shape()
    p = np.asarray(np.load(SCORES_NPY, mmap_mode="r"), np.float32)
    if len(p) != N_ROWS:
        raise SystemExit(f"annotate: qc_artifact_scores rows {len(p):,} != "
                         f"corpus N {N_ROWS:,} — stale/foreign-generation "
                         f"scores; re-run score-full")
    tau = float(np.load(MODEL_NPZ)["tau"])
    # MCCA axes: aligned rows -> map p through global_index_7b
    ax = pd.read_parquet(AXIS_SCORES)
    gi = ax["global_index_7b"].to_numpy(np.int64)
    p_al = p[gi]
    axes_meta = json.load(open(AXES_JSON))
    for i, rec in enumerate(axes_meta["axes"]):
        col = ax[f"axis_{i + 1:02d}"].to_numpy(np.float32)
        fp_, _ = _band_frac(col, p_al, tau, +1)
        fm_, _ = _band_frac(col, p_al, tau, -1)
        rec["qc"] = {"plus_artifact_frac": round(fp_, 4),
                     "minus_artifact_frac": round(fm_, 4),
                     "nuisance_flag": bool(max(fp_, fm_) > NUISANCE_BAND_FRAC)}
    json.dump(axes_meta, open(AXES_JSON, "w"), indent=2, default=str)
    nfl = sum(1 for r in axes_meta["axes"] if r["qc"]["nuisance_flag"])
    log(f"annotate: MCCA axes qc written ({nfl} nuisance-flagged)")

    # ICA axes: positional scores; orientation = heavy tail (skewness) is +pole
    ica = np.load(ICA_SCORES, mmap_mode="r")
    orient, ica_qc = {}, {}
    for k in range(ica.shape[1]):
        col = np.asarray(ica[:, k], np.float32)
        mu, sd = col.mean(), col.std() + 1e-9
        skew = float(((col - mu) ** 3).mean() / sd ** 3)
        sgn = 1 if skew >= 0 else -1
        orient[f"ica{k + 1:02d}"] = {"sign": sgn, "skewness": round(skew, 4)}
        fp_, _ = _band_frac(col, p, tau, +sgn)
        fm_, _ = _band_frac(col, p, tau, -sgn)
        ica_qc[f"ica{k + 1:02d}"] = {
            "plus_artifact_frac": round(fp_, 4),
            "minus_artifact_frac": round(fm_, 4),
            "nuisance_flag": bool(max(fp_, fm_) > NUISANCE_BAND_FRAC)}
    json.dump(orient, open(ICA_ORIENT, "w"), indent=2)
    json.dump(ica_qc, open(ICA_QC, "w"), indent=2)
    nfl = sum(1 for r in ica_qc.values() if r["nuisance_flag"])
    log(f"annotate: ICA orientation + qc written ({nfl} nuisance-flagged)")

    # Communities: flagged, never filtered
    lab = np.load(LEIDEN)
    if len(lab) != N_ROWS:
        raise SystemExit(f"annotate: leiden rows {len(lab):,} != corpus N "
                         f"{N_ROWS:,} — foreign-generation labels")
    s11b = None
    if os.path.exists(S11B):
        try:
            t = pd.read_parquet(S11B)
            cid_col = next((c for c in ("cluster_id", "cluster", "cid")
                            if c in t.columns), None)
            nui_col = next((c for c in t.columns if "nuisance" in c.lower()
                            and t[c].dtype == bool), None)
            if cid_col and nui_col:
                s11b = dict(zip(t[cid_col].astype(int), t[nui_col].astype(bool)))
        except Exception as e:
            log(f"annotate: s11b read failed ({e}) — cross-check skipped")
    comm = {}
    for cid in np.unique(lab):
        if cid < 0:
            continue
        m = lab == cid
        frac = float((p[m] >= tau).mean())
        comm[str(int(cid))] = {
            "n": int(m.sum()), "artifact_frac": round(frac, 4),
            "artifact_community": bool(frac > 0.5),
            "suspect": bool(0.25 < frac <= 0.5),
            "s11b_nuisance": (bool(s11b[int(cid)])
                              if s11b and int(cid) in s11b else None)}
    json.dump(comm, open(COMMUNITY_QC, "w"), indent=2)
    n_art = sum(1 for v in comm.values() if v["artifact_community"])
    n_sus = sum(1 for v in comm.values() if v["suspect"])
    log(f"annotate: {len(comm)} communities -> {COMMUNITY_QC} "
        f"({n_art} artifact, {n_sus} suspect)")

    # AA archetypes (audit for the sampler prefilter)
    if os.path.exists(AA_MIX):
        mix = np.load(AA_MIX, mmap_mode="r")
        aa = {}
        for k in range(mix.shape[1]):
            col = np.asarray(mix[:, k], np.float32)
            frac, nb = _band_frac(col, p, tau, +1)
            aa[f"aa{k:02d}"] = {"band_artifact_frac": round(frac, 4),
                                "band_n": nb}
        json.dump(aa, open(AA_QC, "w"), indent=2)
        log(f"annotate: {len(aa)} AA archetypes -> {AA_QC}")


# --------------------------- lens distortion -------------------------------- #
# Reprojection/lens bow audit (2026-07-03): panorama-derived crops (google /
# bing / apple) can carry systematic barrel/perspective bow — curved verticals
# near the frame edges — which extreme-band sampling could amplify into fake
# "warped" poles and VLMs can misread as scene content. MEASURE it per image
# (edge-chain sagitta/chord), audit per SOURCE and per PART; exclusion only if
# a pole proves lens-driven (same philosophy as the artifact rules).
DIST_PARQUET = os.path.join(QC_DIR, "distortion.parquet")
DIST_REPORT = os.path.join(QC_DIR, "distortion_report.md")
MIN_CHORD = 80.0          # px: chains shorter than this carry no bow signal
BOW_TOP_DECILE = None     # filled by the report from the empirical distribution


def bow_metrics(pil518):
    """Line-bow measurement on the 518 crop: connected components of the
    Canny edge map that are LONG (major-axis span >= MIN_CHORD) and
    QUASI-LINEAR (PCA minor/major spread < 0.25 — straight or gently bowed;
    blobs and crossings are rejected) get a bow = max perpendicular deviation
    from the chord between their extreme points / chord length. Aggregates:
    chord-weighted median/p90 bow, count, and the edge-vs-center ratio
    (barrel bows the frame PERIPHERY; genuine curved geometry has no such
    radial pattern)."""
    import cv2
    g = np.asarray(pil518.convert("L"), np.uint8)
    edges = cv2.Canny(g, 60, 160)
    n_lab, labels = cv2.connectedComponents((edges > 0).astype(np.uint8),
                                            connectivity=8)
    W = g.shape[1]
    ys, xs = np.nonzero(labels)
    labs = labels[ys, xs]
    order = np.argsort(labs, kind="stable")
    ys, xs, labs = ys[order], xs[order], labs[order]
    bounds = np.searchsorted(labs, np.arange(1, n_lab + 1))
    bows, chords, mids = [], [], []
    for i in range(1, n_lab):
        s, e = bounds[i - 1], bounds[i]
        if e - s < MIN_CHORD:
            continue
        pts = np.stack([xs[s:e], ys[s:e]], 1).astype(np.float64)
        mu = pts.mean(0)
        X = pts - mu
        cov = (X.T @ X) / len(X)
        evals, evecs = np.linalg.eigh(cov)          # ascending
        lam2, lam1 = float(evals[0]), float(evals[1])
        if lam1 <= 0 or np.sqrt(max(lam2, 0) / lam1) > 0.25:
            continue                                # blob / crossing — not a line
        major = evecs[:, 1]
        proj = X @ major
        p0 = pts[int(np.argmin(proj))]
        p1 = pts[int(np.argmax(proj))]
        d = p1 - p0
        chord = float(np.hypot(*d))
        if chord < MIN_CHORD:
            continue
        n = np.array([-d[1], d[0]]) / (chord + 1e-9)
        dev = np.abs((pts - p0) @ n)
        bows.append(float(dev.max()) / chord)
        chords.append(chord)
        mids.append(float(pts[:, 0].mean()))        # x of chain centroid
    if not bows:
        return dict(n_lines=0, bow_p50=np.nan, bow_p90=np.nan,
                    bow_edge_p50=np.nan, bow_center_p50=np.nan,
                    bow_edge_ratio=np.nan)
    bows = np.array(bows); chords = np.array(chords); mids = np.array(mids)
    order = np.argsort(bows)
    cw = np.cumsum(chords[order]) / chords.sum()      # chord-weighted quantiles
    q = lambda p: float(bows[order][np.searchsorted(cw, p)])
    edge_m = (mids < W / 3) | (mids > 2 * W / 3)
    med = lambda m: float(np.median(bows[m])) if m.any() else np.nan
    be, bc = med(edge_m), med(~edge_m)
    return dict(n_lines=int(len(bows)), bow_p50=q(0.5), bow_p90=q(0.9),
                bow_edge_p50=be, bow_center_p50=bc,
                bow_edge_ratio=float((be + 1e-4) / (bc + 1e-4))
                if np.isfinite(be) and np.isfinite(bc) else np.nan)


def _bow_one(args):
    gid, path = args
    from PIL import Image
    try:
        m = bow_metrics(center_crop_518(Image.open(path).convert("RGB")))
        m["gid"] = gid
        return m
    except Exception as e:
        return {"gid": gid, "error": str(e)[:120]}


def cmd_distortion(a):
    from concurrent.futures import ThreadPoolExecutor
    _ensure_dirs()
    have = pd.read_parquet(DIST_PARQUET) if os.path.exists(DIST_PARQUET) else None
    done = set(have.gid.astype(np.int64)) if have is not None else set()
    jobs = []
    for p in glob.glob(os.path.join(IMG_DIR, "*.jpg")):
        stem = os.path.basename(p)[:-4]
        if stem.endswith("_pair") or not stem.isdigit():
            continue
        gid = int(stem)
        if gid not in done:
            jobs.append((gid, p))
    if a.limit:
        jobs = jobs[:a.limit]
    log(f"distortion: {len(done):,} cached, {len(jobs):,} new")
    rows = []
    if jobs:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, m in enumerate(ex.map(_bow_one, jobs)):
                if "error" in m:
                    continue
                rows.append(m)
                if (i + 1) % 4000 == 0:
                    log(f"  distortion {i + 1}/{len(jobs)}")
    new = pd.DataFrame(rows)
    out = (pd.concat([have, new], ignore_index=True)
           if have is not None and not new.empty else
           (new if have is None else have))
    if out is None or out.empty:
        log("distortion: nothing measured")
        return
    tmp = DIST_PARQUET + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, DIST_PARQUET)
    log(f"distortion: {len(out):,} rows -> {DIST_PARQUET}")


def cmd_distortion_report(a):
    _ensure_dirs()
    d = pd.read_parquet(DIST_PARQUET)
    man = pd.read_parquet(MANIFEST, columns=["source", "source_dataset"])
    gid = d.gid.to_numpy(np.int64)
    d["source"] = man.source.to_numpy()[gid]
    fin = d[np.isfinite(d.bow_p90) & (d.n_lines >= 3)].copy()
    thr_hi = float(np.nanquantile(fin.bow_p90, 0.9))
    lines = ["# Lens-distortion (line-bow) audit", "",
             f"measured: {len(d):,} images ({len(fin):,} with >=3 usable "
             f"edge chains) · top-decile bow_p90 threshold {thr_hi:.4f}", "",
             "## Per source (bow_p90 quantiles / edge-vs-center ratio p50 / "
             "% in global top decile)", ""]
    for src, g in fin.groupby("source"):
        q = np.nanquantile(g.bow_p90, [0.5, 0.9])
        er = float(np.nanmedian(g.bow_edge_ratio))
        hi = float((g.bow_p90 > thr_hi).mean())
        lines += [f"- **{src}** (n={len(g):,}): p50 {q[0]:.4f} · p90 "
                  f"{q[1]:.4f} · edge/center {er:.2f} · top-decile {hi:.1%}"]
    # per-part composition (caption_set rows)
    sp = pd.read_parquet(SAMPLES)
    if "caption_set" in sp.columns:
        sp = sp[sp.caption_set]
    bow_map = dict(zip(fin.gid.astype(np.int64), fin.bow_p90))
    part_rows = []
    for aid, g in sp.groupby("archetype_id"):
        vals = np.array([bow_map.get(int(x), np.nan) for x in g.global_index])
        vals = vals[np.isfinite(vals)]
        if len(vals) < 10:
            continue
        part_rows.append((str(aid), str(g.kind.iloc[0]), len(vals),
                          float(np.median(vals)),
                          float((vals > thr_hi).mean())))
    part_rows.sort(key=lambda r: -r[4])
    lines += ["", "## Parts most loaded on high-bow frames "
              "(top 20; frac = members in the global top decile)", ""]
    for aid, kind, n, med, frac in part_rows[:20]:
        lines += [f"- `{aid}` ({kind}, n={n}): median bow {med:.4f}, "
                  f"top-decile frac {frac:.1%}"]
    lens_flag = [r for r in part_rows if r[4] > 0.35]
    lines += ["", f"**Parts with >35% top-decile members (lens-suspect): "
              f"{[r[0] for r in lens_flag] or 'none'}**", ""]
    json.dump({"thr_top_decile": thr_hi,
               "lens_suspect_parts": [r[0] for r in lens_flag],
               "per_part": [dict(zip(("part", "kind", "n", "median_bow",
                                      "top_decile_frac"), r))
                            for r in part_rows]},
              open(os.path.join(QC_DIR, "distortion_parts.json"), "w"), indent=1)
    with open(DIST_REPORT, "w") as f:
        f.write("\n".join(lines))
    log(f"wrote {DIST_REPORT} (+distortion_parts.json); lens-suspect parts: "
        f"{[r[0] for r in lens_flag] or 'none'}")
    # montages: most-bowed per source
    rng = np.random.default_rng(SEED)
    for src, g in fin.groupby("source"):
        top = g.sort_values("bow_p90", ascending=False).head(36)
        _montage(top.gid.astype(np.int64),
                 os.path.join(MONTAGE_DIR, f"bow_top_{src}.jpg"),
                 caption_fn=lambda gid, bm=dict(zip(g.gid.astype(np.int64),
                                                    g.bow_p90)):
                 f"bow={bm.get(int(gid), 0):.3f}")
    log(f"montages: bow_top_<source>.jpg -> {MONTAGE_DIR}")


def _selftest_distortion():
    """Known-answer: a straight grid must read ~zero bow; the same grid under
    a synthetic barrel warp must read high bow with an elevated edge/center
    ratio."""
    from PIL import Image
    from scipy.ndimage import map_coordinates
    size = 600
    # parallel verticals only (non-crossing — crossings merge into one
    # component and are correctly rejected by the linearity filter)
    grid = np.full((size, size), 255.0)
    for k in range(40, size, 60):
        grid[:, k - 1:k + 1] = 30
    straight = bow_metrics(Image.fromarray(
        np.stack([grid] * 3, -1).astype(np.uint8)))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = cy = (size - 1) / 2
    xn, yn = (xx - cx) / cx, (yy - cy) / cy
    r2 = xn ** 2 + yn ** 2
    k1 = 0.18
    xs, ys = cx + xn * (1 + k1 * r2) * cx, cy + yn * (1 + k1 * r2) * cy
    warped = map_coordinates(grid, [ys, xs], order=1, mode="nearest")
    bar = bow_metrics(Image.fromarray(
        np.stack([warped] * 3, -1).astype(np.uint8)))
    assert straight["n_lines"] >= 8 and straight["bow_p90"] < 0.006, \
        f"straight grid reads bowed: {straight}"
    assert bar["bow_p90"] > 0.015, f"barrel warp missed: {bar}"
    assert bar["bow_edge_ratio"] > 1.5, \
        f"edge/center signature missed: {bar}"
    log(f"distortion selftest PASS: straight p90 {straight['bow_p90']:.4f} vs "
        f"barrel p90 {bar['bow_p90']:.4f} (edge/center {bar['bow_edge_ratio']:.1f})")


# ------------------------------ montages ----------------------------------- #
def _montage(gids, path, caption_fn=None, cols=8, thumb=160):
    from PIL import Image, ImageDraw
    tiles = []
    for gid in gids:
        jp = os.path.join(IMG_DIR, f"{int(gid)}.jpg")
        if not os.path.exists(jp):
            continue
        try:
            im = center_crop_518(Image.open(jp).convert("RGB")).resize(
                (thumb, thumb))
        except Exception:
            continue
        if caption_fn:
            d = ImageDraw.Draw(im)
            txt = caption_fn(int(gid))
            d.rectangle([0, thumb - 14, thumb, thumb], fill=(0, 0, 0))
            d.text((2, thumb - 13), txt, fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return False
    rows = (len(tiles) + cols - 1) // cols
    from PIL import Image as I
    grid = I.new("RGB", (cols * thumb, rows * thumb), (24, 24, 24))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * thumb, (i // cols) * thumb))
    grid.save(path, quality=88)
    return True


def cmd_montages(a):
    _ensure_dirs()
    qc = pd.read_parquet(QC_PARQUET)
    thr = load_thresholds()
    flg = apply_rules(qc, thr)
    rng = np.random.default_rng(SEED)
    made = []
    if a.mode == "metric":
        top = flg.sort_values(["n_rules", "seam_score"],
                              ascending=False).head(64)
        cap = lambda g: (lambda r: f"{r.rules}"[:22])(
            flg.set_index("gid").loc[g])
        if _montage(top.gid, os.path.join(MONTAGE_DIR, "metric_top64.jpg"), cap):
            made.append("metric_top64.jpg")
        for rule in RULE_NAMES:
            sub = flg[flg.rules.str.contains(rule)].sort_values(
                "n_rules", ascending=False).head(16)
            if _montage(sub.gid,
                        os.path.join(MONTAGE_DIR, f"rule_{rule}_top16.jpg")):
                made.append(f"rule_{rule}_top16.jpg")
        pos, neg, guard = seed_gids(qc)
        for name, gs in (("seed_bad_axis08_15", pos[:36]),
                         ("guard_dark_forest", rng.permutation(guard)[:36]),
                         ("random_clean",
                          rng.permutation(
                              flg.loc[flg.n_rules == 0, "gid"].to_numpy())[:36])):
            if _montage(gs, os.path.join(MONTAGE_DIR, f"{name}.jpg")):
                made.append(f"{name}.jpg")
    else:  # model mode — needs score-full
        p = np.asarray(np.load(SCORES_NPY, mmap_mode="r"), np.float32)
        tau = float(np.load(MODEL_NPZ)["tau"])
        g = flg.gid.to_numpy(np.int64)
        pg = p[g]
        cap = lambda gid: f"p={p[gid]:.2f}"
        order = np.argsort(-pg)
        if _montage(g[order][:64],
                    os.path.join(MONTAGE_DIR, "model_top64.jpg"), cap):
            made.append("model_top64.jpg")
        band = g[(pg >= tau - 0.05) & (pg <= tau + 0.05)]
        if _montage(rng.permutation(band)[:64],
                    os.path.join(MONTAGE_DIR, "model_tau_band.jpg"), cap):
            made.append("model_tau_band.jpg")
        _, _, guard = seed_gids(qc)
        if _montage(rng.permutation(guard)[:36],
                    os.path.join(MONTAGE_DIR, "model_guard.jpg"), cap):
            made.append("model_guard.jpg")
    log(f"montages ({a.mode}): {made} -> {MONTAGE_DIR}")


# ------------------------------ report ------------------------------------- #
def cmd_report(a):
    qc = pd.read_parquet(QC_PARQUET)
    thr = load_thresholds()
    flg = apply_rules(qc, thr)
    lines = ["# Image-QC artifact report", "",
             f"Measured images: {len(qc):,} | thresholds: `{THRESHOLDS}`", ""]
    lines += ["## Rule hits (current thresholds)", ""]
    for r in RULE_NAMES:
        lines += [f"- {r}: {int(flg.rules.str.contains(r).sum()):,}"]
    lines += [f"- metric_flag (informational, >= {thr['min_rules']} rules): "
              f"{int(flg.metric_flag.sum()):,}", "",
              "## Excluding artifact flags", "",
              f"- glitch (cast/noise): {int(flg.glitch_flag.sum()):,}",
              f"- composite (sky+void): {int(flg.composite_flag.sum()):,}",
              f"- black: {int(flg.black_flag.sum()):,}",
              f"- qc_fail (union): {int(flg.qc_fail.sum()):,}", ""]
    lines += ["## Per-source", ""]
    for src, g in flg.groupby("source_dataset"):
        lines += [f"- {src}: n {len(g):,}, qc_fail {g.qc_fail.mean():.3f}"]
    if os.path.exists(MODEL_NPZ):
        d = np.load(MODEL_NPZ)
        lines += ["", "## Classifier", "",
                  f"- AUC {float(d['auc']):.4f} | tau {float(d['tau']):.4f} "
                  f"-> precision {float(d['precision']):.4f}, "
                  f"recall {float(d['recall']):.4f}",
                  f"- dark-forest guard FP: {float(d['guard_fp']):.4f}",
                  f"- train n: pos {int(d['n_pos']):,} / neg {int(d['n_neg']):,}"]
    if os.path.exists(COMMUNITY_QC):
        comm = json.load(open(COMMUNITY_QC))
        art = {k: v for k, v in comm.items() if v["artifact_community"]}
        sus = {k: v for k, v in comm.items() if v["suspect"]}
        lines += ["", "## Communities (flagged, never filtered)", "",
                  f"- artifact (frac > 0.5): "
                  + (", ".join(f"c{k} ({v['artifact_frac']:.2f})"
                               for k, v in sorted(art.items(),
                                                  key=lambda kv: -kv[1]['artifact_frac']))
                     or "none"),
                  f"- suspect (0.25-0.5): "
                  + (", ".join(f"c{k} ({v['artifact_frac']:.2f})"
                               for k, v in sorted(sus.items(),
                                                  key=lambda kv: -kv[1]['artifact_frac']))
                     or "none")]
    if os.path.exists(AXES_JSON):
        axes_meta = json.load(open(AXES_JSON))
        fl = [f"axis{i+1:02d}" for i, r in enumerate(axes_meta.get("axes", []))
              if r.get("qc", {}).get("nuisance_flag")]
        lines += ["", f"## Nuisance-flagged MCCA axes: {fl or 'none'}"]
    if os.path.exists(ICA_QC):
        iq = json.load(open(ICA_QC))
        fl = [k for k, v in iq.items() if v["nuisance_flag"]]
        lines += [f"## Nuisance-flagged ICA axes: {fl or 'none'}"]
    lines += ["", f"Montages: `{MONTAGE_DIR}`", ""]
    with open(REPORT_MD, "w") as f:
        f.write("\n".join(lines))
    log(f"wrote {REPORT_MD}")


# ------------------------------ selftest ----------------------------------- #
def _pil_from(arr):
    from PIL import Image
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def cmd_selftest(a):
    rng = np.random.default_rng(0)
    thr = dict(DEFAULT_THRESHOLDS)

    def rules_for(arr):
        m = crop_metrics(_pil_from(arr))
        m.update(source_dataset="unified", source="google",
                 image_type="img1", gid=0)
        df = pd.DataFrame([m])
        return apply_rules(df, thr).iloc[0]

    # (a) glitch: magenta-cast frame with banding + rainbow confetti noise
    # (the montage-verified axis08+ mode) -> glitch_flag
    gl = np.empty((600, 600, 3))
    gl[..., 0], gl[..., 1], gl[..., 2] = 225, 160, 215      # pink cast
    gl[:, ::7, :] *= 0.85                                    # vertical banding
    conf = rng.uniform(0, 255, (200, 600, 3))                # confetti bottom
    gl[400:, :, :] = conf
    r = rules_for(gl.clip(0, 255))
    assert r.glitch_flag and r.qc_fail, \
        f"glitch not flagged (magenta {r.magenta_frac:.2f})"
    # (b) composite: big blue-sky polygon + dark padding wedge + gray strip
    # (the axis15+ bing mode) -> composite_flag
    cm = np.empty((600, 600, 3))
    cm[..., 0], cm[..., 1], cm[..., 2] = 110, 160, 235       # sky
    cm[:, :90, :] = 18.0                                     # dark wedge
    cm[:, 90:150, 0] = 105; cm[:, 90:150, 1] = 100; cm[:, 90:150, 2] = 95
    r = rules_for(cm)
    assert r.composite_flag and r.qc_fail, \
        f"composite not flagged (sky {r.sky_frac:.2f}, " \
        f"dark_flat {r.dark_flat_frac:.2f})"
    # (c) unrecoverable black -> black_flag
    blk = rng.normal(6, 1.2, (600, 600, 3)).clip(0, 255)
    r = rules_for(blk)
    assert r.black_flag and r.qc_fail, \
        f"black not flagged (lum {r.lum_mean:.3f}, edge {r.edge_density:.4f})"
    # realistic natural-image noise: luminance-shared + spatially correlated
    def _natural(base_rgb, lum_sd, size=600, blk=8):
        lo = size // blk
        lum = np.repeat(np.repeat(rng.normal(0, lum_sd, (lo, lo)), blk, 0),
                        blk, 1)
        img = np.empty((size, size, 3))
        for c in range(3):
            img[..., c] = base_rgb[c] + lum + rng.normal(0, 2, (size, size))
        return img.clip(0, 255)

    # (d) genuine alpine WHITEOUT (bright, desaturated, smooth) -> must PASS
    r = rules_for(_natural((232, 233, 235), 8))
    assert not r.qc_fail, f"whiteout wrongly excluded: glitch={r.glitch_flag} " \
        f"composite={r.composite_flag} (sky {r.sky_frac:.2f}, " \
        f"dark_flat {r.dark_flat_frac:.3f})"
    # (e) genuine textured dark forest -> must PASS
    r = rules_for(_natural((48, 52, 44), 26))
    assert not r.qc_fail, "textured-dark wrongly excluded"
    # (f) genuine green scene with sky strip (green-dominant, structured) -> PASS
    fr = _natural((70, 118, 62), 24)
    fr[:150, :, :] = [180, 200, 235]                         # sky strip
    r = rules_for(fr)
    assert not r.qc_fail, f"green forest wrongly excluded: " \
        f"glitch={r.glitch_flag} composite={r.composite_flag} " \
        f"(magenta {r.magenta_frac:.2f}, sky {r.sky_frac:.2f}, " \
        f"dark_flat {r.dark_flat_frac:.3f})"
    _selftest_distortion()
    log("selftest PASS: glitch/composite/black flag; whiteout, dark forest "
        "and green scene pass; line-bow instrument certified")


# ------------------------------ main ---------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Image-QC instrument")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--limit", type=int, default=None)
    mo = sub.add_parser("montages")
    mo.add_argument("--mode", choices=["metric", "model"], default="metric")
    di = sub.add_parser("distortion")
    di.add_argument("--workers", type=int, default=6)
    di.add_argument("--limit", type=int, default=None)
    sub.add_parser("distortion-report")
    sub.add_parser("train")
    sub.add_parser("recalibrate")
    sub.add_parser("score-full")
    sub.add_parser("annotate")
    sub.add_parser("report")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"metrics": cmd_metrics, "montages": cmd_montages, "train": cmd_train,
     "recalibrate": cmd_recalibrate,
     "distortion": cmd_distortion, "distortion-report": cmd_distortion_report,
     "score-full": cmd_score_full, "annotate": cmd_annotate,
     "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
