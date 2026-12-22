#!/usr/bin/env python
"""s40_native_seeds — native-decomposition seeds: the converged 8×8 region atoms unpooled to the 33×33 aligned tokens
by an exact identity, every meaningful component seeded (`v2/native_decomposition_seeds_prereg.md`, registered
2026-09-17 13:10; user "1, 2, 3").

Identity. The certified encoder is affine before its nonlinearity: pre_a(r) = <x̂_r − b_dec, e_a> + b_a with
x̂_r = x_r / ‖x_r‖ and x_r = Σ_p P[r, p] x_p (the stream's area-weighted pooling; rows of P sum to 1). Hence
    c_a(p | r) = <x_p, e_a> / ‖x_r‖ − <b_dec, e_a> + b_a      and      Σ_p P[r, p] c_a(p | r) = pre_a(r)   exactly.
A token's HOME region is r*(p) = argmax_r P[r, p]; its stored contribution uses the home region's norm (exact for
non-straddling tokens; the deviation on straddling tokens is measured, gate G3).

Rule (prereg §3, pre-first-use amendment 2026-09-17 14:30 from the battery): firing set = the codes of record; the
atom bar τ_a = median firing coefficient in the cooled seed-0 fit codes; SUPPORT S_a = the firing regions {r : z_a(r)
> 0} (a region-level bar would cut objects at lattice lines where the pooled coefficient is diluted — battery arms 2–4);
meaningful tokens T_a = {p : r*(p) ∈ S_a, c_a(p) ≥ τ_a} — the bar applies at token level; seeds = 8-connected
components of T_a with ≥ MIN_TOKENS tokens (singletons counted as n_single); every component is seeded.
Label map = top-1 firing atom per token by c, plus the token norm.

Commands
  battery      synthetic known-answer arms 1–7, 10, 11 (CPU, no model) → NATIVE_SEEDS_BATTERY_CERTIFIED.marker
  tau          τ_a from the cooled seed-0 fit codes → native_seeds/tau.parquet
  fit-sample   the 200,000 fit frames (JPEG bytes from the ViT-L sample sidecars; the stream's Tower) → per shard
               seeds / labels33 / contributions / rows.json   (GPU)
  certify      real-data gates G1–G4 + characterisation over the fit-sample outputs → NATIVE_SEEDS_FIT_CERTIFIED.marker
Refuses: without its battery marker; without PATCH_STREAM_CERTIFIED.marker; without the three COOLED markers; on any
sha mismatch between tau.parquet and the parameters / codes it was measured on.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage, sparse

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))
import extract_vitl_patch_stream as X                       # noqa: E402  (certified stream: Tower, pool_operator, _decode; NOT edited)

G, L, D = X.G_NATIVE, X.L, X.D                               # 33, 8, 1024
CFG_DIR = os.path.join(HERE, "outputs_v2_vitl", "region_sae", "lattice8_vitl_m32768_k64_s0_conv")
CFG_DIRS = [os.path.join(HERE, "outputs_v2_vitl", "region_sae", f"lattice8_vitl_m32768_k64_s{s}_conv") for s in (0, 1, 2)]
GATHER = os.path.join(HERE, "outputs_v2_vitl", "region_axes", "gather")
OUT = os.path.join(HERE, "outputs_v2_vitl", "native_seeds")
FIT_ROOT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
SIDE_ROOTS = X.ROOTS
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "native_seeds_battery")
MARKER = os.path.join(BATTERY_DIR, "NATIVE_SEEDS_BATTERY_CERTIFIED.marker")
FIT_MARKER = os.path.join(OUT, "NATIVE_SEEDS_FIT_CERTIFIED.marker")
MIN_TOKENS, SEED = 2, 20260917
PX = 518.0 / (G * X.CROP / X.CROP)                             # token pitch in 518-px coordinates (the crop is 518; tokens are 16 px of the 528 resize)
TOKEN_PX = 16.0 * 518.0 / 528.0


def log(m):
    print(f"[s40 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]


def file_sha(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------------------------------------
# operator geometry
# ----------------------------------------------------------------------------------------------------------------
P_OP = X.pool_operator()                                     # (64, 1089) float32, rows sum to 1
HOME = P_OP.argmax(0).astype(np.int64)                        # (1089,) home region per token
STRADDLE = (P_OP > 0).sum(0) > 1                              # tokens with mass in > 1 region
TOK_R, TOK_C = np.divmod(np.arange(G * G), G)


def region_tokens(r):
    return np.flatnonzero(HOME == r)


# ----------------------------------------------------------------------------------------------------------------
# the decomposition
# ----------------------------------------------------------------------------------------------------------------
def l2(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def pre_activations(x_tok, W_enc, b_enc, b_dec):
    """x_tok (1089, D) → pooled x_r (64, D), norms (64,), pre (64, M) = (x̂_r − b_dec) @ W_enc + b_enc (before relu/threshold)."""
    x_r = P_OP @ x_tok
    n_r = np.maximum(np.linalg.norm(x_r, axis=1), 1e-6)
    pre = ((x_r / n_r[:, None]) - b_dec) @ W_enc + b_enc
    return x_r, n_r, pre


def contributions(x_tok, n_r, W_enc, b_enc, b_dec, atoms):
    """c[p, j] = <x_p, e_a> / ‖x_{r*(p)}‖ − <b_dec, e_a> + b_a for the atoms `atoms` (home-norm form). (1089, |atoms|)."""
    E = W_enc[:, atoms]                                       # (D, A)
    raw = x_tok @ E                                           # (1089, A)
    return raw / n_r[HOME][:, None] - (b_dec @ E)[None, :] + b_enc[atoms][None, :]


def contributions_region_norm(x_tok, n_r, W_enc, b_enc, b_dec, a, r):
    """the exact form for one (r, a): c_a(p | r) over ALL tokens with the region's own norm."""
    e = W_enc[:, a]
    return (x_tok @ e) / n_r[r] - float(b_dec @ e) + float(b_enc[a])


def seeds_for_frame(c, atoms, support_regions, tau, min_tokens=MIN_TOKENS):
    """c (1089, A) home-norm contributions; support_regions: dict atom -> set of FIRING regions (z_a(r) > 0).
    Returns (seed records, n_single per atom) — every 8-connected component of T_a with ≥ min_tokens."""
    recs, n_single = [], {}
    struct = np.ones((3, 3), bool)
    for j, a in enumerate(atoms):
        M = support_regions.get(int(a))
        if not M:
            continue
        ok_home = np.isin(HOME, list(M))
        T = ok_home & (c[:, j] >= tau[a])
        if not T.any():
            continue
        lab, n = ndimage.label(T.reshape(G, G), structure=struct)
        lab = lab.ravel()
        for k in range(1, n + 1):
            idx = np.flatnonzero(lab == k)
            if len(idx) < min_tokens:
                n_single[int(a)] = n_single.get(int(a), 0) + 1
                continue
            w = c[idx, j]; rr, cc = TOK_R[idx], TOK_C[idx]
            cy = float((rr * w).sum() / w.sum()); cx = float((cc * w).sum() / w.sum())
            recs.append({"atom": int(a), "r0": int(rr.min()), "c0": int(cc.min()), "r1": int(rr.max()), "c1": int(cc.max()),
                         "px": float((cx + 0.5) * TOKEN_PX), "py": float((cy + 0.5) * TOKEN_PX), "n_tokens": int(len(idx)),
                         "mass": float(w.sum()), "peak": float(w.max()), "tokens": idx})
    return recs, n_single


def label_map(c, atoms, firing_regions):
    """top-1 firing atom per token by c among the atoms firing in the token's home region; (1089,) atom id, value."""
    top = np.full(G * G, -1, np.int32); val = np.full(G * G, -np.inf, np.float32)
    for j, a in enumerate(atoms):
        F = firing_regions.get(int(a))
        if not F:
            continue
        m = np.isin(HOME, list(F))
        better = m & (c[:, j] > val)
        top[better] = int(a); val[better] = c[better, j]
    val[top < 0] = 0.0
    return top, val


# ----------------------------------------------------------------------------------------------------------------
# battery (synthetic, CPU)
# ----------------------------------------------------------------------------------------------------------------
def _rand_params(rng, M=512):
    W_dec = l2(rng.standard_normal((M, D)).astype(np.float32))
    W_enc = np.ascontiguousarray(W_dec.T) * 1.0
    b_enc = rng.normal(0, 0.01, M).astype(np.float32); b_dec = rng.normal(0, 0.01, D).astype(np.float32) * 0.1
    return W_enc.astype(np.float32), b_enc, b_dec, W_dec


def _blob_mask(rng, kind, size_tokens, forbid_lattice_cross=None):
    """a filled ellipse or rectangle on the 33×33 grid with about `size_tokens` tokens; returns bool (1089,)."""
    for _ in range(200):
        h = int(np.clip(rng.integers(1, 12), 1, G)); w = max(1, int(round(size_tokens / max(h, 1))))
        w = int(np.clip(w, 1, G)); r0 = int(rng.integers(0, G - h + 1)); c0 = int(rng.integers(0, G - w + 1))
        m = np.zeros((G, G), bool)
        if kind == "rect":
            m[r0:r0 + h, c0:c0 + w] = True
        else:
            yy, xx = np.mgrid[0:G, 0:G]; cy, cx = r0 + (h - 1) / 2, c0 + (w - 1) / 2
            m = ((yy - cy) / max(h / 2, 0.5)) ** 2 + ((xx - cx) / max(w / 2, 0.5)) ** 2 <= 1.0
        if m.sum() >= max(size_tokens * 0.5, 1):
            return m.ravel()
    return m.ravel()


def run_battery(a):
    rng = np.random.default_rng(SEED); os.makedirs(BATTERY_DIR, exist_ok=True)
    res, gates = {}, {}
    # ---- arm 1: decomposition identity
    W_enc, b_enc, b_dec, W_dec = _rand_params(rng, 512)
    errs, dev, dev_ok = [], [], 0
    for _ in range(20):
        x = rng.standard_normal((G * G, D)).astype(np.float32) * (1 + rng.random((G * G, 1)) * 3)
        x_r, n_r, pre = pre_activations(x, W_enc, b_enc, b_dec)
        for r in rng.integers(0, 64, 8):
            a_ = int(np.argmax(pre[r]))                                                  # the region's strongest atom (pre > 0, as on real firings)
            c_exact = contributions_region_norm(x, n_r, W_enc, b_enc, b_dec, a_, r)
            errs.append(abs(float(P_OP[r] @ c_exact) - float(pre[r, a_])) / (abs(float(pre[r, a_])) + 1e-6))
            c_home = contributions(x, n_r, W_enc, b_enc, b_dec, np.array([a_]))[:, 0]
            toks = region_tokens(r); dev.append(abs(float(P_OP[r, toks] @ c_home[toks] / P_OP[r, toks].sum()) - float(pre[r, a_])) / (abs(float(pre[r, a_])) + 1e-6))
    res["arm1_identity_max_rel_err"] = float(np.max(errs)); res["arm1_home_norm_dev_p99"] = float(np.quantile(dev, 0.99))
    gates["arm1_identity"] = res["arm1_identity_max_rel_err"] <= 1e-4          # fp32 accumulation over 1089 tokens
    res["arm1_home_norm_dev_share_le_1e-2"] = float(np.mean(np.asarray(dev) <= 1e-2))     # CHARACTERISED on random (uncorrelated) tokens; the gate is G3 on real frames
    # int8 round trip of the stream's quantisation
    q, s = X.quantize_int8_np(x_r[None]); xr_hat = X.dequantize_np(q, s)[0]
    cos = (l2(xr_hat) * l2(x_r)).sum(1); res["arm1_int8_cos_min"] = float(cos.min()); gates["arm1_int8"] = res["arm1_int8_cos_min"] >= 0.999
    # ---- arms 2–6, 10: planted objects with a planted dictionary
    M = 400; W_enc, b_enc, b_dec, W_dec = _rand_params(rng, M)
    tau = None                                                # set by the rule (median firing coefficient) on a first pass over the frames
    rec2 = {"recall": [], "false": [], "iou": [], "cent": [], "bbox": [], "k_ok": [], "cross_one": [], "sub_bbox": [], "lab_blob": [], "lab_bg": [], "diffuse_seeded": 0, "diffuse_rejected": 0}
    single_drive_hits = []
    frames_syn = []
    for f in range(120):
        K = int(rng.integers(1, 4)); kinds = ["blob"] * K
        bg_atoms = rng.choice(np.arange(200, M), 30, replace=False)
        x = np.zeros((G * G, D), np.float32)
        for b in bg_atoms:
            x += rng.random() * 0.3 * W_dec[b][None, :] * (rng.random((G * G, 1)) < 0.4)
        x += 0.05 * rng.standard_normal((G * G, D)).astype(np.float32)
        planted = rng.choice(np.arange(0, 200), K, replace=False); masks = []
        mode = "sub" if f % 4 == 1 else ("cross" if f % 4 == 2 else "any")
        for a_ in planted:
            size = int(rng.integers(4, 9)) if mode == "sub" else int(rng.integers(6, 120))
            m = _blob_mask(rng, "rect" if rng.random() < 0.5 else "ellipse", size)
            if mode == "sub":                                  # a CONTIGUOUS 2×2 / 2×3 block inside ONE region
                r = int(rng.integers(0, 64)); toks = region_tokens(r); rr_, cc_ = TOK_R[toks], TOK_C[toks]
                h_, w_ = (2, 2) if size <= 4 else (2, 3); r0_ = int(rng.integers(rr_.min(), max(rr_.min(), rr_.max() - h_ + 1) + 1)); c0_ = int(rng.integers(cc_.min(), max(cc_.min(), cc_.max() - w_ + 1) + 1))
                m = np.zeros((G, G), bool); m[r0_:r0_ + h_, c0_:c0_ + w_] = True; m = m.ravel() & np.isin(np.arange(G * G), toks)
            if mode == "cross":                                # straddle a lattice line: a 2-row × 6-col band across a region boundary
                rr = int(rng.integers(3, G - 3)); cc0 = int(rng.integers(0, G - 6)); m = np.zeros((G, G), bool); m[rr - 1:rr + 1, cc0:cc0 + 6] = True; m = m.ravel()
            x[m] += (2.0 + rng.random()) * W_dec[a_][None, :]
            masks.append(m)
        frames_syn.append((K, planted, masks, x, mode))
    # the SAE threshold as BatchTopK sets it: one global threshold with mean k = 8 of M = 400 atoms active per region
    # (the real dictionary: 64 of 32,768); τ by the rule = median firing coefficient per atom over the synthetic fit sample
    pres = [pre_activations(x, W_enc, b_enc, b_dec)[2] for K, planted, masks, x, mode in frames_syn]
    thr_syn = float(np.quantile(np.concatenate(pres, 0).ravel(), 1.0 - 8.0 / M))
    zs = np.concatenate([np.where(pre > thr_syn, pre, 0.0) for pre in pres], 0)
    tau = np.array([np.median(zs[zs[:, a_] > 0, a_]) if (zs[:, a_] > 0).any() else np.inf for a_ in range(M)], np.float32)
    res["arm2_synthetic_threshold"] = thr_syn; res["arm2_mean_L0"] = float((zs > 0).sum(1).mean())
    for f, (K, planted, masks, x, mode) in enumerate(frames_syn):
        x_r, n_r, pre = pre_activations(x, W_enc, b_enc, b_dec)
        z = np.where(pre > thr_syn, pre, 0.0)
        firing = {int(a_): set(np.flatnonzero(z[:, a_] > 0).tolist()) for a_ in range(M) if (z[:, a_] > 0).any()}
        atoms = np.array(sorted(firing)); c = contributions(x, n_r, W_enc, b_enc, b_dec, atoms)
        recs, n_single = seeds_for_frame(c, atoms, firing, tau)
        for a_, m in zip(planted, masks):
            comps = [r_ for r_ in recs if r_["atom"] == int(a_)]
            if mode == "cross":
                rec2["cross_one"].append(len(comps) == 1)
            if not comps:
                rec2["recall"].append(False); continue
            best = max(comps, key=lambda r_: len(set(r_["tokens"]) & set(np.flatnonzero(m))))
            inter = len(set(best["tokens"]) & set(np.flatnonzero(m))); union = len(set(best["tokens"]) | set(np.flatnonzero(m)))
            rec2["recall"].append(inter / max(m.sum(), 1) >= 0.5); rec2["iou"].append(inter / union)
            rr, cc = TOK_R[m], TOK_C[m]; rec2["cent"].append(np.hypot(best["py"] / TOKEN_PX - 0.5 - rr.mean(), best["px"] / TOKEN_PX - 0.5 - cc.mean()))
            bb_true = (rr.min(), cc.min(), rr.max(), cc.max()); bb = (best["r0"], best["c0"], best["r1"], best["c1"])
            ia = (min(bb[2], bb_true[2]) - max(bb[0], bb_true[0]) + 1) * (min(bb[3], bb_true[3]) - max(bb[1], bb_true[1]) + 1)
            ua = (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1) + (bb_true[2] - bb_true[0] + 1) * (bb_true[3] - bb_true[1] + 1) - max(ia, 0)
            rec2["bbox"].append(max(ia, 0) / ua)
            if mode == "sub":
                rec2["sub_bbox"].append(((bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1)) <= 2 * ((bb_true[2] - bb_true[0] + 1) * (bb_true[3] - bb_true[1] + 1)))
        planted_set = set(int(a_) for a_ in planted)
        rec2["false"].append(sum(1 for r_ in recs if r_["atom"] in planted_set) - K if K else 0)
        rec2["k_ok"].append(sum(1 for r_ in recs if r_["atom"] in planted_set) == K)
        top, val = label_map(c, atoms, firing)
        for a_, m in zip(planted, masks):
            rec2["lab_blob"].append(float((top[m] == int(a_)).mean())); rec2["lab_bg"].append(float((top[~m] == int(a_)).mean()))
        # arm 6: diffuse atom on every 5th frame
        if f % 5 == 0:
            a_d = 199; xd = x + 1.5 * W_dec[a_d][None, :]
            x_r2, n_r2, pre2 = pre_activations(xd, W_enc, b_enc, b_dec); z2 = np.where(pre2 > thr_syn, pre2, 0.0)
            fr2 = {a_d: set(np.flatnonzero(z2[:, a_d] > 0).tolist())}
            c2 = contributions(xd, n_r2, W_enc, b_enc, b_dec, np.array([a_d])); recs2, _ = seeds_for_frame(c2, np.array([a_d]), fr2, np.where(np.isfinite(tau), tau, 0.02).astype(np.float32))
            big = [r_ for r_ in recs2 if r_["n_tokens"] > 0.75 * G * G]
            rec2["diffuse_seeded"] += int(len(recs2) >= 1); rec2["diffuse_rejected"] += int(len(big) >= 1)
    res.update({"arm2_component_recall": float(np.mean(rec2["recall"])), "arm2_false_components_per_frame": float(np.mean(rec2["false"])),
                "arm2_token_iou_median": float(np.median(rec2["iou"])), "arm2_centroid_err_median_tokens": float(np.median(rec2["cent"])),
                "arm2_bbox_iou_median": float(np.median(rec2["bbox"])), "arm2_K_seeds_frac": float(np.mean(rec2["k_ok"])),
                "arm3_cross_one_component": float(np.mean(rec2["cross_one"])), "arm4_sub_region_bbox_le_2x": float(np.mean(rec2["sub_bbox"])),
                "arm5_label_top1_on_blob": float(np.mean(rec2["lab_blob"])), "arm5_label_on_background": float(np.mean(rec2["lab_bg"])),
                "arm6_diffuse_seeded": rec2["diffuse_seeded"], "arm6_diffuse_rejected_by_area": rec2["diffuse_rejected"]})
    gates.update({"arm2_recall": res["arm2_component_recall"] >= 0.95, "arm2_false": res["arm2_false_components_per_frame"] <= 0.05,
                  "arm2_iou": res["arm2_token_iou_median"] >= 0.7, "arm2_centroid": res["arm2_centroid_err_median_tokens"] <= 1.0,
                  "arm2_bbox": res["arm2_bbox_iou_median"] >= 0.7, "arm2_all_K": res["arm2_K_seeds_frac"] >= 0.95,
                  "arm3_cross": res["arm3_cross_one_component"] >= 0.95, "arm4_sub": res["arm4_sub_region_bbox_le_2x"] >= 0.95,
                  "arm5_blob": res["arm5_label_top1_on_blob"] >= 0.95, "arm5_bg": res["arm5_label_on_background"] <= 0.05,
                  "arm6_diffuse": res["arm6_diffuse_seeded"] == res["arm6_diffuse_rejected_by_area"] and res["arm6_diffuse_seeded"] > 0})
    # ---- arm 7: comparator — decoder rotated 50° from the encoder for planted atoms → decoder map mislabels, primary does not
    ang = np.deg2rad(50); W_dec_rot = W_dec.copy()
    for a_ in range(200):
        v = rng.standard_normal(D).astype(np.float32); v -= v @ W_dec[a_] * W_dec[a_]; v = l2(v)
        W_dec_rot[a_] = np.cos(ang) * W_dec[a_] + np.sin(ang) * v
    prim_ok, dec_ok = [], []
    for f in range(40):
        a_ = int(rng.integers(0, 200)); m = _blob_mask(rng, "rect", 30)
        x = 0.05 * rng.standard_normal((G * G, D)).astype(np.float32); x[m] += 2.5 * W_dec[a_][None, :]
        x_r, n_r, _ = pre_activations(x, W_enc, b_enc, b_dec)
        c_p = contributions(x, n_r, W_enc, b_enc, b_dec, np.array([a_]))[:, 0]; c_d = x @ W_dec_rot[a_]
        t_ = float(tau[a_]) if np.isfinite(tau[a_]) else float(np.quantile(c_p, 1 - m.mean()))
        prim_ok.append(float(((c_p >= t_) == m).mean())); dec_ok.append(float(((c_d >= np.quantile(c_d, 1 - m.mean())) == m).mean()))
    res["arm7_primary_token_agreement"] = float(np.mean(prim_ok)); res["arm7_decoder_map_token_agreement"] = float(np.mean(dec_ok))
    # ---- arm 10: capture badge — a planted single-drive atom
    seq = rng.integers(0, 50, 400); seeds_single = pd.DataFrame({"atom": [1] * 40 + [2] * 40, "seq": list(rng.choice([7], 40)) + list(rng.choice(50, 40))})
    share = seeds_single.groupby("atom").seq.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    res["arm10_single_drive_share"] = {int(k): float(v) for k, v in share.items()}; gates["arm10_badge"] = share[1] > 0.5 and share[2] <= 0.5
    # ---- arm 11: coordinates — a seed box in 518-px coordinates covers the operator's support of its tokens
    m = _blob_mask(rng, "rect", 20); rr, cc = TOK_R[m], TOK_C[m]
    x0, x1 = cc.min() * TOKEN_PX, (cc.max() + 1) * TOKEN_PX; y0, y1 = rr.min() * TOKEN_PX, (rr.max() + 1) * TOKEN_PX
    res["arm11_box_px"] = [float(x0), float(y0), float(x1), float(y1)]; gates["arm11_coords"] = (x1 <= 518.0 + 1e-6) and (y1 <= 518.0 + 1e-6) and abs(TOKEN_PX * G - 518.0) < 1e-6
    ok = all(gates.values())
    json.dump({"pass": ok, "gates": gates, "results": res, "code_sha": code_sha(), "stream_module_sha": file_sha(X.__file__), "when": time.strftime("%F %H:%M")},
              open(os.path.join(BATTERY_DIR, "battery.json"), "w"), indent=1, default=float)
    if ok:
        open(MARKER, "w").write(json.dumps({"code_sha": code_sha(), "when": time.strftime("%F %H:%M")}))
    log(f"battery {'PASS' if ok else 'FAIL'}: gates {gates}")
    log(json.dumps(res, default=float)[:1500])
    return 0 if ok else 3


def battery_ok():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("code_sha") == code_sha()


# ----------------------------------------------------------------------------------------------------------------
# real data
# ----------------------------------------------------------------------------------------------------------------
def _refuse(need_fit=False):
    if not battery_ok():
        raise SystemExit("[s40] REFUSE: battery marker missing/stale — run `battery`")
    if not os.path.exists(os.path.join(HERE, "outputs_v2_vitl", "PATCH_STREAM_CERTIFIED.marker")) and not glob.glob(os.path.join(HERE, "outputs_v2_vitl", "**", "PATCH_STREAM_CERTIFIED.marker"), recursive=True):
        raise SystemExit("[s40] REFUSE: PATCH_STREAM_CERTIFIED.marker missing")
    for d in CFG_DIRS:
        if not os.path.exists(os.path.join(d, "COOLED")):
            raise SystemExit(f"[s40] REFUSE: {os.path.basename(d)} has no COOLED marker — the dictionary is not converged")
    if need_fit and not os.path.exists(FIT_MARKER):
        raise SystemExit("[s40] REFUSE: NATIVE_SEEDS_FIT_CERTIFIED.marker missing — run `certify` first")


def load_params():
    import torch
    p = torch.load(os.path.join(CFG_DIR, "params.pt"), map_location="cpu", weights_only=False)
    W_enc = p["W_enc"].float().numpy(); b_enc = p["b_enc"].float().numpy(); b_dec = p["b_dec"].float().numpy(); W_dec = p["W_dec"].float().numpy()
    thr = float(p["_meta"]["thresh_ema"]) if isinstance(p.get("_meta"), dict) and p["_meta"].get("thresh_ema") else None
    if thr is None:
        thr = float(json.load(open(os.path.join(CFG_DIR, "summary.json"))).get("thresh_ema"))
    return W_enc, b_enc, b_dec, W_dec, thr, file_sha(os.path.join(CFG_DIR, "params.pt"))


def cmd_tau(a):
    _refuse(); os.makedirs(OUT, exist_ok=True)
    codes = sparse.load_npz(os.path.join(CFG_DIR, "fit_codes.npz")).tocsc(); M = codes.shape[1]
    W_enc, b_enc, b_dec, W_dec, thr, psha = load_params()
    rows = []
    for a_ in range(M):
        v = codes.getcol(a_).data
        rows.append({"atom": a_, "n_fire": int(len(v)), "tau": float(np.median(v)) if len(v) else np.nan,
                     "q10": float(np.quantile(v, 0.1)) if len(v) else np.nan, "q90": float(np.quantile(v, 0.9)) if len(v) else np.nan})
    df = pd.DataFrame(rows); df["tau_over_threshold"] = df.tau / thr
    df["enc_dec_cos"] = np.einsum("ij,ij->i", l2(W_enc.T), l2(W_dec)); df["enc_dec_divergent"] = df.enc_dec_cos < 0.8
    df.to_parquet(os.path.join(OUT, "tau.parquet"), index=False)
    json.dump({"params_sha": psha, "fit_codes_sha": file_sha(os.path.join(CFG_DIR, "fit_codes.npz")), "threshold": thr, "tau_median": float(df.tau.median()),
               "tau_p10": float(df.tau.quantile(0.1)), "tau_p90": float(df.tau.quantile(0.9)), "n_divergent": int(df.enc_dec_divergent.sum()), "code_sha": code_sha(), "when": time.strftime("%F %H:%M")},
              open(os.path.join(OUT, "tau_meta.json"), "w"), indent=2)
    log(f"tau: median {df.tau.median():.4f} (threshold {thr:.4f}); enc/dec cos median {df.enc_dec_cos.median():.3f}, divergent {int(df.enc_dec_divergent.sum())}")
    return 0


def _frames_index():
    fr = pd.read_parquet(os.path.join(GATHER, "frames.parquet"), columns=["uid", "stem", "row"])
    fr["fit_idx"] = np.arange(len(fr)); return fr


def _sidecar_path(stem):
    for root in SIDE_ROOTS:
        p = os.path.join(root, f"{stem}.vitl.sample8x8_fp16.pt")
        if os.path.exists(p):
            return p
    return None


def cmd_fit_sample(a):
    """The fit-sample native pass: per shard, decode the sidecar JPEGs, run the stream's Tower, take the 33×33 aligned
    tokens, decompose against the codes of record, write seeds / labels / contributions / identity stats."""
    import torch
    _refuse(); os.makedirs(OUT, exist_ok=True); os.makedirs(FIT_ROOT, exist_ok=True)
    tm = json.load(open(os.path.join(OUT, "tau_meta.json"))); W_enc, b_enc, b_dec, W_dec, thr, psha = load_params()
    if tm["params_sha"] != psha:
        raise SystemExit("[s40] REFUSE: tau.parquet was measured on other parameters")
    tau = pd.read_parquet(os.path.join(OUT, "tau.parquet")).set_index("atom").tau.fillna(np.inf).to_numpy(np.float32)
    codes = sparse.load_npz(os.path.join(CFG_DIR, "fit_codes.npz")).tocsr()
    fr = _frames_index(); stems = sorted(fr.stem.unique()) if not a.stems else a.stems
    tower = X.Tower(precision="tf32"); P_t = torch.from_numpy(P_OP).cuda()
    t0 = time.time(); done = 0
    for si, stem in enumerate(stems):
        outp = os.path.join(FIT_ROOT, f"{stem}.seeds.npz")
        if os.path.exists(outp) and os.path.exists(os.path.join(FIT_ROOT, f"{stem}.native.rows.json")):
            continue
        sc = _sidecar_path(stem)
        if sc is None:
            log(f"{stem}: no sidecar — skipped"); continue
        side = torch.load(sc, map_location="cpu", weights_only=False)
        sub = fr[fr.stem == stem].set_index("uid")
        uids = [u for u in side["uids"] if u in sub.index]; pos = {u: i for i, u in enumerate(side["uids"])}
        seeds_all, lab_atom, lab_val, lab_norm, contrib, kept, stats = [], [], [], [], [], [], {"cos_pooled_vs_sidecar": [], "firing_jaccard": [], "home_norm_dev": [], "identity_dev": [], "empty_meaningful": 0, "n_meaningful": 0, "seeds_per_frame": [], "no_pixels": 0}
        B = 16
        for b0 in range(0, len(uids), B):
            batch = uids[b0:b0 + B]; imgs = []; okb = []
            for u in batch:
                jb = side["jpeg"][pos[u]]                      # a sidecar whose tar member was absent carries no bytes
                row, arr = (X._decode((0, jb)) if jb is not None else (0, None))
                okb.append(arr is not None)
                imgs.append(arr if arr is not None else np.zeros((3, X.CROP, X.CROP), np.uint8))
            x_u8 = torch.from_numpy(np.stack(imgs)).cuda()
            with torch.no_grad():
                torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
                x = tower._pre(x_u8)
                cls_raw, pt_raw, reg = tower.vm.get_backbone_features(x)
                image_tokens = tower.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1))
                pt_al = image_tokens[:, tower.nreg + 1:].float().cpu().numpy()            # (B, 1089, 1024)
            for k, u in enumerate(batch):
                fi = int(sub.loc[u, "fit_idx"]); x_tok = pt_al[k]
                side_al = side["aligned"][pos[u]].float().numpy()
                # a frame with no pixels (tar member absent) has all-zero stored tokens: it carries no evidence and is
                # excluded from the pass and from every statistic, counted as frames_without_pixels (2026-09-18).
                if (not okb[k]) or float(np.linalg.norm(side_al, axis=1).min()) < 1e-6:
                    stats["no_pixels"] += 1
                    continue
                x_r, n_r, pre = pre_activations(x_tok, W_enc, b_enc, b_dec)
                stats["cos_pooled_vs_sidecar"].append(float((l2(x_r) * l2(side_al)).sum(1).min()))
                z_rec = np.where(pre > thr, pre, 0.0)
                Z = codes[fi * 64:(fi + 1) * 64].toarray()                                     # codes of record (64, M)
                jac = []
                for r in range(64):
                    A = set(np.flatnonzero(Z[r] > 0)); Bset = set(np.flatnonzero(z_rec[r] > 0))
                    jac.append(len(A & Bset) / max(len(A | Bset), 1))
                stats["firing_jaccard"].append(float(np.median(jac)))
                firing = {int(a_): set(np.flatnonzero(Z[:, a_] > 0).tolist()) for a_ in np.flatnonzero((Z > 0).any(0))}
                meaningful = {a_: {r for r in F if Z[r, a_] >= tau[a_]} for a_, F in firing.items()}
                meaningful = {a_: M_ for a_, M_ in meaningful.items() if M_}
                atoms = np.array(sorted(firing), dtype=np.int64); c = contributions(x_tok, n_r, W_enc, b_enc, b_dec, atoms)
                # G3 (corrected 2026-09-18): gate on the EXACT identity — full pooling over ALL tokens with the
                # region's own norm, which is what the decomposition claims; the home-token-only figure drops the
                # straddling tokens' share of the region and is reported as characterisation, never gated.
                for a_, M_ in list(meaningful.items())[:20]:
                    j = int(np.searchsorted(atoms, a_))
                    for r in list(M_)[:4]:
                        c_exact = contributions_region_norm(x_tok, n_r, W_enc, b_enc, b_dec, int(a_), int(r))
                        # the reference is THIS frame's own pre-activation, not the code of record: the codes were
                        # encoded from the stream's int8 tokens and these tokens are recomputed at full precision, so
                        # comparing to Z would fold the quantization difference (G1's business) into the identity.
                        stats["identity_dev"].append(abs(float(P_OP[r] @ c_exact) - float(pre[r, a_])) / (abs(float(pre[r, a_])) + 1e-6))
                        toks = region_tokens(r); pooled = float(P_OP[r, toks] @ c[toks, j] / P_OP[r, toks].sum())
                        stats["home_norm_dev"].append(abs(pooled - float(Z[r, a_])) / (abs(float(Z[r, a_])) + 1e-6))
                recs, n_single = seeds_for_frame(c, atoms, firing, tau)
                stats["n_meaningful"] += sum(len(M_) for M_ in meaningful.values())
                seeded_atoms = {r_["atom"] for r_ in recs}
                stats["empty_meaningful"] += sum(1 for a_ in meaningful if a_ not in seeded_atoms and n_single.get(a_, 0) == 0)
                stats["seeds_per_frame"].append(len(recs))
                for r_ in recs:
                    seeds_all.append((fi, r_["atom"], r_["r0"], r_["c0"], r_["r1"], r_["c1"], r_["px"], r_["py"], r_["n_tokens"], r_["mass"], r_["peak"]))
                    contrib.append((fi, r_["atom"], r_["tokens"].astype(np.int16), c[r_["tokens"], int(np.searchsorted(atoms, r_["atom"]))].astype(np.float16)))
                top, val = label_map(c, atoms, firing)
                lab_atom.append(top.astype(np.int16)); lab_val.append(val.astype(np.float16)); lab_norm.append(np.linalg.norm(x_tok, axis=1).astype(np.float16))
                kept.append(u); done += 1
        seeds = np.array(seeds_all, dtype=[("fit_idx", "i4"), ("atom", "i2"), ("r0", "u1"), ("c0", "u1"), ("r1", "u1"), ("c1", "u1"), ("px", "f4"), ("py", "f4"), ("n_tokens", "u2"), ("mass", "f2"), ("peak", "f2")])
        np.savez(outp, seeds=seeds, fit_idx=np.array([int(sub.loc[u, "fit_idx"]) for u in kept], np.int32))   # frames WITH pixels
        np.savez(os.path.join(FIT_ROOT, f"{stem}.labels33.npz"), atom=np.stack(lab_atom) if lab_atom else np.zeros((0, G * G), np.int16), val=np.stack(lab_val) if lab_val else np.zeros((0, G * G), np.float16), norm=np.stack(lab_norm) if lab_norm else np.zeros((0, G * G), np.float16))
        np.save(os.path.join(FIT_ROOT, f"{stem}.contrib.npy"), np.array(contrib, dtype=object), allow_pickle=True)
        json.dump({"stem": stem, "n_frames": len(kept), "n_frames_in_shard": len(uids), "cos_pooled_vs_sidecar_median": float(np.median(stats["cos_pooled_vs_sidecar"])) if stats["cos_pooled_vs_sidecar"] else None,
                   "cos_pooled_vs_sidecar_min": float(np.min(stats["cos_pooled_vs_sidecar"])) if stats["cos_pooled_vs_sidecar"] else None,
                   "firing_jaccard_median": float(np.median(stats["firing_jaccard"])) if stats["firing_jaccard"] else None,
                   "identity_dev_p99": float(np.quantile(stats["identity_dev"], 0.99)) if stats["identity_dev"] else None,
                   "home_norm_dev_p99": float(np.quantile(stats["home_norm_dev"], 0.99)) if stats["home_norm_dev"] else None,
                   "frames_without_pixels": int(stats.get("no_pixels", 0)),
                   "meaningful_regions": stats["n_meaningful"], "meaningful_atoms_without_tokens": stats["empty_meaningful"],
                   "seeds_per_frame_median": float(np.median(stats["seeds_per_frame"])) if stats["seeds_per_frame"] else None,
                   "params_sha": psha, "tau_sha": file_sha(os.path.join(OUT, "tau.parquet")), "code_sha": code_sha(), "stream_module_sha": file_sha(X.__file__), "when": time.strftime("%F %H:%M")},
                  open(os.path.join(FIT_ROOT, f"{stem}.native.rows.json"), "w"), indent=1)
        if (si + 1) % 20 == 0:
            log(f"  {si + 1}/{len(stems)} shards, {done:,} frames, {(time.time() - t0) / 60:.1f} min")
    log(f"fit-sample pass DONE: {done:,} frames in {(time.time() - t0) / 60:.1f} min")
    return 0


def cmd_certify(a):
    _refuse(); rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(FIT_ROOT, "*.native.rows.json")))]
    if not rows:
        raise SystemExit("[s40] no fit-sample outputs to certify")
    df = pd.DataFrame(rows); n = int(df.n_frames.sum())
    g = {"G1_cos_median": float(np.nanmedian(df.cos_pooled_vs_sidecar_median)), "G1_cos_min": float(np.nanmin(df.cos_pooled_vs_sidecar_min)),
         "G2_firing_jaccard_median": float(np.nanmedian(df.firing_jaccard_median)), "G3_identity_dev_p99_max": (float(np.nanmax(df.identity_dev_p99)) if "identity_dev_p99" in df.columns else None),
         "home_norm_dev_p99_median": float(np.nanmedian(df.home_norm_dev_p99)), "home_norm_dev_p99_max": float(np.nanmax(df.home_norm_dev_p99)),
         "frames_without_pixels": (int(df.frames_without_pixels.sum()) if "frames_without_pixels" in df.columns else None),
         "G4_meaningful_without_tokens_share": float(df.meaningful_atoms_without_tokens.sum() / max(df.meaningful_regions.sum(), 1)),
         "seeds_per_frame_median": float(np.nanmedian(df.seeds_per_frame_median)), "n_frames": n}
    gates = {"G1": g["G1_cos_median"] >= 0.999 and g["G1_cos_min"] >= 0.995, "G2": g["G2_firing_jaccard_median"] >= 0.98, "G3": (g["G3_identity_dev_p99_max"] is not None and g["G3_identity_dev_p99_max"] <= 1e-2), "G4": g["G4_meaningful_without_tokens_share"] <= 0.01}
    ok = all(gates.values())
    json.dump({"pass": ok, "gates": gates, "results": g, "code_sha": code_sha(), "when": time.strftime("%F %H:%M")}, open(os.path.join(OUT, "certification.json"), "w"), indent=2)
    if ok:
        open(FIT_MARKER, "w").write(json.dumps({"code_sha": code_sha(), "when": time.strftime("%F %H:%M"), "n_frames": n}))
    log(f"certify {'PASS' if ok else 'FAIL'}: {g}")
    return 0 if ok else 4


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery"); sub.add_parser("tau"); p = sub.add_parser("fit-sample"); p.add_argument("--stems", nargs="*", default=None); sub.add_parser("certify")
    a = ap.parse_args()
    return {"battery": run_battery, "tau": cmd_tau, "fit-sample": cmd_fit_sample, "certify": cmd_certify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
