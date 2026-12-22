#!/usr/bin/env python
"""s37_region_terms — region <-> term scoring (prereg `v2/region_term_scoring_prereg.md`,
REGISTERED 2026-09-02 19:20). Ø discipline: no prompts; labels = measured terms verbatim.

Vocabulary: ALL terms of ALL caption models with >= 50 caption frames (measured 11,571) —
PRIMARY; the bridge's certified top-400 single-word list = reported subset (`vocab`).
Channel A (`channel-a`): on the 55,971 caption frames, per region atom (frame-max activation,
reg. 2 codes) and per region axis pole (reg. 1 frame-mean score deciles): Fightin'-Words
log-odds z of term presence (pole_terms.fw_z, informative Dirichlet prior) vs a 5 km-BLOCK-
SHUFFLE maxT null (max-|z| over terms -> per-term family-wise p), reject at 0.05 (Amendment 1); ranked by z.
Localization: (i) inherited = the atom's firing-cell map on the term's frames; (ii) direct =
per-cell axis-score / atom-firing profile of the term's frames vs non-term frames, block null.
Channel B (`channel-b`): DINO.txt text tower embeds the vocabulary (Meta template averaging,
`dinotxt_bridge.embed_texts`); region x term similarity = normalized region token . T_patch;
per atom: ranking of the activation-weighted mean token of its top regions; per pole: mean
profile of the pole's top-decile regions; per region: top-3 terms persisted (int16 + fp16).
Agreement (`agree`): overlap@10 + Spearman between the channels per atom/pole; `language_agree`
badge (overlap >= 3 AND rho >= 0.3); disagreement tables. Battery FIRST (`battery`): (a)
channel-A recovery with FDR held under the block null, (b) localization, (c) channel-B ranking
on planted term vectors, (d) agreement statistic, (e) Ø audit (static + every emitted term in
the inventory). Marker `outputs_synthetic/region_terms_battery/REGION_TERMS_BATTERY_CERTIFIED.marker`.
Real stages refuse without it and the reg. 1/2 + bridge + stream markers. Standalone.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(R, "scripts/archive_ingestion"))
import pole_terms as PT                    # noqa: E402  (fw_z — the certified contrastive statistic)
import s32_axis_discovery as S32           # noqa: E402  (_blocks_index / _block_perm — the block null)

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "region_terms_battery")
MARKER = os.path.join(BATTERY_DIR, "REGION_TERMS_BATTERY_CERTIFIED.marker")
OUT_META = os.path.join(HERE, "outputs_v2_vitl")
PARTIAL = os.environ.get("S37_ALLOW_PARTIAL") == "1"
SFX = "_PARTIAL_DRYRUN" if PARTIAL else ""
OUT = os.path.join(OUT_META, "region_terms" + SFX)
AXES_OUT = os.path.join(OUT_META, "region_axes" + SFX)
SAE_OUT = os.path.join(OUT_META, "region_sae" + SFX)
STREAM_MARKER = os.path.join(OUT_META, "PATCH_STREAM_CERTIFIED.marker")
BRIDGE_MARKER = os.path.join(HERE, "outputs_v2_7b/dinotxt_bridge/DINOTXT_BRIDGE_CERTIFIED.marker")
TERM_CACHE = os.path.join(R, "v2_data/caption_campaign/caption_terms_cache.parquet")
# Union caption set (user ruling 2026-09-11 ~10:20, DECISIONS): the targeted pass adds 69,965 frames
# (molmo2 + gemma4, same extractor config, disjoint from the stratified 55,971) — the caption channel
# runs over main ∪ targeted, deduplicated by image_uid with the main store first.
TERM_CACHES = [TERM_CACHE, os.path.join(R, "v2_data/caption_campaign/targeted/regional_atoms/caption_terms_cache.parquet")]
INVENTORY_TOP400 = os.path.join(R, "v2_data/curation/a2_vocab_inventory.json")
MANIFEST = os.path.join(HERE, "outputs_v2_7b/manifest.parquet")
VOCAB_FLOOR = 50
Q_FDR = 0.05
AGREE_OVERLAP, AGREE_RHO = 3, 0.3
SEED = 20260902
CELLS = 64


def log(m):
    print(f"[s37 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def module_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# =============================================================================
# Core statistics
# =============================================================================
def fw_matrix(P, on, prior_p):
    """P: (n_frames, V) bool/float presence; on: (n_frames,) weights in [0, inf) for one
    condition (0 = off). Returns z (V,) of term presence in ON frames vs OFF frames."""
    w = on > 0
    y_a = P[w].sum(0); y_b = P[~w].sum(0)
    return PT.fw_z(y_a, float(w.sum()), y_b, float((~w).sum()), prior_p)


def block_null_max(P, on, prior_p, blocks, n_perm, rng):
    """Null of max|z| over terms when the condition vector is block-permuted across frames."""
    order_of, by_size = S32._blocks_index(blocks)
    n = len(blocks)
    out = np.empty(n_perm)
    for p in range(n_perm):
        perm = S32._block_perm(order_of, by_size, rng, n)
        out[p] = np.abs(fw_matrix(P, on[perm], prior_p)).max()
    return out


def _block_perms_torch(order_of, by_size, gen, n, n_perm, device):
    """n_perm block permutations (blocks swapped within equal-size classes) drawn on the device —
    the same null as S32._block_perm, vectorised over draws (2026-09-06: the per-draw Python loop
    made ~30k conditions x 100 draws infeasible)."""
    import torch
    perm = torch.empty((n_perm, n), dtype=torch.int64, device=device)
    for size, bs in by_size.items():
        stack = torch.from_numpy(np.stack([order_of[b] for b in bs]).astype(np.int64)).to(device)   # (nb, size)
        tgt = torch.argsort(torch.rand((n_perm, len(bs)), generator=gen, device=device), dim=1)   # (n_perm, nb)
        perm[:, stack.reshape(-1)] = stack[tgt].reshape(n_perm, -1)
    return perm


def channel_a_one_torch(Pt, tot, on, prior_p_t, bidx, n_perm, gen, alpha=Q_FDR):
    """channel_a_one on the device: identical Fightin'-Words z (PT.fw_z algebra, A0 prior) and the
    same maxT block-permutation null; the permutations are drawn on the device. Pt: (F, V) fp32
    presence; tot: (V,) column sums; on: (F,) numpy weights (>0 = ON)."""
    import torch
    if 1.0 / (n_perm + 1) > alpha:
        raise ValueError("null resolution insufficient for alpha")
    order_of, by_size = bidx
    F = Pt.shape[0]
    w = torch.from_numpy((np.asarray(on) > 0).astype(np.float32)).to(Pt.device)
    perms = _block_perms_torch(order_of, by_size, gen, F, n_perm, Pt.device)
    ON = torch.cat([w[None], w[perms]], 0)                            # row 0 = observed condition
    y_a = ON @ Pt                                                     # exact integer counts in fp32
    n_a = ON.sum(1, keepdim=True)
    y_b = tot[None] - y_a; n_b = F - n_a
    a_w = PT.A0 * prior_p_t
    la = torch.log((y_a + a_w) / (n_a + PT.A0 - y_a - a_w))
    lb = torch.log((y_b + a_w) / (n_b + PT.A0 - y_b - a_w))
    z_all = (la - lb) / torch.sqrt(1.0 / (y_a + a_w) + 1.0 / (y_b + a_w))
    z = z_all[0]; null = z_all[1:].abs().max(1).values
    pv = (1 + (null[None, :] >= z.abs()[:, None]).sum(1)).double() / (n_perm + 1)
    sig = (pv <= alpha) & (z > 0)
    return z.double().cpu().numpy(), pv.cpu().numpy(), sig.cpu().numpy()


def _torch_setup(P, prior_p, blocks, device):
    """Device copies for channel_a_one_torch (TF32 off: the counts must stay exact)."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(device)
    tot = Pt.sum(0)
    prior_p_t = torch.from_numpy(np.asarray(prior_p, np.float32)).to(device)
    gen = torch.Generator(device=device); gen.manual_seed(SEED)
    return Pt, tot, prior_p_t, S32._blocks_index(blocks), gen


def bh(pv, q):
    pv = np.asarray(pv); m = pv.size
    if m == 0:
        return np.zeros(0, bool)
    o = np.argsort(pv); ranked = pv[o] * m / np.arange(1, m + 1)
    ok = ranked <= q
    if not ok.any():
        return np.zeros(m, bool)
    kmax = np.flatnonzero(ok).max()
    res = np.zeros(m, bool); res[o[:kmax + 1]] = True
    return res


def channel_a_one(P, on, prior_p, blocks, n_perm, rng, alpha=Q_FDR):
    """One condition (atom or pole): z per term; maxT (Westfall-Young) block-permutation null —
    the null of max|z| over ALL terms — gives per-term FAMILY-WISE p-values directly; reject at
    alpha (Amendment 1: FWER per condition, stricter than the registered FDR; BH on permutation
    p-values is infeasible at V ~ 1e4 because min p = 1/(n_perm+1)). Requires the resolution
    guard 1/(n_perm+1) <= alpha."""
    if 1.0 / (n_perm + 1) > alpha:
        raise ValueError("null resolution insufficient for alpha")
    z = fw_matrix(P, on, prior_p)
    null = block_null_max(P, on, prior_p, blocks, n_perm, rng)
    pv = (1 + (null[None, :] >= np.abs(z)[:, None]).sum(1)) / (n_perm + 1)
    sig = (pv <= alpha) & (z > 0)
    return z, pv, sig


def overlap_at(a, b, k=10):
    return len(set(a[:k]) & set(b[:k]))


def spearman(ra, rb):
    """Spearman rho between two full rankings given as arrays of term indices (best first)."""
    V = len(ra)
    pa = np.empty(V); pb = np.empty(V)
    pa[np.asarray(ra)] = np.arange(V); pb[np.asarray(rb)] = np.arange(V)
    return float(np.corrcoef(pa, pb)[0, 1])


def heat_inherited(A_cells, term_frames):
    """A_cells: (F, cells) atom activation per cell; term_frames: bool (F,) -> (cells,) mean
    firing rate on the term's frames (inherited localization)."""
    return (A_cells[term_frames] > 0).mean(0)


def heat_direct(S_cells, term_frames, blocks, rng, n_perm=50):
    """S_cells: (F, cells) a per-cell statistic (axis score or atom firing); z per cell of the
    term-frame mean vs non-term mean against the block null."""
    d = S_cells[term_frames].mean(0) - S_cells[~term_frames].mean(0)
    order_of, by_size = S32._blocks_index(blocks)
    n = len(blocks)
    null = np.empty((n_perm, S_cells.shape[1]))
    for p in range(n_perm):
        tf = term_frames[S32._block_perm(order_of, by_size, rng, n)]
        null[p] = S_cells[tf].mean(0) - S_cells[~tf].mean(0)
    return d / np.maximum(null.std(0), 1e-9)


def frame_mean_scores(S, scale, gi):
    """Frame-mean axis scores (len(gi), K) from a region-score store S (N, cells, K). An int8 store
    (s35 `score --dtype int8`) keeps code = rint(value / scale) with one fp16 scale per (row, cell), so
    value = code * scale and the scale is applied before the mean over cells (AUD F53: the 09-19 run
    averaged the bare codes, weighting each cell by 1 / its scale). An int8 store without its scale is refused."""
    x = np.asarray(S[gi], dtype=np.float32)
    if S.dtype == np.int8:
        if scale is None:
            raise SystemExit("REFUSED: int8 region scores without their .scale.npy sidecar")
        x *= np.asarray(scale[gi], dtype=np.float32)[:, :, None]
    return x.mean(1)


# =============================================================================
# Ø audit
# =============================================================================
FORBIDDEN = [r"you are an?", r"describe (the|this) (image|photo|scene)", r"answer:", r"assistant:",
             r"<\|im_start\|>", r"\bprompt\s*=", r"system prompt"]


def o_audit(source_path=__file__, emitted_terms=None, vocabulary=None):
    src = open(source_path).read().lower()
    hits = [pat for pat in FORBIDDEN if re.search(pat, src.replace("forbidden = [", ""))]
    hits = [h for h in hits if not src.count(h.lower()) <= 1]      # the list itself is not a hit
    ok_terms = True
    n_out = 0
    if emitted_terms is not None and vocabulary is not None:
        vocab = set(vocabulary)
        n_out = len(set(emitted_terms) - vocab)
        ok_terms = n_out == 0
    return {"static_hits": hits, "static_ok": not hits, "emitted_outside_inventory": n_out, "terms_ok": ok_terms}


# =============================================================================
# Battery
# =============================================================================
def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res, gates = {}, {}
    # (a) channel-A recovery with FDR held under the block null
    F, V, n_atoms, n_planted = 6000, 400, 30, 20
    blocks = np.arange(F) // 40
    zipf = 1.0 / np.arange(1, V + 1) ** 0.8; base_p = 0.35 * zipf / zipf.max() + 0.01
    P = (rng.random((F, V)) < base_p[None, :]).astype(np.float32)
    A = (rng.random((F, n_atoms)) < 0.12) * rng.uniform(0.5, 2.0, size=(F, n_atoms))
    planted = [(a, t) for a, t in zip(range(n_planted), rng.choice(V, n_planted, replace=False))]
    for a, t in planted:
        on = A[:, a] > 0
        P[on, t] = (rng.random(on.sum()) < 0.75)              # strongly enriched on the atom's frames
    prior_p = np.maximum(P.mean(0), 1e-4); prior_p /= prior_p.sum()
    tp = fp = 0; n_sig_unplanted = 0; sig_lists = {}
    for a in range(n_atoms):
        z, pv, sig = channel_a_one(P, A[:, a], prior_p, blocks, 100, rng)
        sig_lists[a] = np.flatnonzero(sig)
        pt = dict(planted).get(a)
        if pt is not None:
            tp += bool(sig[pt]); fp += int(sig.sum() - bool(sig[pt]))
        else:
            n_sig_unplanted += int(sig.sum())
    res["a_channel_a"] = {"planted_recovered": tp, "n_planted": n_planted, "false_on_planted_atoms": fp,
                          "false_on_unplanted_atoms": n_sig_unplanted,
                          "false_rate_per_atom": (fp + n_sig_unplanted) / n_atoms}
    gates["a_planted_recovered"] = tp >= 0.9 * n_planted
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if has_cuda:
        Pt, tot, prior_p_t, bidx, gen = _torch_setup(P, prior_p, blocks, "cuda")
        tp_g = fp_g = 0; n_sig_unplanted_g = 0; dz = 0.0
        for a in range(n_atoms):
            z_g, pv_g, sig_g = channel_a_one_torch(Pt, tot, A[:, a], prior_p_t, bidx, 100, gen)
            dz = max(dz, float(np.abs(z_g - fw_matrix(P, A[:, a], prior_p)).max()))
            pt = dict(planted).get(a)
            if pt is not None:
                tp_g += bool(sig_g[pt]); fp_g += int(sig_g.sum() - bool(sig_g[pt]))
            else:
                n_sig_unplanted_g += int(sig_g.sum())
        res["a_channel_a_torch"] = {"planted_recovered": tp_g, "false_on_planted_atoms": fp_g,
                                    "false_on_unplanted_atoms": n_sig_unplanted_g, "max_abs_dz_vs_cpu": dz}
        gates["a_torch_planted_recovered"] = tp_g >= 0.9 * n_planted
        gates["a_torch_fwer_held"] = (fp_g + n_sig_unplanted_g) / n_atoms <= 0.1
        gates["a_torch_z_matches_cpu"] = dz < 1e-3
    gates["a_fwer_held"] = (fp + n_sig_unplanted) <= max(1, 0.1 * n_atoms)     # false rejections at ~alpha per condition
    log(f"(a) channel A: {tp}/{n_planted} planted recovered, false {fp + n_sig_unplanted} over {n_atoms} atoms")
    # (b) localization: planted atom fires in a fixed cell set; inherited heat map == planted;
    #     direct heat map fires on the same cells
    cells = 64
    cellset = np.zeros(cells, bool); cellset[[0, 1, 2, 8, 9, 10]] = True
    Ac = np.zeros((F, cells), np.float32)
    on = A[:, 0] > 0
    Ac[np.ix_(on, cellset)] = rng.uniform(0.5, 2.0, size=(on.sum(), cellset.sum()))
    tf = P[:, planted[0][1]] > 0
    hi = heat_inherited(Ac, tf)
    corr_i = float(np.corrcoef(hi, cellset.astype(float))[0, 1])
    S = Ac + 0.3 * rng.standard_normal((F, cells)).astype(np.float32)
    hd = heat_direct(S, tf, blocks, rng, 50)
    corr_d = float(np.corrcoef(hd, cellset.astype(float))[0, 1])
    res["b_localization"] = {"inherited_corr": corr_i, "direct_corr": corr_d,
                             "direct_z_on_cells": float(hd[cellset].mean()), "direct_z_off_cells": float(np.abs(hd[~cellset]).mean())}
    gates["b_inherited_map"] = corr_i >= 0.95
    gates["b_direct_map"] = corr_d >= 0.8 and hd[cellset].mean() > 3
    log(f"(b) localization: inherited corr {corr_i:.3f}, direct corr {corr_d:.3f}")
    # (c) channel-B ranking: region tokens = planted term vector + noise -> top-1 recovered
    d = 128
    T = rng.standard_normal((V, d)).astype(np.float32); T /= np.linalg.norm(T, axis=1, keepdims=True)
    which = rng.integers(0, V, size=2000)
    Rg = T[which] + (1.0 / np.sqrt(d)) * rng.standard_normal((2000, d)).astype(np.float32)   # cos ~ 0.7 to the true term
    Rg /= np.linalg.norm(Rg, axis=1, keepdims=True)
    top = (Rg @ T.T).argmax(1)
    res["c_channel_b_top1"] = float((top == which).mean())
    gates["c_channel_b_top1"] = res["c_channel_b_top1"] >= 0.95
    # (c2) the amended core: a shared hub direction is added to every term and region (modality gap +
    # hubness); raw cosine then ranks the hub-nearest term first, the centered hub-corrected z must
    # still recover the planted term as top-1 and put it above the family-wise bar.
    import torch as _torch
    dev = "cuda" if _torch.cuda.is_available() else "cpu"
    h = rng.standard_normal(d).astype(np.float32); h /= np.linalg.norm(h)
    lam = rng.uniform(0.0, 3.0, size=(V, 1)).astype(np.float32)        # term-specific hub loading -> hub terms
    Th = T + lam * h; Th /= np.linalg.norm(Th, axis=1, keepdims=True)
    Rh = Rg + 1.5 * h; Rh /= np.linalg.norm(Rh, axis=1, keepdims=True)
    Tt = _torch.from_numpy(Th).to(dev); mu_txt = Tt.mean(0); Tc = Tt - mu_txt; Tc = Tc / Tc.norm(dim=1, keepdim=True)
    mu_img, m_t, s_t, null = channel_b_reference(Rh, Tc, dev, n_ref=2000, n_perm=50, n_cond=20, seed=SEED)
    bar = float(np.quantile(null, 0.95))
    hits = above = 0; n_cond = 40
    for j in range(n_cond):
        t_ = int(which[j]); sel = np.flatnonzero(which == t_)
        if sel.size < 1:
            continue
        z, _ = channel_b_condition(Rh[sel], np.ones(sel.size, np.float32), Tc, mu_img, m_t, s_t, dev)
        zc = z.cpu().numpy(); hits += int(zc.argmax() == t_); above += int(zc[t_] >= bar)
    raw_top1 = float(((Rh @ Th.T).argmax(1) == which).mean())
    res["c2_channel_b_hub"] = {"raw_cosine_top1_under_hub": raw_top1, "centered_z_top1": hits / n_cond,
                               "planted_above_bar": above / n_cond, "bar": bar}
    gates["c2_centered_top1"] = hits / n_cond >= 0.95
    gates["c2_hub_matters"] = raw_top1 < hits / n_cond                     # the raw ranking is hub-dominated
    gates["c2_planted_above_bar"] = above / n_cond >= 0.9
    # (d) agreement statistic
    ra = rng.permutation(V); rb = rng.permutation(V)
    res["d_agreement"] = {"identical_overlap": overlap_at(ra, ra), "identical_rho": spearman(ra, ra),
                          "independent_overlap": overlap_at(ra, rb), "independent_rho": spearman(ra, rb),
                          "expected_independent_overlap": 100 / V}
    gates["d_identical"] = res["d_agreement"]["identical_overlap"] == 10 and abs(res["d_agreement"]["identical_rho"] - 1) < 1e-9
    gates["d_independent"] = res["d_agreement"]["independent_overlap"] <= 2 and abs(res["d_agreement"]["independent_rho"]) < 0.15
    # (e) Ø audit: static + emitted terms must be inventory members
    aud = o_audit(__file__, emitted_terms=["sky", "tree"], vocabulary=["sky", "tree", "road"])
    aud_bad = o_audit(__file__, emitted_terms=["sky", "made-up-label"], vocabulary=["sky", "tree"])
    res["e_o_audit"] = {"static": aud, "catches_outside_term": not aud_bad["terms_ok"]}
    gates["e_static_clean"] = aud["static_ok"]
    gates["e_catches_outside_term"] = not aud_bad["terms_ok"]
    # (f) int8 region-score decoding (AUD F53): an s35 int8 store (per-(row, cell) max-abs scale) must give the
    # float frame means and the same top-decile pole frames; the bare-code mean must not; a missing scale is refused
    rf = np.random.default_rng(SEED + 6)
    nf, nk = 400, 16
    vals = (rf.standard_normal((nf, CELLS, nk)) * rf.uniform(0.2, 3.0, (nf, CELLS, 1))).astype(np.float32)
    sc_ = np.maximum(np.abs(vals).max(-1, keepdims=True) / 127.0, 1e-8)
    q8 = np.clip(np.rint(vals / sc_), -127, 127).astype(np.int8); sc16 = sc_[..., 0].astype(np.float16)
    gi_ = np.sort(rf.permutation(nf)[:300])
    ref = vals[gi_].mean(1); got = frame_mean_scores(q8, sc16, gi_); bare = q8[gi_].astype(np.float32).mean(1)

    def decile_jaccard(a, b):
        out = []
        for k in range(a.shape[1]):
            ta = set(np.flatnonzero(a[:, k] >= np.quantile(a[:, k], 0.9))); tb = set(np.flatnonzero(b[:, k] >= np.quantile(b[:, k], 0.9)))
            out.append(len(ta & tb) / max(len(ta | tb), 1))
        return float(np.mean(out))
    try:
        frame_mean_scores(q8, None, gi_); refused = False
    except SystemExit:
        refused = True
    f16 = vals.astype(np.float16)
    res["f_int8_decoding"] = {"rel_err": float(np.abs(got - ref).max() / np.abs(ref).max()),
                              "decile_jaccard_decoded": decile_jaccard(got, ref), "decile_jaccard_bare_codes": decile_jaccard(bare, ref),
                              "missing_scale_refused": refused,
                              "fp16_store_rel_err": float(np.abs(frame_mean_scores(f16, None, gi_) - ref).max() / np.abs(ref).max())}
    gates["f_int8_decoded_matches_float"] = res["f_int8_decoding"]["rel_err"] < 0.02 and res["f_int8_decoding"]["decile_jaccard_decoded"] >= 0.95
    gates["f_bare_codes_differ"] = res["f_int8_decoding"]["decile_jaccard_bare_codes"] < 0.9
    gates["f_missing_scale_refused"] = refused
    gates["f_fp16_store_unchanged"] = res["f_int8_decoding"]["fp16_store_rel_err"] < 1e-3
    log(f"(f) int8 decoding: {res['f_int8_decoding']}")
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']}")
    json.dump(res, open(os.path.join(BATTERY_DIR, "battery_report.json"), "w"), indent=1, default=float)
    if res["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(MARKER, "w"))
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("module_sha1") == module_sha()


# =============================================================================
# Real data
# =============================================================================
def _refuse(need=()):
    if not marker_valid():
        raise SystemExit("REFUSED: region-terms battery marker missing/stale — run `battery`")
    if not PARTIAL:
        for m in (STREAM_MARKER, BRIDGE_MARKER) + tuple(need):
            if not os.path.exists(m):
                raise SystemExit(f"REFUSED: {m} missing")


def cmd_vocab(a):
    """The measured vocabulary (verbatim, with counts) + the bridge top-400 subset flag."""
    import pandas as pd
    import collections
    os.makedirs(OUT, exist_ok=True)
    parts, seen, srcs = [], set(), {}
    for cp in TERM_CACHES:
        if not os.path.exists(cp):
            log(f"vocab: caption cache absent, skipped: {cp}")
            continue
        dd = pd.read_parquet(cp)
        dd = dd[~dd.image_uid.isin(seen)]                     # main store first; a uid is never double-counted
        seen.update(dd.image_uid.unique())
        srcs[os.path.basename(os.path.dirname(cp)) or "main"] = int(dd.image_uid.nunique())
        parts.append(dd)
    d = pd.concat(parts, ignore_index=True)
    log(f"vocab: caption sources {srcs} -> {d.image_uid.nunique():,} frames, models {sorted(d.model.unique())}")
    frames = collections.defaultdict(set)
    per_model = collections.defaultdict(lambda: collections.Counter())
    for u, m, t in zip(d.image_uid, d.model, d.terms):
        tt = [str(x) for x in t]
        frames[u].update(tt); per_model[m].update(set(tt))
    cnt = collections.Counter()
    for u, s in frames.items():
        cnt.update(s)
    top400 = set(t for t, _ in json.load(open(INVENTORY_TOP400))["top500"] if " " not in t)
    top400 = set(list(sorted(top400, key=lambda t: -cnt.get(t, 0)))[:400])
    rows = [(t, c, " " in t, t in top400) + tuple(per_model[m].get(t, 0) for m in sorted(per_model))
            for t, c in cnt.items() if c >= VOCAB_FLOOR]
    voc = pd.DataFrame(rows, columns=["term", "n_frames", "multiword", "bridge_top400"] + [f"n_{m}" for m in sorted(per_model)])
    # deterministic order (2026-09-06 defect: an unstable sort among n_frames ties re-ordered the vocabulary
    # between runs while the cached text matrices kept the old row order -> scrambled term embeddings)
    voc = voc.sort_values(["n_frames", "term"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    voc["term_id"] = np.arange(len(voc))
    voc.to_parquet(os.path.join(OUT, "vocabulary.parquet"), index=False)
    # frame x term presence (sparse) over the caption frames — the channel-A input
    from scipy import sparse
    uids = sorted(frames); ti = {t: i for i, t in enumerate(voc.term)}
    rows_, cols_ = [], []
    for i, u in enumerate(uids):
        for t in frames[u]:
            j = ti.get(t)
            if j is not None:
                rows_.append(i); cols_.append(j)
    P = sparse.csr_matrix((np.ones(len(rows_), np.float32), (rows_, cols_)), shape=(len(uids), len(voc)))
    sparse.save_npz(os.path.join(OUT, "presence.npz"), P)
    vs = vocab_sha(voc)
    for mat in ("text_patch_matrix", "text_full_matrix"):                # cached text matrices must match THIS vocabulary
        mp = os.path.join(OUT, mat + ".npy"); mm = os.path.join(OUT, mat + "_meta.json")
        if os.path.exists(mp):
            have = json.load(open(mm)).get("vocab_sha1") if os.path.exists(mm) else None
            if have != vs:
                log(f"vocab: {mat}.npy was built for another vocabulary order (sha {have} != {vs}) -> removed; it is rebuilt from this vocabulary")
                os.remove(mp)
    json.dump({"n_frames": len(uids), "n_terms": int(len(voc)), "n_multiword": int(voc.multiword.sum()), "vocab_sha1": vs,
               "caption_sources": srcs,
               "n_bridge_top400": int(voc.bridge_top400.sum()), "floor": VOCAB_FLOOR, "models": sorted(per_model),
               "source": TERM_CACHE, "uids": uids, "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(OUT, "vocabulary_meta.json"), "w"))
    log(f"vocab: {len(voc):,} terms (>= {VOCAB_FLOOR} frames; {int(voc.multiword.sum()):,} multi-word; "
        f"{int(voc.bridge_top400.sum())} in the bridge top-400) over {len(uids):,} caption frames")
    return 0


def _primary_cfg():
    """The reg.-2 primary config directory (follows S36_TAG, e.g. the 20-epoch refit `_e20`)."""
    import s36_region_sae as S36
    return S36.cfg_name(8, "vitl", 32768, 64, 0)


def vocab_sha(voc):
    """sha1 of the ordered term list — the identity every text matrix must carry."""
    return hashlib.sha1("\n".join(map(str, voc.term)).encode()).hexdigest()


def _caption_frame_rows():
    """Caption frames -> (global_index, stem, row, block5km) via the manifest image_uid."""
    import pandas as pd
    meta = json.load(open(os.path.join(OUT, "vocabulary_meta.json")))
    man = pd.read_parquet(MANIFEST, columns=["image_uid", "global_index", "embedding_file", "row_index_in_file",
                                             "lv95_easting", "lv95_northing"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    man = man.set_index("image_uid").loc[meta["uids"]]
    man["block5km"] = (np.floor(man.lv95_easting.values / 5000).astype(np.int64) * 100000 +
                       np.floor(man.lv95_northing.values / 5000).astype(np.int64))
    return man.reset_index()


def _region_codes_for_frames(fr_rows):
    """Frame-max atom activations + per-cell firing for the caption frames from the corpus
    codes (reg. 2 score stage); frames whose shard is not scored are dropped (reported)."""
    from scipy import sparse
    sm = json.load(open(os.path.join(SAE_OUT, _primary_cfg(), "score_meta.json")))
    cd = sm["dir"]
    have = np.array([os.path.exists(os.path.join(cd, s + ".codes.npz")) for s in fr_rows.stem])
    fr_rows = fr_rows[have].reset_index(drop=True)
    parts, cell_parts = [], []
    from s36_region_sae import load_codes
    for st, g in fr_rows.groupby("stem", sort=False):
        A = load_codes(os.path.join(cd, st + ".codes.npz"))
        rows = (g.row_index_in_file.values[:, None] * CELLS + np.arange(CELLS)[None, :]).ravel()
        blk = A[rows].tocoo()                                     # (n*cells, M), ~64 nnz per row
        M = blk.shape[1]
        fmax = np.zeros((len(g), M), np.float32)
        np.maximum.at(fmax, (blk.row // CELLS, blk.col), blk.data)
        parts.append(sparse.csr_matrix(fmax))
        cell_parts.append(sparse.csr_matrix((np.ones(blk.nnz, np.uint8), (blk.row, blk.col)), shape=blk.shape))
    Fm = sparse.vstack(parts).tocsr()
    cells = sparse.vstack(cell_parts).tocsc()                     # (F*cells, M) firing, sparse (dense was ~117 GB)
    return fr_rows, Fm, cells, int(have.sum()), int((~have).sum())


def cmd_channel_a(a):
    """Atom <-> term and axis-pole <-> term via Fightin'-Words + block null + BH; inherited and
    direct localization maps for the significant (atom, term) pairs."""
    import pandas as pd
    from scipy import sparse
    _refuse(need=(os.path.join(SAE_OUT, "REGION_SAE_DONE.marker"), os.path.join(AXES_OUT, "REGION_AXES_DONE.marker")))
    voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
    P = sparse.load_npz(os.path.join(OUT, "presence.npz")).tocsr()
    fr = _caption_frame_rows()
    fr, Fm, cells_csc, n_have, n_miss = _region_codes_for_frames(fr)
    keep = pd.Index(json.load(open(os.path.join(OUT, "vocabulary_meta.json")))["uids"]).get_indexer(fr.image_uid)
    P = P[keep].toarray().astype(np.float32)
    blocks = fr.block5km.values
    prior_p = np.maximum(P.mean(0), 1e-5); prior_p /= prior_p.sum()
    rng = np.random.default_rng(SEED)
    atoms = np.flatnonzero(np.asarray((Fm > 0).sum(0)).ravel() >= a.min_frames)
    import torch
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        Pt, tot, prior_p_t, bidx, gen = _torch_setup(P, prior_p, blocks, "cuda")
        def one(on):
            return channel_a_one_torch(Pt, tot, on, prior_p_t, bidx, a.n_perm, gen)
        # identity check of the statistic against the certified CPU form on the first atoms
        dz = max(float(np.abs(one(Fm[:, at].toarray().ravel())[0] - fw_matrix(P, Fm[:, at].toarray().ravel(), prior_p)).max())
                 for at in atoms[:3])
        log(f"channel A on GPU: max |z_gpu - z_cpu| over 3 atoms = {dz:.2e}")
        if dz > 1e-3:
            raise SystemExit("REFUSED: GPU channel-A statistic disagrees with the certified CPU form")
    else:
        def one(on):
            return channel_a_one(P, on, prior_p, blocks, a.n_perm, rng)
    log(f"channel A: {len(fr):,} caption frames with codes ({n_miss} without), {len(atoms):,} atoms with >= {a.min_frames} frames, "
        f"{P.shape[1]:,} terms, {a.n_perm} block permutations, device {'cuda' if use_gpu else 'cpu'}")
    recs = []
    t0 = time.time()
    for i, at in enumerate(atoms):
        on = Fm[:, at].toarray().ravel()
        z, pv, sig = one(on)
        order = np.argsort(-z)
        recs.append({"atom": int(at), "n_frames_on": int((on > 0).sum()), "n_sig": int(sig.sum()),
                     "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": z[order[:50]].tolist(),
                     "sig_terms": [str(voc.term[j]) for j in np.flatnonzero(sig)[np.argsort(-z[sig])]],
                     "q_top": pv[order[:50]].tolist()})
        if (i + 1) % 200 == 0:
            log(f"  atoms {i + 1}/{len(atoms)}, {(time.time() - t0) / 60:.1f} min")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(recs).to_parquet(os.path.join(OUT, "atom_terms_channel_a.parquet"), index=False)
    # axis poles (reg. 1 8x8 raw + centered, frame-mean scores of the caption frames)
    pole_recs = []
    for variant in ("raw", "centered"):
        sp = os.path.join(AXES_OUT, "scores", f"scores8_{variant}.npy")
        if not os.path.exists(sp):
            log(f"channel A poles: {sp} absent, variant {variant} skipped")
            continue
        S = np.load(sp, mmap_mode="r")
        scp = sp[:-len(".npy")] + ".scale.npy"
        fm = frame_mean_scores(S, np.load(scp, mmap_mode="r") if os.path.exists(scp) else None, fr.global_index.values)   # (F, K)
        log(f"channel A poles: {variant} frame-mean scores {fm.shape} from {S.dtype} store{' x per-cell scale' if S.dtype == np.int8 else ''}")
        for k in range(fm.shape[1]):
            for sign, name in ((1, "+"), (-1, "-")):
                v = sign * fm[:, k]
                on = (v >= np.quantile(v, 0.9)).astype(np.float32)
                z, pv, sig = one(on)
                order = np.argsort(-z)
                pole_recs.append({"variant": variant, "axis": k, "pole": name, "n_sig": int(sig.sum()),
                                  "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": z[order[:50]].tolist(),
                                  "sig_terms": [str(voc.term[j]) for j in np.flatnonzero(sig)[np.argsort(-z[sig])]]})
    pd.DataFrame(pole_recs).to_parquet(os.path.join(OUT, "axis_pole_terms_channel_a.parquet"), index=False)
    # localization for the top significant pair of each atom (inherited + direct)
    loc = {}
    for r in recs[: a.max_loc_atoms]:
        if not r["sig_terms"]:
            continue
        t = int(voc.index[voc.term == r["sig_terms"][0]][0])
        tf = P[:, t] > 0
        Ac = cells_csc[:, r["atom"]].toarray().reshape(len(fr), CELLS).astype(np.float32)
        loc[f"{r['atom']}::{r['sig_terms'][0]}"] = {"inherited": heat_inherited(Ac, tf).tolist(),
                                                   "direct_z": heat_direct(Ac, tf, blocks, rng, 50).tolist()}
    json.dump(loc, open(os.path.join(OUT, "term_localization_channel_a.json"), "w"))
    aud = o_audit(__file__, emitted_terms=[t for r in recs for t in r["ranked_terms"]], vocabulary=list(voc.term))
    json.dump({"n_atoms": len(atoms), "n_frames": len(fr), "n_frames_without_codes": n_miss, "n_perm": a.n_perm,
               "n_poles": len(pole_recs), "o_audit": aud, "partial": PARTIAL, "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(OUT, "channel_a_meta.json"), "w"), indent=1)
    log(f"channel A DONE: {len(atoms)} atoms, {len(pole_recs)} poles; Ø audit {aud}")
    return 0


def build_text_matrices(voc, device):
    """Both DINO.txt text matrices (full-frame Tf and patch-aligned Tp) from the ordered vocabulary in one
    pass of the certified bridge (block-wise; embed_texts keeps a block's 80x templates on the GPU); metas
    carry the vocabulary sha so a stale matrix is refused/rebuilt, never silently reused."""
    import torch
    import dinotxt_bridge as DB
    model, tok, prov = DB._model()
    terms = list(voc.term); pf, pp = [], []
    t0 = time.time()
    for i in range(0, len(terms), 500):
        Tf_b, Tp_b = DB.embed_texts(model, tok, terms[i:i + 500], chunk=256)
        pf.append(np.asarray(Tf_b, np.float32).astype(np.float16)); pp.append(np.asarray(Tp_b, np.float32).astype(np.float16))
        del Tf_b, Tp_b; torch.cuda.empty_cache()
        if (i // 500) % 5 == 0:
            log(f"  text matrices {min(i + 500, len(terms))}/{len(terms)} terms, {(time.time() - t0) / 60:.1f} min")
    del model; torch.cuda.empty_cache()
    vs = vocab_sha(voc)
    for name, parts in (("text_full_matrix", pf), ("text_patch_matrix", pp)):
        M = np.concatenate(parts); np.save(os.path.join(OUT, name + ".npy"), M)
        json.dump({"n_terms": int(len(voc)), "dim": int(M.shape[1]), "vocab_sha1": vs, "provenance": prov, "block_terms": 500,
                   "vocabulary": "vocabulary.parquet", "templates": "meta_templates (80)", "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "seconds": time.time() - t0}, open(os.path.join(OUT, name + "_meta.json"), "w"), indent=1)
    log(f"text matrices rebuilt for vocabulary sha {vs} ({len(terms):,} terms, {(time.time() - t0) / 60:.1f} min)")


def _center(X, mu, device):
    """L2-normalise rows, remove the modality mean mu (a normalised-token mean), re-normalise."""
    import torch
    xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    xb = xb / xb.norm(dim=1, keepdim=True).clamp_min(1e-6) - mu
    return xb / xb.norm(dim=1, keepdim=True).clamp_min(1e-6)


def channel_b_reference(Xf, Tc, device, n_ref=200000, n_perm=100, n_cond=2000, seed=SEED):
    """Amendment 2 (2026-09-06): the image-side modality mean mu_img over n_ref random fit-sample
    regions; per-term reference mean m_t / sd s_t of the centered cosine over those regions (the
    hub correction: a term that is close to everything is scored against its own baseline); and the
    maxT null over terms of the standardised mean for random region sets of size n_cond (n_perm draws)
    -> the per-condition family-wise bar (alpha 0.05). The standardised statistic is scale-free in n,
    so the bar is applied to conditions of other sizes too (reported)."""
    import torch
    rng = np.random.default_rng(seed)
    N = Xf.shape[0]
    ref = np.sort(rng.choice(N, min(n_ref, N), replace=False))
    Xr = torch.from_numpy(np.ascontiguousarray(Xf[ref], dtype=np.float32)).to(device)
    Xr = Xr / Xr.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mu_img = Xr.mean(0)
    Xr = Xr - mu_img; Xr = Xr / Xr.norm(dim=1, keepdim=True).clamp_min(1e-6)
    V = Tc.shape[0]
    sums = torch.zeros(V, dtype=torch.float64, device=device); sq = torch.zeros_like(sums)
    for s0 in range(0, len(ref), 16384):
        c = Xr[s0:s0 + 16384] @ Tc.T
        sums += c.sum(0).double(); sq += (c * c).sum(0).double()
    m_t = (sums / len(ref)); s_t = torch.sqrt(torch.clamp(sq / len(ref) - m_t * m_t, min=1e-12))
    m_t = m_t.float(); s_t = s_t.float()
    null = np.empty(n_perm)
    for p in range(n_perm):
        sel = torch.from_numpy(rng.choice(len(ref), n_cond, replace=False)).to(device)
        c = (Xr[sel] @ Tc.T).mean(0)
        null[p] = float(((c - m_t) / (s_t / np.sqrt(n_cond))).abs().max())
    return mu_img, m_t, s_t, null


def channel_b_condition(Xt, w, Tc, mu_img, m_t, s_t, device):
    """One condition (atom or pole): weighted mean centered cosine over its regions per term, and the
    hub-corrected z = (mean - m_t) / (s_t / sqrt(n_eff)) with the Kish effective n of the weights."""
    import torch
    xb = _center(Xt, mu_img, device)
    wt = torch.from_numpy(np.asarray(w, np.float32)).to(device); wt = wt / wt.sum()
    c = xb @ Tc.T
    mean_c = (c * wt[:, None]).sum(0)
    n_eff = float(1.0 / (wt * wt).sum())
    z = (mean_c - m_t) / (s_t / np.sqrt(n_eff))
    return z, mean_c


def cmd_channel_b(a):
    """DINO.txt region x term scoring (Amendment 2: per-modality centering + hub-corrected reference +
    maxT bar): per-atom / per-pole z-rankings from the fit-sample regions (top-activating), and per-region
    top-3 hub-corrected terms corpus-wide."""
    import shutil
    import torch
    import pandas as pd
    from scipy import sparse
    import dinotxt_bridge as DB
    import extract_vitl_patch_stream as X
    _refuse(need=(os.path.join(SAE_OUT, "REGION_SAE_DONE.marker"),))
    voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
    tp = os.path.join(OUT, "text_patch_matrix.npy")
    vs = vocab_sha(voc)
    mp = os.path.join(OUT, "text_patch_matrix_meta.json")
    if os.path.exists(tp) and (not os.path.exists(mp) or json.load(open(mp)).get("vocab_sha1") != vs):
        log("channel B: text_patch_matrix.npy does not carry this vocabulary's sha -> rebuilt")
        os.remove(tp)
    if not os.path.exists(tp):
        build_text_matrices(voc, a.device)
    Tp = torch.from_numpy(np.load(tp).astype(np.float32)).to(a.device)          # (V, 1024) normed
    Tp = Tp / Tp.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mu_txt = Tp.mean(0)
    Tc = Tp - mu_txt; Tc = Tc / Tc.norm(dim=1, keepdim=True).clamp_min(1e-6)     # centered text vectors
    cfg = os.path.join(SAE_OUT, _primary_cfg())
    A = sparse.load_npz(os.path.join(cfg, "fit_codes.npz")).tocsc()
    Xf = np.load(os.path.join(AXES_OUT, "gather", "fit8_aligned.npy"), mmap_mode="r")
    t0 = time.time()
    mu_img, m_t, s_t, null = channel_b_reference(Xf, Tc, a.device, n_cond=a.top_regions)
    bar = float(np.quantile(null, 0.95))
    np.savez(os.path.join(OUT, "channel_b_reference.npz"), mu_img=mu_img.cpu().numpy(), mu_txt=mu_txt.cpu().numpy(),
             m_t=m_t.cpu().numpy(), s_t=s_t.cpu().numpy(), null_max_abs_z=null, bar=bar)
    log(f"channel B reference: {len(voc):,} terms; hub baseline m_t median {float(m_t.median()):.4f} "
        f"(max {float(m_t.max()):.4f}), s_t median {float(s_t.median()):.4f}; maxT bar (n {a.top_regions}, 100 draws) {bar:.2f}; "
        f"{(time.time() - t0) / 60:.1f} min")
    live = np.flatnonzero(np.diff(A.indptr) >= a.min_regions)
    rank_a, prof, recs = {}, {}, []
    t0 = time.time()
    for i, at in enumerate(live):
        col = A.getcol(at)
        rows, vals = col.indices, col.data
        o = np.argsort(-vals)[: a.top_regions]; top, w = rows[o], vals[o]
        srt = np.argsort(top); top, w = top[srt], w[srt]                     # rows sorted for the memmap; weights aligned
        z, mean_c = channel_b_condition(Xf[top], w, Tc, mu_img, m_t, s_t, a.device)
        zc = z.cpu().numpy(); order = np.argsort(-zc)
        rank_a[int(at)] = order[:200].tolist()
        prof[int(at)] = mean_c.cpu().numpy().astype(np.float16)
        sig = np.flatnonzero(zc >= bar)
        recs.append({"atom": int(at), "n_regions": int(len(top)), "ranked_term_ids": order[:200].tolist(),
                     "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": zc[order[:50]].tolist(),
                     "n_sig": int(sig.size), "sig_terms": [str(voc.term[j]) for j in sig[np.argsort(-zc[sig])]]})
        if (i + 1) % 2000 == 0:
            log(f"  atoms {i + 1}/{len(live)}, {(time.time() - t0) / 60:.1f} min")
    pd.DataFrame(recs).to_parquet(os.path.join(OUT, "atom_terms_channel_b.parquet"), index=False)
    np.save(os.path.join(OUT, "atom_term_profile_channel_b.npy"), np.stack([prof[k] for k in rank_a]) if prof else np.zeros((0, len(voc)), np.float16))
    # per pole: top-decile regions of each 8x8 axis (fit sample scores), unweighted
    pole = []
    for variant in ("raw", "centered"):
        fs = os.path.join(AXES_OUT, f"lattice8/{variant}/fit_scores.npy")
        if not os.path.exists(fs):
            continue
        S = np.load(fs, mmap_mode="r")
        for k in range(S.shape[1]):
            for sign, name in ((1, "+"), (-1, "-")):
                v = sign * S[:, k].astype(np.float32)
                top = np.sort(np.argsort(-v)[: a.top_regions])
                z, mean_c = channel_b_condition(Xf[top], np.ones(len(top), np.float32), Tc, mu_img, m_t, s_t, a.device)
                zc = z.cpu().numpy(); order = np.argsort(-zc); sig = np.flatnonzero(zc >= bar)
                pole.append({"variant": variant, "axis": k, "pole": name, "ranked_term_ids": order[:200].tolist(),
                             "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": zc[order[:50]].tolist(),
                             "n_sig": int(sig.size), "sig_terms": [str(voc.term[j]) for j in sig[np.argsort(-zc[sig])]]})
    pd.DataFrame(pole).to_parquet(os.path.join(OUT, "axis_pole_terms_channel_b.parquet"), index=False)
    # per region top-3 hub-corrected terms corpus-wide (z per single region; persisted; resumable per shard)
    if a.regions:
        root = X.pick_root()
        sd = os.path.join(root, "region_top3_terms_c" + SFX); os.makedirs(sd, exist_ok=True)
        link = os.path.join(OUT, "region_top3_terms")
        old_sd = os.path.join(root, "region_top3_terms" + SFX)
        if os.path.isdir(old_sd):                                            # the provisional (uncentered) pass: superseded
            log(f"removing the provisional per-region terms {old_sd}")
            shutil.rmtree(old_sd)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(sd, link)
        vidx = X.load_index()
        stems = sorted(vidx) if not a.max_stems else sorted(vidx)[:a.max_stems]
        for i, st in enumerate(stems):
            outp = os.path.join(sd, st + ".top3.npz")
            if os.path.exists(outp):
                continue
            sh = torch.load(os.path.join(vidx[st], st + X.PATCH_SUFFIX), map_location="cpu", weights_only=False)
            T = X.dequantize_np(sh["q"].numpy(), sh["scale"].numpy()).reshape(-1, 1024)
            idx = np.empty((len(T), 3), np.int16); val = np.empty((len(T), 3), np.float16)
            for s0 in range(0, len(T), 16384):
                xb = _center(T[s0:s0 + 16384], mu_img, a.device)
                zb = (xb @ Tc.T - m_t) / s_t
                v_, i_ = torch.topk(zb, 3, dim=1)
                idx[s0:s0 + 16384] = i_.cpu().numpy(); val[s0:s0 + 16384] = v_.cpu().numpy()
            np.savez(outp, idx=idx, val=val)
            if (i + 1) % 50 == 0:
                log(f"  regions {i + 1}/{len(stems)} shards")
    aud = o_audit(__file__, emitted_terms=[str(voc.term[j]) for v in rank_a.values() for j in v[:50]], vocabulary=list(voc.term))
    json.dump({"n_atoms": len(rank_a), "n_poles": len(pole), "top_regions": a.top_regions, "o_audit": aud,
               "ranking_statistic": "hub-corrected z of the activation-weighted mean CENTERED cosine (per-modality mean "
                                    "removed on both sides) vs the per-term reference over 200k random fit-sample regions; "
                                    "family-wise bar = 95th percentile of the max-|z| null over 100 random region sets "
                                    "(Amendment 2, user 2026-09-06 17:40)",
               "bar": bar, "n_sig_atoms": int(sum(r["n_sig"] > 0 for r in recs)), "n_sig_poles": int(sum(p["n_sig"] > 0 for p in pole)),
               "provisional": False, "config": _primary_cfg(),
               "partial": PARTIAL, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(OUT, "channel_b_meta.json"), "w"), indent=1)
    log(f"channel B DONE: {len(rank_a)} atoms ({sum(r['n_sig'] > 0 for r in recs)} with terms above the bar), "
        f"{len(pole)} poles ({sum(p['n_sig'] > 0 for p in pole)}); Ø audit {aud}")
    return 0


def cmd_agree(a):
    """Per atom / per pole: overlap@10 + Spearman between channels; badge; disagreement tables."""
    import pandas as pd
    _refuse()
    voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
    V = len(voc); ti = {t: i for i, t in enumerate(voc.term)}
    A = pd.read_parquet(os.path.join(OUT, "atom_terms_channel_a.parquet")).set_index("atom")
    B = pd.read_parquet(os.path.join(OUT, "atom_terms_channel_b.parquet")).set_index("atom")
    rows = []
    for at in sorted(set(A.index) & set(B.index)):
        ra = [ti[t] for t in A.loc[at].ranked_terms]; rb = list(B.loc[at].ranked_term_ids)
        ov = overlap_at(ra, rb, 10)
        # Spearman over the union of both top-200s (the rest is unranked noise for both channels)
        rho = float("nan")
        common = sorted(set(ra) | set(rb[:200]))
        if len(common) >= 10:
            pa = {t: i for i, t in enumerate(ra)}; pb = {t: i for i, t in enumerate(rb)}
            xa = np.array([pa.get(t, len(ra)) for t in common]); xb = np.array([pb.get(t, len(rb)) for t in common])
            rho = float(np.corrcoef(np.argsort(np.argsort(xa)), np.argsort(np.argsort(xb)))[0, 1])
        # fill-free statistic (2026-09-11): the registered `spearman_top` fills each channel's MISSING terms
        # to the tail, which on near-disjoint top-lists FORCES rho = -0.478 +- 0.035 (calibrated in
        # `scripts/one_off/_s37_agree_orientation.py`; an agreeing pair gives +0.38). It is kept for the
        # registered badge but is not interpretable on its own; `spearman_intersection` uses only terms both
        # channels rank (>= 5 required) and is the number to read.
        inter = [t for t in ra if t in set(rb)]
        rho_i = float("nan")
        if len(inter) >= 5:
            pa_i = {t: i for i, t in enumerate(ra)}; pb_i = {t: i for i, t in enumerate(rb)}
            xa_i = np.array([pa_i[t] for t in inter]); xb_i = np.array([pb_i[t] for t in inter])
            rho_i = float(np.corrcoef(np.argsort(np.argsort(xa_i)), np.argsort(np.argsort(xb_i)))[0, 1])
        badge = bool(ov >= AGREE_OVERLAP and (rho == rho) and rho >= AGREE_RHO)
        rows.append({"atom": at, "overlap_at10": ov, "overlap_at50": len(set(ra[:50]) & set(rb[:50])),
                     "n_intersection": len(inter), "spearman_intersection": rho_i,
                     "spearman_top_FILL_BIASED": rho, "spearman_top": rho, "language_agree": badge,
                     "caption_only": bool(A.loc[at].n_sig > 0 and not badge),
                     "top10_channel_a": list(A.loc[at].ranked_terms[:10]), "top10_channel_b": list(B.loc[at].ranked_terms[:10]),
                     "n_sig_channel_a": int(A.loc[at].n_sig)})
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(OUT, "atom_terms_agreement.parquet"), index=False)
    ok = df.spearman_intersection.notna()
    summ = {"n_atoms": len(df), "n_language_agree": int(df.language_agree.sum()), "overlap_dist": np.bincount(df.overlap_at10, minlength=11).tolist(),
            "overlap_at10_mean": float(df.overlap_at10.mean()), "overlap_at50_mean": float(df.overlap_at50.mean()),
            "intersection_size_quantiles": np.quantile(df.n_intersection, [0.1, 0.5, 0.9]).tolist(),
            "n_with_ge5_common": int(ok.sum()),
            "spearman_intersection_quantiles": (df.spearman_intersection[ok].quantile([0.05, 0.5, 0.95]).round(3).to_dict() if ok.any() else None),
            "rho_quantiles_FILL_BIASED": df.spearman_top.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_dict(),
            "fill_bias_calibration": {"disjoint_lists": -0.478, "sd": 0.035, "agreeing_lists": 0.38,
                                      "source": "scripts/one_off/_s37_agree_orientation.py"},
            "V": V, "partial": PARTIAL, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(summ, open(os.path.join(OUT, "agreement_summary.json"), "w"), indent=1, default=float)
    if not PARTIAL:
        json.dump({"module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(OUT, "REGION_TERMS_DONE.marker"), "w"))
    log(f"agree: {summ}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery")
    sub.add_parser("vocab")
    p = sub.add_parser("channel-a"); p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--min-frames", type=int, default=30); p.add_argument("--max-loc-atoms", type=int, default=2000)
    p = sub.add_parser("channel-b"); p.add_argument("--device", default="cuda"); p.add_argument("--top-regions", type=int, default=2000)
    p.add_argument("--min-regions", type=int, default=50); p.add_argument("--regions", action="store_true")
    p.add_argument("--max-stems", type=int, default=0)
    sub.add_parser("agree")
    p = sub.add_parser("text-matrices"); p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    def cmd_text_matrices(a):
        import pandas as pd
        voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet")); build_text_matrices(voc, a.device); return 0
    return {"battery": lambda a: run_battery(), "text-matrices": cmd_text_matrices, "vocab": cmd_vocab, "channel-a": cmd_channel_a,
            "channel-b": cmd_channel_b, "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
