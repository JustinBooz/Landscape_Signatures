#!/usr/bin/env python
"""s32_axis_discovery — the v2 interpretive frame: shared cross-backbone axes
with a DISCOVERED count (prereg: v2/axis_discovery_prereg.md, Amendments 1-4).

MAXVAR multiset CCA over PCA-whitened views; dimension rule = stepwise-DEFLATED
spatial-block permutation null (Winkler et al. 2020, arXiv:2002.10046) +
HALF-vs-FULL subspace CONTAINMENT stability (margin absorbs near-tie ordering
jitter) + in-sample AND held-out pairwise-agreement floors, sequential; the
whitening rank is SELECTED by held-out correlation, never fixed a priori.
Battery-first: `battery` plants K_true shared latents across three synthetic
views and must recover the count and the axes; `derive` REFUSES without the
marker. Standalone, NOT in run_pipeline.STEPS.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rigor import benjamini_hochberg  # noqa: E402,F401  (tested primitive)

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "axis_battery")
MARKER = os.path.join(BATTERY_DIR, "AXIS_BATTERY_CERTIFIED.marker")


def log(m):
    print(f"[s32] {m}", flush=True)


# ---------------------------------------------------------------------------
# MAXVAR MCCA (covariance path — scales to 1M x 4096 without an n x d SVD)
# ---------------------------------------------------------------------------
def whiten(X, rank, chunk=65536):
    """PCA-whiten to `rank` dims via the covariance eigendecomposition
    (chunked; never materializes an n-sized factor). Returns (Z, back, mu)
    with back (d, r) mapping input space to whitened coords."""
    n, d = X.shape
    mu = X.mean(0, dtype=np.float64)
    C = np.zeros((d, d), np.float64)
    for s in range(0, n, chunk):
        B = X[s:s + chunk].astype(np.float64) - mu
        C += B.T @ B
    C /= (n - 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:min(rank, d)]
    w, V = w[order], V[:, order]
    keep = w > 1e-10
    w, V = w[keep], V[:, keep]
    back = V / np.sqrt(w)
    Z = np.empty((n, len(w)), np.float32)
    for s in range(0, n, chunk):
        Z[s:s + chunk] = ((X[s:s + chunk] - mu) @ back).astype(np.float32)
    return Z, back, mu


def mcca(views, rank, n_comp=None):
    """MAXVAR MCCA: whiten each view, eigendecompose the concat correlation
    matrix (auto blocks are exactly I — assembled from cross blocks only;
    equivalent to the SVD of the stacked whitened views, without the n-sized
    factor). Returns per-view input-space axes, per-view component scores,
    the MAXVAR spectrum (lambda in [0, m]), and the whitened views. All
    outputs truncated to the top n_comp components when given."""
    Zs, backs = [], []
    for X in views:
        Z, back, _ = whiten(X, rank)
        Zs.append(Z); backs.append(back)
    dims = [Z.shape[1] for Z in Zs]
    off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    n = len(Zs[0])
    M = np.eye(off[-1], dtype=np.float64)
    for i in range(len(Zs)):
        for j in range(i + 1, len(Zs)):
            R = (Zs[i].T @ Zs[j]).astype(np.float64) / (n - 1)
            M[off[i]:off[i + 1], off[j]:off[j + 1]] = R
            M[off[j]:off[j + 1], off[i]:off[i + 1]] = R.T
    w, V = np.linalg.eigh(M)
    order = np.argsort(w)[::-1]
    if n_comp is not None:
        order = order[:n_comp]
    lam = w[order]
    Vt = V[:, order].T                       # (K, total)
    comps = [Vt[:, off[v]:off[v + 1]] for v in range(len(Zs))]
    proj = [(Z @ c.T).astype(np.float32) for Z, c in zip(Zs, comps)]
    axes = [b @ c.T for b, c in zip(backs, comps)]
    axes = [(a / np.maximum(np.linalg.norm(a, axis=0, keepdims=True), 1e-12)
             ).astype(np.float32) for a in axes]
    return axes, proj, lam, Zs


def pairwise_corrs(proj, k):
    """All pairwise |corr| across views for component k (reported per pair —
    never averaged; JEPA-vs-DINO alignability is expected to be asymmetric)."""
    m = len(proj)
    cs = []
    for i in range(m):
        for j in range(i + 1, m):
            a, b = proj[i][:, k], proj[j][:, k]
            c = abs(np.corrcoef(a, b)[0, 1])
            cs.append(((i, j), c))
    return cs


# ---------------------------------------------------------------------------
# Stepwise-deflated spatial-block permutation null (Winkler et al. 2020)
# ---------------------------------------------------------------------------
def _blocks_index(blocks):
    blocks = np.asarray(blocks)
    uniq = np.unique(blocks)
    order_of = {b: np.where(blocks == b)[0] for b in uniq}
    by_size = {}
    for b in uniq:
        by_size.setdefault(len(order_of[b]), []).append(b)
    return order_of, by_size


def _block_perm(order_of, by_size, rng, n):
    """One block permutation (blocks swapped within equal-size classes)."""
    perm = np.empty(n, dtype=np.int64)
    for size, bs in by_size.items():
        tgt = list(bs); rng.shuffle(tgt)
        for src, dst in zip(bs, tgt):
            perm[order_of[src]] = order_of[dst]
    return perm


def deflate_whiten(Zs, proj, k):
    """Winkler-style stepwise deflation: remove the fitted canonical variates
    1..k from every whitened view, then re-whiten the residual. Testing the
    TOP statistic of this deflated system against its own permutation null is
    the valid sequential test — per-position nulls on the undeflated spectrum
    systematically over-certify later components (arXiv:2002.10046)."""
    out = []
    for Z, T in zip(Zs, proj):
        Zd = Z
        if k > 0:
            Qt, _ = np.linalg.qr(T[:, :k].astype(np.float64))
            Zd = Z - (Qt @ (Qt.T @ Z)).astype(np.float32)
        A = (Zd.T @ Zd).astype(np.float64) / (len(Zd) - 1)
        w, V = np.linalg.eigh(A)
        keep = w > 1e-8
        W = V[:, keep] / np.sqrt(w[keep])
        out.append((Zd @ W).astype(np.float32))
    return out


def concat_top_eig(Zs):
    """Top MAXVAR eigenvalue of the concat correlation matrix, assembled from
    cross blocks only (auto blocks are exactly I for whitened views)."""
    m = len(Zs)
    n = len(Zs[0])
    dims = [Z.shape[1] for Z in Zs]
    off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    M = np.eye(off[-1], dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            R = (Zs[i].T @ Zs[j]).astype(np.float64) / (n - 1)
            M[off[i]:off[i + 1], off[j]:off[j + 1]] = R
            M[off[j]:off[j + 1], off[i]:off[i + 1]] = R.T
    return float(np.linalg.eigvalsh(M)[-1])


def deflated_null(Zd, blocks, n_perm, rng):
    """Null of the deflated top statistic: independently block-permute ALL
    views except view 0 (permuting a single view leaves the remaining views'
    shared structure intact — Amendment 1), record the top eigenvalue."""
    order_of, by_size = _blocks_index(blocks)
    n = len(blocks)
    tops = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        Zp = [Zd[0]] + [Z[_block_perm(order_of, by_size, rng, n)]
                        for Z in Zd[1:]]
        tops[p] = concat_top_eig(Zp)
    return tops


# ---------------------------------------------------------------------------
# The registered sequential dimension rule
# ---------------------------------------------------------------------------
def _prefix_k(per_comp, pair_floor, bar):
    K = 0
    for c in per_comp:
        ok = (c["null_ok"] and c["halffull_subspace_cos"] >= bar
              and c["min_pairwise_corr"] >= pair_floor
              and c["min_pairwise_holdout"] >= pair_floor)
        if ok:
            K = c["k"] + 1
        else:
            break
    return K


def discover(views, blocks, ranks=(64,), n_perm=100, cos_bar=0.8,
             pair_floor=0.3, seed=0, max_k=64, holdout_frac=0.2,
             stab_margin=3, progress=False):
    """Returns (K, axes, report). Component k is an axis iff ALL of:
    (1) deflated-null exceedance, (2) HALF-vs-FULL subspace containment,
    (3) in-sample pairwise floor, (4) HELD-OUT pairwise floor. Sequential —
    the count is the largest contiguous prefix passing all four. The loop
    continues to the weaker 0.7 sensitivity bar so K@0.7 (the field norm,
    arXiv:2501.16615) is reportable alongside the registered K@0.8."""
    n = len(views[0])
    if 1.0 / (n_perm + 1) > 0.05:
        raise ValueError("null resolution insufficient")
    blocks = np.asarray(blocks)
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    m = len(views)
    cos_sens = 0.5   # continue-loop floor: records exist down to bar 0.5 so
    # K(bar) is a published CURVE, not one gated number (user ruling
    # 2026-08-26; 0.8 remains the stated OPERATING CONVENTION downstream)
    n_comp = max_k + stab_margin + 1

    # (0) whitening-rank selection by HELD-OUT correlation (block-level
    # fit/holdout split; the rank is a regularization knob — Amendment 3)
    n_ho = max(1, int(round(len(uniq) * holdout_frac)))
    ho_bl = rng.choice(uniq, size=n_ho, replace=False)
    ho = np.isin(blocks, ho_bl)
    fitm = ~ho
    sweep = {}
    for r in ranks:
        axes_f, _, _, _ = mcca([v[fitm] for v in views], r, n_comp=n_comp)
        t_ho = [views[v][ho] @ axes_f[v] for v in range(m)]
        h = min(max_k, axes_f[0].shape[1])
        mp = []
        for k in range(h):
            cs = [abs(np.corrcoef(t_ho[i][:, k], t_ho[j][:, k])[0, 1])
                  for i in range(m) for j in range(i + 1, m)]
            mp.append(float(min(cs)))
        score = float(sum(mp[:min(32, len(mp))]))
        sweep[int(r)] = {"score": score, "minpair_holdout": mp}
        if progress:
            log(f"rank sweep r={r}: holdout score {score:.3f}")
    rank = int(max(ranks, key=lambda r: (sweep[int(r)]["score"], -r)))
    mph = sweep[rank]["minpair_holdout"]

    # full-data fit at the selected rank — the SHIPPED axes
    axes, proj, lam, Zs = mcca(views, rank, n_comp=n_comp)

    # half fits BY BLOCK (spatial honesty) for the stability criterion
    hb = rng.permutation(uniq)
    hmask = np.isin(blocks, hb[:len(uniq) // 2])
    axes_a, _, _, _ = mcca([v[hmask] for v in views], rank, n_comp=n_comp)
    axes_b, _, _, _ = mcca([v[~hmask] for v in views], rank, n_comp=n_comp)

    per_comp = []
    for k in range(min(max_k, axes[0].shape[1])):
        # (1) stepwise-deflated spatial-block null
        Zd = deflate_whiten(Zs, proj, k)
        obs = concat_top_eig(Zd)
        nt = deflated_null(Zd, blocks, n_perm, rng)
        thr = float(np.percentile(nt, 95))
        null_ok = bool(obs > thr)
        # (2) subspace stability, HALF-vs-FULL CONTAINMENT (Amendments 2+4):
        # the SHIPPED full-fit top-(k+1) span must be contained in each
        # half's top-(k+1+margin) span; the margin absorbs rank-ordering
        # jitter inside near-tied spectral blocks (an equal-k span test
        # rejected a detectable component on ordering alone)
        Qf, _ = np.linalg.qr(axes[0][:, :k + 1].astype(np.float64))
        cos_list = []
        for ax_h in (axes_a, axes_b):
            kh = min(k + 1 + stab_margin, ax_h[0].shape[1])
            Qh, _ = np.linalg.qr(ax_h[0][:, :kh].astype(np.float64))
            sv = np.linalg.svd(Qf.T @ Qh, compute_uv=False)
            cos_list.append(float(sv.min()))
        cos_ab = min(cos_list)
        # (3) in-sample pairwise floor + (4) held-out pairwise floor
        pcs = pairwise_corrs(proj, k)
        min_pair = min(c for _, c in pcs)
        ho_pair = float(mph[k]) if k < len(mph) else 0.0
        per_comp.append({
            "k": k, "lambda": float(lam[k]),
            "deflated_obs": obs, "deflated_null95": thr, "null_ok": null_ok,
            "halffull_subspace_cos": cos_ab,
            "stable": cos_ab >= cos_bar,
            "min_pairwise_corr": float(min_pair),
            "pair_ok": min_pair >= pair_floor,
            "min_pairwise_holdout": ho_pair,
            "holdout_ok": ho_pair >= pair_floor,
            "pairwise": {f"{i}-{j}": float(c) for (i, j), c in pcs},
        })
        if progress:
            c = per_comp[-1]
            log(f"k={k}: lam {c['lambda']:.3f} defl {obs:.3f}/null95 "
                f"{thr:.3f} cos {cos_ab:.3f} pair {min_pair:.3f} "
                f"ho {ho_pair:.3f}")
        # continue to the SENSITIVITY bar so K@0.7 is reportable
        if not (null_ok and cos_ab >= cos_sens
                and min_pair >= pair_floor and ho_pair >= pair_floor):
            break
    K = _prefix_k(per_comp, pair_floor, cos_bar)
    K_sens = _prefix_k(per_comp, pair_floor, 0.7)
    bar_grid = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
    k_curve = {str(b): _prefix_k(per_comp, pair_floor, b) for b in bar_grid}
    return K, axes, {"per_component": per_comp, "K": K,
                     "K_at_cos07": K_sens, "K_curve": k_curve,
                     "rank_selected": rank,
                     "rank_sweep": {r: {"score": s["score"]}
                                    for r, s in sweep.items()},
                     "n_perm": n_perm, "cos_bar": cos_bar,
                     "pair_floor": pair_floor, "n": n,
                     "holdout_frac": holdout_frac,
                     "stab_margin": stab_margin,
                     "ceiling_reached": bool(K >= max_k)}


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
def gen_three_views(n=6000, dims=(96, 96, 64), k_shared=12, n_private=6,
                    noise=0.10, seed=0, scales=None):
    rng = np.random.default_rng(seed)
    if scales is None:
        scales = 1.0 / np.sqrt(np.arange(1, k_shared + 1))
    L = rng.standard_normal((n, k_shared)) * scales
    views, true_axes = [], []
    for d in dims:
        M = np.linalg.qr(rng.standard_normal((d, d)))[0][:, :k_shared]
        P = np.linalg.qr(rng.standard_normal((d, d)))[0][:, k_shared:
                                                         k_shared + n_private]
        cp = rng.standard_normal((n, n_private))
        X = L @ M.T + 0.8 * cp @ P.T + noise * rng.standard_normal((n, d))
        views.append(X.astype(np.float32))
        true_axes.append(M)
    return views, true_axes


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    res = {}
    blocks = (np.arange(6000) // 200)
    # Arm 1: planted shared dimension recovered exactly (rank sweep exercised)
    views, true_axes = gen_three_views(seed=0)
    K, axes, rep = discover(views, blocks, ranks=(32, 64), n_perm=100)
    Q, _ = np.linalg.qr(true_axes[0])
    incl = [float(np.linalg.norm(Q.T @ axes[0][:, k]))
            for k in range(max(K, 1))]
    res["arm1"] = {"K_true": 12, "K_found": int(K),
                   "rank_selected": rep["rank_selected"],
                   "min_subspace_alignment": float(min(incl)) if K else 0.0}
    # Arm 2: negative control — independent views
    rng = np.random.default_rng(9)
    iv = [rng.standard_normal((6000, d)).astype(np.float32)
          for d in (96, 96, 64)]
    K0, _, _ = discover(iv, blocks, ranks=(32, 64), n_perm=100)
    res["arm2"] = {"K_found_independent": int(K0)}
    # Arm 3: POWER MEASUREMENT — steep spectrum (1/j); the rule must stop at
    # a contiguous prefix; where it stops is the measured floor, not a gate
    rng3 = np.random.default_rng(4)
    L3 = rng3.standard_normal((6000, 12)) / np.arange(1, 13)
    v3 = []
    for d in (96, 96, 64):
        M = np.linalg.qr(rng3.standard_normal((d, d)))[0][:, :12]
        P = np.linalg.qr(rng3.standard_normal((d, d)))[0][:, 12:18]
        cp = rng3.standard_normal((6000, 6))
        v3.append((L3 @ M.T + 0.8 * cp @ P.T
                   + 0.10 * rng3.standard_normal((6000, d))).astype(np.float32))
    K3, _, rep3 = discover(v3, blocks, ranks=(32, 64), n_perm=100)
    res["arm3_power"] = {"K_found_steep": int(K3),
                        "note": "measured detection floor under 1/j spectrum; "
                                "contiguity is the gate, the count is a "
                                "measurement"}
    gates = {
        "dimension_exact": res["arm1"]["K_found"] == 12,
        "axes_in_planted_subspace": res["arm1"]["min_subspace_alignment"]
        >= 0.9,
        "negative_control_zero": res["arm2"]["K_found_independent"] == 0,
        "power_arm_contiguous": res["arm3_power"]["K_found_steep"] >= 1,
    }
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']} "
        f"(K_found {res['arm1']['K_found']}/12, "
        f"align {res['arm1']['min_subspace_alignment']:.3f}, "
        f"neg {res['arm2']['K_found_independent']}, "
        f"steep {res['arm3_power']['K_found_steep']})")
    res["arm1_per_component"] = rep["per_component"]
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    if res["verdict"] == "PASS":
        sha = hashlib.sha1(open(__file__, "rb").read()).hexdigest()
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", "module_sha1": sha}, f)
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    rec = json.load(open(MARKER))
    return rec.get("module_sha1") == hashlib.sha1(
        open(__file__, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------
# Real-data derivation (the v2 axes)
# ---------------------------------------------------------------------------
def run_derive(args):
    import time
    import pandas as pd
    sys.path.insert(0, os.path.join(HERE, "interrogation"))
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP

    variants = args.variants
    anchor = variants[0]
    out = os.path.join(iio.out_dir(anchor), "axis_discovery")
    os.makedirs(out, exist_ok=True)

    def _t(msg, t0):
        log(f"{msg} ({time.time() - t0:.0f}s)")
        return time.time()

    # shared corpus: anchor selector rows (dedup + exclusions + content gate)
    # ∩ every partner's uid set; stratified (source × 5 km block) systematic
    # draw with spatial spread by construction. ALL uid joins are HASH-based
    # (pandas Index) — sort-based np.isin on 16.6M-row string arrays wedged.
    t0 = time.time()
    mask, sel_prov = FP.train_selector(anchor)
    t0 = _t(f"selector: {int(mask.sum()):,} kept", t0)
    rows = np.nonzero(mask)[0]
    uids_a = iio.manifest_cols(("image_uid",), anchor)["image_uid"].to_numpy()
    t0 = _t(f"anchor uids loaded ({len(uids_a):,})", t0)
    ua = pd.Index(uids_a[rows])
    uid_index = {}
    for v in variants[1:]:
        uv = iio.manifest_cols(("image_uid",), v)["image_uid"].to_numpy()
        t0 = _t(f"{v} uids loaded ({len(uv):,})", t0)
        uid_index[v] = pd.Index(uv)
        keep = ua.isin(uid_index[v])
        rows = rows[keep]
        ua = ua[keep]
        t0 = _t(f"uid intersection with {v}: {len(rows):,} rows remain", t0)
    rng = np.random.default_rng(args.seed)
    xy = iio.lv95(anchor)[rows]
    blk = ((np.floor(xy[:, 0] / 5000).astype(np.int64) << 32)
           | (np.floor(xy[:, 1] / 5000).astype(np.int64) & 0xFFFFFFFF))
    src = pd.Series(iio.source_labels(anchor)[rows]).fillna("_na").astype(str)
    strat = pd.factorize(src)[0]
    n_take = min(args.n, len(rows))
    order = np.lexsort((rng.random(len(rows)), blk, strat))
    take = np.sort(order[np.linspace(0, len(order) - 1, n_take).astype(int)])
    rows = rows[take]
    t0 = _t(f"stratified draw: {len(rows):,} rows "
            f"({src.iloc[take].value_counts().to_dict()})", t0)

    uids_S = uids_a[rows]
    views = []
    for v in variants:
        if v == anchor:
            ridx = rows
        else:
            ridx = uid_index[v].get_indexer(pd.Index(uids_S))
            if (ridx < 0).any():
                raise RuntimeError(f"uid join lost rows for {v}")
        srt = np.argsort(ridx)
        inv = np.empty_like(srt); inv[srt] = np.arange(len(srt))
        X = iio.load_rows(v, ridx[srt])[inv]        # sorted mmap read
        views.append(X)
        t0 = _t(f"loaded {v}: {X.shape} ({X.nbytes/2**30:.1f} GiB)", t0)
    xy = iio.lv95(anchor)[rows]
    blocks = ((np.floor(xy[:, 0] / 5000).astype(np.int64) << 32)
              | (np.floor(xy[:, 1] / 5000).astype(np.int64) & 0xFFFFFFFF))
    log(f"{len(np.unique(blocks)):,} spatial blocks (5 km)")

    K, axes, rep = discover(views, blocks, ranks=tuple(args.ranks),
                            n_perm=args.n_perm, max_k=args.max_k,
                            seed=args.seed, progress=True)
    rep["variants"] = variants
    rep["seed"] = args.seed
    rep["selector_provenance"] = {k: sel_prov[k] for k in
                                  ("n_kept", "n_manifest") if k in sel_prov}
    rep["marker_sha1"] = json.load(open(MARKER))["module_sha1"]
    pair_names = {f"{i}-{j}": f"{variants[i]}~{variants[j]}"
                  for i in range(len(variants))
                  for j in range(i + 1, len(variants))}
    rep["pair_names"] = pair_names
    for v, a in zip(variants, axes):
        np.save(os.path.join(out, f"axes_{v}.npy"), a)
    np.save(os.path.join(out, "sample_rows_anchor.npy"), rows)
    with open(os.path.join(out, "discovery_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    # human table
    lines = ["# v2 axis discovery — report",
             f"\nvariants: {' / '.join(variants)}; n = {rep['n']:,}; "
             f"rank selected = {rep['rank_selected']} "
             f"(sweep: {rep['rank_sweep']}); n_perm = {rep['n_perm']}",
             f"\n**DISCOVERED K = {K}** (registered cos bar 0.8); "
             f"K@0.7 sensitivity = {rep['K_at_cos07']}; "
             f"ceiling_reached = {rep['ceiling_reached']}",
             "\n| k | lambda | defl obs | null95 | cos h/f | " +
             " | ".join(pair_names[p] for p in sorted(pair_names)) +
             " | holdout | verdict |",
             "|---|--------|----------|--------|---------|" +
             "----|" * len(pair_names) + "---------|---------|"]
    for c in rep["per_component"]:
        ok = (c["null_ok"] and c["stable"] and c["pair_ok"]
              and c["holdout_ok"])
        pw = " | ".join(f"{c['pairwise'][p]:.3f}"
                        for p in sorted(pair_names))
        lines.append(
            f"| {c['k']} | {c['lambda']:.3f} | {c['deflated_obs']:.3f} | "
            f"{c['deflated_null95']:.3f} | {c['halffull_subspace_cos']:.3f} "
            f"| {pw} | {c['min_pairwise_holdout']:.3f} | "
            f"{'AXIS' if ok else 'stop'} |")
    with open(os.path.join(out, "discovery_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"DISCOVERED K = {K} (K@0.7 = {rep['K_at_cos07']}); wrote {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "derive"])
    ap.add_argument("--variants", nargs="+",
                    default=["7b_v2", "aim_v2", "vjepa2_v2"])
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--ranks", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--max-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260824)
    a = ap.parse_args()
    if a.cmd == "battery":
        return run_battery()
    if not marker_valid():
        log("REFUSED: no valid AXIS_BATTERY_CERTIFIED.marker — run battery")
        return 1
    return run_derive(a)


if __name__ == "__main__":
    raise SystemExit(main())
