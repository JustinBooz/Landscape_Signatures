"""
Step 07j: Intrinsic-dimension cross-check — is "ID ~ 13" a one-method artifact?  (standalone)
=============================================================================================
The headline intrinsic dimension (TwoNN ~ 12.4 / 13.9) currently rests on a single
estimator AND a single duplicate-handling convention. This step computes independent
estimates of the same quantity, full-data, from artifacts that already exist (no new
kNN, no GPU):

  1. **Levina-Bickel kNN MLE** (NIPS 2004, MacKay-Ghahramani aggregation) — a second
     LOCAL, NONLINEAR estimator, the apples-to-apples cross-check for TwoNN, computed
     at several k. LB pools k-1 log-ratios per point, so it is intrinsically robust to
     the twin-neighbor contamination that biases TwoNN (below).
  2. **TwoNN across a tol x discard grid** — the existing estimator's own parameter
     sensitivity (the headline number should not depend on tol=0.05 / discard=0.1).
  3. **Participation ratio of the PCA spectrum** — the GLOBAL LINEAR dimension, with
     exact bounds from the partial (top-d) spectrum + the exact covariance trace
     (trace = 1 - ||mean||^2 for L2-normed rows). On a curved manifold PR >> local ID
     is EXPECTED; reported as the linear envelope, not a competing estimate.
  4. **Dip statistic of the 1st-NN-distance distribution** per tol/convention — the
     s07g unimodality effect size, recomputed so s07k can show the continuum signal
     is not an artifact of one masking setting.

**Two duplicate-handling conventions, both reported (2026-06-05 finding):**
  - *prefix-masked* — the s07g convention: per-row, drop neighbors at distance <= tol.
    This fixes a point's OWN twin (tiny r1 -> ratio explodes -> ID collapses) but NOT
    its NEIGHBOR'S twin: if my nearest neighbor y has a near-duplicate y', then
    r2 ~ r1 (mu ~ 1) and TwoNN is biased UP. On synthetic data with 30% twins and
    true ID 5, prefix-masked TwoNN reads ~12 (test_id_crosscheck.py).
  - *dedup-collapsed* — scene-level: union-find over all kNN edges <= tol collapses
    each near-duplicate component to ONE representative; estimates use only kept
    rows and kept neighbors. This is the geometrically correct convention (consistent
    with s11c's location-level view); on the same synthetic, TwoNN reads ~7 (TwoNN's
    normal high bias) and LB ~5.
The prefix-vs-dedup delta on the real data MEASURES the twin-inflation bias in the
published TwoNN number.

Everything streams over `neighbors/distances_k{k}_{tag}.npy` (s04 artifacts: cosine
inner products, descending per row, col 0 = self). CPU-only, a few passes of a few
GB each, minutes for 7.2M x 100.

NOT in run_pipeline.STEPS; run explicitly (per variant):
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python -m s07j_id_crosscheck
Output: intrinsic_dim_crosscheck_{tag}.json (+ .md).
"""

from __future__ import annotations

import os
import sys
import json
import glob
import time
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

DEFAULT_TOLS = (0.02, 0.05, 0.10)
DEFAULT_DISCARDS = (0.05, 0.10, 0.20)
DEFAULT_LB_KS = (10, 20, 50)


def crosscheck_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"intrinsic_dim_crosscheck_{tag}.json")


def _dedup_keep_mask(tag, k_file, tol, chunk=500_000):
    """Scene-level dedup: connected components of the <=tol kNN subgraph, keeping
    the lowest-index representative of each component.

    Streaming pass over the s04 neighbors+distances files collects the (i, j)
    pairs with 0 < d <= tol; scipy connected_components labels the twin
    components. Returns (keep_mask bool (n,), n_components_collapsed).
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    nbr = np.load(config.knn_neighbors_path_tag(tag, k_file), mmap_mode="r")
    sims = np.load(config.knn_distances_path_tag(tag, k_file), mmap_mode="r")
    if nbr.shape != sims.shape:
        raise RuntimeError(
            f"[s07j] neighbors {nbr.shape} != distances {sims.shape} for "
            f"(tag={tag}, k={k_file}) — mismatched/stale s04 artifacts.")
    n, K = sims.shape
    rows_l, cols_l = [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = np.asarray(sims[s:e], dtype=np.float64)
        d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * S))
        J = np.asarray(nbr[s:e])
        I = np.repeat(np.arange(s, e, dtype=np.int64), K).reshape(e - s, K)
        m = (d > 0) & (d <= tol) & (J >= 0) & (J != I)
        if m.any():
            rows_l.append(I[m])
            cols_l.append(J[m].astype(np.int64))
    if not rows_l:
        return np.ones(n, dtype=bool), 0
    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    G = sp.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)),
                      shape=(n, n)).tocsr()
    ncc, labels = connected_components(G, directed=False)
    # representative = lowest index per component
    rep = np.full(ncc, n, dtype=np.int64)
    np.minimum.at(rep, labels, np.arange(n, dtype=np.int64))
    keep = rep[labels] == np.arange(n, dtype=np.int64)
    return keep, int(n - keep.sum())


def _stream_neighbor_stats(tag, k_file, tols, lb_ks, chunk=500_000, keep=None):
    """Streaming pass over the s04 files -> per-tol r1/r2 arrays + pooled
    Levina-Bickel sufficient statistics per (tol, k).

    A neighbor is VALID if its distance is finite and > tol (and, when ``keep``
    is given, if the neighbor is a kept scene representative). Valid distances
    per row are compacted by sorting invalid entries to +inf. When ``keep`` is
    given, only kept rows contribute (their r1/r2 stay +inf otherwise).

    Returns (r1r2, lb_stats, n): r1r2[tol] = (r1, r2) float32 with +inf where
    unavailable; lb_stats[(tol, k)] = dict(sum_U, sum_minv, n_used) where
    U = sum_{j<k} ln(T_k/T_j) pooled across rows (MacKay-Ghahramani) and
    sum_minv = sum of per-point (k-1)/U (the original Levina aggregate).
    """
    dpath = config.knn_distances_path_tag(tag, k_file)
    sims = np.load(dpath, mmap_mode="r")
    n, K = sims.shape
    kmax = max(max(lb_ks), 2)
    if kmax > K - 1:
        raise ValueError(f"max LB k={kmax} needs k_file > {kmax} (have {K})")
    nbr = (np.load(config.knn_neighbors_path_tag(tag, k_file), mmap_mode="r")
           if keep is not None else None)
    if nbr is not None and nbr.shape != sims.shape:
        raise RuntimeError(
            f"[s07j] neighbors {nbr.shape} != distances {sims.shape} for "
            f"(tag={tag}, k={k_file}) — mismatched/stale s04 artifacts.")
    if keep is not None and keep.shape[0] != n:
        raise RuntimeError(
            f"[s07j] keep mask length {keep.shape[0]} != rows {n} — the dedup "
            f"mask was built from different s04 artifacts.")

    r1r2 = {t: (np.full(n, np.inf, np.float32), np.full(n, np.inf, np.float32))
            for t in tols}
    lb = {(t, k): {"sum_U": 0.0, "sum_minv": 0.0, "n_used": 0}
          for t in tols for k in lb_ks}

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = np.asarray(sims[s:e], dtype=np.float64)
        d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * S))
        d[~np.isfinite(d)] = np.inf
        if keep is not None:
            J = np.asarray(nbr[s:e])
            d[(J < 0) | ~keep[np.maximum(J, 0)]] = np.inf
            row_ok = keep[s:e]
        else:
            row_ok = None
        for t in tols:
            dm = np.where(d <= t, np.inf, d)
            T = np.sort(dm, axis=1)[:, :kmax + 1]
            if row_ok is not None:
                T[~row_ok] = np.inf
            valid2 = np.isfinite(T[:, 1]) & (T[:, 0] > 0)
            r1r2[t][0][s:e][valid2] = T[valid2, 0]
            r1r2[t][1][s:e][valid2] = T[valid2, 1]
            with np.errstate(divide="ignore"):
                logT = np.where(T > 0, np.log(np.maximum(T, 1e-30)), -np.inf)
            csum = np.cumsum(np.where(np.isfinite(logT), logT, 0.0), axis=1)
            for k in lb_ks:
                ok = np.isfinite(T[:, k - 1]) & (T[:, 0] > 0)
                if not ok.any():
                    continue
                U = (k - 1) * logT[ok, k - 1] - csum[ok, k - 2]
                U = np.maximum(U, 1e-12)
                lb[(t, k)]["sum_U"] += float(U.sum())
                lb[(t, k)]["sum_minv"] += float(((k - 1) / U).sum())
                lb[(t, k)]["n_used"] += int(ok.sum())
    return r1r2, lb, n


def _estimates_from_stats(r1r2, lb, tols, discards, lb_ks):
    """TwoNN per (tol, discard), dip per tol, LB per (tol, k) from streamed stats."""
    twonn, dip, dropped, lb_out = {}, {}, {}, {}
    for t in tols:
        r1, r2 = r1r2[t]
        finite = np.isfinite(r2) & (r1 > 0)
        dropped[str(t)] = float(np.mean(~finite))
        r1f = r1[finite].astype(np.float64)
        r2f = r2[finite].astype(np.float64)
        twonn[str(t)] = {str(dc): (rigor.twonn_from_neighbor_distances(r1f, r2f, dc)
                                   if r1f.size > 10 else None) for dc in discards}
        dres = rigor.dip_test_pvalue(r1f) if r1f.size > 10 else None
        dip[str(t)] = (dres | {"n": int(r1f.size)}) if dres else None
        lb_out[str(t)] = {}
        for k in lb_ks:
            st = lb[(t, k)]
            if st["n_used"] == 0:
                lb_out[str(t)][str(k)] = None
                continue
            lb_out[str(t)][str(k)] = {
                "mackay": float(st["n_used"] * (k - 1) / st["sum_U"]),
                "levina": float((st["sum_minv"] / st["n_used"]) * (k - 2) / (k - 1)),
                "n_used": int(st["n_used"]),
            }
    return {"twonn": twonn, "dip_nn_distance": dip, "frac_rows_unusable": dropped,
            "levina_bickel": lb_out}


def _participation_ratio_report():
    """PR of the PCA covariance spectrum from the largest pca_{d}_model.pkl, with
    exact-trace bounds (trace(Cov) = 1 - ||mean||^2 for L2-normed rows)."""
    models = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "pca_*_model.pkl")),
                    key=lambda p: int(os.path.basename(p).split("_")[1]))
    if not models:
        return None
    path = models[-1]
    with open(path, "rb") as f:
        ipca = pickle.load(f)
    lam = np.asarray(ipca.explained_variance_, dtype=np.float64)
    mean = np.asarray(ipca.mean_, dtype=np.float64)
    trace = float(1.0 - mean @ mean)              # exact for unit rows
    bounds = rigor.participation_ratio_from_partial_spectrum(lam, trace)
    ratio = np.asarray(getattr(ipca, "explained_variance_ratio_",
                               lam / max(trace, 1e-12)), dtype=np.float64)
    cum = np.cumsum(np.sort(ratio)[::-1])
    dims_at = {f"dims_for_{int(q*100)}pct_var": (int(np.searchsorted(cum, q) + 1)
                                                 if cum[-1] >= q else None)
               for q in (0.90, 0.95, 0.99)}
    return {
        "model": os.path.basename(path),
        "n_components": int(lam.size),
        "trace_total_variance": trace,
        "pr_top_spectrum_only": rigor.participation_ratio(lam),
        **bounds, **dims_at,
    }


def run(tag=None, k_file=None, tols=DEFAULT_TOLS, discards=DEFAULT_DISCARDS,
        lb_ks=None, chunk=500_000, dedup_tol=0.05):
    tag = tag or config.active_reduction_tag()
    k_file = k_file or config.REF_K
    if lb_ks is None:
        lb_ks = list(DEFAULT_LB_KS) + ([k_file - 1] if k_file - 1 > max(DEFAULT_LB_KS)
                                       else [])
    t0 = time.time()
    print(f"[s07j] intrinsic-dimension cross-check for '{tag}' "
          f"(variant={config.VARIANT}, k_file={k_file}, tols={list(tols)}, "
          f"lb_ks={list(lb_ks)}, dedup_tol={dedup_tol})")

    dpath = config.knn_distances_path_tag(tag, k_file)
    if not os.path.exists(dpath):
        print(f"[s07j] {dpath} not found — run s04 first. Aborting.")
        return None

    report = {"tag": tag, "variant": config.VARIANT, "k_file": int(k_file),
              "tols": list(tols), "discards": list(discards),
              "lb_ks": [int(k) for k in lb_ks], "dedup_tol": dedup_tol}

    # --- convention 1: prefix-masked (s07g continuity) -------------------------
    print("[s07j] pass 1/3: prefix-masked estimates (s07g convention)...")
    r1r2, lb, n = _stream_neighbor_stats(tag, k_file, tuple(tols), tuple(lb_ks), chunk)
    prefix = _estimates_from_stats(r1r2, lb, tols, discards, lb_ks)
    report["n_rows"] = int(n)
    report["prefix_masked"] = prefix
    del r1r2, lb

    # --- convention 2: dedup-collapsed (scene-level, corrected) ----------------
    print(f"[s07j] pass 2/3: union-find scene dedup at tol={dedup_tol}...")
    keep, n_collapsed = _dedup_keep_mask(tag, k_file, dedup_tol, chunk)
    print(f"[s07j]   collapsed {n_collapsed:,}/{n:,} rows "
          f"({n_collapsed/max(n,1)*100:.1f}%) into scene representatives")
    print("[s07j] pass 3/3: dedup-collapsed estimates...")
    r1r2d, lbd, _ = _stream_neighbor_stats(tag, k_file, tuple(tols), tuple(lb_ks),
                                           chunk, keep=keep)
    dedup = _estimates_from_stats(r1r2d, lbd, tols, discards, lb_ks)
    dedup["n_scene_representatives"] = int(keep.sum())
    dedup["n_rows_collapsed"] = n_collapsed
    report["dedup_collapsed"] = dedup
    del r1r2d, lbd, keep

    # --- participation ratio (global linear dimension) -------------------------
    pr = _participation_ratio_report()
    report["participation_ratio"] = pr
    if pr:
        print(f"[s07j] participation ratio (linear, {pr['model']}): "
              f"[{pr['pr_lower']:.1f}, {pr['pr_upper']:.1f}] "
              f"({pr['captured_variance_fraction']*100:.1f}% var captured)")
    else:
        print("[s07j] no pca_*_model.pkl found — participation ratio skipped")

    # --- headline + agreement synthesis ----------------------------------------
    th, dh = "0.05", "0.1"

    def _cell(block, kind, k="20"):
        if kind == "twonn":
            return block["twonn"].get(th, {}).get(dh)
        v = block["levina_bickel"].get(th, {}).get(k)
        return v["mackay"] if v else None

    head = {
        "twonn_prefix_masked": _cell(prefix, "twonn"),
        "twonn_dedup_collapsed": _cell(dedup, "twonn"),
        "lb_k20_prefix_masked": _cell(prefix, "lb"),
        "lb_k20_dedup_collapsed": _cell(dedup, "lb"),
    }
    vals = [v for v in (head["twonn_dedup_collapsed"],
                        head["lb_k20_dedup_collapsed"]) if v]
    head["dedup_estimators_agree_within_35pct"] = bool(
        len(vals) == 2 and abs(vals[0] - vals[1]) / max(vals) < 0.35)
    if head["twonn_prefix_masked"] and head["twonn_dedup_collapsed"]:
        head["twonn_twin_inflation_ratio"] = float(
            head["twonn_prefix_masked"] / head["twonn_dedup_collapsed"])
    report["headline"] = head

    report["interpretation"] = (
        "TwoNN and Levina-Bickel are independent local nonlinear ID estimators. The "
        "DEDUP-COLLAPSED convention is the geometrically correct one: the prefix-"
        "masked convention (current s07g) is biased UP when a point's nearest "
        "neighbor has a near-duplicate twin (r2~r1, mu~1) — on synthetic data with "
        "30% twins and true ID 5 it reads ~12. LB pools k-1 ratios and is robust to "
        "this, so prefix-vs-dedup agreement on LB plus the TwoNN delta isolates the "
        "twin-inflation bias in the published TwoNN number. The participation ratio "
        "is the GLOBAL LINEAR dimension and sits far above the local ID on a curved "
        "manifold by construction — the linear envelope, not a contradiction.")

    out = crosscheck_path(tag)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    def _grid_md(block, title):
        md = [f"## {title}", "",
              "TwoNN (tol x discard):", "",
              "| tol \\ discard | " + " | ".join(str(d) for d in discards) + " |",
              "|---|" + "---|" * len(discards)]
        for t in tols:
            md.append("| " + str(t) + " | " + " | ".join(
                (f"{block['twonn'][str(t)][str(dc)]:.2f}"
                 if block['twonn'][str(t)][str(dc)] else "—") for dc in discards) + " |")
        md += ["", "Levina-Bickel MLE (tol x k, MacKay aggregation):", "",
               "| tol \\ k | " + " | ".join(str(k) for k in lb_ks) + " |",
               "|---|" + "---|" * len(lb_ks)]
        for t in tols:
            md.append("| " + str(t) + " | " + " | ".join(
                (f"{block['levina_bickel'][str(t)][str(k)]['mackay']:.2f}"
                 if block['levina_bickel'][str(t)][str(k)] else "—")
                for k in lb_ks) + " |")
        md += ["", "Dip statistic of 1st-NN distances:", ""]
        for t in tols:
            d = block["dip_nn_distance"][str(t)]
            md.append(f"- tol={t}: " + (f"dip **{d['dip']:.4f}** (p={d['pvalue']:.3g}, "
                                        f"n={d['n']:,})" if d else "skipped"))
        return md + [""]

    md = [f"# Intrinsic-dimension cross-check — {tag} (variant {config.VARIANT})", "",
          f"- source: s04 kNN k={k_file}, all {n:,} rows, streaming (no subsample)",
          f"- dedup: union-find over kNN edges <= {dedup_tol} collapsed "
          f"{n_collapsed:,} rows ({n_collapsed/max(n,1)*100:.1f}%) into "
          f"{dedup['n_scene_representatives']:,} scene representatives", ""]
    md += _grid_md(prefix, "Convention A — prefix-masked (s07g continuity; "
                           "twin-inflation-BIASED for TwoNN)")
    md += _grid_md(dedup, "Convention B — dedup-collapsed (scene-level, corrected)")
    if pr:
        md += ["## Participation ratio (global LINEAR dimension)", "",
               f"- spectrum: {pr['model']} ({pr['n_components']} components, "
               f"{pr['captured_variance_fraction']*100:.1f}% of exact trace "
               f"{pr['trace_total_variance']:.4f})",
               f"- PR bounds: **[{pr['pr_lower']:.1f}, {pr['pr_upper']:.1f}]**; "
               f"dims for 90/95/99% var: {pr.get('dims_for_90pct_var')}/"
               f"{pr.get('dims_for_95pct_var')}/{pr.get('dims_for_99pct_var')}", ""]
    md += ["## Headline", ""]
    for k, v in head.items():
        md.append(f"- {k}: **{v:.2f}**" if isinstance(v, float) else f"- {k}: **{v}**")
    md += ["", f"> {report['interpretation']}"]
    with open(out.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s07j] headline: " + ", ".join(
        f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
        for k, v in head.items()))
    print(f"[s07j] wrote {out}  ({(time.time()-t0)/60:.1f} min)")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--k", type=int, default=None, help="which s04 k-file (default REF_K)")
    ap.add_argument("--tols", default=None, help="comma list, default 0.02,0.05,0.10")
    ap.add_argument("--discards", default=None, help="comma list, default 0.05,0.1,0.2")
    ap.add_argument("--lb-ks", default=None, help="comma list, default 10,20,50[,k-1]")
    ap.add_argument("--dedup-tol", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=500_000)
    a = ap.parse_args()
    run(tag=a.tag, k_file=a.k,
        tols=tuple(float(x) for x in a.tols.split(",")) if a.tols else DEFAULT_TOLS,
        discards=tuple(float(x) for x in a.discards.split(",")) if a.discards
        else DEFAULT_DISCARDS,
        lb_ks=[int(x) for x in a.lb_ks.split(",")] if a.lb_ks else None,
        chunk=a.chunk, dedup_tol=a.dedup_tol)
