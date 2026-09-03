"""
Step 07h: Cross-Paradigm Candidate Gate  (standalone, CONSEQUENTIAL, FULL-DATASET)
===================================================================================
A Leiden community is only a candidate landscape signature if it is recovered by
inductive biases that are genuinely DIFFERENT from "optimize graph modularity".
This produces per-cluster booleans that s14 consumes as REQUIRED gates — a Leiden
community no other paradigm recovers is downgraded to "Leiden-only", not reported as
a signature. (advice 2026-06-01; not a report-only diagnostic.)

Computed on ALL 7.2M points — no gate is decided on a token subsample:
  1. **Density recovery (HDBSCAN).** Per ref cluster, over the FULL HDBSCAN labels
     (s09, every setting): best-match Jaccard AND the fraction of its members HDBSCAN
     calls noise. `density_recovered` = best_jaccard >= tau AND noise <= nu. A
     graph-connected but not density-coherent cluster fails.
  2. **Modal separation (soft / vMF assignment).** Centroids = the L2-normed mean of
     EVERY member; responsibilities = softmax(cos(z, centroids)/temp) for EVERY point
     (chunked). `modally_separated` = mean top-responsibility of the cluster's members
     >= rho. A cluster whose members sit in 0.5/0.5 transition zones is a gradient
     slice, not a mode.

Plus a GLOBAL diagnostic (not a per-cluster gate): centroid k-means tessellates the
sphere into k cells whether or not structure exists, so ARI(Leiden, kmeans@K) is
compared to a structureless null (kmeans@K twice on a matched Gaussian). MiniBatchKMeans
scales to the full set.

NOT in run_pipeline.STEPS; run after s09 + the reference Leiden:
    conda run -n baukultur_vpr python -m s07h_cross_paradigm
Output: cross_paradigm_support.parquet (per cluster).
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

CHUNK = 200_000

# GPU (torch) accelerates the full-data passes (centroid accumulation + the soft
# responsibility matmul z @ C^T over all 7.2M points); numpy is the fallback.
_FORCE_CPU = os.environ.get("S07H_CPU", "").lower() in ("1", "true", "yes")
try:
    import torch
    _CUDA = (not _FORCE_CPU) and torch.cuda.is_available()
except Exception:
    torch = None
    _CUDA = False


def _l2(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _l2_inplace(a):
    """Row-normalize a float32 array in place (no quotient copy)."""
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return a


def _centroids_full(red, labels, all_ids, d):
    """L2-normed mean per cluster over ALL members (one chunked pass, GPU when available)."""
    n = red.shape[0]
    # Under the fragment floor, all_ids holds ONLY communities >= CLUSTER_MIN_SIZE,
    # so searchsorted returns len(all_ids) for sub-floor labels -> IndexError
    # (this cascaded into s07e and s14 failing on all three backbones,
    # 2026-08-30). Sub-floor rows are marked -1 and SKIPPED, never folded
    # into a real cluster's centroid.
    inv = np.searchsorted(all_ids, labels).astype(np.int64)
    inv[inv >= len(all_ids)] = -1
    ok = inv >= 0
    inv[ok & (all_ids[np.clip(inv, 0, len(all_ids) - 1)] != labels)] = -1
    K = len(all_ids)
    if _CUDA:
        acc = torch.zeros((K, d), dtype=torch.float32, device="cuda")
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            m = inv[s:e] >= 0
            if not m.any():
                continue
            X = torch.as_tensor(np.asarray(red[s:e], dtype=np.float32)[m],
                                device="cuda")
            X /= X.norm(dim=1, keepdim=True).clamp_min(1e-12)
            acc.index_add_(0, torch.as_tensor(inv[s:e][m], device="cuda"), X)
        acc = acc.cpu().numpy()
    else:
        acc = np.zeros((K, d), dtype=np.float64)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            m = inv[s:e] >= 0
            if not m.any():
                continue
            X = _l2(np.asarray(red[s:e], dtype=np.float32)[m])
            np.add.at(acc, inv[s:e][m], X)
    return _l2(acc).astype(np.float32)


def _modal_full(red, labels, all_ids, C, temperature):
    """Per-cluster soft-assignment summaries over ALL points (chunked, GPU when
    available — the z @ C^T responsibility matmul is the cost).

    Returns (mean_top, mean_ent, frac_ambig, mean_self):
      - mean_top:  mean of each member's MAX responsibility over all K centroids.
      - mean_self: mean of each member's responsibility to ITS OWN cluster centroid.
        (audit F2: `modally_separated` thresholds mean_top, but max-over-K does not
        verify a point is assigned to its OWN cluster — mean_self is the honest modal
        measure and is reported alongside so the gate's naming is transparent.)
    """
    n = red.shape[0]
    # same fragment-floor guard as _centroids_full: sub-floor labels are not in
    # all_ids and would index out of bounds; mark -1 and skip them.
    inv = np.searchsorted(all_ids, labels).astype(np.int64)
    inv[inv >= len(all_ids)] = -1
    _v = inv >= 0
    inv[_v & (all_ids[np.clip(inv, 0, len(all_ids) - 1)] != labels)] = -1
    K = len(all_ids)
    sum_top = np.zeros(K); cnt = np.zeros(K); sum_ent = np.zeros(K)
    sum_self = np.zeros(K); n_ambig = 0
    Ct = torch.as_tensor(C, dtype=torch.float32, device="cuda") if _CUDA else None
    n_used = 0
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        keep = inv[s:e] >= 0                 # drop sub-floor rows (floor guard)
        if not keep.any():
            continue
        ri = inv[s:e][keep]
        raw = np.asarray(red[s:e], dtype=np.float32)[keep]
        n_used += len(ri)
        if _CUDA:
            X = torch.as_tensor(raw, device="cuda")
            X /= X.norm(dim=1, keepdim=True).clamp_min(1e-12)
            sim = (X @ Ct.T) / max(temperature, 1e-6)
            sim = sim - sim.max(1, keepdim=True).values
            ex = torch.exp(sim); resp = ex / ex.sum(1, keepdim=True)
            top = resp.max(1).values
            rc = resp.clamp_min(1e-12); ent = -(rc * torch.log2(rc)).sum(1)
            self_r = resp[torch.arange(len(ri), device="cuda"),
                          torch.as_tensor(ri, device="cuda")]
            top = top.cpu().numpy(); ent = ent.cpu().numpy(); self_r = self_r.cpu().numpy()
        else:
            X = _l2(raw)
            resp = rigor.soft_responsibilities(X, C, temperature=temperature)
            top = resp.max(1); ent = rigor.assignment_entropy(resp)
            self_r = resp[np.arange(len(ri)), ri]
        n_ambig += int((top < 0.5).sum())
        np.add.at(sum_top, ri, top); np.add.at(sum_ent, ri, ent)
        np.add.at(sum_self, ri, self_r); np.add.at(cnt, ri, 1.0)
    cnt = np.maximum(cnt, 1)
    # ambiguity fraction is over the rows actually scored (floored partition),
    # not the raw corpus — reported as such
    return sum_top / cnt, sum_ent / cnt, n_ambig / max(n_used, 1), sum_self / cnt


def _best_jaccard_excluding_noise(ref, ref_inv, ref_ids, ref_sizes, h):
    """Best-match Jaccard of each ref cluster to a REAL (non-noise) HDBSCAN cluster.

    Noise (-1) is excluded from the candidate matches by dropping it from the
    contingency COLUMNS (so it can't be 'matched'), but ref cluster sizes stay full,
    so a Leiden cluster with many noise members correctly gets a low Jaccard. The
    contingency is 157 x n_real (n_real = # real HDBSCAN clusters, small) — never
    157 x (#noise points), which would be billions of cells. Jaccard is symmetric,
    so this is the standard best-match metric restricted to real clusters.
    """
    # BOTH masks: real HDBSCAN cluster AND a ref row above the fragment floor
    # (ref_inv == -1 for sub-floor rows; bincount rejects negatives, and a
    # fancy index would silently wrap -1 to the LAST community — 2026-09-01).
    real = (h >= 0) & (ref_inv >= 0)
    if not real.any():
        return np.zeros(len(ref_ids))
    h_ids, h_inv = np.unique(h[real], return_inverse=True)
    n_real = len(h_ids)
    real_sizes = np.bincount(h_inv, minlength=n_real)
    flat = ref_inv[real].astype(np.int64) * n_real + h_inv
    inter = np.bincount(flat, minlength=len(ref_ids) * n_real).reshape(len(ref_ids), n_real)
    union = ref_sizes[:, None] + real_sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    return jac.max(axis=1) if n_real else np.zeros(len(ref_ids))


def _density_full(labels, all_ids, tau, nu):
    """Per ref cluster: best HDBSCAN Jaccard (to a real cluster, noise excluded) +
    member noise fraction, over FULL labels, best across s09 settings. Returns dict
    or None if HDBSCAN labels are absent."""
    pw = config.hdbscan_pointwise_labels_path()
    if not os.path.exists(pw):
        return None
    # read ONLY the label columns: the two 16.5M-row string id columns
    # (image_id/image_uid) cost ~5 GB of Python objects and are never used
    # (2026-09-02 OOM refill).
    import pyarrow.parquet as pq
    cols = [c for c in pq.ParquetFile(pw).schema_arrow.names if c.startswith("hdbscan_")]
    if not cols:
        return None
    hdb = pd.read_parquet(pw, columns=cols)
    _keep_h, ref_ids, _inv_h, _nd_h = rigor.effective_partition(labels)
    ref_inv = np.full(len(labels), -1, dtype=np.int64)
    ref_inv[_keep_h] = _inv_h
    if _nd_h:
        print(f"[s07h] fragment floor: {len(ref_ids):,} communities, "
              f"{_nd_h:,} sub-floor rows excluded", flush=True)
    ref_sizes = np.bincount(ref_inv[ref_inv >= 0], minlength=len(ref_ids))
    row_of = {c: i for i, c in enumerate(ref_ids)}
    best = {c: {"jaccard": 0.0, "noise_frac": 1.0, "setting": None} for c in all_ids}
    for col in cols:
        h = hdb[col].to_numpy()
        jvec = _best_jaccard_excluding_noise(labels, ref_inv, ref_ids, ref_sizes, h)
        noise_mask = (h == -1) & (ref_inv >= 0)
        noise_per = np.bincount(ref_inv[noise_mask], minlength=len(ref_ids)) / np.maximum(ref_sizes, 1)
        for c in all_ids:
            i = row_of[c]
            if jvec[i] > best[c]["jaccard"]:
                best[c] = {"jaccard": float(jvec[i]),
                           "noise_frac": float(noise_per[i]), "setting": col}
    return {c: {"hdbscan_best_jaccard": b["jaccard"], "hdbscan_noise_frac": b["noise_frac"],
                "hdbscan_setting": b["setting"],
                "density_recovered": bool(b["jaccard"] >= tau and b["noise_frac"] <= nu)}
            for c, b in best.items()}


def _kmeans_vs_null(red, labels, fit_sample, seed):
    """Global real-lumps-vs-tessellation diagnostic via MiniBatchKMeans (scales)."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import adjusted_rand_score
    _keep_k, _ids_k, _inv_k, _nd_k = rigor.effective_partition(labels)
    K = len(_ids_k)
    N = red.shape[0]
    rng = np.random.default_rng(seed)
    fit_idx = np.sort(rng.choice(N, min(fit_sample, N), replace=False))
    # Gather + normalize IN PLACE into ONE preallocated float32 block. The
    # previous `_l2(np.asarray(red[fit_idx], dtype=np.float32))` held the fp16
    # gather, its fp32 cast and the normalized quotient at once (~40 GB at
    # 1M x 4096) and OOM-killed the v2 refill (2026-09-02). Same values.
    d = red.shape[1]
    Xfit = np.empty((len(fit_idx), d), dtype=np.float32)
    for s in range(0, len(fit_idx), CHUNK):
        e = min(s + CHUNK, len(fit_idx))
        Xfit[s:e] = red[fit_idx[s:e]]
    _l2_inplace(Xfit)
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, n_init=3, batch_size=10000).fit(Xfit)
    del Xfit
    pred = np.empty(N, dtype=np.int32)
    for s in range(0, N, CHUNK):
        e = min(s + CHUNK, N)
        blk = np.asarray(red[s:e], dtype=np.float32)
        _l2_inplace(blk)
        pred[s:e] = km.predict(blk)
    # ARI on the EFFECTIVE partition rows only — comparing the raw 194k-label
    # vector against a K=324 k-means would mix conventions (audit 2026-09-01).
    ari_real = float(adjusted_rand_score(labels[_keep_k], pred[_keep_k]))
    # structureless null: a matched Gaussian (fit_sample rows), kmeans twice.
    # structureless null generated chunk-wise straight into float32 (the
    # float64 draw + cast + quotient was another ~3x transient).
    nG = min(fit_sample, N)
    G = np.empty((nG, d), dtype=np.float32)
    for s in range(0, nG, CHUNK):
        e = min(s + CHUNK, nG)
        G[s:e] = rng.normal(size=(e - s, d))
    _l2_inplace(G)
    k1 = MiniBatchKMeans(n_clusters=K, random_state=seed, n_init=2, batch_size=10000).fit_predict(G)
    k2 = MiniBatchKMeans(n_clusters=K, random_state=seed + 1, n_init=2, batch_size=10000).fit_predict(G)
    ari_null = float(adjusted_rand_score(k1, k2))
    return {"ari_leiden_vs_kmeans": ari_real, "ari_null_tessellation": ari_null,
            "lumpiness_excess": ari_real - ari_null}


def _free_threshold_sensitivity(mean_top, mean_self, jac, noise, rho_grid, tau_grid, nu_grid):
    """How many clusters PASS each gate as a function of the thresholds — recomputed by
    RE-THRESHOLDING the already-computed per-cluster vectors (free; no extra full-data
    passes). Mirrors the real gate (which picks the best-Jaccard HDBSCAN setting and
    checks its noise), so this is exactly the gate's count vs the knobs (audit F2: the
    candidate count is threshold-dependent, not a measurement)."""
    out = {
        "modal_pass_vs_rho_topresp": {f"{r:.2f}": int((mean_top >= r).sum()) for r in rho_grid},
        "modal_pass_vs_rho_selfresp": {f"{r:.2f}": int((mean_self >= r).sum()) for r in rho_grid},
    }
    if jac is not None:
        out["density_pass_vs_tau_nu"] = {
            f"tau={t:.2f},nu={u:.2f}": int(((jac >= t) & (noise <= u)).sum())
            for t in tau_grid for u in nu_grid}
        out["joint_pass_grid_topresp"] = {
            f"rho={r:.2f},tau={t:.2f},nu={u:.2f}":
                int(((mean_top >= r) & (jac >= t) & (noise <= u)).sum())
            for r in rho_grid for t in tau_grid for u in nu_grid}
    return out


def run(tau=0.5, nu=0.5, rho=0.5, temperature=0.1, kmeans_fit_sample=1_000_000,
        seed=None, tag=None, temp_sweep=True,
        temp_grid=(0.03, 0.05, 0.1, 0.2, 0.3),
        rho_grid=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
        tau_grid=(0.3, 0.5, 0.7), nu_grid=(0.3, 0.5, 0.7)):
    seed = config.RANDOM_STATE if seed is None else seed
    # Free-VRAM gate: only use the GPU if enough is actually free now (another
    # process may hold the card) — else run the matmul passes on CPU, not OOM.
    global _CUDA
    if _CUDA:
        try:
            free = torch.cuda.mem_get_info()[0] / 1e9
        except Exception:
            free = 0.0
        if free <= 6.0:
            print(f"[s07h] GPU has {free:.1f} GB free (<6) — using CPU to avoid OOM.")
            _CUDA = False
    # Tag-aware: default to the active reduction (the CANONICAL native tag when
    # REDUCTION_TAG=native4096/native1280), so the required candidate gate computes
    # on the raw clustering — not the legacy pca256 anchor.
    tag = tag or config.active_reduction_tag()
    lab_path = config.leiden_labels_path_tag(tag, REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if not os.path.exists(lab_path):
        print(f"[s07h] reference labels not found: {lab_path}"); return None
    labels = np.load(lab_path)
    all_ids = rigor.effective_partition(labels)[1]
    red = config.load_reduced(tag, mode="r")
    d = red.shape[1]
    print(f"[s07h] FULL dataset: {red.shape[0]:,} points, {len(all_ids)} clusters, tag={tag}")

    # --- modal separation (full) --------------------------------------------
    C = _centroids_full(red, labels, all_ids, d)
    mean_top, mean_ent, frac_ambig, mean_self = _modal_full(red, labels, all_ids, C, temperature)
    print(f"[s07h] soft membership (ALL points): {frac_ambig*100:.1f}% ambiguous "
          f"(top responsibility < 0.5) — transition-zone fraction")

    # --- density recovery (full) --------------------------------------------
    dens = _density_full(labels, all_ids, tau, nu)
    if dens is None:
        print("[s07h] HDBSCAN labels absent (run s09) — density gate INACTIVE; "
              "cross_paradigm_pass requires modal separation only.")
    jac_vec = (np.array([dens[c]["hdbscan_best_jaccard"] for c in all_ids])
               if dens is not None else None)
    noise_vec = (np.array([dens[c]["hdbscan_noise_frac"] for c in all_ids])
                 if dens is not None else None)

    # --- global tessellation diagnostic -------------------------------------
    km = _kmeans_vs_null(red, labels, kmeans_fit_sample, seed)
    print(f"[s07h] k-means vs Leiden ARI={km['ari_leiden_vs_kmeans']:.3f} | "
          f"null tessellation ARI={km['ari_null_tessellation']:.3f} | "
          f"lumpiness excess={km['lumpiness_excess']:.3f}")

    rows = []
    for i, c in enumerate(all_ids):
        modal_ok = bool(mean_top[i] >= rho)
        rec = {"cluster_id": int(c), "n_members": int(np.sum(labels == c)),
               "mean_top_responsibility": float(mean_top[i]),
               "mean_self_responsibility": float(mean_self[i]),
               "mean_assignment_entropy_bits": float(mean_ent[i]),
               "modally_separated": modal_ok}
        density_ok = None
        if dens is not None:
            rec.update(dens[c]); density_ok = dens[c]["density_recovered"]
        support = int(modal_ok) + (int(bool(density_ok)) if density_ok is not None else 0)
        rec["cross_paradigm_support"] = support
        rec["cross_paradigm_pass"] = bool(modal_ok and (density_ok is not False))
        rows.append(rec)
    df = pd.DataFrame(rows).sort_values("cross_paradigm_support", ascending=False)
    for k_, v_ in km.items():
        df[k_] = v_
    df["frac_points_ambiguous"] = frac_ambig

    out = config.cross_paradigm_path()
    df.to_parquet(out, index=False)
    n_pass = int(df["cross_paradigm_pass"].sum())
    print(f"[s07h] wrote {out}")
    print(f"[s07h] {n_pass}/{len(df)} clusters PASS the cross-paradigm gate "
          f"(modally separated{' + density-recovered' if dens is not None else ''}).")

    # --- threshold-sensitivity curve (audit F2) -----------------------------
    # The candidate COUNT is the product of uncalibrated round-number thresholds
    # (rho/tau/nu=0.5, temperature=0.1). Report how it moves with those knobs so the
    # finding is the qualitative "very few clusters survive a different inductive bias
    # → continuum", not a single fragile integer.
    import json
    sens = {
        "tag": tag, "variant": config.VARIANT,
        "operating_point": {"rho": rho, "tau": tau, "nu": nu, "temperature": temperature,
                            "n_pass_at_operating_point": n_pass},
        "density_gate_active": dens is not None,
        "fragment_floor": {"min_size": rigor.cluster_min_size(),
                           "k_effective": int(len(all_ids)),
                           "k_raw": int(np.unique(labels).size),
                           "n_rows_sub_floor": int(len(labels) - rigor.effective_partition(labels)[0].sum()),
                           "frac_rows_sub_floor": float(1 - rigor.effective_partition(labels)[0].mean())},
        "free_threshold_sweep": _free_threshold_sensitivity(
            mean_top, mean_self, jac_vec, noise_vec, rho_grid, tau_grid, nu_grid),
    }
    if temp_sweep:
        # the ONLY knob needing recomputation (it changes the responsibilities); the
        # full-data matmul pass is cheap, so sweep a small temperature grid.
        tsw = {}
        for T in temp_grid:
            mt, _, fa, ms = _modal_full(red, labels, all_ids, C, T)
            entry = {"frac_points_ambiguous": float(fa),
                     "modal_pass_topresp_at_rho": int((mt >= rho).sum()),
                     "modal_pass_selfresp_at_rho": int((ms >= rho).sum())}
            if jac_vec is not None:
                entry["joint_pass_topresp"] = int(
                    ((mt >= rho) & (jac_vec >= tau) & (noise_vec <= nu)).sum())
            tsw[f"{T:.3f}"] = entry
        sens["temperature_sweep_at_rho_tau_nu"] = tsw
    sens_out = out.replace(".parquet", "_sensitivity.json")
    with open(sens_out, "w") as f:
        json.dump(sens, f, indent=2)
    print(f"[s07h] wrote sensitivity curve -> {sens_out}")
    print(f"[s07h]   cross-paradigm passers vs rho (top-resp): "
          f"{sens['free_threshold_sweep']['modal_pass_vs_rho_topresp']}")
    if temp_sweep:
        print(f"[s07h]   modal passers vs temperature (rho={rho}): "
              + ", ".join(f"T={t}:{v['modal_pass_topresp_at_rho']}"
                          for t, v in sens["temperature_sweep_at_rho_tau_nu"].items()))
    print("[s07h]   → report the SENSITIVITY, not a single candidate count (F2).")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5, help="HDBSCAN best-Jaccard min")
    ap.add_argument("--nu", type=float, default=0.5, help="HDBSCAN member-noise max")
    ap.add_argument("--rho", type=float, default=0.5, help="mean top-responsibility min")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--kmeans-fit-sample", type=int, default=1_000_000,
                    help="rows to FIT MiniBatchKMeans on (it then predicts ALL points)")
    ap.add_argument("--tag", default=None, help="reduction tag (default: active, e.g. native4096)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-temp-sweep", action="store_true",
                    help="skip the temperature sensitivity sweep (a few extra full-data passes)")
    args = ap.parse_args()
    run(tau=args.tau, nu=args.nu, rho=args.rho, temperature=args.temperature,
        kmeans_fit_sample=args.kmeans_fit_sample, seed=args.seed, tag=args.tag,
        temp_sweep=not args.no_temp_sweep)
