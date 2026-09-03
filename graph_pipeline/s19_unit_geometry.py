"""
Step 19: Per-Unit Geometry, Rarefaction & Subspace Nesting (WS1 core)
======================================================================
The measurement spine of `embedding_structure_experiment.md` §3, computed in the
s18 global frame (the licensed "ruler"), for every unit of every s17 level with
n >= n_floor:

  PER UNIT (ws1_unit_geometry.parquet)
    * covariance eigenspectrum in the frame -> MDL dims to 80/90/95% var,
      participation ratio;
    * TwoNN local ID (rigor.py, <=1000-pt rule) + rarefaction ID(n') at the
      pre-registered n' ladder (both TwoNN and rank90 flavors);
    * curvature gap = rank90(n'=1000) - TwoNN(n'=1000)  (§3.6);
    * G/R/L variance fractions (G = frame's first c_G comps, removed first).

  PER PARENT (ws1_nesting.parquet), for each registered parent->children chain
  (canton->municipality, h3_r4->r5->r6, ...):
    * dim(R): shared-subspace dimension across the children BEYOND G (mean child
      projector spectrum, eigenvalue >= tau_share);
    * intersection-vs-union ratio = dim(R) / median child residual dim;
    * child<->parent leading principal angles;
    * spatial-shuffle null (B pseudo-children of matched sizes drawn from the
      parent's pooled rows) -> z / empirical p for dim(R) & shared variance,
      BH-FDR across parents per level (rigor.benjamini_hochberg);
    * Grassmann distance matrix among sibling residual subspaces
      (ws1_grassmann_{level}.npz) for the dendrogram.

Registered constants live in config/ws1_preregistration.yaml (loaded at start,
echoed into the report — change THERE, not here). Sampling concessions, also
registered: per-unit row samples are capped at `unit_sample_cap` for the TwoNN /
rarefaction / null computations (covariances for the MAIN per-unit spectra use
ALL of a unit's rows via streaming — the n<=1000 cap applies only to O(n^2)
TwoNN, per the repo rule).

Checkpointed; CPU-only. Run AFTER s17 + s18:
  LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s19_unit_geometry.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import rigor  # noqa: E402
import s19_gpu  # noqa: E402  GPU helpers for the null loops (CPU-default, opt-in)
from s18_global_frame import frame_path  # noqa: E402

logger = config.setup_logging("s19_unit_geometry")

CHAINS = [("canton", "municipality"),
          ("h3_r4", "h3_r5"), ("h3_r5", "h3_r6")]


def load_prereg():
    """Registered constants. WS1_PREREG env overrides the path ONLY for the
    synthetic harness / smoke tests — real runs use the registered file."""
    import yaml
    p = os.environ.get("WS1_PREREG") or os.path.join(
        os.path.dirname(config.BASE_DIR), "config", "ws1_preregistration.yaml")
    with open(p) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
def eig_metrics(cov, prefix=""):
    w = np.linalg.eigvalsh(cov)[::-1]
    w = np.maximum(w, 0)
    tot = w.sum()
    if tot <= 0:
        return {f"{prefix}rank80": np.nan, f"{prefix}rank90": np.nan,
                f"{prefix}rank95": np.nan, f"{prefix}pr_id": np.nan}, w
    cum = np.cumsum(w) / tot
    return {f"{prefix}rank80": int(np.searchsorted(cum, 0.80) + 1),
            f"{prefix}rank90": int(np.searchsorted(cum, 0.90) + 1),
            f"{prefix}rank95": int(np.searchsorted(cum, 0.95) + 1),
            f"{prefix}pr_id": float(tot ** 2 / (w ** 2).sum())}, w


def leading_subspace(cov, m):
    w, V = np.linalg.eigh(cov)
    return V[:, ::-1][:, :m]                       # (r, m), orthonormal


def cov_of(Z):
    Zc = Z - Z.mean(0, keepdims=True)
    return (Zc.T @ Zc) / max(len(Z) - 1, 1)


def shared_subspace_dim(child_frames, tau):
    """Mean projector spectrum across children; eig >= tau counts as SHARED.
    Returns (dim_R, shared_basis (r,dimR), spectrum)."""
    r = child_frames[0].shape[0]
    P = np.zeros((r, r))
    for F in child_frames:
        P += F @ F.T
    P /= len(child_frames)
    w, V = np.linalg.eigh(P)
    w = w[::-1]
    V = V[:, ::-1]
    dim_r = int((w >= tau).sum())
    return dim_r, V[:, :max(dim_r, 1)], w


def grassmann_dist(Fa, Fb):
    s = np.linalg.svd(Fa.T @ Fb, compute_uv=False)
    s = np.clip(s, -1, 1)
    return float(np.sqrt(np.sum(np.arccos(s) ** 2)))


# ---------------------------------------------------------------------------
def run(args):
    pre = load_prereg()
    tag = config.active_reduction_tag()
    sfx = getattr(args, "out_suffix", "") or ""
    out_units = os.path.join(config.OUTPUT_DIR, f"ws1_unit_geometry{sfx}.parquet")
    out_nest = os.path.join(config.OUTPUT_DIR, f"ws1_nesting{sfx}.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR, f"ws1_report{sfx}.json")
    chains_dir = os.path.join(config.OUTPUT_DIR, f"ws1_s19_chains_{tag}{sfx}")
    # Skip ONLY if ALL outputs exist — out_units alone (written before the long
    # CHAINS phase) used to make a crashed-mid-CHAINS run look "done" and skip on
    # re-run, silently leaving the nesting unwritten. The CHAINS phase now
    # checkpoints per chain (below) so a re-run RESUMES rather than recomputes.
    done = all(os.path.exists(p) for p in (out_units, out_nest, out_rep))
    if done and not args.force:
        logger.info("[CHECKPOINT] all s19 outputs present — skip (--force to redo)")
        return
    if args.force and os.path.isdir(chains_dir):
        shutil.rmtree(chains_dir, ignore_errors=True)   # --force = clean resume state
    os.makedirs(chains_dir, exist_ok=True)

    fz = np.load(frame_path(tag))
    mean = fz["mean"].astype(np.float32)
    comps = fz["components"].astype(np.float32)        # (r, d)
    r = int(fz["r"])
    c_G = int(pre.get("c_G", int(fz["c_G"])))
    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"))
    levels = [lv for lv in pre["levels"] if lv in units.columns]
    n = len(units)
    n_floor = int(max(pre["n_floor_factor"] * r, pre["n_floor_min"]))
    ladder = [int(x) for x in pre["rarefaction_ladder"]]
    cap = int(pre["unit_sample_cap"])
    m_sub = int(pre["subspace_dim_m"])
    tau = float(pre["tau_share"])
    B = int(pre["null_permutations"])
    rng = np.random.default_rng(int(pre.get("seed", config.RANDOM_STATE)))
    _GPU = s19_gpu.device()   # CUDA device if S19_DEVICE=cuda + available, else None
    t0 = time.time()
    logger.info(f"STEP 19 | tag={tag} r={r} c_G={c_G} levels={levels} "
                f"n_floor={n_floor} ladder={ladder} m={m_sub} tau={tau} B={B} "
                f"device={'GPU(cuda)' if _GPU is not None else 'CPU'}")

    # ---- pass 1: kept units + per-unit row samples --------------------------
    kept = {}                                  # (level, unit) -> n
    samples = {}                               # (level, unit) -> row idx (<=cap)
    for lv in levels:
        vc = units[lv].value_counts(dropna=True)
        ok = vc[vc >= n_floor]
        logger.info(f"  level {lv}: {len(ok)}/{len(vc)} units >= n_floor")
        gb = units.groupby(lv, observed=True).indices
        for u in ok.index:
            idx = np.asarray(gb[u])
            kept[(lv, u)] = len(idx)
            samples[(lv, u)] = np.sort(
                rng.choice(idx, size=min(cap, len(idx)), replace=False))

    # ---- gather sampled rows ONCE, project into the frame --------------------
    all_rows = np.unique(np.concatenate(list(samples.values())))
    logger.info(f"  gathering {len(all_rows):,} sampled rows -> frame (r={r})")
    emb = config.load_reduced(tag)
    Zs = np.empty((len(all_rows), r), np.float32)
    for s in range(0, len(all_rows), args.chunk):
        e = min(s + args.chunk, len(all_rows))
        X = np.asarray(emb[all_rows[s:e]], dtype=np.float32)
        Zs[s:e] = (X - mean) @ comps.T
        if (s // args.chunk) % 10 == 0:
            logger.info(f"    {e:,}/{len(all_rows):,} ({time.time()-t0:.0f}s)")
    pos = pd.Series(np.arange(len(all_rows)), index=all_rows)

    # ---- pass 2: FULL-data per-unit covariance via one stream ---------------
    # accumulate sum + outer per kept unit (in the frame), level by level
    logger.info("  full-data per-unit covariance stream…")
    acc = {key: [np.zeros(r, np.float64), np.zeros((r, r), np.float64), 0]
           for key in kept}
    lv_codes = {}
    lv_lookup = {}
    for lv in levels:
        codes, cats = pd.factorize(units[lv], use_na_sentinel=True)
        lv_codes[lv] = codes
        lv_lookup[lv] = {i: c for i, c in enumerate(cats) if (lv, c) in kept}
    for s in range(0, n, args.chunk):
        e = min(s + args.chunk, n)
        X = np.asarray(emb[s:e], dtype=np.float32)
        Z = (X - mean) @ comps.T
        Z64 = Z.astype(np.float64)
        for lv in levels:
            codes = lv_codes[lv][s:e]
            for code in np.unique(codes):
                if code < 0 or code not in lv_lookup[lv]:
                    continue
                key = (lv, lv_lookup[lv][code])
                m = codes == code
                Zg = Z64[m]
                a = acc[key]
                a[0] += Zg.sum(0)
                a[1] += Zg.T @ Zg
                a[2] += len(Zg)
        logger.info(f"    stream {e:,}/{n:,} ({time.time()-t0:.0f}s)")

    # ---- per-unit metrics -----------------------------------------------------
    G_idx = np.arange(c_G)
    R_idx = np.arange(c_G, r)                     # G removed first (§3.2)
    unit_rows = []
    frames_resid = {}                              # (lv,u) -> leading-m residual frame
    for key, (s1, S, cnt) in acc.items():
        lv, u = key
        mu = s1 / cnt
        cov = S / cnt - np.outer(mu, mu)
        met, w = eig_metrics(cov, prefix="full_")
        var_tot = float(w.sum())
        var_G = float(w[:0].sum())                 # placeholder; G frac from coords:
        # variance fractions in the FRAME coordinates: G dims vs rest
        dG = float(np.trace(cov[np.ix_(G_idx, G_idx)]))
        var_G_frac = dG / max(var_tot, 1e-12)
        cov_res = cov[np.ix_(R_idx, R_idx)]
        met_res, w_res = eig_metrics(cov_res, prefix="resid_")
        F = leading_subspace(cov_res, m_sub)
        frames_resid[key] = F

        Zu = Zs[pos.reindex(samples[key]).to_numpy()]
        row = {"level": lv, "unit": str(u), "n": int(cnt),
               "var_G_frac": var_G_frac, **met, **met_res}
        # TwoNN + rarefaction on the sample (raw-frame Z; TwoNN <=1000 rule)
        for npr in ladder:
            if npr > len(Zu):
                row[f"twonn_n{npr}"] = np.nan
                row[f"rank90_n{npr}"] = np.nan
                continue
            sub = Zu[rng.choice(len(Zu), npr, replace=False)]
            row[f"twonn_n{npr}"] = float(rigor.twonn_intrinsic_dimension(
                sub[:min(npr, 1000)], seed=0))
            m90, _ = eig_metrics(cov_of(sub))
            row[f"rank90_n{npr}"] = m90["rank90"]
        if np.isfinite(row.get("twonn_n1000", np.nan)) and \
           np.isfinite(row.get("rank90_n1000", np.nan)):
            row["curvature_gap_n1000"] = row["rank90_n1000"] - row["twonn_n1000"]
        unit_rows.append(row)
    udf = pd.DataFrame(unit_rows)
    udf.to_parquet(out_units + ".tmp", index=False)
    os.rename(out_units + ".tmp", out_units)
    logger.info(f"wrote {out_units} ({len(udf)} units)")

    # ---- null-referenced H1 (adaptive dim) + rarefaction-shape, per level ----
    # H1: is the BETWEEN-unit dispersion of local ID larger than size-matched
    # resampling from the global pool produces? (replaces the old fixed-IQR rule)
    # Shape: is the median rarefaction slope steeper than the pure-sampling slope
    # of the SAME finite manifold? (replaces the fixed saturating_slope rule)
    npr_t = int(pre["adaptive_test_nprime"])
    rA, rB_ = [int(x) for x in pre["slope_rungs"]]
    B_lv = int(pre["level_null_draws"])
    u_cap = int(pre["level_null_unit_cap"])
    level_tests = {}
    for lv in levels:
        sub = udf[udf.level == lv]
        tw = sub[f"twonn_n{npr_t}"].dropna()
        slA = sub[f"twonn_n{rA}"]
        slB = sub[f"twonn_n{rB_}"]
        sl = ((np.log(slB) - np.log(slA))
              / (np.log(rB_) - np.log(rA))).dropna()
        if len(tw) < 8:
            continue
        iqr_real = float(tw.quantile(0.75) - tw.quantile(0.25))
        slope_real = float(sl.median())
        n_pseudo = min(len(tw), u_cap)
        null_iqr = np.empty(B_lv)
        null_slope = np.empty(B_lv)
        M = B_lv * n_pseudo
        # pre-generate the M pseudo-unit row-draws in the SAME (b, t) order as the
        # original CPU loop, so rng state + draws are identical CPU vs GPU
        samp = np.stack([rng.choice(len(Zs), rB_, replace=False)
                         for _ in range(M)])
        if _GPU is not None:
            idd = s19_gpu.level_null_twonn(Zs, samp, [rB_, rA, npr_t], dev=_GPU)
            idB_all, idA_all, ids_all = idd[rB_], idd[rA], idd[npr_t]
        else:
            idB_all = np.empty(M); idA_all = np.empty(M); ids_all = np.empty(M)
            for i in range(M):
                Xb = Zs[samp[i]]
                idB_all[i] = rigor.twonn_intrinsic_dimension(Xb[:min(rB_, 1000)], seed=0)
                idA_all[i] = rigor.twonn_intrinsic_dimension(Xb[:rA][:min(rA, 1000)], seed=0)
                ids_all[i] = rigor.twonn_intrinsic_dimension(
                    Xb[:npr_t][:min(npr_t, 1000)], seed=0)
        sls_all = ((np.log(np.maximum(idB_all, 1e-9))
                    - np.log(np.maximum(idA_all, 1e-9)))
                   / (np.log(rB_) - np.log(rA)))
        ids_bt = ids_all.reshape(B_lv, n_pseudo)
        sls_bt = sls_all.reshape(B_lv, n_pseudo)
        for b in range(B_lv):
            null_iqr[b] = np.quantile(ids_bt[b], 0.75) - np.quantile(ids_bt[b], 0.25)
            null_slope[b] = np.median(sls_bt[b])
        level_tests[lv] = {
            "iqr_real": iqr_real,
            "null_iqr_mean": float(null_iqr.mean()),
            "p_adaptive": float(rigor.gpd_tail_pvalue(null_iqr, iqr_real,
                                                      tail="right")),
            "median_slope_real": slope_real,
            "null_slope_mean": float(null_slope.mean()),
            "p_climbing": float(rigor.gpd_tail_pvalue(null_slope, slope_real,
                                                      tail="right")),
            "n_units": int(len(tw)), "n_pseudo": n_pseudo, "B": B_lv}
        logger.info(f"  level {lv}: IQR {iqr_real:.2f} vs null "
                    f"{null_iqr.mean():.2f} (p={level_tests[lv]['p_adaptive']:.4f}); "
                    f"slope {slope_real:.3f} vs null {null_slope.mean():.3f} "
                    f"(p={level_tests[lv]['p_climbing']:.4f})")

    # ---- nesting per chain + spatial-shuffle null ------------------------------
    nest_rows = []
    for ci, (parent_lv, child_lv) in enumerate(CHAINS):
        ckpt = os.path.join(chains_dir, f"chain_{ci}.pkl")
        if os.path.exists(ckpt) and not args.force:
            with open(ckpt, "rb") as f:
                d = pickle.load(f)
            nest_rows.extend(d["nest_rows"])
            rng.bit_generator.state = d["rng_state"]   # restore so LATER chains' perms match
            logger.info(f"  chain {ci} {parent_lv}->{child_lv}: RESUMED from checkpoint "
                        f"({len(d['nest_rows'])} parents; rng restored)")
            continue
        if parent_lv not in levels or child_lv not in levels:
            continue
        pvals = []
        # group children under parents via the units table
        par_codes = units[parent_lv]
        chd_codes = units[child_lv]
        pair = pd.DataFrame({"p": par_codes, "c": chd_codes}).dropna()
        kids_of = pair.groupby("p", observed=True)["c"].unique()
        gdists = {}
        for pu, kids in kids_of.items():
            kid_keys = [(child_lv, c) for c in kids if (child_lv, c) in frames_resid]
            if len(kid_keys) < int(pre["min_children"]):
                continue
            CF = [frames_resid[k] for k in kid_keys]
            dim_R, basis_R, spec = shared_subspace_dim(CF, tau)
            shared_var = float(spec[:max(dim_R, 1)].sum())
            resid_dims = [int(udf.loc[(udf.level == child_lv)
                                      & (udf.unit == str(k[1])),
                                      "resid_rank90"].iloc[0]) for k in kid_keys]
            # parent-child principal angles (parent residual frame, if kept)
            ang_med = np.nan
            if (parent_lv, pu) in frames_resid:
                from scipy.linalg import subspace_angles
                angs = [np.median(subspace_angles(frames_resid[(parent_lv, pu)], F))
                        for F in CF]
                ang_med = float(np.median(angs))
            # ---- null: pseudo-children of matched sizes from the parent pool ----
            pool_keys = kid_keys
            pool_rows = np.concatenate([samples[k] for k in pool_keys])
            pool_Z = Zs[pos.reindex(pool_rows).to_numpy()][:, R_idx[0]:]
            sizes = [min(kept[k], cap) for k in kid_keys]
            n_lead = min(m_sub, len(spec))
            # pre-generate the B null assignments in the SAME rng order as the CPU
            # path, so draws are identical CPU vs GPU.
            # CONTIGUOUS-ROTATION NULL (geometry audit A2, 2026-08-05; replaces the
            # i.i.d. rng.permutation). The old draw scattered rows, destroying the
            # within-child spatial autocorrelation that REAL children have — so real
            # children aligned more than null children from contiguity alone, and the
            # Horn envelope + the only BH-FDR in WS1 sat on an anti-conservative null.
            # pool_Z is concatenated child-by-child (each child an h3 cell = spatially
            # compact), so a random circular shift keeps every pseudo-child a
            # contiguous run (segments of <= 2 real children): the 1-D analogue of
            # s20's torus-shift idiom. shift=0 (the real assignment) is excluded.
            _n_pool = len(pool_Z)
            _base = np.arange(_n_pool)
            _shifts = rng.integers(1, _n_pool, size=B)
            perms = np.stack([np.roll(_base, int(s)) for s in _shifts])
            if _GPU is not None:
                null_dimR, null_shared, null_spec = s19_gpu.chains_null_batched(
                    pool_Z, sizes, perms, m_sub, tau, n_lead, dev=_GPU)
            else:
                null_dimR = np.empty(B, np.int32)
                null_shared = np.empty(B, np.float64)
                null_spec = np.empty((B, n_lead), np.float64)   # rank-wise (Horn)
                for b in range(B):
                    fr = []
                    o = 0
                    for sz in sizes:
                        Zc = pool_Z[perms[b][o:o + sz]]
                        o += sz
                        fr.append(leading_subspace(cov_of(Zc), m_sub))
                    dR, _, sp = shared_subspace_dim(fr, tau)
                    null_dimR[b] = dR
                    null_shared[b] = float(sp[:max(dR, 1)].sum())
                    null_spec[b] = sp[:n_lead]
            # Horn-style parallel analysis (the PRIMARY, threshold-free dim(R)):
            # rank k is SHARED iff the observed k-th mean-projector eigenvalue
            # exceeds the (1-alpha) quantile of the null's k-th eigenvalue.
            env = np.quantile(null_spec, 1.0 - float(pre["alpha_horn"]), axis=0)
            below = np.nonzero(spec[:n_lead] <= env)[0]
            dim_R_horn = int(below[0]) if len(below) else n_lead
            # GPD-extended empirical p (resolves below the 1/(B+1) floor for FDR)
            p_dim = float(rigor.gpd_tail_pvalue(null_dimR.astype(np.float64),
                                                float(dim_R_horn), tail="right"))
            z_shared = float((shared_var - null_shared.mean())
                             / max(null_shared.std(), 1e-9))
            pvals.append(p_dim)
            # Grassmann distances among sibling residual subspaces
            if _GPU is not None and len(CF) >= 2:
                Dg = s19_gpu.grassmann_matrix(CF, dev=_GPU)
            else:
                Dg = np.zeros((len(CF), len(CF)))
                for a in range(len(CF)):
                    for c in range(a + 1, len(CF)):
                        Dg[a, c] = Dg[c, a] = grassmann_dist(CF[a], CF[c])
            gdists[str(pu)] = (np.array([str(k[1]) for k in kid_keys]), Dg)
            nest_rows.append({
                "chain": f"{parent_lv}->{child_lv}", "parent": str(pu),
                "n_children": len(kid_keys),
                "dim_R_horn": dim_R_horn,            # PRIMARY (parallel analysis)
                "dim_R_tau": dim_R,                   # descriptive (fixed tau)
                "shared_var": shared_var, "null_dimR_mean": float(null_dimR.mean()),
                "p_dimR": p_dim, "z_shared_var": z_shared,
                "median_child_resid_rank90": float(np.median(resid_dims)),
                "intersection_ratio": dim_R_horn / max(np.median(resid_dims), 1),
                "median_parent_child_angle_rad": ang_med})
        if pvals:
            qs = rigor.benjamini_hochberg(np.asarray(pvals))
            for row, q in zip([x for x in nest_rows
                               if x["chain"] == f"{parent_lv}->{child_lv}"], qs):
                row["q_dimR"] = float(q)
        if gdists:
            np.savez_compressed(
                os.path.join(config.OUTPUT_DIR, f"ws1_grassmann_{child_lv}.npz"),
                **{f"{pu}__labels": v[0] for pu, v in gdists.items()},
                **{f"{pu}__dist": v[1] for pu, v in gdists.items()})
        logger.info(f"  chain {parent_lv}->{child_lv}: "
                    f"{sum(1 for x in nest_rows if x['chain'].startswith(parent_lv))} parents")
        # checkpoint THIS chain (its rows + the rng state AFTER it) so a crash in a
        # later chain resumes here instead of recomputing the whole CHAINS phase
        this_rows = [x for x in nest_rows if x["chain"] == f"{parent_lv}->{child_lv}"]
        with open(ckpt, "wb") as f:
            pickle.dump({"nest_rows": this_rows,
                         "rng_state": rng.bit_generator.state}, f)

    ndf = pd.DataFrame(nest_rows)
    ndf.to_parquet(out_nest + ".tmp", index=False)
    os.rename(out_nest + ".tmp", out_nest)
    logger.info(f"wrote {out_nest} ({len(ndf)} parent rows)")

    report = {"variant": config.VARIANT, "tag": tag, "r": r, "c_G": c_G,
              "n_floor": n_floor, "prereg": pre,
              "units_kept": int(len(udf)),
              "levels": {lv: int((udf.level == lv).sum()) for lv in levels},
              "nesting_parents": int(len(ndf)),
              "level_tests": level_tests,
              "verdicts": {
                  "median_full_pr_id": float(udf.full_pr_id.median()),
                  "median_twonn_n1000": float(udf.get("twonn_n1000",
                                                      pd.Series(dtype=float)).median()),
                  "median_curvature_gap": float(udf.get("curvature_gap_n1000",
                                                        pd.Series(dtype=float)).median()),
                  # H1 verdict: any geographic level with adaptive-dim p < alpha
                  "adaptive_dim_p_by_level": {lv: t["p_adaptive"]
                                              for lv, t in level_tests.items()},
                  "rarefaction_climbing_p_by_level": {lv: t["p_climbing"]
                                                      for lv, t in level_tests.items()},
                  "frac_parents_nesting_q05": float((ndf.get("q_dimR",
                                                             pd.Series(dtype=float))
                                                     < 0.05).mean()) if len(ndf) else None,
                  "median_intersection_ratio": float(ndf.intersection_ratio.median())
                  if len(ndf) else None},
              "elapsed_s": round(time.time() - t0, 1)}
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {out_rep} ({report['elapsed_s']}s)")
    shutil.rmtree(chains_dir, ignore_errors=True)   # all chains assembled — drop resume state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for output artifacts (audit re-runs write beside, "
                         "never over, the registered parquets; e.g. '_nullv2')")
    run(ap.parse_args())
