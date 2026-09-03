"""
Step 20: STL Concordance Across Representation Scales  (WS1/WS2 — standalone)
==============================================================================
Does the manifold's structure correspond to the published Swiss
Landschaftstypologie (STL) — and AT WHICH representation scales? Two halves:

  C1 partition sweep — chance-aware STL agreement (AMI + per-cluster enrichment)
     for the reference Leiden clustering of EVERY reduction tag on disk
     (pca128/256/512/1024, native, umap/pacmap if present), all seeds. The
     deliverable is the AMI-vs-DR-scale CURVE; no scale is promoted (the same
     contract as s07f: a support result, never a crowned DR).
  C2 geometry spectrum — STL class separability eta^2(r) measured in the s18
     global frame (the pre-registered WS1 rank ruler), cumulative over nested
     rank prefixes + the full-native endpoint, FULL-DATA in one streaming pass.
     Per-component delta-eta^2 localizes WHICH directions carry STL alignment
     (feeds WS3 axis naming); the G (c_G common-mode) vs residual split ties it
     to the s19 G/R/L decomposition.
  C3 kNN STL purity — full-data same-type fraction among the s04 k=100
     neighbors (the local-geometry counterpart of C2's global statistic).
  C4 edges vs boundaries (WS2b) — do s16 perceptual-edge cells coincide with
     STL polygon boundaries? Torus-shift null on the 1 km cell lattice.
  C5 localizability by type (WS2a) — descriptive s15 stratification.

Null (pre-registered, `cell_mosaic_permutation`): STL types and the embedding
field are BOTH spatially autocorrelated, so i.i.d. label shuffles overstate
significance. The null keeps the embedding field untouched and keeps the label
field a cell-level mosaic of the SAME granularity (10 km cells = the s13
SPATIAL_NULL_CELL_M convention): each populated cell takes the majority STL
class of another cell under a random permutation. Observed statistics are
computed on EXACT point labels; `*_cellmode` (majority-per-cell labels, the
null's exchangeable counterpart) is reported alongside for an apples-to-apples
delta. The null destroys placement, not granularity.

Registered constants: config/ws1_preregistration.yaml `s20_stl_concordance:`
(echoed into the report; amend THERE). Inputs: stl_point_validation.parquet
(s12's clustering-independent sidecar), ws1_global_frame_{tag}.npz (s18),
neighbors_k{k}_{tag}.npy (s04), gradient_field_grid.parquet (s16),
localizability_per_image.parquet (s15). Every component skips gracefully when
its input is absent. NOT in run_pipeline.STEPS — invoke explicitly (the
_run_ws12_after_vjepa.sh launcher runs it after s19 per variant). CPU-only.

Run:
  LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s20_stl_concordance.py
Known-answer check (no real data touched):  python s20_stl_concordance.py --selftest
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import interp_common  # noqa: E402
import rigor   # noqa: E402

logger = config.setup_logging("s20_stl_concordance")

LEIDEN_RE = re.compile(
    r"^leiden_([A-Za-z0-9]+)_k(\d+)_([a-z_]+?)_res(\d+)_seed(\d+)\.npy$")


def load_prereg():
    import yaml
    p = os.environ.get("WS1_PREREG") or os.path.join(
        os.path.dirname(config.BASE_DIR), "config", "ws1_preregistration.yaml")
    with open(p) as f:
        full = yaml.safe_load(f)
    pre = full.get("s20_stl_concordance")
    if pre is None:
        raise SystemExit("ws1_preregistration.yaml has no s20_stl_concordance block")
    return pre


# ---------------------------------------------------------------------------
# pure helpers (selftest-able: no file IO)
# ---------------------------------------------------------------------------
def cell_index(ex, ey, cell_m):
    """Factorized cell id per row over a square LV95 lattice."""
    cx = np.floor(ex / cell_m).astype(np.int64)
    cy = np.floor(ey / cell_m).astype(np.int64)
    key = cx * 1_000_003 + cy
    uniq, inv = np.unique(key, return_inverse=True)
    return inv.astype(np.int64), len(uniq)


def cell_majority(cls, cellidx, n_cells, n_classes):
    """Majority class per cell over labeled rows (cls>=0); -1 for empty cells."""
    sel = cls >= 0
    flat = cellidx[sel] * n_classes + cls[sel]
    counts = np.bincount(flat, minlength=n_cells * n_classes).reshape(
        n_cells, n_classes)
    majo = counts.argmax(1).astype(np.int32)
    majo[counts.sum(1) == 0] = -1
    return majo


def mosaic_row_labels(majo, cellidx, perm):
    """Per-row labels under a cell-mosaic permutation (identity perm = cellmode)."""
    permuted = majo[perm]
    return permuted[cellidx]


def group_sums(idx, k, X):
    """Row-group sums: (k, X.shape[1]) float64, via one sparse matmul."""
    from scipy import sparse
    m = X.shape[0]
    M = sparse.csr_matrix((np.ones(m, np.float64),
                           (idx, np.arange(m))), shape=(k, m))
    return np.asarray(M @ X.astype(np.float64))


def eta2_curve(cls_cnt, cls_sum, tot_sum, tot_sumsq, n, ranks):
    """Pooled between/total variance share over nested rank prefixes.
    cls_sum (C,r), tot_sum/tot_sumsq (r,): per-dim sums over LABELED rows."""
    mean = tot_sum / n
    total_j = tot_sumsq - n * mean ** 2                       # per-dim total SS
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_c = cls_sum / np.maximum(cls_cnt[:, None], 1)
    between_j = (cls_cnt[:, None] * (mu_c - mean[None, :]) ** 2).sum(0)
    cb, ct = np.cumsum(between_j), np.cumsum(total_j)
    eta = {int(r): float(cb[r - 1] / ct[r - 1]) for r in ranks if r <= len(total_j)}
    return eta, between_j, total_j


def eta2_null_curves(cell_cnt, cell_sum, majo, tot_sum, tot_sumsq, n,
                     ranks, n_classes, n_perm, rng):
    """Null eta^2(r) draws from per-cell sufficient statistics: permute the
    cells' majority classes, regroup cell sums by permuted class. The embedding
    field (cell_sum) and the mosaic granularity are preserved; placement is not."""
    pop = np.nonzero(majo >= 0)[0]
    draws = {int(r): np.empty(n_perm) for r in ranks if r <= cell_sum.shape[1]}
    for b in range(n_perm):
        perm = pop[rng.permutation(len(pop))]
        cls_of_cell = np.full(len(majo), -1, np.int64)
        cls_of_cell[pop] = majo[perm]
        ok = cls_of_cell >= 0
        cnt = np.bincount(cls_of_cell[ok], weights=cell_cnt[ok],
                          minlength=n_classes)
        csum = group_sums(cls_of_cell[ok], n_classes, cell_sum[ok])
        eta, _, _ = eta2_curve(cnt, csum, tot_sum, tot_sumsq, n, ranks)
        for r, v in eta.items():
            draws[r][b] = v
    return draws


def knn_same_fraction(labels, nbrs_block, row_labels, min_valid=10):
    """Mean same-label fraction for a block of rows (labels int, -1 = missing)."""
    nl = labels[nbrs_block]
    valid = nl >= 0
    same = (nl == row_labels[:, None]) & valid
    nv = valid.sum(1)
    ok = (row_labels >= 0) & (nv >= min_valid)
    frac = np.where(nv > 0, same.sum(1) / np.maximum(nv, 1), np.nan)
    return frac, ok


def torus_shift_null(edge_keys, boundary_keys, pop_keys, span, n_shift, rng):
    """Null precision of edge-boundary overlap under random torus shifts of the
    boundary mask over the populated lattice (cells encoded as x*span+y)."""
    sx, sy = span
    bx, by = boundary_keys // sy, boundary_keys % sy
    pop = set(pop_keys.tolist())
    edge = set(edge_keys.tolist())
    out = np.empty(n_shift)
    for i in range(n_shift):
        dx, dy = rng.integers(1, sx), rng.integers(1, sy)
        shifted = ((bx + dx) % sx) * sy + (by + dy) % sy
        sset = set(shifted.tolist()) & pop
        denom = len(edge & pop)
        out[i] = len(edge & sset) / denom if denom else np.nan
    return out


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------
def load_stl_rows(n):
    """Per-row TYP_NR aligned to global_index (-1 = missing/outside).

    JOIN KEY (B20): `image_uid` when the manifest AND the s12 sidecar both
    carry it (the v2 contract — image_id is a known-colliding key across
    providers, and a colliding left-merge silently mis-assigns TYP_NR).
    Under *_v2 an image_uid-less sidecar is a hard error, never a fallback.
    v1 keeps the legacy image_id join (its collisions are handled by
    drop_duplicates, preserving registered behavior) with a uniqueness check
    logged rather than assumed."""
    import pyarrow.parquet as pq
    p = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if not os.path.exists(p):
        return None
    man_names = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    stl_names = set(pq.ParquetFile(p).schema_arrow.names)
    use_uid = "image_uid" in man_names and "image_uid" in stl_names
    if interp_common.is_v2() and not use_uid:
        raise SystemExit(
            f"s20: image_uid missing from "
            f"{'manifest' if 'image_uid' not in man_names else 'stl sidecar'} "
            f"under {config.VARIANT} — the v2 STL join MUST key on image_uid "
            f"(image_id collides across providers; a positional/id join would "
            f"silently mis-assign TYP_NR). Re-run s12 on the v2 manifest.")
    key = "image_uid" if use_uid else "image_id"
    man = pd.read_parquet(config.manifest_path(),
                          columns=["global_index", key])
    stl = pd.read_parquet(p, columns=[key, "TYP_NR"])
    n_dup = int(stl[key].duplicated().sum())
    if use_uid:
        if n_dup:
            raise SystemExit(f"s20: {n_dup:,} duplicate image_uid rows in the "
                             f"STL sidecar — sidecar key must be unique")
        if man[key].duplicated().any():
            raise SystemExit("s20: manifest image_uid not unique — corrupt "
                             "manifest, refusing the join")
        df = man.merge(stl, on=key, how="left", validate="1:1")
    else:
        if n_dup:
            logger.warning(f"s20: {n_dup:,} duplicate {key} rows in the STL "
                           f"sidecar (known v1 provider collisions) — "
                           f"drop_duplicates keeps the first")
            stl = stl.drop_duplicates(key)
        df = man.merge(stl, on=key, how="left")
    assert len(df) == len(man), \
        f"s20: STL merge fanned out ({len(df):,} rows from {len(man):,})"
    out = np.full(n, -1, np.int16)
    out[df["global_index"].to_numpy(np.int64)] = \
        df["TYP_NR"].fillna(-1).to_numpy(np.int16)
    return out


def load_coords():
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    return (man["lv95_easting"].to_numpy(np.float64),
            man["lv95_northing"].to_numpy(np.float64))


def discover_leiden(n):
    """All reference-config Leiden labelings on disk: [(tag, seed, path)]."""
    res_str = f"{config.REF_RES:.2f}".replace(".", "")
    found = []
    for p in sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "leiden_*.npy"))):
        m = LEIDEN_RE.match(os.path.basename(p))
        if not m:
            continue
        tag, k, graph, res, seed = m.groups()
        if int(k) != config.REF_K or graph != config.REF_GRAPH or res != res_str:
            continue
        found.append((tag, int(seed), p))
    return found


# ---------------------------------------------------------------------------
# components
# ---------------------------------------------------------------------------
def c1_partition_sweep(stl, cellidx, n_cells, majo, pre, rng, force):
    out = os.path.join(config.OUTPUT_DIR, "stl_partition_sweep.parquet")
    if os.path.exists(out) and not force:
        logger.info(f"[CHECKPOINT] {out} exists — reuse")
        return pd.read_parquet(out)
    from sklearn.metrics import adjusted_mutual_info_score as ami_fn
    n = len(stl)
    entries = discover_leiden(n)
    if not entries:
        logger.warning("C1: no reference-config Leiden labelings found — skip")
        return None
    labeled = np.nonzero(stl >= 0)[0]
    samp = labeled if len(labeled) <= pre["ami_sample"] else \
        np.sort(rng.choice(labeled, pre["ami_sample"], replace=False))
    stl_s, cell_s = stl[samp].astype(np.int64), cellidx[samp]
    # shared null AMI draws are per-labeling (clusterings differ), but the null
    # LABELS are reusable: precompute the permuted mosaic label matrix once.
    null_labels = np.empty((pre["n_perm_partition"], len(samp)), np.int16)
    pop = np.nonzero(majo >= 0)[0]
    for b in range(pre["n_perm_partition"]):
        perm = np.full(len(majo), -1, np.int64)
        perm[pop] = majo[pop[rng.permutation(len(pop))]]
        null_labels[b] = perm[cell_s]
    marginal = rigor.marginal_distribution(stl[labeled])
    rows = []
    for tag, seed, path in entries:
        lab = np.load(path, mmap_mode="r")
        if len(lab) != n:
            logger.warning(f"C1: {os.path.basename(path)} rows {len(lab)} != {n} — skip")
            continue
        lab_s = np.asarray(lab[samp], np.int64)
        ok = lab_s >= 0
        ami = float(ami_fn(lab_s[ok], stl_s[ok]))
        nulls = np.array([
            float(ami_fn(lab_s[ok & (nl >= 0)], nl[ok & (nl >= 0)]))
            for nl in null_labels])
        # per-cluster enrichment vs the coverage marginal (full data, this tag)
        full = np.asarray(lab[labeled], np.int64)
        dfc = pd.DataFrame({"c": full, "t": stl[labeled]})
        enr = []
        for cid, g in dfc.groupby("c"):
            if cid < 0:
                continue
            e = rigor.categorical_enrichment(g["t"].to_numpy(), marginal)
            enr.append((e["binom_p"], e["log2_enrichment"]))
        ep = np.array([x[0] for x in enr])
        eq = rigor.benjamini_hochberg(ep) if len(ep) else np.array([])
        rows.append({
            "variant": config.VARIANT, "tag": tag,
            "dim": config.dim_from_tag(tag), "seed": seed,
            "n_clusters": int(dfc["c"].nunique()), "n_points": int(len(dfc)),
            "ami": ami, "ami_null_mean": float(nulls.mean()),
            "ami_null_q95": float(np.quantile(nulls, 0.95)),
            "ami_p": rigor.gpd_tail_pvalue(nulls, ami, tail="right"),
            "frac_enriched_q05": float((eq <= pre["alpha"]).mean()) if len(eq) else np.nan,
            "median_log2_enrichment": float(np.median([x[1] for x in enr])) if enr else np.nan,
        })
        logger.info(f"C1  {tag} seed{seed}: AMI={ami:.4f} "
                    f"(null {nulls.mean():.4f}) clusters={rows[-1]['n_clusters']}")
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values(["dim", "seed"])
    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    logger.info(f"C1 wrote {out} ({len(df)} labelings)")
    return df


def c2_geometry_spectrum(stl, cellidx, n_cells, majo, pre, rng, force, chunk):
    tag = config.active_reduction_tag()
    out = os.path.join(config.OUTPUT_DIR, f"stl_geometry_spectrum_{tag}.parquet")
    out_comp = os.path.join(config.OUTPUT_DIR,
                            f"stl_geometry_components_{tag}.parquet")
    if os.path.exists(out) and not force:
        logger.info(f"[CHECKPOINT] {out} exists — reuse")
        return pd.read_parquet(out), (pd.read_parquet(out_comp)
                                      if os.path.exists(out_comp) else None)
    fp = os.path.join(config.OUTPUT_DIR, f"ws1_global_frame_{tag}.npz")
    if not os.path.exists(fp):
        logger.warning(f"C2: {fp} absent (run s18 first) — skip")
        return None, None
    fr = np.load(fp)
    mean, W = fr["mean"].astype(np.float32), fr["components"].astype(np.float32)
    r, c_g = int(fr["r"]), int(fr["c_G"])
    classes = np.unique(stl[stl >= 0])
    C = len(classes)
    cls = np.full(len(stl), -1, np.int64)
    cls[stl >= 0] = np.searchsorted(classes, stl[stl >= 0])
    emb = config.load_reduced(tag)
    n, d = emb.shape
    ranks = sorted({min(int(x), r) for x in pre["rank_grid"]} | {r})
    logger.info(f"C2: spectrum | tag={tag} d={d} frame r={r} C={C} classes "
                f"ranks={ranks} (full-data pass)")
    cls_cnt = np.zeros(C)
    cls_sum = np.zeros((C, r))
    cell_cnt = np.zeros(n_cells)
    cell_sum = np.zeros((n_cells, r))
    tot_sum, tot_sumsq = np.zeros(r), np.zeros(r)
    cls_sum_d = np.zeros((C, d))          # full-native endpoint
    tot_sum_d = np.zeros(d)
    tot_sumsq_scalar = 0.0
    t0 = time.time()
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        sel = cls[a:b] >= 0
        if not sel.any():
            continue
        X = np.asarray(emb[a:b], np.float32)[sel]
        S = (X - mean) @ W.T
        li, ci = cls[a:b][sel], cellidx[a:b][sel]
        cls_cnt += np.bincount(li, minlength=C)
        cls_sum += group_sums(li, C, S)
        cell_cnt += np.bincount(ci, minlength=n_cells)
        cell_sum += group_sums(ci, n_cells, S)
        tot_sum += S.sum(0, dtype=np.float64)
        tot_sumsq += (S.astype(np.float64) ** 2).sum(0)
        cls_sum_d += group_sums(li, C, X)
        tot_sum_d += X.sum(0, dtype=np.float64)
        tot_sumsq_scalar += float((X.astype(np.float64) ** 2).sum())
        if (a // chunk) % 5 == 0:
            logger.info(f"  C2 {b:,}/{n:,} ({time.time()-t0:.0f}s)")
    nlab = int(cls_cnt.sum())
    eta_obs, between_j, total_j = eta2_curve(cls_cnt, cls_sum, tot_sum,
                                             tot_sumsq, nlab, ranks)
    eta_mode, _, _ = eta2_curve(
        *_cellmode_class_stats(cell_cnt, cell_sum, majo, C),
        tot_sum, tot_sumsq, nlab, ranks)
    nulls = eta2_null_curves(cell_cnt, cell_sum, majo, tot_sum, tot_sumsq,
                             nlab, ranks, C, pre["n_perm_geometry"], rng)
    # full-native endpoint eta^2 (between/total in raw d-space)
    gmean_d = tot_sum_d / nlab
    tot_d = tot_sumsq_scalar - nlab * float(gmean_d @ gmean_d)
    mu_cd = cls_sum_d / np.maximum(cls_cnt[:, None], 1)
    btw_d = float((cls_cnt[:, None] * (mu_cd - gmean_d[None, :]) ** 2).sum())
    eta_full = btw_d / tot_d
    rows = []
    for rr in ranks:
        nu = nulls[rr]
        rows.append({"rank": rr, "eta2": eta_obs[rr], "eta2_cellmode": eta_mode[rr],
                     "eta2_null_mean": float(nu.mean()),
                     "eta2_null_q95": float(np.quantile(nu, 0.95)),
                     "eta2_null_q99": float(np.quantile(nu, 0.99)),
                     "p_gpd": rigor.gpd_tail_pvalue(nu, eta_obs[rr], tail="right")})
    spec = pd.DataFrame(rows)
    spec["eta2_full_native"] = eta_full
    cb, ct = np.cumsum(between_j), np.cumsum(total_j)
    spec["eta2_G"] = float(cb[min(c_g, r) - 1] / ct[min(c_g, r) - 1])  # common-mode share
    spec.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    with np.errstate(invalid="ignore", divide="ignore"):
        comp = pd.DataFrame({"component": np.arange(r),
                             "delta_eta2": between_j / total_j,
                             "between_ss": between_j, "total_ss": total_j,
                             "in_G": np.arange(r) < c_g})
    comp.to_parquet(out_comp + ".tmp", index=False)
    os.rename(out_comp + ".tmp", out_comp)
    logger.info(f"C2 wrote {out}: eta2(r={r})={eta_obs[r]:.4f} "
                f"(null q95 {rows[-1]['eta2_null_q95']:.4f}) "
                f"full-native={eta_full:.4f} ({time.time()-t0:.0f}s)")
    return spec, comp


def _cellmode_class_stats(cell_cnt, cell_sum, majo, C):
    ok = majo >= 0
    cnt = np.bincount(majo[ok], weights=cell_cnt[ok], minlength=C)
    return cnt, group_sums(majo[ok], C, cell_sum[ok])


def c3_knn_purity(stl, cellidx, majo, pre, rng, force, chunk):
    tag = config.active_reduction_tag()
    out = os.path.join(config.OUTPUT_DIR, f"stl_knn_purity_{tag}.parquet")
    if os.path.exists(out) and not force:
        logger.info(f"[CHECKPOINT] {out} exists — reuse")
        return pd.read_parquet(out)
    np_path = config.knn_neighbors_path_tag(tag, config.REF_K)
    if not os.path.exists(np_path):
        logger.warning(f"C3: {np_path} absent — skip")
        return None
    nbrs = np.load(np_path, mmap_mode="r")
    n = len(stl)
    if nbrs.shape[0] != n:                       # stale s04 vs this manifest
        raise SystemExit(f"C3: kNN rows {nbrs.shape[0]:,} != manifest rows "
                         f"{n:,} — stale s04 artifacts; rebuild s04 first")
    lab = stl.astype(np.int16)
    tot, cnt = 0.0, 0
    per_class_sum = {}
    per_class_n = {}
    t0 = time.time()
    for a in range(0, n, chunk):                  # observed: FULL DATA
        b = min(a + chunk, n)
        frac, ok = knn_same_fraction(lab, np.asarray(nbrs[a:b], np.int64),
                                     lab[a:b])
        tot += float(frac[ok].sum()); cnt += int(ok.sum())
        for c in np.unique(lab[a:b][ok]):
            m = ok & (lab[a:b] == c)
            per_class_sum[c] = per_class_sum.get(c, 0.0) + float(frac[m].sum())
            per_class_n[c] = per_class_n.get(c, 0) + int(m.sum())
        if (a // chunk) % 10 == 0:
            logger.info(f"  C3 {b:,}/{n:,} ({time.time()-t0:.0f}s)")
    obs = tot / max(cnt, 1)
    # null on a registered subsample (observed stays full-data)
    labeled = np.nonzero(stl >= 0)[0]
    sub = np.sort(rng.choice(labeled, min(pre["knn_null_sample"], len(labeled)),
                             replace=False))
    NB = np.asarray(nbrs[sub], np.int32)   # row indices fit int32 up to 2.1B
                                           # rows (>> any corpus here); halves RAM
    pop = np.nonzero(majo >= 0)[0]
    nulls = np.empty(pre["n_perm_knn"])
    for i in range(pre["n_perm_knn"]):
        pm = np.full(len(majo), -1, np.int64)
        pm[pop] = majo[pop[rng.permutation(len(pop))]]
        nl = pm[cellidx].astype(np.int16)
        frac, ok = knn_same_fraction(nl, NB, nl[sub])
        nulls[i] = float(np.nanmean(frac[ok]))
    marg = np.bincount(stl[labeled])
    marg = marg / marg.sum()
    df = pd.DataFrame([{
        "variant": config.VARIANT, "tag": tag, "k": config.REF_K,
        "purity_mean": obs, "n_rows": cnt,
        "null_mean": float(nulls.mean()),
        "null_q95": float(np.quantile(nulls, 0.95)),
        "p_gpd": rigor.gpd_tail_pvalue(nulls, obs, tail="right"),
        "iid_chance": float((marg ** 2).sum()),
    }])
    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    pc = pd.DataFrame({"TYP_NR": sorted(per_class_n),
                       "purity": [per_class_sum[c] / per_class_n[c]
                                  for c in sorted(per_class_n)],
                       "n": [per_class_n[c] for c in sorted(per_class_n)]})
    pc_out = os.path.join(config.OUTPUT_DIR, f"stl_knn_purity_byclass_{tag}.parquet")
    pc.to_parquet(pc_out + ".tmp", index=False)
    os.rename(pc_out + ".tmp", pc_out)
    logger.info(f"C3 wrote {out}: purity={obs:.4f} null={nulls.mean():.4f} "
                f"iid-chance={(marg**2).sum():.4f}")
    return df


def c4_edges_vs_boundaries(stl, ex, ey, pre, rng, force):
    out = os.path.join(config.OUTPUT_DIR, "stl_edges_vs_boundaries.parquet")
    if os.path.exists(out) and not force:
        logger.info(f"[CHECKPOINT] {out} exists — reuse")
        return pd.read_parquet(out)
    gp = os.path.join(config.OUTPUT_DIR, "gradient_field_grid.parquet")
    if not os.path.exists(gp):
        logger.warning(f"C4: {gp} absent (run s16 first) — skip")
        return None
    grid = pd.read_parquet(gp)
    g = float(pre["edge_grid_m"])
    sel = stl >= 0
    cx = np.floor(ex[sel] / g).astype(np.int64)
    cy = np.floor(ey[sel] / g).astype(np.int64)
    x0, y0 = cx.min(), cy.min()
    cx -= x0; cy -= y0
    sx, sy = int(cx.max()) + 2, int(cy.max()) + 2
    key = cx * sy + cy
    cidx = np.unique(key)
    inv = np.searchsorted(cidx, key)
    classes = np.unique(stl[sel])
    cnt = np.zeros((len(cidx), len(classes)), np.int64)
    np.add.at(cnt, (inv, np.searchsorted(classes, stl[sel])), 1)
    majo = cnt.argmax(1)
    # boundary cells: a populated 4-neighbor with a different majority class
    cell_cls = dict(zip(cidx.tolist(), majo.tolist()))
    bset = []
    for k_, c_ in cell_cls.items():
        for dk in (sy, -sy, 1, -1):
            o = cell_cls.get(k_ + dk)
            if o is not None and o != c_:
                bset.append(k_); break
    boundary = np.array(sorted(bset), np.int64)
    gx = grid["cell_x"].to_numpy(np.int64) - x0
    gy = grid["cell_y"].to_numpy(np.int64) - y0
    ok = (gx >= 0) & (gx < sx) & (gy >= 0) & (gy < sy)
    gkey = gx[ok] * sy + gy[ok]
    # s16 renamed `is_edge` -> `gradient_quantile_flag` (2026-08-10, A5/L6): same
    # numbers, honest name (a top-X% RANKING, not a test). v1 grids still carry
    # the old name; refuse rather than silently score an all-False flag.
    flag_col = next((c for c in ("gradient_quantile_flag", "is_edge")
                     if c in grid.columns), None)
    if flag_col is None:
        raise SystemExit(f"C4: {gp} has neither 'gradient_quantile_flag' nor "
                         f"'is_edge' — rebuild s16 before s20")
    logger.info(f"C4: edge flag column = {flag_col} (top-percentile RANKING, "
                f"not a significance test; s16 also writes "
                f"'gradient_excess_significant' when available)")
    edge = gkey[grid[flag_col].to_numpy()[ok]]
    pop = np.intersect1d(cidx, gkey)            # populated in BOTH layers
    eset, bset_, pset = set(edge.tolist()), set(boundary.tolist()), set(pop.tolist())
    e_in = eset & pset
    obs = len(e_in & bset_) / max(len(e_in), 1)
    nulls = torus_shift_null(np.array(sorted(e_in), np.int64), boundary,
                             pop, (sx, sy), pre["n_shift_edges"], rng)
    nulls = nulls[np.isfinite(nulls)]
    base = len(bset_ & pset) / max(len(pset), 1)
    df = pd.DataFrame([{
        "variant": config.VARIANT, "grid_m": g, "edge_flag_column": flag_col,
        "n_cells_universe": len(pset), "n_edge_cells": len(e_in),
        "n_boundary_cells": len(bset_ & pset),
        "precision_obs": obs, "boundary_base_rate": base,
        "null_mean": float(nulls.mean()) if len(nulls) else np.nan,
        "null_q95": float(np.quantile(nulls, 0.95)) if len(nulls) else np.nan,
        "lift_vs_null": obs / nulls.mean() if len(nulls) and nulls.mean() > 0 else np.nan,
        "p_gpd": rigor.gpd_tail_pvalue(nulls, obs, tail="right") if len(nulls) else np.nan,
    }])
    df.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    logger.info(f"C4 wrote {out}: precision={obs:.3f} null={df.null_mean[0]:.3f} "
                f"lift={df.lift_vs_null[0]:.2f}")
    return df


def c5_localizability_by_type(stl, force):
    out = os.path.join(config.OUTPUT_DIR, "stl_localizability_by_type.parquet")
    if os.path.exists(out) and not force:
        logger.info(f"[CHECKPOINT] {out} exists — reuse")
        return pd.read_parquet(out)
    lp = os.path.join(config.OUTPUT_DIR, "localizability_per_image.parquet")
    if not os.path.exists(lp):
        logger.warning(f"C5: {lp} absent (run s15 first) — skip")
        return None
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(lp).schema_arrow.names
    loc_cols = sorted(c for c in cols if c.startswith("localizability_corrected_k"))
    if not loc_cols:
        logger.warning("C5: no localizability_corrected_k* column — skip")
        return None
    col = loc_cols[0]
    use = [col] + (["global_index"] if "global_index" in cols else [])
    df = pd.read_parquet(lp, columns=use)
    v = np.full(len(stl), np.nan, np.float32)
    if "global_index" in df.columns:
        v[df["global_index"].to_numpy(np.int64)] = df[col].to_numpy(np.float32)
    elif len(df) == len(stl):
        v = df[col].to_numpy(np.float32)
    else:
        logger.warning(f"C5: rows {len(df)} != manifest {len(stl)} and no "
                       "global_index — skip")
        return None
    sd = pd.DataFrame({"TYP_NR": stl, "loc": v})
    sd = sd[(sd["TYP_NR"] >= 0) & np.isfinite(sd["loc"].to_numpy())]
    st = (sd.groupby("TYP_NR")["loc"]
          .agg(["mean", "median",
                lambda x: x.quantile(0.1), lambda x: x.quantile(0.9), "size"]))
    st.columns = ["mean", "median", "q10", "q90", "n"]
    st = st.reset_index()
    st["metric"] = col
    st.to_parquet(out + ".tmp", index=False)
    os.rename(out + ".tmp", out)
    logger.info(f"C5 wrote {out} ({len(st)} STL types, metric={col})")
    return st


# ---------------------------------------------------------------------------
def run(args):
    pre = load_prereg()
    tag = config.active_reduction_tag()
    rep_path = os.path.join(config.OUTPUT_DIR, "stl_concordance_report.json")
    # generation-scoped data-integrity gate (B19)
    interp_common.alignment_marker_gate()
    t0 = time.time()
    ex, ey = load_coords()
    n = len(ex)
    stl = load_stl_rows(n)
    if stl is None or (stl >= 0).sum() == 0:
        logger.warning("stl_point_validation.parquet absent/empty for this "
                       "variant — run s12 first. Nothing to do (graceful skip).")
        return
    rng = np.random.default_rng(pre.get("seed", config.RANDOM_STATE))
    cellidx, n_cells = cell_index(ex, ey, float(pre["null_cell_m"]))
    classes = np.unique(stl[stl >= 0])
    cls = np.full(n, -1, np.int64)
    cls[stl >= 0] = np.searchsorted(classes, stl[stl >= 0])
    majo = cell_majority(cls, cellidx, n_cells, len(classes))
    logger.info(f"STEP 20: STL concordance | variant={config.VARIANT} tag={tag} "
                f"| {int((stl>=0).sum()):,}/{n:,} rows typed, "
                f"{int((majo>=0).sum())}/{n_cells} populated "
                f"{pre['null_cell_m']/1000:.0f} km cells, {len(classes)} types")

    sweep = c1_partition_sweep(stl, cellidx, n_cells, majo, pre, rng, args.force)
    spec, comp = c2_geometry_spectrum(stl, cellidx, n_cells, majo, pre, rng,
                                      args.force, args.chunk)
    knn = c3_knn_purity(stl, cellidx, majo, pre, rng, args.force, args.chunk)
    edges = c4_edges_vs_boundaries(stl, ex, ey, pre, rng, args.force)
    locst = c5_localizability_by_type(stl, args.force)

    report = {"variant": config.VARIANT, "tag": tag, "prereg": pre,
              "n_typed": int((stl >= 0).sum()), "n_types": int(len(classes)),
              "n_cells": int((majo >= 0).sum())}
    if sweep is not None:
        s0 = sweep[sweep.seed == config.REF_SEED]
        report["partition_sweep"] = {
            r.tag: {"ami": round(r.ami, 4), "ami_null_q95": round(r.ami_null_q95, 4),
                    "n_clusters": int(r.n_clusters)}
            for r in s0.itertuples()}
    if spec is not None:
        report["geometry_spectrum"] = {
            f"r{int(r.rank)}": {"eta2": round(r.eta2, 4),
                                "null_q95": round(r.eta2_null_q95, 4)}
            for r in spec.itertuples()}
        report["eta2_full_native"] = round(float(spec["eta2_full_native"].iloc[0]), 4)
        if comp is not None:
            top = comp.nlargest(8, "delta_eta2")
            report["top_stl_components"] = {
                int(r.component): round(float(r.delta_eta2), 4)
                for r in top.itertuples()}
    if knn is not None and len(knn):
        k0 = knn.iloc[0]
        report["knn_purity"] = {"obs": round(float(k0.purity_mean), 4),
                                "null_mean": round(float(k0.null_mean), 4),
                                "iid_chance": round(float(k0.iid_chance), 4)}
    if edges is not None and len(edges):
        e0 = edges.iloc[0]
        report["edges_vs_boundaries"] = {
            "precision": round(float(e0.precision_obs), 4),
            "null_mean": round(float(e0.null_mean), 4),
            "lift": round(float(e0.lift_vs_null), 3)}
    if locst is not None:
        report["localizability_by_type_n"] = int(len(locst))
    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {rep_path} ({report['elapsed_s']}s)")


# ---------------------------------------------------------------------------
def selftest():
    """Known-answer check on fabricated data (no real outputs touched):
    aligned embeddings must beat the mosaic null; misaligned must not."""
    rng = np.random.default_rng(0)
    n, d, cell_m = 40_000, 16, 10_000.0
    ex = rng.uniform(0, 60_000, n)
    ey = rng.uniform(0, 60_000, n)
    stl = (ex // 20_000).astype(np.int16)            # 3 spatial bands
    cellidx, n_cells = cell_index(ex, ey, cell_m)
    cls = stl.astype(np.int64)
    majo = cell_majority(cls, cellidx, n_cells, 3)
    ranks = [1, 2, 4, 8, 16]

    def spectrum(X):
        cls_cnt = np.bincount(cls, minlength=3).astype(float)
        cls_sum = group_sums(cls, 3, X)
        cell_cnt = np.bincount(cellidx, minlength=n_cells).astype(float)
        cell_sum = group_sums(cellidx, n_cells, X)
        tot_sum = X.sum(0, dtype=np.float64)
        tot_sumsq = (X.astype(np.float64) ** 2).sum(0)
        eta, _, _ = eta2_curve(cls_cnt, cls_sum, tot_sum, tot_sumsq, n, ranks)
        nulls = eta2_null_curves(cell_cnt, cell_sum, majo, tot_sum, tot_sumsq,
                                 n, ranks, 3, 100, np.random.default_rng(1))
        return eta, nulls

    mu = rng.normal(0, 1, (3, d))
    X_aligned = mu[cls] + rng.normal(0, 1.0, (n, d))
    X_null = mu[rng.permutation(cls)] + rng.normal(0, 1.0, (n, d))  # detached
    ea, na = spectrum(X_aligned.astype(np.float32))
    en, nn = spectrum(X_null.astype(np.float32))
    q95a = float(np.quantile(na[16], 0.95))
    q95n = float(np.quantile(nn[16], 0.95))
    assert ea[16] > q95a, f"aligned eta2 {ea[16]:.4f} <= null q95 {q95a:.4f}"
    assert en[16] < max(q95n, 0.02), \
        f"misaligned eta2 {en[16]:.4f} unexpectedly above null q95 {q95n:.4f}"
    # kNN purity: aligned neighbors share types far above the mosaic null
    from sklearn.neighbors import NearestNeighbors
    nb = NearestNeighbors(n_neighbors=11).fit(X_aligned)
    _, nbrs = nb.kneighbors(X_aligned[:5000])
    frac, ok = knn_same_fraction(stl, nbrs[:, 1:].astype(np.int64), stl[:5000])
    pur = float(np.nanmean(frac[ok]))
    pm = np.full(n_cells, -1, np.int64)
    pop = np.nonzero(majo >= 0)[0]
    pm[pop] = majo[pop[np.random.default_rng(2).permutation(len(pop))]]
    nlab = pm[cellidx].astype(np.int16)
    fr_n, ok_n = knn_same_fraction(nlab, nbrs[:, 1:].astype(np.int64), nlab[:5000])
    pur_null = float(np.nanmean(fr_n[ok_n]))
    assert pur > pur_null + 0.1, f"knn purity {pur:.3f} !>> null {pur_null:.3f}"
    print(f"[s20-selftest] PASS  eta2_aligned={ea[16]:.3f}>q95={q95a:.3f}  "
          f"eta2_detached={en[16]:.4f}<=~q95={q95n:.4f}  "
          f"knn_purity={pur:.3f}>null={pur_null:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer check on fabricated data; touches nothing")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a)
