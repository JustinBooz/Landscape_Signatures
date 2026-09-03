"""
Step 13: Calibrated Negative Controls
=====================================
Computes empirical p-values for spatial coherence and geodata purity
by comparing true cluster scores against a null distribution generated
by randomly permuting cluster labels (preserving size distribution).

Checkpoint is VALIDATING (WSF_READINESS "stale tag-agnostic checkpoints"): an
existing p-value parquet is reused only if its cluster_id set matches the
active reference labels — a stale wrong-tag file would otherwise feed WRONG
p-values into s14's REQUIRED FDR gate. Same caveat as s11: a same-N same-tag
milestone swap that reproduces an identical cluster-id set is only caught by
milestone isolation (orchestrator).

Outputs:
  - negative_control_pvalues.parquet
  - negative_control_null_distributions.parquet — the size-binned permutation-null
    score distributions themselves (B3 calibration hook: calibrate_criteria_v2.py
    derives the pre-registered spatial_coherence_min / geodata_purity_min
    thresholds from these percentiles; without this artifact those two s14
    gates stay TBD/inactive forever).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial import distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from leiden_parallel import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

logger = config.setup_logging("s13_negative_controls")

def get_labels(pca_dim, k, graph_type, res, seed):
    path = config.leiden_labels_path_tag(config.active_reduction_tag(), k, graph_type, res, seed)
    if not os.path.exists(path):
        return None
    return np.load(path)

SIZE_BINS = np.array([0, 10, 30, 100, 300, 1_000, 3_000, 10_000,
                      30_000, 100_000, 300_000, np.inf])


def negative_control_null_dists_path():
    """Size-binned s13 permutation-null score distributions (long format:
    metric / size_bin / bin_lo / bin_hi / value, plus variant / reduction_tag /
    n_clusters provenance columns). Calibration input for
    calibrate_criteria_v2.py (B3: activate the two TBD s14 gates)."""
    return os.path.join(config.OUTPUT_DIR,
                        "negative_control_null_distributions.parquet")


def _size_bin(n):
    """Return the index of the size bin a cluster of size n falls into."""
    return int(np.searchsorted(SIZE_BINS, n, side='right') - 1)


def _purity_from_codes(codes):
    if len(codes) == 0:
        return 0.0
    return float(np.bincount(codes).max() / len(codes))


def build_spatial_pools(df, cell_m):
    """Map coarse spatial cell -> array of category codes of all points in it.

    Used by the spatially-matched null: a null cluster reproduces a true cluster's
    exact distribution over these cells but draws random members, so it shares the
    cluster's geography while discarding its visual identity. Beating it shows the
    geodata coherence is driven by visual structure, not mere spatial proximity.
    """
    cells = (np.floor(df['lv95_easting'].to_numpy() / cell_m).astype(np.int64) * 100003
             + np.floor(df['lv95_northing'].to_numpy() / cell_m).astype(np.int64))
    cats = (df['landcover_class'].astype(str) + " / "
            + df['nearest_building_category'].astype(str))
    codes = pd.factorize(cats)[0].astype(np.int64)
    # factorize emits -1 for any missing/NaN category; remap to its own bucket so
    # np.bincount (which forbids negatives) is happy and "missing" is a real class.
    if (codes < 0).any():
        codes[codes < 0] = int(codes.max()) + 1
    pools = {}
    order = np.argsort(cells, kind="stable")
    cs, co = cells[order], codes[order]
    uniq, starts = np.unique(cs, return_index=True)
    ends = np.append(starts[1:], len(cs))
    for u, a, b in zip(uniq, starts, ends):
        pools[int(u)] = co[a:b]
    return cells, codes, pools


def spatial_matched_purity_pvalue(member_cells, member_codes, pools, rng,
                                  n_eval=10000, K=200):
    """Right-tailed p for geodata purity vs spatially-matched random draws.

    Both the true purity and the null draws use the SAME sample size and the SAME
    per-cell footprint (only visual membership differs), so the comparison is
    size-matched and unbiased. ``n_eval`` caps that matched size: it is a compute
    bound on the K null draws (each draws n_eval points across the footprint cells,
    repeated K times per cluster), NOT a frivolous statistic — at n_eval=10000 the
    purity standard error is ~0.5%, far below the enrichment effect sizes of interest.
    Clusters smaller than n_eval use all their members.
    """
    m = len(member_codes)
    if m > n_eval:
        sub = rng.choice(m, n_eval, replace=False)
        cells, codes = member_cells[sub], member_codes[sub]
    else:
        cells, codes = member_cells, member_codes
    true_pur = _purity_from_codes(codes)
    uc, cnts = np.unique(cells, return_counts=True)
    null = np.empty(K)
    for it in range(K):
        drawn = [pools[int(c)][rng.integers(0, len(pools[int(c)]), size=int(n))]
                 for c, n in zip(uc, cnts) if int(c) in pools and len(pools[int(c)])]
        null[it] = _purity_from_codes(np.concatenate(drawn)) if drawn else 0.0
    return rigor.gpd_tail_pvalue(null, true_pur, tail="right"), true_pur


def compute_null_iteration(df, rng, all_clusters):
    """Run one null permutation. Returns dicts mapping size_bin -> [scores].

    Permuting labels preserves the per-cluster size distribution, so each
    null cluster of size N yields a score directly comparable to a true cluster
    of similar size (in the same bin). This avoids the original bug where a
    100-member true cluster was compared against null scores dominated by
    very-large pseudo-clusters.
    """
    shuffled_labels = rng.permutation(df['cluster_id'].values)
    df = df.assign(null_cluster_id=shuffled_labels)

    # Sample a subset of pseudo-clusters per iteration to save time
    sampled_clusters = rng.choice(all_clusters, size=min(100, len(all_clusters)),
                                  replace=False)
    sub = df[df['null_cluster_id'].isin(sampled_clusters)]
    groups = sub.groupby('null_cluster_id', sort=False)

    coh_by_bin = {}
    pur_by_bin = {}
    for c, c_df in groups:
        n_members = len(c_df)
        if n_members < 2:
            continue
        b = _size_bin(n_members)

        if n_members > 1000:
            sample_df = c_df.sample(n=1000, random_state=rng.integers(0, 2**31 - 1))
        else:
            sample_df = c_df

        sample_pts = sample_df[['lv95_easting', 'lv95_northing']].values
        coh = float(np.median(distance.pdist(sample_pts, 'euclidean')))

        cats = c_df['landcover_class'].astype(str) + " / " + c_df['nearest_building_category'].astype(str)
        val_counts = cats.value_counts()
        pur = val_counts.iloc[0] / len(cats) if len(val_counts) > 0 else 0.0

        coh_by_bin.setdefault(b, []).append(coh)
        pur_by_bin.setdefault(b, []).append(pur)

    return coh_by_bin, pur_by_bin

def run():
    logger.info("=" * 60)
    logger.info("STEP 13: Calibrated Negative Controls")
    logger.info("=" * 60)

    t0 = time.time()

    ref_labels = get_labels(REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if ref_labels is None:
        logger.error("Reference clustering not found.")
        return
    ref_ids = set(int(x) for x in np.unique(ref_labels))

    out_path = config.negative_control_pvalues_path()
    if os.path.exists(out_path):
        # Validating checkpoint: reuse only if the file describes THIS clustering.
        try:
            old_ids = set(int(x) for x in
                          pd.read_parquet(out_path, columns=['cluster_id'])['cluster_id'])
        except Exception:
            old_ids = None
        if old_ids == ref_ids:
            logger.info(f"[CHECKPOINT] Negative controls match the reference "
                        f"clustering ({len(ref_ids)} clusters): {out_path}")
            if not os.path.exists(negative_control_null_dists_path()):
                # Pre-patch output: p-values exist but the null distributions
                # were never persisted, so the B3 gate calibration
                # (calibrate_criteria_v2.py) has no input. Warn, don't recompute
                # (the p-values themselves are valid).
                logger.warning(
                    f"[CHECKPOINT] {negative_control_null_dists_path()} is "
                    f"missing (output predates the null-persistence patch) — "
                    f"calibrate_criteria_v2.py cannot run against this output; "
                    f"delete {out_path} and re-run s13 if gate calibration is "
                    f"needed.")
            return
        logger.warning(f"[CHECKPOINT] {out_path} exists but does NOT match the "
                       f"active reference labels — recomputing (stale p-values "
                       f"would poison the s14 FDR gate).")

    is_v2 = config.VARIANT.endswith("_v2")

    logger.info("Loading data for null modeling...")
    man_cols = ['lv95_easting', 'lv95_northing', 'global_index']
    if is_v2:
        man_cols.append('image_uid')
    manifest = pd.read_parquet(config.manifest_path(), columns=man_cols)
    # Positional-join contract (WSF_READINESS): labels index by global_index.
    if len(ref_labels) != len(manifest):
        raise ValueError(f"[s13] reference labels ({len(ref_labels):,}) != manifest "
                         f"({len(manifest):,}) rows — stale labels; rebuild first.")
    gi = manifest['global_index'].to_numpy()
    if not np.array_equal(gi, np.arange(len(manifest), dtype=gi.dtype)):
        raise ValueError("[s13] manifest global_index != arange(N) — row order corrupted.")

    if is_v2:
        geodata = pd.read_parquet(
            os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet"),
            columns=['image_uid', 'landcover_class', 'nearest_building_category'])
        df = pd.merge(manifest, geodata, on='image_uid', how='inner', validate='1:1')
    else:
        geodata = pd.read_parquet(
            os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet"),
            columns=['global_index', 'landcover_class', 'nearest_building_category'])
        df = pd.merge(manifest, geodata, on='global_index', how='inner')
    cover = len(df) / max(len(manifest), 1)
    if cover < 0.99:
        msg = (f"[s13] manifest x geodata join covers only {cover*100:.2f}% of rows "
               f"(< 99%) — sidecar stale or truncated.")
        if is_v2:
            raise ValueError(msg)
        logger.warning(msg)
    df['cluster_id'] = ref_labels[df['global_index'].values]

    all_clusters = df['cluster_id'].unique()

    # Spatially-matched null prep (audit follow-up): per-cell category pools and
    # per-cluster (cell, code) member arrays, so we can test geodata purity
    # against geographically-matched random sets — controlling for the spatial
    # autocorrelation of geodata that the label-permutation null ignores.
    logger.info("Building spatially-matched null pools...")
    member_cells_all, member_codes_all, cell_pools = build_spatial_pools(
        df, config.SPATIAL_NULL_CELL_M)
    cl_arr = df['cluster_id'].to_numpy()
    cluster_members = {}
    for c in all_clusters:
        m = np.nonzero(cl_arr == c)[0]
        cluster_members[int(c)] = (member_cells_all[m], member_codes_all[m])

    rng = np.random.default_rng(config.RANDOM_STATE)
    n_iterations = 100
    logger.info(f"Running {n_iterations} size-stratified null permutations...")

    null_coh_by_bin = {}
    null_pur_by_bin = {}

    for i in range(n_iterations):
        coh_b, pur_b = compute_null_iteration(df, rng, all_clusters)
        for b, vs in coh_b.items():
            null_coh_by_bin.setdefault(b, []).extend(vs)
        for b, vs in pur_b.items():
            null_pur_by_bin.setdefault(b, []).extend(vs)
        if (i+1) % 10 == 0:
            total_coh = sum(len(v) for v in null_coh_by_bin.values())
            logger.info(f"  {i+1}/{n_iterations} permutations complete "
                        f"({total_coh:,} null scores)")

    null_coh_by_bin = {b: np.asarray(v) for b, v in null_coh_by_bin.items()}
    null_pur_by_bin = {b: np.asarray(v) for b, v in null_pur_by_bin.items()}

    # Persist the null distributions themselves (B3 calibration hook). Written
    # BEFORE the p-value parquet so a present checkpoint implies this file is
    # present too. calibrate_criteria_v2.py reads it to derive the
    # spatial_coherence_min / geodata_purity_min gate thresholds from the
    # pre-registered percentiles of these distributions.
    null_rows = []
    for metric, by_bin in (("spatial_coherence", null_coh_by_bin),
                           ("geodata_purity", null_pur_by_bin)):
        for b, vals in sorted(by_bin.items()):
            null_rows.append(pd.DataFrame({
                'metric': metric,
                'size_bin': int(b),
                'bin_lo': float(SIZE_BINS[b]),
                'bin_hi': float(SIZE_BINS[b + 1]),
                'value': np.asarray(vals, dtype=np.float64),
            }))
    null_df = pd.concat(null_rows, ignore_index=True)
    null_df['variant'] = config.VARIANT
    null_df['reduction_tag'] = config.active_reduction_tag()
    null_df['n_clusters'] = len(ref_ids)
    null_df['n_permutations'] = n_iterations
    null_out = negative_control_null_dists_path()
    null_df.to_parquet(null_out, index=False)
    logger.info(f"Saved null score distributions ({len(null_df):,} draws) to {null_out}")

    # Load true cluster scores (need cluster sizes too)
    val_path = config.cluster_spatial_validation_path()
    if not os.path.exists(val_path):
        logger.error("Spatial validation scores not found. Run s11_spatial.py first.")
        return

    true_df = pd.read_parquet(val_path)
    # The s11 file must describe THIS clustering (stale wrong-tag file -> the
    # p-values below would be computed for the WRONG clusters, silently).
    true_ids = set(int(x) for x in true_df['cluster_id'])
    if true_ids != ref_ids:
        raise ValueError(
            f"[s13] {val_path} covers {len(true_ids)} clusters but the reference "
            f"clustering has {len(ref_ids)} — stale s11 output for the active tag "
            f"({config.active_reduction_tag()}); delete it and re-run s11.")

    pvalues = []
    for _, row in true_df.iterrows():
        c = int(row['cluster_id'])
        true_coh = row['spatial_coherence_score']
        true_pur = row['geodata_purity_score']
        size = int(row['cluster_size']) if 'cluster_size' in row else int(np.sum(df['cluster_id'] == c))
        b = _size_bin(size)

        # Fall back to the global pool if a size-bin has too few samples.
        coh_null = null_coh_by_bin.get(b, np.array([]))
        if len(coh_null) < 20:
            coh_null = np.concatenate(list(null_coh_by_bin.values())) if null_coh_by_bin else np.array([])
        pur_null = null_pur_by_bin.get(b, np.array([]))
        if len(pur_null) < 20:
            pur_null = np.concatenate(list(null_pur_by_bin.values())) if null_pur_by_bin else np.array([])

        # Empirical p-values via the shared, tested estimator (audit items 13/15).
        # spatial coherence: smaller is better → left tail; purity: right tail.
        # When the observation beats every null draw (empirical p hits its
        # 1/(N+1) floor — which a large cluster's sparse size-bin may exceed the
        # 0.01 gate with), a Generalized-Pareto tail fit resolves below the floor
        # instead of reporting it.
        p_coh = rigor.gpd_tail_pvalue(coh_null, true_coh, tail="left") if len(coh_null) else 1.0
        p_pur = rigor.gpd_tail_pvalue(pur_null, true_pur, tail="right") if len(pur_null) else 1.0
        # Stricter purity test vs the spatially-MATCHED null: random sets with this
        # cluster's exact 10km footprint. Beating it means the geodata coherence is
        # driven by visual membership, not by the cluster's geography (nearby points
        # trivially share geodata). This is the test that licenses "landscape".
        if int(c) in cluster_members:
            mc, mco = cluster_members[int(c)]
            p_pur_spatial, _ = spatial_matched_purity_pvalue(mc, mco, cell_pools, rng)
        else:
            p_pur_spatial = 1.0
        # A cluster must beat the random-label null (spatial non-randomness) AND the
        # spatially-matched null (excess geodata purity beyond its geography).
        p_combined = max(p_coh, p_pur, p_pur_spatial)

        pvalues.append({
            'cluster_id': c,
            'cluster_size': size,
            'size_bin': b,
            'pvalue_spatial_coherence': p_coh,
            'pvalue_geodata_purity': p_pur,
            'pvalue_geodata_purity_spatial_matched': p_pur_spatial,
            'negative_control_pvalue': p_combined,
            'n_null_samples_in_bin': int(len(coh_null)),
            'pvalue_floor_in_bin': rigor.pvalue_floor(len(coh_null)),
        })

    res_df = pd.DataFrame(pvalues)
    # Benjamini-Hochberg FDR across all clusters (audit item 4): with 157 clusters
    # tested, the raw-p<=alpha gate has uncontrolled family-wise error. Downstream
    # (s14) should gate on the q-value, not the raw p.
    res_df['negative_control_qvalue'] = rigor.benjamini_hochberg(
        res_df['negative_control_pvalue'].values)
    res_df.to_parquet(out_path, index=False)
    logger.info(f"Saved negative control p-values to {out_path}")
    n_floored = int((res_df['negative_control_pvalue'] <= res_df['pvalue_floor_in_bin'] + 1e-12).sum())
    logger.info(f"  {n_floored}/{len(res_df)} clusters were at/under their p-value floor "
                f"(GPD tail applied where possible); BH q-values added.")

    # Diagnostic: report null distribution percentiles per size bin
    logger.info("=" * 60)
    logger.info("NULL DISTRIBUTION PERCENTILES BY SIZE BIN:")
    for b in sorted(null_coh_by_bin):
        lo, hi = SIZE_BINS[b], SIZE_BINS[b + 1]
        coh_p1 = np.percentile(null_coh_by_bin[b], 1)
        pur_p99 = np.percentile(null_pur_by_bin.get(b, [0]), 99) if b in null_pur_by_bin else float('nan')
        logger.info(f"  size [{lo:.0f}, {hi:.0f}): coh_p1={coh_p1:.1f} m, "
                    f"pur_p99={pur_p99:.4f}, n={len(null_coh_by_bin[b])}")
    logger.info("=" * 60)

    logger.info(f"Time: {(time.time() - t0) / 60:.1f} min")

if __name__ == "__main__":
    run()
