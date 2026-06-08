"""
Step 14: Final Assembly & Report
===================================
Merges all outputs into a master parquet and creates the method summary.
Generates cluster_signatures_summary.parquet and Candidate Signature flags.

Outputs:
  - landscape_embedding_analysis_master.parquet
  - cluster_signatures_summary.parquet
  - reports/README_method_summary.md
"""

import os
import sys
import shutil
import time
import yaml
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from leiden_parallel import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

logger = config.setup_logging("s14_final_assembly")


def _require_columns(df, required, source_name):
    """Assert that a dataframe has the columns we're about to read. Catches
    the column-rename-but-forgot-to-update-readers class of bug at the first
    failing step rather than producing silently-wrong output."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{source_name}: missing required columns {missing}. "
                       f"Have: {list(df.columns)}")


def _load_yaml_config():
    path = os.path.join(config.BASE_DIR, "..", "config", "candidate_signature_criteria.yaml")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    return None


def _assert_reference_consistency(yaml_config):
    """Provenance guard (audit item 1): the pre-registered reference in the
    criteria file MUST equal the reference the pipeline actually validates.
    """
    if not yaml_config or 'reference_configuration' not in yaml_config:
        return
    ref = yaml_config['reference_configuration']
    active_tag = config.active_reduction_tag()
    
    ok = (int(ref.get('k', 0)) == int(REF_K)
          and str(ref.get('graph_type', '')) == str(REF_GRAPH)
          and float(ref.get('resolution', 0.0)) == float(REF_RES)
          and int(ref.get('seed', 0)) == int(REF_SEED))
          
    yaml_tag = ref.get('tag')
    if yaml_tag:
        if str(yaml_tag).startswith("native") and str(active_tag).startswith("native"):
            tag_ok = True
        else:
            tag_ok = (str(yaml_tag) == str(active_tag))
    else:
        tag_ok = (f"pca{ref.get('pca_dim')}" == str(active_tag))
        
    if not (ok and tag_ok):
        raise ValueError(
            "Pre-registration mismatch: candidate_signature_criteria.yaml "
            f"reference_configuration={ref} does NOT match the active pipeline configuration "
            f"(active_tag={active_tag}, k={REF_K}, graph={REF_GRAPH}, "
            f"res={REF_RES}, seed={REF_SEED}). Please update config.py or "
            "the criteria YAML to align with the canonical gold standard raw run.")
            
    logger.info(f"  Provenance OK: active configuration matches candidate_signature_criteria.yaml "
                f"({active_tag}/k{REF_K}/{REF_GRAPH}/res{REF_RES}/seed{REF_SEED}).")

    # Verify active tag matches s07f benchmark recommends (warn only)
    canon = config.get_canonical_config()
    if canon:
        canon_tag = canon.get("tag")
        canon_variant = canon.get("variant")
        matches = (str(canon_tag) == str(active_tag)
                   and str(canon_variant) == str(config.VARIANT))
        if not matches:
            logger.warning(
                f"  Canonical mismatch: s07f benchmark recommends "
                f"variant={canon_variant} tag={canon_tag} "
                f"(composite={canon.get('composite_score')}), but this run's reference "
                f"is variant={config.VARIANT} tag={active_tag}. The canonical reference "
                f"should be the benchmark support result.")
        else:
            logger.info(f"  Canonical OK: this run's reference ({config.VARIANT}/{active_tag}) "
                        f"matches the s07f benchmark support result.")

def _build_master_parquet():
    """Merge manifest + Leiden + HDBSCAN/FINCH + metrics."""
    output_path = config.master_parquet_path()
    
    logger.info("Building master parquet...")
    df = pd.read_parquet(config.manifest_path())
    logger.info(f"  Manifest: {len(df):,} rows")

    # Primary clustering config
    active_tag = config.active_reduction_tag()
    ref_label_path = config.leiden_labels_path_tag(active_tag, REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if os.path.exists(ref_label_path):
        df['primary_leiden_cluster_id'] = np.load(ref_label_path)
        df['primary_clustering_config'] = f"{active_tag}_k{REF_K}_{REF_GRAPH}_res{REF_RES}_seed{REF_SEED}"
    else:
        logger.error(f"Primary clustering labels not found at: {ref_label_path}!")
        return None, None

    # (Microclustering was dropped 2026-06-03 — the FINCH comparator below runs
    # FULL-DATA on the kNN graph, with no 50k-microcluster coarsening.)

    # Confidence scores (cluster level -> broadcast to points)
    conf_path = config.cluster_confidence_path()
    if os.path.exists(conf_path):
        conf_df = pd.read_parquet(conf_path)
        _require_columns(conf_df, ['cluster_id', 'overall_cluster_confidence',
                                    'seed_stability', 'k_stability',
                                    'graph_stability', 'resolution_stability'],
                          conf_path)
        df = df.merge(conf_df, left_on='primary_leiden_cluster_id', right_on='cluster_id', how='left')
        df.drop(columns=['cluster_id'], inplace=True)

    # Auxiliary FINCH comparator (full-data, s09b): merge the hierarchy level whose
    # cluster count is closest to the reference Leiden count as an informational column.
    finch_path = config.finch_labels_path()
    if os.path.exists(finch_path):
        fc = pd.read_parquet(finch_path)
        lvl_cols = [c for c in fc.columns if c.startswith('finch_level')]
        if lvl_cols:
            k_ref = int(df['primary_leiden_cluster_id'].nunique())
            best = min(lvl_cols, key=lambda c: abs(int(fc[c].nunique()) - k_ref))
            df['finch_comparator_label'] = fc[best].values
            logger.info(f"  merged FINCH comparator from {best} "
                        f"({fc[best].nunique()} clusters, ~Leiden {k_ref})")

    hdb_pw_path = config.hdbscan_pointwise_labels_path()
    if os.path.exists(hdb_pw_path):
        hdb_pw = pd.read_parquet(hdb_pw_path)
        # carry over all setting-specific columns
        for col in hdb_pw.columns:
            if col.startswith('hdbscan_mcs'):
                df[col] = hdb_pw[col].values

    finch_path = config.finch_labels_path()
    if os.path.exists(finch_path):
        finch_df = pd.read_parquet(finch_path)
        for col in finch_df.columns:
            df[col] = finch_df[col].values

    # Spatial / Geodata Validation
    spatial_path = config.cluster_spatial_validation_path()
    if os.path.exists(spatial_path):
        spatial_df = pd.read_parquet(spatial_path, columns=['cluster_id', 'spatial_coherence_score', 'geodata_purity_score', 'geodata_entropy'])
        df = df.merge(spatial_df, left_on='primary_leiden_cluster_id', right_on='cluster_id', how='left')
        df.drop(columns=['cluster_id'], inplace=True)

    # Negative Controls (carry the BH q-value through if s13 produced it)
    nc_path = config.negative_control_pvalues_path()
    if os.path.exists(nc_path):
        _nc_all = pd.read_parquet(nc_path)
        _nc_cols = ['cluster_id', 'negative_control_pvalue']
        if 'negative_control_qvalue' in _nc_all.columns:
            _nc_cols.append('negative_control_qvalue')
        nc_df = _nc_all[_nc_cols]
        df = df.merge(nc_df, left_on='primary_leiden_cluster_id', right_on='cluster_id', how='left')
        df.drop(columns=['cluster_id'], inplace=True)

    # External Validation (Swiss Landschaftstypologie / STL)
    ext_path = config.external_validation_path()
    if os.path.exists(ext_path):
        ext_df = pd.read_csv(ext_path)
        # F3 guard: the STL summary must describe the SAME reference clustering. A stale,
        # wrong-tag file (e.g. PCA-256's 157 clusters merged by cluster_id onto the 116
        # native clusters) silently gives every cluster a DIFFERENT cluster's STL profile.
        # Require the cluster_id sets to match exactly and fail loud otherwise.
        _primary_ids = set(int(x) for x in df['primary_leiden_cluster_id'].dropna().unique())
        _ext_ids = set(int(x) for x in ext_df['cluster_id'].unique())
        if _ext_ids != _primary_ids:
            raise ValueError(
                f"[s14] STL external_validation cluster axis mismatch: {ext_path} has "
                f"{len(_ext_ids)} clusters (max {max(_ext_ids)}) but the reference "
                f"clustering has {len(_primary_ids)} (max {max(_primary_ids)}). The file is "
                f"stale for the active tag ({config.active_reduction_tag()}) — delete it and "
                f"re-run s12.")
        ext_df_cols = [c for c in ext_df.columns if c != 'cluster_size']
        df = df.merge(ext_df[ext_df_cols], left_on='primary_leiden_cluster_id',
                      right_on='cluster_id', how='left', validate='m:1')
        df.drop(columns=['cluster_id'], inplace=True)

    # Point-level STL data
    stl_point_path = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if os.path.exists(stl_point_path):
        logger.info("Merging point-level STL validation data...")
        stl_point_df = pd.read_parquet(stl_point_path)
        stl_point_df.rename(columns={
            'TYP_NR': 'point_stl_typology_id',
            'NAME_DE': 'point_stl_typology_name',
            'is_touristic': 'point_is_touristic',
            'is_naturnahe': 'point_is_naturnahe',
            'is_seelandschaften': 'point_is_seelandschaften'
        }, inplace=True)
        df = df.merge(stl_point_df, on='image_id', how='left')

    # Medoids
    med_path = config.medoids_path(REF_RES)
    df['medoid_flag'] = False
    if os.path.exists(med_path):
        med_df = pd.read_parquet(med_path)
        if 'medoid_global_index' in med_df.columns:
            med_indices = med_df['medoid_global_index'].values
            df.loc[df['global_index'].isin(med_indices), 'medoid_flag'] = True

    # Candidate Signature Flag
    yaml_config = _load_yaml_config()
    _assert_reference_consistency(yaml_config)
    candidate_cluster_ids = set()

    if yaml_config and 'candidate_signature_thresholds' in yaml_config:
        thresh = yaml_config['candidate_signature_thresholds']
        # Combine metrics to find candidates
        # We need cluster-level metrics
        if os.path.exists(conf_path) and os.path.exists(spatial_path) and os.path.exists(nc_path):
            summary_df = conf_df.merge(spatial_df, on='cluster_id').merge(nc_df, on='cluster_id')
            if os.path.exists(ext_path):
                ext_df = pd.read_csv(ext_path)
                ext_df_cols = [c for c in ext_df.columns if c != 'cluster_size']
                summary_df = summary_df.merge(ext_df[ext_df_cols], on='cluster_id', how='left')
            # Chance-corrected STL enrichment (s12b), if available.
            stl_enr_path = config.stl_enrichment_path()
            if os.path.exists(stl_enr_path):
                enr = pd.read_parquet(stl_enr_path)
                enr_cols = [c for c in ['cluster_id', 'log2_enrichment', 'enrichment',
                                        'binom_q', 'entropy_gap_bits'] if c in enr.columns]
                summary_df = summary_df.merge(enr[enr_cols], on='cluster_id', how='left')
            # Cross-method consensus (s07e), if available — the cross-backbone/DR
            # persistence score; high == strong candidate landscape signature.
            cons_path = config.cross_method_consensus_path()
            if os.path.exists(cons_path):
                cons = pd.read_parquet(cons_path)[
                    ['anchor_cluster_id', 'consensus_co_association']].rename(
                    columns={'anchor_cluster_id': 'cluster_id'})
                summary_df = summary_df.merge(cons, on='cluster_id', how='left')
            # Nuisance confound flags (s11b): a cluster explained by camera/source/
            # UGC/season is an acquisition artifact, not a landscape signature.
            nuis_path = config.nuisance_control_path()
            if os.path.exists(nuis_path):
                nz = pd.read_parquet(nuis_path)[
                    ['cluster_id', 'nuisance_confounded', 'nuisance_confound_score',
                     'nuisance_worst_field']]
                summary_df = summary_df.merge(nz, on='cluster_id', how='left')
            # Cross-paradigm gate (s07h): density-recovered (HDBSCAN) AND modally
            # separated (soft assignment). A Leiden community no other inductive bias
            # recovers is NOT a signature.
            xpar_path = config.cross_paradigm_path()
            if os.path.exists(xpar_path):
                xp = pd.read_parquet(xpar_path)[
                    ['cluster_id', 'cross_paradigm_pass', 'cross_paradigm_support',
                     'modally_separated', 'mean_top_responsibility']]
                summary_df = summary_df.merge(xp, on='cluster_id', how='left')
            # Frame- vs location-weighted robustness (s11c): report both so cluster
            # size / coherence / purity can be shown not to hinge on capture density.
            locw_path = config.location_weighted_path()
            if os.path.exists(locw_path):
                lw = pd.read_parquet(locw_path)
                lw_cols = [c for c in ['cluster_id', 'location_count', 'redundancy_ratio',
                                       'spatial_coherence_location', 'typology_purity_location',
                                       'log2_enrichment_location'] if c in lw.columns]
                summary_df = summary_df.merge(lw[lw_cols], on='cluster_id', how='left')
            
            # Build the candidate mask gate-by-gate, logging which gates are
            # ACTIVE vs INACTIVE so an inactive (TBD) gate is never silently
            # treated as "passed" (audit item 6). A TBD threshold means the gate
            # is not yet calibrated — we record it as inactive instead of
            # pretending every cluster cleared it.
            def _num(key):
                try:
                    return float(thresh.get(key))
                except (TypeError, ValueError):
                    return None  # 'TBD' / missing -> inactive

            mask = pd.Series(True, index=summary_df.index)
            active, inactive = [], []

            def _gate(active_cond, name):
                nonlocal mask
                mask = mask & active_cond
                active.append(name)

            _gate(summary_df['seed_stability'] >= thresh.get('seed_stability_min', 0), 'seed_stability')
            _gate(summary_df['k_stability'] >= thresh.get('k_stability_min', 0), 'k_stability')
            _gate(summary_df['graph_stability'] >= thresh.get('graph_stability_min', 0), 'graph_stability')
            _gate(summary_df['resolution_stability'] >= thresh.get('resolution_stability_min', 0), 'resolution_stability')

            # Negative control: prefer the BH FDR q-value (family-wise control)
            # over the raw p (audit item 4). Fall back to raw p only if q absent.
            fdr_alpha = _num('fdr_alpha') or 0.05
            if 'negative_control_qvalue' in summary_df.columns:
                _gate(summary_df['negative_control_qvalue'] <= fdr_alpha,
                      f'negative_control_qvalue<= {fdr_alpha} (BH-FDR)')
            else:
                p_max = thresh.get('negative_control_p_max', 1.0)
                _gate(summary_df['negative_control_pvalue'] <= p_max,
                      f'negative_control_pvalue<= {p_max} (RAW p — no FDR available)')

            coh_min = _num('spatial_coherence_min')
            if coh_min is not None and 'spatial_coherence_score' in summary_df.columns:
                _gate(summary_df['spatial_coherence_score'] <= coh_min, 'spatial_coherence')
            else:
                inactive.append('spatial_coherence (TBD/uncalibrated)')

            pur_min = _num('geodata_purity_min')
            if pur_min is not None and 'geodata_purity_score' in summary_df.columns:
                _gate(summary_df['geodata_purity_score'] >= pur_min, 'geodata_purity')
            else:
                inactive.append('geodata_purity (TBD/uncalibrated)')

            # Optional STL enrichment gate (chance-corrected; s12b). Only applied
            # if the column is present and a threshold is set.
            stl_min = _num('stl_log2_enrichment_min')
            if stl_min is not None and 'log2_enrichment' in summary_df.columns:
                _gate(summary_df['log2_enrichment'] >= stl_min, 'stl_log2_enrichment')
            elif stl_min is not None:
                inactive.append('stl_log2_enrichment (s12b not run)')

            # Nuisance gate (s11b): a candidate signature must NOT be a capture
            # artifact (dominated by one camera/source/UGC/season beyond the
            # marginal). Applied whenever the flag is present.
            if 'nuisance_confounded' in summary_df.columns:
                _gate(~summary_df['nuisance_confounded'].fillna(False).astype(bool),
                      'not_nuisance_confounded')
            else:
                inactive.append('nuisance control (s11b not run)')

            # Cross-paradigm gate (s07h): REQUIRED — a candidate must be recovered by
            # a genuinely different inductive bias (density peak / modal separation),
            # not just graph-modularity. This is the core defense against "Leiden-only"
            # artifacts; a community that fails is downgraded, not reported as a signature.
            if 'cross_paradigm_pass' in summary_df.columns:
                _gate(summary_df['cross_paradigm_pass'].fillna(False).astype(bool),
                      'cross_paradigm_pass (HDBSCAN density + soft modal)')
            else:
                inactive.append('cross_paradigm gate (s07h not run)')

            logger.info(f"  Candidate gates ACTIVE: {active}")
            logger.info(f"  Candidate gates INACTIVE (not applied): {inactive or 'none'}")
            # F7 clarification: the named spatial_coherence / geodata_purity gates being
            # 'inactive' (TBD thresholds) does NOT mean those signals are untested — they
            # enter the ACTIVE negative_control_qvalue gate, whose p =
            # max(p_spatial_coherence, p_geodata_purity, p_geodata_purity_spatial_matched)
            # (s13). So spatial-coherence + geodata-purity ARE controlled, via the FDR gate.
            if 'negative_control_qvalue' in summary_df.columns or \
               'negative_control_pvalue' in summary_df.columns:
                logger.info("    NOTE: spatial-coherence + geodata-purity are still tested "
                            "via the negative_control q/p gate (s13 combined null), even "
                            "though their standalone TBD gates are inactive.")
            candidate_cluster_ids = set(summary_df[mask]['cluster_id'].values)
            
            summary_df['candidate_signature_flag'] = summary_df['cluster_id'].isin(candidate_cluster_ids)
            
            # Overall score = significance-weighted quality. HEURISTIC soft ranking
            # only (NOT a gate). Prefer the BH q-value — the same quantity the gate
            # uses — over the raw p for consistency (audit F7); fall back to p if q is
            # absent. -log10(sig) weights how unlikely the cluster is under the null
            # (capped to avoid divide-by-zero), times the additive quality terms
            # (cluster confidence + the UNCALIBRATED geodata purity), both in [0, 1].
            _sig_col = ('negative_control_qvalue'
                        if 'negative_control_qvalue' in summary_df.columns
                        else 'negative_control_pvalue')
            sig = summary_df[_sig_col].clip(lower=1e-6)
            quality = (summary_df['overall_cluster_confidence']
                        + summary_df['geodata_purity_score'])
            summary_df['overall_candidate_signature_score'] = (-np.log10(sig)) * quality
            summary_df['overall_candidate_signature_score_basis'] = _sig_col
            
            # Add medoids
            if os.path.exists(med_path) and 'medoid_global_index' in med_df.columns:
                summary_df = summary_df.merge(
                    med_df[['cluster_id', 'medoid_global_index']],
                    on='cluster_id', how='left'
                )
                
            # Sizes
            sizes = df['primary_leiden_cluster_id'].value_counts().reset_index()
            sizes.columns = ['cluster_id', 'cluster_size']
            summary_df = summary_df.merge(sizes, on='cluster_id', how='left')
            
            summary_df['method'] = 'Leiden'
            summary_df['config'] = df['primary_clustering_config'].iloc[0]
            
            summ_out = config.cluster_signatures_summary_path()
            summary_df.to_parquet(summ_out, index=False)
            logger.info(f"Saved cluster signatures summary: {summ_out}")
            logger.info(f"  Found {len(candidate_cluster_ids)} Candidate Signatures.")

    df['candidate_signature_flag'] = df['primary_leiden_cluster_id'].isin(candidate_cluster_ids)

    # Save
    df.to_parquet(output_path + ".tmp", index=False)
    os.rename(output_path + ".tmp", output_path)
    logger.info(f"\nMaster parquet saved: {output_path}")
    logger.info(f"  {len(df):,} rows, {len(df.columns)} columns")
    
    return df, yaml_config


def _write_method_summary(yaml_config):
    """Write the method summary README according to requested reporting language."""
    output_path = config.method_summary_path()

    content = """# Method Summary: Graph-Based Visual Landscape Embedding Analysis

## Overview

DINOv3 ViT-7B16 embeddings were treated as a high-dimensional visual similarity
space for street-level landscape images. After L2 normalization and compression
diagnostics, we constructed approximate nearest-neighbor graphs using cosine
similarity.

Leiden identifies visual-embedding communities. Communities that remain stable 
across graph construction choices, clustering parameters, auxiliary methods, 
spatial validation, geodata validation, and negative controls are treated as 
**candidate landscape signatures**. The robustness checks in this pipeline establish 
that, conditional on the DINOv3 embedding, the identified communities are not 
artifacts of clustering parameters. Validation that the embedding itself corresponds
to human perceptual structure is addressed separately (gaze tracking).

## Pre-Registered Candidate Criteria

The pipeline automatically applied the following robustness thresholds:

```yaml
"""
    if yaml_config:
        content += yaml.dump(yaml_config, default_flow_style=False)
    else:
        content += "No YAML config found.\n"
        
    content += """```

## Pipeline Extensions

1. **Auxiliary Comparators (full-data)**: HDBSCAN (s09) and FINCH (s09b) are run on ALL 7.2M points via the kNN graph — no microcluster coarsening.
2. **Graph Variants**: SNN Jaccard and Mutual SNN Jaccard were evaluated to ensure topological robustness.
3. **Fractional Grid**: A targeted 13-run Leiden grid perturbed seeds, k, graphs, and resolutions around the reference configuration.
4. **Spatial Null Models**: Geodata purity and spatial coherence were scored via empirical p-values against 100 random label permutations.
5. **External Typology Validation**: We spatially joined the 7.2M street-level coordinates against the official Swiss Landschaftstypologie (STL) polygons and their specialty overlays (touristic, near-natural, and lake overlays) to compute per-cluster enrichment profiles.

"""

    with open(output_path, 'w') as f:
        f.write(content)
    logger.info(f"Method summary written: {output_path}")


def run():
    logger.info("=" * 60)
    logger.info("STEP 14: Final Assembly & Report")
    logger.info("=" * 60)

    t0 = time.time()

    df, yaml_config = _build_master_parquet()
    if df is not None:
        _write_method_summary(yaml_config)

    elapsed = time.time() - t0
    logger.info(f"\nFinal assembly complete in {elapsed / 60:.1f} min")
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    run()
