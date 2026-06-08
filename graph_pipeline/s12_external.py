"""
Step 12: External Validation (Swiss Landschaftstypologie / STL)
===============================================================
Spatially joins the 7.2M street-level image coordinates against the Swiss
Landschaftstypologie (STL) typologies and the touristy, near-natural, and
lake overlay datasets. 

Processes in chunks to guarantee minimal memory footprint and absolute stability.
Outputs cluster-level validation stats.

Output: outputs/external_validation_summary.csv
"""

import os
import sys
import time
import gc
import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s12_external")


def load_shapefiles():
    """Load the main STL typology and the three special overlay shapefiles."""
    stl_dir = os.path.join(config.BASE_DIR, "geodata", "STL")
    
    # 1. Main Landschaftstypologie
    main_shp = os.path.join(stl_dir, "landschaftstypologie_extracted", "Shape", "Landschaftstypologie_Schweiz.shp")
    if not os.path.exists(main_shp):
        raise FileNotFoundError(f"Main STL shapefile not found at {main_shp}")
    
    logger.info("Loading and projecting main STL shapefile...")
    main_gdf = gpd.read_file(main_shp).to_crs("EPSG:2056")[['TYP_NR', 'NAME_DE', 'geometry']]
    logger.info(f"  Loaded main STL: {len(main_gdf)} features")
    
    # 2. Overlays
    overlays = {
        'touristic': "spezialauswertungen_extracted/Shape/50_touristische_LandschaftsrДume.shp",
        'naturnahe': "spezialauswertungen_extracted/Shape/60_Grosse_naturnahe_LandschaftsrДume.shp",
        'seelandschaften': "spezialauswertungen_extracted/Shape/70_Seelandschaften.shp"
    }
    
    overlay_gdfs = {}
    for name, rel_path in overlays.items():
        shp_path = os.path.join(stl_dir, rel_path)
        if os.path.exists(shp_path):
            logger.info(f"Loading and projecting {name} overlay...")
            overlay_gdfs[name] = gpd.read_file(shp_path).to_crs("EPSG:2056")[['geometry']]
            logger.info(f"  Loaded {name} overlay: {len(overlay_gdfs[name])} features")
        else:
            logger.warning(f"  Overlay shapefile not found: {shp_path}")
            
    return main_gdf, overlay_gdfs


def run_chunked_sjoin(points_df, main_gdf, overlay_gdfs, chunk_size=500_000):
    """Spatially join points in small chunks to keep memory footprint < 1 GB."""
    n = len(points_df)
    logger.info(f"Starting chunked spatial join for {n:,} points...")
    
    # Prepare result lists
    typ_nrs = np.full(n, -1, dtype=np.int32)
    name_des = np.full(n, "Unknown", dtype=object)
    
    overlay_flags = {name: np.zeros(n, dtype=np.int8) for name in overlay_gdfs}
    
    t_start = time.time()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        t_chunk = time.time()
        
        # Slice coordinates
        chunk_coords = points_df.iloc[start:end][['lv95_easting', 'lv95_northing']].copy()
        
        # Create Point geometry GeoDataFrame
        geom = gpd.points_from_xy(chunk_coords['lv95_easting'], chunk_coords['lv95_northing'])
        pts_gdf = gpd.GeoDataFrame(chunk_coords, geometry=geom, crs="EPSG:2056")
        
        # Spatial join with main STL typology
        joined_main = gpd.sjoin(pts_gdf, main_gdf, how="left", predicate="intersects")
        # Handle rare case where a point falls exactly on a boundary and matches multiple polygons
        joined_main = joined_main[~joined_main.index.duplicated(keep='first')]
        
        # Save results
        typ_nrs[start:end] = joined_main['TYP_NR'].fillna(-1).astype(np.int32).values
        name_des[start:end] = joined_main['NAME_DE'].fillna("Unknown").values
        
        # Spatial join with overlays
        for name, o_gdf in overlay_gdfs.items():
            joined_o = gpd.sjoin(pts_gdf, o_gdf, how="left", predicate="intersects")
            joined_o = joined_o[~joined_o.index.duplicated(keep='first')]
            overlay_flags[name][start:end] = joined_o['index_right'].notna().astype(np.int8).values
            
        elapsed = time.time() - t_chunk
        logger.info(f"  Processed chunk {start:,} to {end:,} in {elapsed:.1f}s")
        
        # Explicit garbage collection to prevent any memory build-up
        del chunk_coords, geom, pts_gdf, joined_main, joined_o
        gc.collect()
        
    logger.info(f"Chunked spatial join complete in {(time.time() - t_start) / 60:.1f} min")
    
    # Pack into dataframe
    results_df = pd.DataFrame({
        'TYP_NR': typ_nrs,
        'NAME_DE': name_des
    })
    for name, flags in overlay_flags.items():
        results_df[f'is_{name}'] = flags
        
    return results_df


def compute_shannon_entropy(series):
    """Compute Shannon entropy (base 2) of a frequency distribution."""
    counts = series.value_counts()
    probs = counts / len(series)
    return -float(np.sum(probs * np.log2(probs)))


def _summary_matches(path, n_clusters):
    """True iff a per-cluster STL summary CSV exists and covers exactly the reference
    clustering (rows == clusters, max cluster_id == clusters-1). Guards against a
    stale, wrong-tag file (audit F3)."""
    if not os.path.exists(path):
        return False
    try:
        ids = pd.read_csv(path, usecols=['cluster_id'])['cluster_id']
    except Exception:
        return False
    return len(ids) == n_clusters and int(ids.max()) == n_clusters - 1


def run():
    logger.info("=" * 60)
    logger.info("STEP 12: External Validation (Swiss Landschaftstypologie)")
    logger.info("=" * 60)

    output_path = config.external_validation_path()          # tag-aware (F3)

    # 1. Load reference Leiden clustering labels FIRST (needed to validate the
    #    checkpoint against the actual cluster count, not just a filename).
    manifest_path = config.manifest_path()
    labels_parquet_path = config.leiden_parquet_path()
    if not os.path.exists(manifest_path):
        logger.error(f"Manifest not found at {manifest_path}!")
        return
    if not os.path.exists(labels_parquet_path):
        logger.error(f"Leiden labels not found at {labels_parquet_path}!")
        return

    logger.info("Loading reference Leiden cluster labels...")
    # Consolidated columns are tag-prefixed (e.g. leiden_native1280_k100_...); legacy
    # pca runs wrote the un-prefixed form. Prefer the active-tag column, fall back to legacy.
    import pyarrow.parquet as _pq
    _res = f"{config.REF_RES:.2f}".replace('.', '')
    _tagged = f"leiden_{config.active_reduction_tag()}_k{config.REF_K}_g{config.REF_GRAPH}_res{_res}_seed{config.REF_SEED}"
    _legacy = f"leiden_k{config.REF_K}_g{config.REF_GRAPH}_res{_res}_seed{config.REF_SEED}"
    _avail = set(_pq.ParquetFile(labels_parquet_path).schema.names)
    ref_col = _tagged if _tagged in _avail else _legacy
    if ref_col not in _avail:
        logger.error(f"Reference Leiden column not found ({_tagged} / {_legacy}); have: {sorted(_avail)[:5]}…")
        return
    logger.info(f"  reference column: {ref_col}")
    df_labels = pd.read_parquet(labels_parquet_path, columns=['image_id', ref_col])
    df_labels.rename(columns={ref_col: 'cluster_id'}, inplace=True)
    n_clusters = int(df_labels['cluster_id'].nunique())
    logger.info(f"  reference clustering has {n_clusters} clusters")

    # --- validating, tag-aware checkpoint (audit F3) -------------------------
    if _summary_matches(output_path, n_clusters):
        logger.info(f"[CHECKPOINT] STL summary already matches {n_clusters} clusters: {output_path}")
        return
    if os.path.exists(output_path):
        logger.warning(f"[CHECKPOINT] {output_path} exists but does NOT match "
                       f"{n_clusters} clusters — recomputing.")
    else:
        # Migrate an ALREADY-CORRECT pre-F3 bare file to the tag-aware name instead of
        # recomputing (e.g. the ViT-H run's file was valid; only 7B's was stale).
        legacy = config.external_validation_legacy_path()
        if _summary_matches(legacy, n_clusters):
            import shutil
            shutil.copyfile(legacy, output_path)
            logger.info(f"[CHECKPOINT] Migrated already-correct legacy summary "
                        f"({n_clusters} clusters) -> {output_path}")
            return
        if os.path.exists(legacy):
            logger.warning(f"  legacy {legacy} is STALE (≠ {n_clusters} clusters); "
                           f"ignoring it and recomputing the tag-aware file.")

    # 2. Build per-point (image_id -> TYP_NR + overlays). REUSE the cached spatial-join
    #    sidecar if present — it is clustering-INDEPENDENT (image_id -> typology), so the
    #    7.2M-point sjoin never has to run again just to re-aggregate per cluster (F3:
    #    the corrected re-run is a groupby, not an hours-long re-join).
    stl_point_path = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    _need_cols = ['image_id', 'TYP_NR', 'NAME_DE', 'is_touristic', 'is_naturnahe', 'is_seelandschaften']
    if os.path.exists(stl_point_path):
        logger.info(f"Reusing cached point-level STL sidecar: {stl_point_path} (skipping sjoin)")
        sidecar = pd.read_parquet(stl_point_path, columns=_need_cols)
        df_merged = df_labels.merge(sidecar, on='image_id', how='inner')
        cover = len(df_merged) / max(len(df_labels), 1)
        logger.info(f"  sidecar covers {cover*100:.2f}% of labeled points")
        if cover < 0.99:
            logger.warning("  sidecar coverage < 99% — falling back to a full spatial join.")
            df_merged = None
    else:
        df_merged = None

    if df_merged is None:
        logger.info("Loading manifest coordinates for a full spatial join...")
        df_coords = pd.read_parquet(manifest_path, columns=['image_id', 'lv95_easting', 'lv95_northing'])
        df_merged = df_coords.merge(df_labels, on='image_id', how='inner')

        # 2b. Load shapefiles + spatial join (the heavy path; first run only).
        main_gdf, overlay_gdfs = load_shapefiles()
        spatial_results = run_chunked_sjoin(df_merged, main_gdf, overlay_gdfs)
        df_merged = pd.concat([df_merged, spatial_results], axis=1)

        logger.info(f"Saving point-level STL validation sidecar to {stl_point_path}...")
        df_merged[_need_cols].to_parquet(stl_point_path, index=False)

    # 4. Aggregations per cluster
    logger.info("Aggregating typology validation metrics per cluster...")
    t0 = time.time()
    
    clusters = df_merged['cluster_id'].unique()
    clusters = sorted(clusters)
    
    cluster_results = []
    groups = df_merged.groupby('cluster_id')
    
    for c_id, c_df in groups:
        size = len(c_df)
        
        # Main Typology frequency
        typ_counts = c_df['TYP_NR'].value_counts()
        dominant_typ = int(typ_counts.index[0]) if len(typ_counts) > 0 else -1
        
        # Get dominant name
        dom_name_df = c_df[c_df['TYP_NR'] == dominant_typ]
        dominant_name = dom_name_df['NAME_DE'].iloc[0] if len(dom_name_df) > 0 else "Unknown"
        
        purity = float(typ_counts.iloc[0] / size) if len(typ_counts) > 0 else 0.0
        entropy = compute_shannon_entropy(c_df['TYP_NR'])
        
        # Overlays
        prop_touristic = float(c_df['is_touristic'].mean()) if 'is_touristic' in c_df.columns else 0.0
        prop_naturnahe = float(c_df['is_naturnahe'].mean()) if 'is_naturnahe' in c_df.columns else 0.0
        prop_seelandschaften = float(c_df['is_seelandschaften'].mean()) if 'is_seelandschaften' in c_df.columns else 0.0
        
        cluster_results.append({
            'cluster_id': int(c_id),
            'cluster_size': int(size),
            'dominant_typology_id': dominant_typ,
            'dominant_typology_name': dominant_name,
            'typology_purity': purity,
            'typology_entropy': entropy,
            'prop_touristic': prop_touristic,
            'prop_naturnahe': prop_naturnahe,
            'prop_seelandschaften': prop_seelandschaften
        })
        
    df_out = pd.DataFrame(cluster_results)
    df_out.to_csv(output_path, index=False)
    logger.info(f"Saved cluster-level external validation summary: {output_path}")
    logger.info(f"Aggregation completed in {time.time() - t0:.1f}s")
    logger.info("STEP 12 COMPLETE")


if __name__ == "__main__":
    run()
