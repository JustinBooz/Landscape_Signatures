"""
Preprocess graph-pipeline outputs into compact JSON files for the webapp.

Inputs come from graph_pipeline/outputs/.
Outputs go to webapp/data/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "graph_pipeline" / "outputs"
WEB_DIR = Path(__file__).resolve().parent
DATA_DIR = WEB_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _to_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame to list-of-dicts with JSON-safe values."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(6)
    return json.loads(df.to_json(orient="records"))


def export_clusters() -> pd.DataFrame:
    print("[1/7] cluster signatures summary ...")
    sig = pd.read_parquet(OUT_DIR / "cluster_signatures_summary.parquet")
    val = pd.read_parquet(OUT_DIR / "cluster_spatial_validation.parquet")
    nul = pd.read_parquet(OUT_DIR / "negative_control_pvalues.parquet")

    # Bring in spatial validation extras the summary doesn't have
    spatial_extra_cols = [
        "cluster_id",
        "bbox_area_m2",
        "convex_hull_area_m2",
        "elevation_mean",
        "elevation_std",
        "elevation_p25",
        "elevation_p50",
        "elevation_p75",
        "nearest_road_distance_m_mean",
        "nearest_road_distance_m_median",
        "nearest_rail_distance_m_median",
        "nearest_water_distance_m_median",
        "nearest_forest_distance_m_median",
        "nearest_building_distance_m_median",
        "dominant_geodata_1",
        "dominant_geodata_2",
        "dominant_geodata_3",
    ]
    val_slim = val[[c for c in spatial_extra_cols if c in val.columns]]
    merged = sig.merge(val_slim, on="cluster_id", how="left")

    nul_slim = nul[
        [
            "cluster_id",
            "size_bin",
            "pvalue_spatial_coherence",
            "pvalue_geodata_purity",
            "n_null_samples_in_bin",
        ]
    ]
    merged = merged.merge(nul_slim, on="cluster_id", how="left")

    merged = merged.sort_values("cluster_size", ascending=False).reset_index(drop=True)

    out_path = DATA_DIR / "clusters.json"
    with out_path.open("w") as f:
        json.dump(_to_records(merged), f)
    print(f"      wrote {len(merged)} rows -> {out_path.name} ({out_path.stat().st_size/1024:.1f} kB)")
    return merged


def export_medoids():
    print("[2/7] cluster medoids ...")
    md = pd.read_parquet(OUT_DIR / "cluster_medoids_res100.parquet")

    def _split(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return []
        return [s for s in str(x).split(",") if s]

    rows = []
    for _, r in md.iterrows():
        top = _split(r["top_nearest_image_ids"])[:30]
        rand = _split(r["random_sample_image_ids"])[:30]
        spat = _split(r["spatial_sample_image_ids"])[:30]
        rows.append(
            {
                "cluster_id": int(r["cluster_id"]),
                "medoid_image_id": r["medoid_image_id"],
                "intra_mean_sim": round(float(r["intra_mean_sim"]), 4),
                "intra_p25_sim": round(float(r["intra_p25_sim"]), 4),
                "intra_p50_sim": round(float(r["intra_p50_sim"]), 4),
                "intra_p75_sim": round(float(r["intra_p75_sim"]), 4),
                "top_nearest_image_ids": top,
                "random_sample_image_ids": rand,
                "spatial_sample_image_ids": spat,
            }
        )

    out_path = DATA_DIR / "medoids.json"
    with out_path.open("w") as f:
        json.dump(rows, f)
    print(f"      wrote {len(rows)} medoids -> {out_path.name} ({out_path.stat().st_size/1024:.1f} kB)")


def export_umap_sample():
    print("[3/7] UMAP full 500k sample -> binary ...")
    df = pd.read_parquet(OUT_DIR / "umap_sample_500k.parquet")
    df = df[["umap_x", "umap_y", "leiden_res100"]].dropna()
    n = len(df)
    out_path = DATA_DIR / "umap.bin"
    cid_max = int(df["leiden_res100"].max())
    use_u16 = cid_max > 255
    with out_path.open("wb") as f:
        # header: magic, version, N, dtype-flag
        f.write(b"UMAP")
        f.write(np.uint32(1).tobytes())
        f.write(np.uint32(n).tobytes())
        f.write(np.uint32(1 if use_u16 else 0).tobytes())
        df["umap_x"].to_numpy(dtype=np.float32).tofile(f)
        df["umap_y"].to_numpy(dtype=np.float32).tofile(f)
        if use_u16:
            df["leiden_res100"].to_numpy(dtype=np.uint16).tofile(f)
        else:
            df["leiden_res100"].to_numpy(dtype=np.uint8).tofile(f)
    print(f"      wrote {n:,} points -> {out_path.name} ({out_path.stat().st_size/1024/1024:.1f} MB)")


def export_map_points_binary():
    """Stream full master parquet -> compact binary file with all 7.2M lat/lon/cluster/sig."""
    print("[4/7] master parquet -> full map binary ...")
    master_path = OUT_DIR / "landscape_embedding_analysis_master.parquet"
    cols = ["lat", "lon", "primary_leiden_cluster_id", "candidate_signature_flag"]
    pf = pq.ParquetFile(master_path)

    # Two-pass: first count valid rows, then write
    # To save memory, we collect arrays per row group and concat at the end.
    lats, lons, cids, sigs = [], [], [], []
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=cols).to_pandas()
        rg = rg.dropna(subset=["lat", "lon", "primary_leiden_cluster_id"])
        lats.append(rg["lat"].to_numpy(dtype=np.float32))
        lons.append(rg["lon"].to_numpy(dtype=np.float32))
        cids.append(rg["primary_leiden_cluster_id"].to_numpy(dtype=np.int32))
        sigs.append(rg["candidate_signature_flag"].fillna(False).to_numpy(dtype=np.uint8))
        print(f"      row-group {i}: {len(rg):,} valid points (running)")

    lat = np.concatenate(lats)
    lon = np.concatenate(lons)
    cid = np.concatenate(cids)
    sig = np.concatenate(sigs)
    del lats, lons, cids, sigs

    n = len(lat)
    cid_max = int(cid.max())
    use_u16 = cid_max > 255
    print(f"      total points: {n:,}  cluster_max={cid_max}  cluster-dtype={'u16' if use_u16 else 'u8'}")

    out_path = DATA_DIR / "points.bin"
    with out_path.open("wb") as f:
        f.write(b"PTS1")                                  # magic
        f.write(np.uint32(1).tobytes())                   # version
        f.write(np.uint32(n).tobytes())                   # count
        f.write(np.uint32(1 if use_u16 else 0).tobytes())  # cluster dtype flag
        lat.tofile(f)
        lon.tofile(f)
        if use_u16:
            cid.astype(np.uint16).tofile(f)
        else:
            cid.astype(np.uint8).tofile(f)
        sig.tofile(f)
    print(f"      wrote {n:,} points -> {out_path.name} ({out_path.stat().st_size/1024/1024:.1f} MB)")


def export_stl_matrix():
    print("[5/7] STL external validation matrix ...")
    df = pd.read_csv(OUT_DIR / "external_validation_summary.csv")
    out_path = DATA_DIR / "stl_matrix.json"
    with out_path.open("w") as f:
        json.dump(_to_records(df), f)
    print(f"      wrote {len(df)} rows -> {out_path.name} ({out_path.stat().st_size/1024:.1f} kB)")


def export_stability_summary():
    print("[6/7] stability summary text ...")
    txt = (OUT_DIR / "stability_summary.md").read_text()
    method = (OUT_DIR / "reports" / "README_method_summary.md").read_text()
    payload = {
        "stability_md": txt,
        "method_md": method,
    }
    out_path = DATA_DIR / "docs.json"
    with out_path.open("w") as f:
        json.dump(payload, f)
    print(f"      wrote docs -> {out_path.name} ({out_path.stat().st_size/1024:.1f} kB)")


def export_run_meta(clusters_df: pd.DataFrame):
    print("[7/7] aggregate run metadata ...")
    sig = clusters_df
    meta = {
        "total_images": 7_215_142,
        "n_clusters": int(len(sig)),
        "n_singletons": 0,
        "n_candidate_signatures": int(sig["candidate_signature_flag"].sum()),
        "reference_config": {
            "pca_dim": 256,
            "k": 100,
            "graph_type": "snn_jaccard",
            "leiden_resolution": 1.0,
            "seed": 0,
        },
        "stability": {
            "seed_ari": 0.8694,
            "seed_nmi": 0.9180,
            "k_ari": 0.7349,
            "k_nmi": 0.8345,
            "graph_ari": 0.5829,
            "graph_nmi": 0.7458,
            "resolution_ari": 0.6044,
            "resolution_nmi": 0.8267,
        },
        "thresholds": {
            "seed_stability_min": 0.7,
            "k_stability_min": 0.6,
            "graph_stability_min": 0.6,
            "resolution_stability_min": 0.5,
            "negative_control_p_max": 0.01,
        },
    }
    out_path = DATA_DIR / "run_meta.json"
    with out_path.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"      wrote run meta -> {out_path.name}")


def main():
    clusters_df = export_clusters()
    export_medoids()
    export_umap_sample()
    export_map_points_binary()
    export_stl_matrix()
    export_stability_summary()
    export_run_meta(clusters_df)
    print("\nAll JSON payloads written to", DATA_DIR)


if __name__ == "__main__":
    main()
