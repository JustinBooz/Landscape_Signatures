"""Precompute BAFU NEU_14a Städtisches Grün as % urban-green per municipality.

BAFU's published indicator (Auswertungsprotokoll NEU_14a, 2022):
  - Compute Sentinel-2 NDVI annual median (mid-May to mid-Sep) at 10 m
  - Mark pixels inside the urban Siedlungsfläche mask as "urban"
  - Of those urban pixels, mark as "green" those with NDVI > 0.35
  - Indicator value = green-urban pixels / urban pixels, aggregated per
    biogeoregion or ARE Gemeindetyp.

This script delivers the same indicator at MUNICIPALITY granularity (finer than
BAFU's published biogeoregion aggregation), suitable for joining each manifest
point to its containing municipality's % urban green.

Approach (efficient):
  1. Load NOAS04 (100 m LV95) — proxy for the urban Siedlungsfläche mask via
     classes {11, 12, 13, 15, 16, 17} (same set used by ind3, empirically
     calibrated to BAFU 2009 settlement totals at ±6.4% per biogeoregion).
  2. Enumerate the centre of every urban 100 m cell (~290k cells).
  3. Sample BAFU's NDVI raster (10 m LV03) at each cell centre.
  4. Sample the municipality polygon (BAFU Zersiedlung 2018 Gemeinde, 2,222
     features) at each cell centre.
  5. Group by municipality: % cells with NDVI ≥ 0.35 → urban-green-pct per muni.
  6. Write to geodata/external/neu14_pct_per_municipality.csv.

Output schema: bfs_nummer (Int64), neu14_urban_green_pct (float64, 0–100),
            n_urban_cells (Int64), n_green_cells (Int64).

Run: $CONDA_PREFIX/bin/python scripts/compute_neu14_per_muni.py
"""
from __future__ import annotations
import logging, sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.warp import transform as rio_transform

PROJECT_ROOT = Path("/home/jubooz/landscape_signatures")
NOAS04_PATH = PROJECT_ROOT / "geodata/external/labes_rasters/noas04_landuse_codes_lv95.tif"
NDVI_PATH = PROJECT_ROOT / "geodata/external/labes_rasters/labes_ind_neu14_ndvi_2020_lv95.tif"
MUNI_GDB = PROJECT_ROOT / "geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb"
MUNI_LAYER = "Zersiedlung_2018_Gemeinde"
OUTPUT_CSV = PROJECT_ROOT / "geodata/external/neu14_pct_per_municipality.csv"

URBAN_CLASSES = {11, 12, 13, 15, 16, 17}
GREEN_NDVI_THRESHOLD = 0.35
NDVI_SCALE = 1.0e-4  # raster values are NDVI ×10000

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main() -> int:
    log.info("loading NOAS04 raster %s", NOAS04_PATH)
    with rasterio.open(NOAS04_PATH) as ds:
        noas_arr = ds.read(1)
        noas_transform = ds.transform
        noas_crs = ds.crs
    log.info("  shape=%s crs=%s", noas_arr.shape, noas_crs)

    # Identify urban cells
    urban_mask = np.isin(noas_arr, list(URBAN_CLASSES))
    rows, cols = np.where(urban_mask)
    log.info("urban cells (NOAS04 ∈ %s): %s", sorted(URBAN_CLASSES), f"{len(rows):,}")

    # Cell centre coords (LV95)
    xs, ys = rasterio.transform.xy(noas_transform, rows, cols)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    # Sample NDVI raster (LV03) at urban cell centres
    log.info("opening NDVI raster %s", NDVI_PATH)
    with rasterio.open(NDVI_PATH) as ds:
        ndvi_crs = ds.crs
        if str(ndvi_crs) != str(noas_crs) and not (hasattr(ndvi_crs, "to_epsg") and ndvi_crs.to_epsg() == 2056):
            log.info("  reprojecting %d coords %s → %s", len(xs), noas_crs, ndvi_crs)
            nxs, nys = rio_transform(noas_crs, ndvi_crs, xs, ys)
        else:
            nxs, nys = xs, ys
        log.info("  sampling %d points (this is the slow step)...", len(nxs))
        samples = list(ds.sample(zip(nxs, nys), masked=False))
        ndvi_vals = np.array([s[0] if s is not None else np.nan for s in samples], dtype=np.float64)

    # Filter out sentinel nodata (Esri float ~3.4e38, also generic NaN)
    valid = (np.abs(ndvi_vals) < 1e30) & ~np.isnan(ndvi_vals)
    log.info("NDVI valid samples: %d / %d (%.1f%%)", int(valid.sum()), len(valid), 100*valid.mean())
    ndvi_scaled = ndvi_vals * NDVI_SCALE  # → NDVI in [-1, 1]
    green = (ndvi_scaled >= GREEN_NDVI_THRESHOLD) & valid

    # Spatial join to municipality polygon
    log.info("loading municipality polygon %s/%s", MUNI_GDB.name, MUNI_LAYER)
    munis = gpd.read_file(MUNI_GDB, layer=MUNI_LAYER)
    munis = munis.to_crs("EPSG:2056")
    munis = munis[["bfs_nummer", "geometry"]].copy()
    munis["bfs_nummer"] = pd.to_numeric(munis["bfs_nummer"], errors="coerce").astype("Int64")

    log.info("building urban cell GeoDataFrame (%s rows)", f"{len(xs):,}")
    pts = gpd.GeoDataFrame(
        pd.DataFrame({"green": green, "valid": valid}),
        geometry=gpd.points_from_xy(xs, ys),
        crs="EPSG:2056",
    )
    log.info("spatial-join urban cells → municipality")
    joined = gpd.sjoin(pts, munis, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    n_with_muni = joined["bfs_nummer"].notna().sum()
    log.info("  matched to municipality: %s / %s (%.1f%%)", f"{n_with_muni:,}", f"{len(joined):,}", 100.0 * n_with_muni / len(joined))

    # Aggregate
    log.info("aggregating per muni...")
    g = (
        joined.dropna(subset=["bfs_nummer"])
        .groupby("bfs_nummer")
        .agg(n_urban_cells=("valid", "size"),
             n_valid_cells=("valid", "sum"),
             n_green_cells=("green", "sum"))
        .reset_index()
    )
    g["neu14_urban_green_pct"] = 100.0 * g["n_green_cells"] / g["n_valid_cells"].replace(0, np.nan)
    g = g[["bfs_nummer", "neu14_urban_green_pct", "n_urban_cells", "n_valid_cells", "n_green_cells"]]
    log.info("output rows: %d", len(g))
    log.info("urban-green-pct distribution: min=%.2f median=%.2f p90=%.2f max=%.2f",
             g["neu14_urban_green_pct"].min(skipna=True),
             g["neu14_urban_green_pct"].median(skipna=True),
             g["neu14_urban_green_pct"].quantile(0.90),
             g["neu14_urban_green_pct"].max(skipna=True))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUTPUT_CSV, index=False)
    log.info("wrote %s", OUTPUT_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
