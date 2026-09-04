# Euler side of the spatial leg (2026-09-04)

Plan: `../EULER_PLAN.md` (revised: the field is the artefact; LiDAR streams locally by region; Euler = CPU
preprocessing). Everything here is CPU-only, idempotent, and tested locally on the Montreux pilot before
it goes to the cluster. Nothing has run on Euler yet.

| script | job | local test (2026-09-04) |
|---|---|---|
| `regions.py` → `out/regions.parquet`, `out/tiles.parquet` | region grid: 582 × 10 km regions over the 38,683 scene tiles (50,722 tiles with 3×3 neighbourhoods) | built, committed (400 KB) |
| `fetch_rasters_region.py` + `rasters_array.sbatch` | per region: latest-survey 0.5 m surface raster (3 km buffer) and 2 m DTM (17 km buffer) mosaics in the pilot's conventions (float32, NaN, row 0 = north, x0/y_top/res, n_x/n_y) with per-tile years, STAC ids and source sha1 in `rasters_meta.json` | region 255-114 (zero buffers): 100/100 tiles each, 16 s total; **byte-identical to the pilot's rasters over the 4×6 km / 10×10 km overlap (5,000 samples, max diff 0.0 m, NaN pattern equal)** |
| `sidecars.py` + `sidecars_array.sbatch` | per tile: all swissSURFACE3D surveys, latest year, asset URL/size, generation, LAS-header point count / density via one HTTP range read for COPC (gen-2) tiles, nominal density for gen-1 zips (upgraded to measured by the local streaming pass), registry candidates by canton | chunk of 11 tiles in 6 s: 10 with a survey, 3 gen-2 (e.g. 27.2 pts/m² measured from the header) |
| `identity_check.py` + `identity_fetch.sbatch` | the two-tile identity check (user go): same pilot code path run on Euler for Montreux + Rorschach, then per-window point count / class histogram / voxel count / raster samples compared with the local pilot data (`windows_2559-1142_W1.csv`, 129 windows, stride R/√2) | **self-test A-vs-A PASS: 129/129 windows, all deltas 0, 25 s** |
| `asset_array.sbatch` | (withdrawn design — national COPC asset) kept for the record; do not submit | — |

Not yet written: pre-cut windows for the dense cantonal sources (NE/GE/AG) — optional, after the identity check.
Env: `tools/spatial_cpu.yml` (python 3.11, laspy[lazrs], PDAL, rasterio, pyproj, pyarrow, requests). Paths on Euler:
checkout in `$HOME` (quota 45 GB), outputs under `/cluster/scratch/$USER/spatial` (2.5 TB), rsync home to the 2 TB drive.
Region gitignore: `out/rasters_region/`, `out/raw_rasters/`, `out/sidecars/`, `out/identity/`, `out/_*.log` are local products.
