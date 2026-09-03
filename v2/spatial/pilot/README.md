# Stage-0 spatial pilot — one tile, real data (2026-08-26)

The first executed piece of `v2/SPATIAL_ANALYSIS_DESIGN_DRAFT.md` (v0.3): the distribution-panorama record
rendered for every scene of swisstopo km tile **2559-1142 (Montreux)** — lakeshore, dense town, forested slope
to Glion, cross-border far field over Lake Geneva; double LiDAR coverage (2018 zipped LAS, 2024 COPC).
Purpose: measurements to base the format/β/K/ladder/storage decisions on (§12 stage 0). **No findings about
Switzerland come out of this.**

| step | script | output |
|---|---|---|
| downloads (swissSURFACE3D both cycles 3×3 km, DSM 0.5 m 7×7, swissALTI3D 0.5 m 3×3 + 2 m 35×35, GLO-30 ±250 km) | `fetch_pilot_data.py` | `data/` (~5 GB, gitignored), `data/fetch_manifest.json` |
| scene + frame tables from the frozen v2 manifest; census heading join | `build_viewpoints.py` | `out/scenes.parquet`, `out/frames.parquet`, `out/viewpoints_meta.json` |
| raster ladder mosaics (memmap) + datum / DSM-vs-DTM checks | `prep_rasters.py` | `out/rasters/*.npy`, `out/rasters/rasters_meta.json` |
| the renderer (points full density both cycles < 300 m; 0.5 m DSM → 2 m DTM → GLO-30 sweep to 250 km; adaptive-bandwidth solid-angle weighting; first-layer channel; horizon 3,600 bins; β-sweep LoD arm) | `render_pano.py` | `out/records_main/chunk_*.npz`, `lod_chunk_*.npz`, `render_meta.json` |
| compact record + study notes + figures | `assemble_study.py` | `out/record_compact.npz`, `out/STUDY_NOTES.md`, `out/study_measurands.json`, `out/figures/` |

Run order: fetch → build_viewpoints → prep_rasters → render (`--worker k --nworkers n` shards chunks; every chunk is a
checkpoint) → assemble. CPU only; all long steps were launched as `systemd-run --user` units
(`spatial-pilot-fetch`, `spatial-pilot-prep`, `spatial-pilot-render-{0..3}`), logs `*.log` here.

Record semantics (see the renderer docstring): per 5°×el bin, `view` = unoccluded solid-angle-weighted depth
distribution with layer stacking (depth complexity = Σweight / bin solid angle), `vis` = first layer (visible
surface, occlusion as a *derived* readout), `ret` = return-count-weighted (points only); 500-bin log2-depth axis
in the study, K-quantile uint16 sketches in the compact record.
