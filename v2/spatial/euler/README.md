# Euler side of the spatial leg (scaffolding, 2026-09-04)

Plan: `../EULER_PLAN.md`. Status: DESIGNED; the two-tile identity check is the first thing to run (user go), AFTER
the max-extent GPU test fixes `thinning_params.json`.

Files (to be completed once the asset-builder ownership is settled with the spatial session):
- `../../../tools/spatial_cpu.yml` — CPU-only env (laspy/lazrs, PDAL, pyarrow). No CUDA.
- `asset_array.sbatch` — SLURM array, 24 h chunks, 6 × 8-core tasks, idempotent.
- `build_scene_asset.py` — `batch` (STAC query by batch bbox → download → per-tile COPC with §2.2 thinning + provenance),
  `tile` (one tile, for the identity check), `manifest` (merge batch manifests). NOT WRITTEN YET.
- `identity_check.py` — cut the pilot windows from the Euler-built and the locally-built COPC for Montreux 2559-1142
  and one gen-2 site; assert equality within the registered thinning tolerance; write a report. NOT WRITTEN YET.

Transfer home: `rsync -aP --partial euler:/cluster/scratch/$USER/scene_asset/copc/ /media/jubooz/<2TB-LABEL>/scene_asset/`.
