# Euler deployment plan — for approval before anything touches the cluster (2026-09-04 16:40)

**Principle.** Read-only first, then the two small jobs, then verify, then stop. No national LiDAR, no asset build, no
rasters array in this round. Every step is one command, printed here verbatim, idempotent, and reversible by deleting
one directory on scratch. Nothing is written to `$HOME` on Euler except the code checkout (~2 MB) and the conda env.

## 0. Access (read-only probe; nothing written)
Host `euler.ethz.ch`, user `jubooz`, the ETH ED25519 key already in this box's agent (the interactive session on this
machine uses the same). Probe: `ssh jubooz@euler.ethz.ch 'hostname; id -un; df -h /cluster/scratch/$USER | tail -1;
squeue -u $USER | wc -l; command -v sbatch; module avail python 2>&1 | head -3'`. Abort if the user or the scratch path
differ from §5 of `EULER_PLAN.md` (2.5 TB soft) or if any job is already queued that I did not submit.

## 1. Transfer (≈ 2 MB; to `$HOME/landscape_signatures/`)
`v2/spatial/euler/{*.py,*.sbatch,*.md,out/regions.parquet,out/tiles.parquet}`, `v2/spatial/scene_cloud.py`,
`v2/spatial/sources_registry.json`, `v2/spatial/pilot/{fetch_pilot_data.py,prep_rasters.py}`, `tools/spatial_cpu.yml`.
Not transferred: rasters, LiDAR, GLO-30 (8.8 GB), manifests, embeddings, anything from `v2_data/`.

## 2. Environment (once; `$HOME/envs/spatial_cpu`, ~3–5 GB of the 45 GB home quota)
`conda env create -f tools/spatial_cpu.yml -p $HOME/envs/spatial_cpu` (conda-forge: python 3.11, numpy, pyarrow, pandas,
requests, pdal/python-pdal, laspy[lazrs], copclib, rasterio, pyproj). If no conda is on the login node, Miniforge is installed
under `$HOME/miniforge3` (≈ 400 MB) and symlinked as `$HOME/miniconda3` so the sbatch files' `conda activate` works.
Verification: `python -c "import laspy, pdal, rasterio, pyarrow"` on the login node.

## 3. Jobs submitted in this round (both tested locally on the Montreux pilot, both idempotent)
| job | array | per task | wall | writes (scratch) | depends on max-extent verdict? |
|---|---|---|---|---|---|
| `sp_sidecars` (`sidecars_array.sbatch`) | 200 chunks, 12 concurrent | 2 cores / 4 GiB | 2 h | `out/sidecars/<chunk>.parquet`, ~50 MB total (one row per tile: surveys, latest year, asset URL/size, generation, COPC header density) | no |
| `sp_identity` (`identity_fetch.sbatch`) | 1 task | 8 cores / 24 GiB | 3 h | `/cluster/scratch/$USER/spatial/identity/<tile>/` for Montreux 2559-1142 + Rorschach 2757-1260: raw LiDAR tiles (~2–4 GB each) → LAZ + 0.5 m/2 m rasters, the pilot code path | no (it IS the pre-check the user ordered) |
Network: STAC queries + HTTP HEAD/range reads (sidecars); ~10 GB of tile downloads (identity). Both fit the 48-core share
with room; nothing else of ours runs there.

## 4. Withheld in this round — and why
- **`sp_rasters` (582 regional mosaics).** As built (3 km dsm05 / 17 km alti2 buffers, float32) it writes **≈ 3.5 TB** of
  heavily overlapping arrays (4.1 + 1.9 GB per region) — more than the 2.5 TB scratch quota and more than the 2 TB home
  drive; the local test ran with zero buffers (20k × 20k) and never exercised the defaults. The non-overlapping products
  are ≈ 77 GB (national 2 m DTM mosaic) + ≈ 0.8 TB (0.5 m surface over the 50,722 scene/neighbour tiles, no per-region
  duplication). **Redesigned by the spatial lane (16:55): the only Euler raster product is ONE national 2 m DSM** (0.5 m tiles
  streamed transiently over the 50,722 tiles, 4×4 mean + max band, int16 cm, ~39 GB, LV95 km-aligned, coverage mask; windows
  ≤ 400 m are cut from LiDAR returns, L9+ read the local GLO-30; no DTM) — its job script is the spatial lane's to write and
  test locally — **DONE 17:10: `v2/spatial/pilot/fetch_dsm2_national.py`, Montreux test PASS** (49 tiles, 4×4 mean + max bands,
  uint16 dm offset −500 m, 174,500 × 110,500 grid = 38.6 GB per band, |diff| ≤ 0.05 m vs the pilot mosaic, coverage 1.0; idempotent
  per tile; SLURM-array mode = per-region blocks assembled by `--from-blocks`). It is **round 2** of this plan after §5 verifies,
  submitted with `SUBMIT_RASTERS=1` once the Euler session's block-emitting sbatch exists.
- **National LiDAR / scene asset** (`asset_array.sbatch`): withdrawn design; never submitted.
- **Cantonal dense clouds (NE/GE/AG fetchers)**: after the identity check passes and the user picks the storage route.

## 5. Verification before I report "done"
1. `squeue` shows the two jobs; logs appear under `/cluster/scratch/$USER/spatial/logs/`.
2. Sidecars: `pull_from_euler.sh` brings `out/sidecars/*.parquet`; locally: 50,722 rows, one per tile, latest-year rule
   matches the local `sidecars.py` self-test rows for Montreux (byte-equal parquet on the overlap).
3. Identity: `identity_check.py` run LOCALLY on the pulled Euler tiles vs the local pilot data — 129 Montreux windows:
   point count, class histogram, voxel count, raster samples equal (the A-vs-A self-test passed 129/129); Rorschach the same
   against a local fetch. PASS → the Euler code path is certified for the spatial inputs; FAIL → nothing further goes to Euler.

## 6. Abort / rollback
`scancel -u jubooz -n sp_sidecars -n sp_identity`; `rm -rf /cluster/scratch/$USER/spatial` (all products of this round);
`rm -rf $HOME/landscape_signatures $HOME/envs/spatial_cpu` to leave no trace. Nothing on the local box changes.

## 7. What this round buys
The per-tile provenance register (the input every later spatial job cites) and the certified identity of the Euler
input path — the two things every subsequent Euler job depends on — without committing any large storage or any
design decision that is still open.
