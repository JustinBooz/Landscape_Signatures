# Euler (ETH) for the spatial leg — plan (2026-09-04, DESIGNED, not executed; share limits filled in)

**Constraint that shapes everything (user, 2026-09-04): the Euler public share is 48 CPU cores, 128 GiB RAM, no
GPUs.** The point-cloud encoders (Utonia / Sonata / Concerto = PTv3 with CUDA sparse-conv + flash-attention; no CPU
path in the vendored code) and SLFM training therefore stay on this machine. What Euler can take is the spatial
leg's **download + CPU half**, which after the window artefact (2026-09-03 17:00) is the actual bottleneck:
the national GPU cost is ~850k window forwards ≈ 60 4090-h ≈ 1 day on two cards; the LiDAR footprint to stream
is ~3 TB (≈ 41k 1-km tiles, mean 116 MB measured on the pilot sites; gen-2 tiles larger).

## 1. Division of labour

| Where | What | Why |
|---|---|---|
| **Euler (CPU, SLURM array)** | Pull every swissSURFACE3D tile for Switzerland from the swisstopo STAC, decompress (`las.zip` → LAZ), drop noise classes 7/18, keep the class schema, and write the **national scene asset**: one COPC (cloud-optimised) LAZ per 1-km tile with the §2.2 LoD thinning baked into the octree (full density near the ground plane the windows read, importance-weighted thinning above the registered tolerance). Persist per-tile provenance (`year`, `cycle_actual`, density, class schema, sha). | 48 cores decompress/thin in parallel while the local 24 cores are busy decoding for the patch stream; the 3 TB staging never touches local disks (root 1.1 TB free, DISK_2 441 G, EXTERNAL_4 filling with patch shards); ETH-internal bandwidth to data.geo.admin.ch. |
| **Transfer, once** | The asset (planning figure ~0.8–1 TB; measure on the first batch) to `DISK_2` (ext4) — `rsync` over the ETH network, resumable. | One copy, resumable, verifiable by sha. |
| **Local GPUs** | `encode_windows.py` reads windows from the COPC asset (random access by octree node, no per-scene tile loading) and runs the forwards: ~1 day on both cards once the patch sweep is done. | Encoders need CUDA; the forwards are small once the I/O half is gone. |
| **Not on Euler** | Encoding, SLFM, SAE fits, MCCA nulls (the local GPU null is 2.4 min/component vs 1.3 h on 24 cores; 48 cores would still be ~40 min). | CPU-only is slower than the local GPUs for everything numeric we still have to do. |

## 2. Euler job design

- **Unit** = one geographic batch of tiles (e.g. a 20 × 20 km block ⇒ ≤ 400 tiles ≈ 45 GB raw) so scratch use stays
  bounded whatever the quota is; ~110 batches cover the country. SLURM array `--array=0-109%K`, `K` = parallel
  batches allowed by the share (fill in after `my_share_info` / `scontrol show partition`).
- **Per batch**: STAC query by bbox (paging, 5 retries, as in `pilot/fetch_pilot_data.py`) → download with resume
  (HEAD size test, `.part` + rename) → per-tile worker pool: decompress (`laspy[lazrs]`), class filter, LoD thinning
  per §2.2, COPC write (PDAL `writers.copc` or `laspy` + `copc` builder), sha + provenance row → delete the raw
  tile → append the batch manifest. Idempotent: a tile whose COPC + provenance exist is skipped, so a killed job
  re-runs cleanly inside the share's wall-clock limit.
- **Resources per task**: 8 cores / 24 GiB (one tile ≈ 15–40 M points; 4 tiles in flight) ⇒ 6 concurrent tasks
  within the 48-core / 128 GiB share. Throughput estimate: LAZ decode ~5–10 M pts/s per core ⇒ the ~700 G national
  points decode in ~1 h of aggregate core time; COPC writing and thinning dominate — budget **4–8 h of wall-clock**
  for the whole country at 6 tasks, plus queue wait. Network: 3 TB at ETH-internal rates is hours, not days.
- **Scratch**: rolling — a batch's raw tiles are deleted as its COPCs land; peak per task ~50 GB; asset accumulates
  to ~1 TB (if the public scratch quota is below that, ship batches as they finish and delete on Euler).
- **Env on Euler**: a plain CPU conda env (python 3.10, laspy[lazrs], pdal or copc-lib, pyarrow, numpy, requests) —
  none of the CUDA stack; built from a small `tools/spatial_cpu.yml` (to write). No model weights needed.

## 3. Rigor conditions (the asset is an instrument input, so it is certified like one)

1. **Identity check before scaling**: build the two pilot tiles (Montreux 2559-1142 + one gen-2 site) on Euler and
   locally; the window clouds cut from both assets must be identical up to the registered LoD tolerance (§12 item
   12: thinning is a computational device, not a change of the record). Only then the national array.
2. **Provenance on every tile**: source id, year, `cycle_actual`, density, class schema, thinning parameters, tool
   versions, sha — the same fields the local loader persists today (`years_used`, `cycle_actual`).
3. **Latest-survey rule per 1-km tile** (adopted 2026-09-03 15:40) applied at fetch time; mixed-year sites recorded.
4. **No new decisions inside the job**: the §2.2 ladder, the 300k-voxel budget and the window stride stay as
   registered; the asset only changes where the points are read from.

## 4. What it buys, honestly

- Removes the download-bound step from the local critical path and the 3 TB staging from local disks; the local
  spatial cost becomes ~1 GPU-day of forwards. Wall-clock for the national asset: about a day on Euler including
  queue, versus days of local download/decode contending with the patch stream.
- It does **not** speed up any GPU work (none available), and it adds one 1 TB transfer and one env to maintain.
- If the local box is on the ETH network and disk is freed instead, the same asset build could run locally in
  ~2–3 days of background CPU; Euler wins on disk and on not fighting the patch decode for cores.

## 5. Share limits (user, 2026-09-04) and what they imply

| Resource | Limit | Consequence for the design |
|---|---|---|
| Compute | 48 cores, 128 GiB, no GPUs; jobs continuous up to **24 h** | 6 tasks × 8 cores fit one job; the array is cut into ≤ 24 h chunks and every task is idempotent, so a chunk that hits the wall simply re-submits and resumes — no batch is lost. National asset ≈ 4–8 h aggregate ⇒ one or two 24 h submissions. |
| `/cluster/scratch/jubooz` | **2.50 TB soft / 2.70 TB hard; 1 M files soft** | The whole ~1 TB asset fits on scratch at once, with ≥ 1 TB headroom for rolling raw staging (peak ~50 GB per task) — no need to ship batch-by-batch. File count ~41k COPC + ~41k provenance + transient raw ≪ 1 M. Purge policy: check the scratch retention window; rsync the asset home as soon as it is complete. |
| `/cluster/home/jubooz` | 45 GB soft / 50 GB hard | Holds the CPU conda env (~3–5 GB) and the code checkout; nothing else. |

## 5b. Measured footprint (2026-09-04 12:55, frozen manifest) — the storage decision it forces

| quantity | value |
|---|---|
| 1-km tiles holding frames | **38,683** (frames sit in nearly every tile of the country; median 139 frames/tile, 7,274 tiles with < 10) |
| tiles incl. the 3 × 3 neighbourhood every window needs | **50,722** |
| lossless COPC asset at 100 / 116 (measured mean) / 150 MB per tile | **5.1 / 5.9 / 7.6 TB** |
| what we own | 2 TB drive (empty) · Euler scratch 2.7 TB hard · local free: `/` 1.1 TB, DISK_2 0.44 TB |

The spatial session's asset contract (lossless preferred; 0.16 m keep-nearest-centre thinning only where the source
is denser than that) saves almost nothing nationally, because gen-1/gen-2 spacing (0.22–0.32 m) is already coarser
than 0.16 m. So a **persisted lossless national asset does not fit on anything we own.** Options for the user:

1. **Transient waves (no new hardware).** Euler builds the asset in ~3 waves of ≤ 2.3 TB (scratch-bounded); each
   wave is rsynced to the 2 TB drive + `/`, the local GPUs encode its windows (~8 h per wave), the wave is deleted.
   Persisted record = embeddings + per-tile provenance + the Euler build recipe (re-buildable, not re-readable).
   Cost: the design's "anything re-renders from the scene asset" promise (§2.5) becomes "anything re-builds it".
2. **Buy ~8 TB** (one HDD; the asset is a cold archive read once per encode pass — the "spinning = image archives
   only" placement rule would need an explicit exception for it). Lossless, persisted, simplest for rigor.
3. **A coarser thinning as a registered deviation** (e.g. 0.3 m keep-nearest-centre ≈ half the W1 voxel): ~2× smaller
   ⇒ ~3 TB — still above the 2 TB drive, and it changes the record. Not recommended.

## 6. Rulings (user, 2026-09-04)

1. **Asset home = the user's empty 2 TB drive** (ext4, mounted by LABEL, connected when the asset is ready; ~1 TB
   asset + headroom). Until then the identity-check tiles live under `v2/spatial/euler/out/` (a few GB).
2. **Wait for the max-extent GPU test** (1.5 h after the patch sweep) — its verdict fixes the ladder parameters the
   thinning bakes in.
3. **GO on the two-tile identity check** (Montreux 2559-1142 gen-1 + one gen-2 site): Euler build vs local build,
   window clouds identical within the registered thinning tolerance, before any national batch.

Sequencing if approved: max-extent test (local, 1.5 h) → two-tile identity build on Euler + local → national array
on Euler (~1 day) → rsync (~hours) → local `encode_windows.py` national pass (~1 GPU-day) → stage-1 battery on the
frozen format. The spatial national record then lands about a week after the patch sweep instead of competing
with it.
