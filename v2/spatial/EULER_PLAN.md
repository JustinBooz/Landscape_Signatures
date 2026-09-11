# Euler (ETH) for the spatial leg — plan (2026-09-04 13:15, DESIGNED, not executed; revised: field is the artefact, LiDAR streams)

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
| `/cluster/scratch/jubooz` | **2.50 TB soft / 2.70 TB hard; 1 M files soft; files older than 15 days are DELETED without notice, and changing time stamps to avoid the purge is an offence** (`__USAGE_RULES__`) | The whole ~1 TB asset fits on scratch at once, with ≥ 1 TB headroom for rolling raw staging (peak ~50 GB per task) — no need to ship batch-by-batch. File count ~41k COPC + ~41k provenance + transient raw ≪ 1 M. Purge policy: check the scratch retention window; rsync the asset home as soon as it is complete. |
| `/cluster/home/jubooz` | 45 GB soft / 50 GB hard | Holds the CPU conda env (~3–5 GB) and the code checkout; nothing else. |

## 5b. Measured footprint (2026-09-04 12:55, frozen manifest) — and why it does not force a purchase

| quantity | value |
|---|---|
| 1-km tiles holding frames | **38,683** (frames sit in nearly every tile of the country; median 139 frames/tile, 7,274 tiles with < 10) |
| tiles incl. the 3 × 3 neighbourhood every window needs | **50,722** |
| lossless COPC asset at 100 / 116 (measured mean) / 150 MB per tile | **5.1 / 5.9 / 7.6 TB** |
| what we own | 2 TB drive (empty) · Euler scratch 2.7 TB hard · local free: `/` 1.1 TB, DISK_2 0.44 TB |

**Resolution (spatial session, 2026-09-04 13:10; adopted here as the design):** the LiDAR was never the artefact to
keep — **the FIELD is.** Under the adopted window design every tile is touched exactly once (encode its ~22 windows,
pool its scenes, done), so the national LiDAR is a **transient input streamed by region**, and the persisted outputs
are small: 25 m field cells ≈ 32 M × 1,224 fp16 ≈ 80 GB (16 GB at PCA-256), scene reads 7.57 M × 3 radii ≈ 55 GB,
class pools ≈ 75 GB — **≈ 200 GB, on the 2 TB drive with room to spare.** Consequences:

- Buying 8 TB buys nothing the pipeline needs; a coarser thinning cannot go below the W1 voxel (0.32 m) without
  changing the record and would save only ~40 % anyway. Neither is pursued.
- **Streaming scheme (local):** download a ~10 × 10 km block (~100 tiles, ~12 GB, ~2 min at 100 MB/s on the ETH LAN),
  run `encode_windows.py` on it, keep field / reads / provenance, delete the LAZ. GPU-bound at ~5–6 s per tile ⇒
  ~60 4090-hours ⇒ ~1.5–2 days on both cards with the download hidden underneath.
- **Euler's remaining CPU role** (no GPU in any of it): the national 2 m DTM / 0.5 m DSM mosaics per region for
  W3–W4 and the far ladder (those levels never touch LiDAR); density / provenance sidecars per tile; and, if
  wanted, pre-cut window clouds for the dense cantonal sources (NE / GE / AG at 85–135 pts/m², where a 0.16 m
  keep-nearest-centre thinning does bite) shipped as small per-window LAZ. The §1 "national COPC asset on scratch"
  is therefore withdrawn; scratch holds region mosaics and sidecars (hundreds of GB), not the point clouds.
- **The two-tile identity check stays exactly as agreed** (window centres: `euler/windows_2559-1142_W1.csv`, 129
  windows) — it now certifies the Euler-side preprocessing (mosaics, sidecars, pre-cut dense windows) against the
  local path, not a persisted asset.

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

## 7. Data-quality jobs on Euler (user ruling 2026-09-04 15:55: "if our spatial data can be higher quality by using Euler then we need to do that")

| source (best-density rule) | route | status 2026-09-04 | facts measured |
|---|---|---|---|
| **Neuchâtel SITN LiDAR 2022** (registry 120 pts/m²) | static STAC, 3,218 COPC tiles of 500 m, open | **fetcher built + tested** (`euler/fetch_ne.py`, `ne_array.sbatch`, 17 regions): 1 corpus tile = 4 COPC parts in 25 s | covers **815 scene tiles / 143,993 frames** (859 tiles with neighbourhoods); parts 106–539 MB, header density **135–217 pts/m²**, point format 7, classes 2 / 3 / 4 / 5 / 7 / 18 / **31** (custom — mapping needed); raw ≈ 1 TB ⇒ waves on scratch |
| **Aargau AGIS LiDAR 2024** (85 pts/m²) | per-municipality on-demand LAS zip (GET only, no Range; the server builds the archive first; Aarau = 24.6 GB) | **fetcher built + tested** (`euler/fetch_ag.py`, `ag_array.sbatch`, 196 municipalities with frames, ≤3 concurrent): Wiliberg = 872 MB zip in 109 s → 6 km-tile LAZ 1.4 (pf 6), 145.6 M points, classes 1/2/3/6/7/64; **measured density 76 pts/m² (53–114 per tile)**, consistent with the registry's 85 | **196 municipalities / 2,243,914 frames (13.5 %)**; LAS → LAZ on Euler with per-file bounds, class histogram, sha1, and a tile index for 3×3 gathers; class 64 is AGIS-specific (legend unpublished). **Transfer quota (2026-09-05, corrected 22:45): the canton cuts every client at ~9.5 GB per ~20 min (not the proxy: a local no-proxy stream was cut at 9.50 GB; six concurrent Euler tasks broke at ~1 GB each) → archives > 8 GB are streamed at ≤ 4 MB/s (`fetch_ag.py` MAX_RATE); on Euler municipalities > 9.2 GB are DEFERRED (`provenance.json.deferred`) and fetched off-cluster (`_run_ag_local.sh`, 43 municipalities / 783 GB, `out/ag_local_list.txt`); ≤ 9.5 GB ones run on Euler 1-at-a-time at full speed; the large set is walked from BOTH ends — locally smallest-first, on Euler largest-first (`ag_big_array.sbatch`, job 12974184, after the small-set array)** |
| **Geneva SITG LiDAR 2025** (≥100 pts/m²) | only the interactive "extracteur de données"; the SITG open-data ArcGIS group holds no raw point cloud (68 items on "lidar": solar potential, canopy surface models) — checked 2026-09-04 | **not pursued** (user: no manual extraction) → Geneva stays on the swissSURFACE3D floor under the best-AVAILABLE-density rule; recorded like the paid Riviera/Lausanne clouds (route-blocked, not data-blocked) | 1.3 % of frames |
| swissSURFACE3D gen-2 refresh | STAC (already wired) | covered by `sidecars.py` (latest survey per tile); a recurring 24 h job re-queries and re-fetches changed tiles when the streaming pass is repeated | — |
| Bern city 2023 (30 pts/m²) | geoportal order, max 50 ha per order | not pursued unless the order can be scripted | — |

Thinning (spatial contract): none in the raw fetch; 0.16 m keep-nearest-centre only where the source is denser than that
(all NE parts are), applied in the pre-cut step or at read time, recorded per tile. Class schemas are mapped to the
encoder's class groups by the spatial session (NE code 31 open).

## 8. Amendment 2026-09-10 — exhaustive coverage without individual orders (user ruling ~02:00, DECISIONS §8)

**Ruling.** "Coverage is consistent, exhaustive, and doesn't rely on me making individual orders. We likely need high
res data from surrounding countries and to default to the 2 m national cloud if a higher res is not available."

**(1) The Aargau Geodatenshop order is DROPPED.** No per-municipality request to any authority from now on. The 73
municipalities above the API's deliverable size (and the two name variants the API never resolved) fall back to the
national 2 m cloud like any other uncovered ground; 121 municipalities + 9 fetched locally keep their cantonal returns.
`out/ag_geodatenshop_order.md` is retained as a record of the route, not as a task.

**(2) Buffer geometry — what actually needs foreign data, from our own ladder.** The ladder is R_k = 50·2^k m
(k = 0..12) and the source hand-over is measured (EXTENT_NOTES): returns feed the fine levels, the national 2 m DSM
covers L5–L6 at 100 %, DSM/DTM split at L7, GLO-30 beyond. So two different buffers, not one:
- **Point-cloud buffer ≈ 1 km.** Returns are read up to L4 (R = 800 m) plus the field's largest pool radius (100 m):
  a viewpoint within ~0.9 km of the border reads foreign ground with returns. Foreign LiDAR is needed only there.
- **Raster buffer ≈ 10 km.** For L5–L7 discs (1.6–6.4 km) of a border viewpoint the ground beyond the national DSM
  currently falls straight to GLO-30 (30 m). Any foreign 1–5 m DSM/DTM is a strict improvement over that, out to
  ~6.4 km + pool radius, taken to 10 km for margin.
**Corpus at stake (measured on the tile register, 2026-09-10):** 1,072,125 frames (6.47 %) sit in tiles outside CH;
705,461 frames (4.3 %) lie within 2 km of an out-of-CH tile, 3,068,442 (18.5 %) within 10 km, 4,824,090 (29.1 %)
within 15 km. The 1-km point-cloud buffer therefore touches ~4 % of the corpus and the 10-km raster buffer ~19 %.

**(3) Coverage rule (replaces "cantonal where it exists").** Per tile: best available density wins — cantonal /
foreign returns > national 2 m cloud > foreign 1–5 m DSM/DTM > GLO-30 — and **the national 2 m cloud is the
guaranteed fallback for every CH tile**, so no viewpoint is ever without a record. The chosen source, its density and
its licence ride the window's provenance sidecar as covariates, which is what makes source a testable confound rather
than a silent one. Nothing is fetched per request; every source is enumerated by script or it is not used.

**(4) Foreign sources.** Inventory with licence, density, format and whether the source is machine-enumerable:
`v2/spatial/neighbour_lidar_sources.md` (DE Baden-Württemberg + Bavaria, FR IGN LiDAR HD, IT Lombardy / Piedmont /
Aosta / South Tyrol, AT Vorarlberg / Tirol, LI). Portal-only sources are recorded and NOT used, by this ruling.

**(5) Euler scratch against the 09-19 purge (measured 2026-09-10).** Quota 1.73 TB used of 2.50 TB soft / 2.70 TB
hard; `cantonal/` holds 1.6 TB (Aargau 629 GB, Neuchâtel 929 GB), `dsm2_blocks/` 56 GB. Files dated 09-04/05 are
purged from ~09-19/20 and **timestamps must not be touched**. A foreign-source fetch of the 1-km point-cloud buffer
is small (a strip of ~1,900 km² at 10–25 pts/m² ≈ 150–400 GB); the 10-km raster buffer is a few tens of GB at 1–5 m.
Both fit the remaining ~0.8 TB of soft quota only if the cantonal clouds leave scratch first — hence (6).

**(6) Local pull, capacity-adapted (announced before running).** Destination capacity has changed since the ruling:
EXTERNAL_3 has 406 GB free (not 672 GB — the region-SAE codes moved there) and DISK_3 452 GB. Aargau alone is
629 GB, so no single drive holds it. `_pull_cantonal.sh` (running since 2026-09-10) pulls Aargau per tile, fills
DISK_3 to a 30 GB floor and continues on EXTERNAL_3, recording the root of every tile in `out/ag_tile_roots.csv` for
the loader; nothing is deleted on Euler. **Neuchâtel (929 GB) is NOT pulled — it does not fit anywhere and its
source is a static STAC with no rate limit, so re-fetching it is cheaper than storing it** (the 2026-09-05 re-fetch
ruling still governs there). Aargau is pulled instead because its API route is now closed for the large tiles.

### 8.1 Source outcome (inventory 2026-09-10, `v2/spatial/neighbour_lidar_sources.md`) and what the ruling admits

The "no individual orders" rule decides most of the map by itself, because it excludes every source that is ordered
rather than enumerated:
| jurisdiction | returns (point cloud) | admitted? | raster fallback for the 10 km buffer |
|---|---|---|---|
| France (IGN LiDAR HD) | ≥ 10 pts/m², 1 km COPC.LAZ, Etalab 2.0, WFS-enumerable (`data.geopf.fr`, `IGNF_NUAGES-DE-POINTS-LIDAR-HD:dalle`) | **yes — the one high-density enumerable source** | n/a (returns) |
| Liechtenstein | already inside swissSURFACE3D (swisstopo 2024 campaign, released Jan 2026) | **yes — no separate lane, widen the STAC bbox** | n/a |
| Bavaria (LDBV) | ≥ 4 pts/m², 1 km LAZ, CC BY 4.0, Metalink bulk | **yes** (small yield: only the Lake Constance frontage) | open DGM/DOM |
| South Tyrol | Solar Tirol 2013 LAS, CC0, WFS coverage index | **yes, semi-scriptable** | open rasters |
| Baden-Württemberg | ALS_3 ≥ 8 pts/m² but **e-mail order, fee from €60** | **no — excluded by the ruling** | **open DGM/DOM rasters on the portal → these serve the Schaffhausen/Basel/Bodensee frontage** |
| Austria (Tirol, Vorarlberg) | Tirol charges €86/h; Vorarlberg publishes rasters only | **no** | Vorarlberg 50 cm terrain COG, Tirol rasters |
| Italy (Lombardy, Piedmont, Aosta) | PEC request / raster-only / 5 m DTM | **no** | open DTM/DSM (5 m Piedmont, PST-A Aosta) |

Consequence, and it is a good one: **the ruling costs us almost nothing in returns.** The only excluded high-density
cloud is Baden-Württemberg's, and its own portal publishes DGM/DOM rasters that already beat GLO-30 for the raster
buffer, so no viewpoint loses its record — it loses returns it would otherwise have had within ~1 km of that frontage.

**Volume, recomputed on OUR geometry (the inventory's 2–5 TB assumed a 10–20 km strip of returns; our returns buffer
is ~1 km).** Border lengths ≈ FR 572 km, IT 744 km, AT 180 km, DE 347 km, LI 41 km. A 1 km returns strip is therefore
≈ 570 km² against France at ~200 MB/km² ≈ **115 GB**, plus Bavaria's Bodensee frontage and South Tyrol at a few tens
of GB. The 10 km raster buffer is a few tens of GB at 1–5 m. **That fits the remaining Euler soft quota (~0.77 TB)
without touching the cantonal clouds** — but the fetch still runs per region (fetch → encode → delete) rather than as
a bulk store, so scratch never carries more than one region's returns at a time.

## 9. Amendment 2026-09-10 — the national per-viewpoint record as a background build (user ruling ~02:20, DECISIONS §8)

**Ruling.** "Forget the path network extension for now. Can we begin making this dataset in the background?" The path
extension is parked in FUTURE_WORK; the national per-viewpoint spatial record starts as a background build that yields
to every ruled lane.

**Cost, quoted before the first region and MEASURED, not extrapolated.** The unit of work is the WINDOW, not the
scene (features are computed once per window and read per scene, stride R/√2), so the spike's 0.75 s/scene is not the
national rate. Window counts computed on the real viewpoint coordinates (7,189,628 distinct LV95 scene positions from
16,576,564 frames), times per window measured on the seven pilot sites (Utonia, bf16, 4090):

| level | R | stride | windows nationally | s/window | GPU-h (one card) | windows/scene |
|---|---|---|---|---|---|---|
| W1 | 100 m | 71 m | 1,068,214 | 0.99 | 294 | 0.149 |
| W2 | 200 m | 141 m | 576,007 | 2.06 | 330 | 0.080 |
| W3 | 400 m | 283 m | 247,769 | 4.06 | 279 | 0.034 |
| W4 | 800 m | 566 m | 94,046 | 0.70 | 18 | 0.013 |
| **all four** | | | **1,986,036** | | **921 GPU-h** | 0.276 |

**921 GPU-h = 38 card-days on one card, 19 days on two** — against 1,576 GPU-h if scenes were encoded individually,
i.e. the field design pays for itself 1.7× at these radii, and the per-scene equivalent is 0.461 s.

**Encoder for the first national pass: Utonia only, bf16** — the 2026-09-05 ruling ("Utonia nationally now only");
Sonata and Concerto stay a comparison axis on site samples, so a second encoder would multiply the 921 GPU-h with no
national claim attached. bf16 is already what the quoted times were measured in (W2–W3 run above the 375 k fp32 design
cap without OOM in bf16). Batching is NOT assumed in the quote: the rate is dominated by voxels per forward, so
batching can only help the small levels (W4), and any gain will be measured on the first region before it is claimed.

**Order — a complete coarse national layer at every moment (ruling item 2).** 38,687 1-km cells carry scenes
(median 42 scenes/cell, p90 415). The build walks cells **block-stratified round-robin**: Switzerland is cut into
20 × 20 km blocks and one 1-km cell is taken from each block in rotation, so any prefix of the run is spread over the
whole country while consecutive cells still share LiDAR tiles (I/O locality). Within a cell all four levels are
encoded, so a cell is either complete or absent — never half-described. Progress is therefore reported as national
coverage (cells done / 38,687), not as a bounding box.

**Footprint (announced before launching, ruling item 5).** Records: 4 levels × 1,224-d fp16 = 9.6 KiB per viewpoint →
**69 GB for all 7,189,628 viewpoints** on EXTERNAL_3 (406 GB free today), plus provenance (source, density, licence,
clipped fraction, window id, distance to window centre) per record. Buffered tiles are transient: one region's COPC
assets at a time, ≤ ~40 GB, deleted after the region's windows are encoded. Host RAM: the encoder's window budget is
300 k voxels (375 k cap), ~10–14 GB resident per worker; the build takes ONE card at a time through the emptiest-card
picker with the RAM-aware wait and never pre-empts a running lane.

**Sequence.** (1) stage-1 record-format certification battery (a synthetic region with planted geometry: record count
= scene count, provenance fields non-null, source/density match the register, re-running a region is idempotent, a
killed region resumes without duplication); (2) the streaming builder (fetch region → best-density asset per the
09-10 coverage rule → encode_windows on the GPU → persist per-viewpoint records → discard points), resumable per
region; (3) first region only after the battery passes and only on GPU 1 once the e40 chain lands.

### 9.1 Stage 1 built and CERTIFIED (2026-09-11; user ruling 09:45 "Vit-l confirm chain and then spatial build")

`v2/spatial/record_build.py` (orchestrator + record writer; the encoding stays `encode_windows.py`, unchanged and
certified) and `v2/spatial/record_battery.py` (stage-1 certification, **PASS 6/6**, marker sha-pinned over both
files). Real runs REFUSE until the marker is valid and a card is released — `--dry-run` plans and prices only.

**The run order now realises the ruling's own words ("one viewpoint per 1 km cell across the whole country first,
then densify") at WINDOW level, not cell level.** Every window is tagged with its 1-km cell and its rank inside it
(rank 0 = the window serving that cell's most viewpoints); the run is sorted by (rank, 20-km block, seeded jitter).
**Pass 0 therefore puts one window in every inhabited cell in the country**, and each later pass densifies:

| level | pass 0 windows | pass 0 GPU-h | frames covered by pass 0 | full level GPU-h |
|---|---|---|---|---|
| W1 (100 m) | 38,689 | 10.6 | 1,393,686 | 294 |
| W2 (200 m) | 38,708 | 22.1 | 2,511,078 | 330 |
| W3 (400 m) | 38,531 | 43.5 | 4,731,855 | 279 |
| W4 (800 m) | 38,203 | 7.4 | 9,249,400 | 18 |
| **all four** | **154,131** | **83.6** | — | **921** |

So **a complete coarse national record at all four scales costs ~3.5 card-days (83.6 GPU-h), 9 % of the full build**,
and the widest level alone — 7.4 GPU-h, one overnight — already describes 9.2 M of the 16.6 M frames, because an
800 m window serves many viewpoints. The remaining 837 GPU-h is densification that can stop at any point without
leaving a hole in the map.

**Certification arms (all PASS):** completeness (one record per viewpoint per level, none lost or duplicated);
provenance (source_id / density / licence / encoder / cycle / voxel / window id / offset / clipped fraction non-null
on every row and matching what the coverage rule chose); **fallback (a tile with no high-density source is written
with the national 2 m cloud, never dropped — the "no gaps" half of §8)**; idempotence (a finished cell rebuilds
byte-identically); resume (a killed run rebuilds exactly the lost shards, no duplicates); order (pass 0 touches
every inhabited cell exactly once).

**Footprint at launch:** records ≈ 70 GB for all four levels on EXTERNAL_3 (406 GB free); buffered points transient,
one region at a time, deleted after encoding; ~10–14 GB host RAM per worker; one card at a time through the
emptiest-card picker, GPU 1 first, yielding to every ruled lane. Nothing starts until the ViT-L confirm chain lands.
