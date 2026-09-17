# v2 CAMPAIGN — CURRENT STATE (the anti-staleness anchor)

## ★ LIVE STATE — 2026-09-15 (Mon) 13:00 (read this block first; everything below is history)

**Mandate (user 2026-08-23): finalize/execute/close out geometry + language + clustering. Deliverable (user 2026-09-11): VALID REGIONS,
each characterised by embeddings, geometry and words. Queue ownership (user 2026-09-13 21:30): the local-axes session runs and records
every lane; the pipeline session keeps the documents and a read-only watch.**

### LANE MAP — 2026-09-15 13:00

| Lane | State | Unit / gate | Next → done when | Where |
|---|---|---|---|---|
| **Clustering confirm chain** (4 backbones) | **COMPLETE: 0 candidate signatures on every backbone — 7B 0/324 · AIM 0/422 · V-JEPA2 0/392 · ViT-L 0/297 (09-12 14:27)** | — | closed | RESULTS §5 |
| **Geometry battery** (4 backbones) | COMPLETE (ViT-L 09-10 20:04): continuum, folded, ID 12–22 | — | closed | RESULTS §2 |
| **Axes** (F3 35 · FD 76 · FDt 67 · local axes · extent · full term vectors) | **COMPLETE 09-14 09:30** (environment-axes lane closed) | — | names await approval | RESULTS §3–3f |
| **Content regions** (s44–s52; the deliverable) | fine map = **45 FD persistent lineages (fixed key, adopted 09-17)**, coarse = F3 K 12; 41 profiles on the enlarged captions; backfill (atoms, extent, local axes, registration) DONE; STL discovery DONE | (molmo2 lane stopped 16:08; was `captions-fd-atoms-molmo2-r2`) (GPU 1, ≈ 02:00 09-16) → `fd-closeout-chain` (local-axes) | terms → lineage-atom names → final profiles → RESULTS §10 closed | RESULTS §10–11 |
| **Dictionaries → convergence** (NEW 09-15 16:20, `v2/sae_fit_to_convergence_prereg.md`) | **RUNNING**: region primary CONVERGED under patience 2 (seeds at e110 / e100 / e120, FVU 0.1218 / 0.1226 / 0.1211); **real cooldowns running since 09-17 12:54** (the first ones trained at full rate — F18); then the chain (≈ 18 Sep) · 7B scene (`sae-scene-conv-7b-s0/-s1/-s2`, one seed per unit on GPU 0): seed 0 reached a single sub-threshold gain at e55 (FVU 0.1714) and resumes under patience 2; seeds 1/2 at e35 (0.1748 / 0.1746); then the cooldown and the corpus encode at the cooled endpoint | gate 45 G / 40 G | region: chain tail (codes → link → consensus → reg. 3) automatic; scene 7B: corpus encode at the end → then ViT-L, AIM, V-JEPA2 scene | RESULTS §8/§8b |
| **Language** (captions 4 families; SAE matches; DINO.txt bridge + atom pass; zone concepts) | caption stores: main 55,971 · targeted atoms 69,965 · lineages 10,281 · lineage atoms 238,372 gemma4 done, **molmo2 STOPPED 09-15 16:08 at the user's ruling (resumable; re-selected on the converged 7B dictionary)**; FD close-out waiter stopped | — | resumes after the 7B scene dictionary converges | RESULTS §4 |
| **Element naming** (source 2 = DINO.txt split-half validation, s37b; source 3 = region-crop captions, s37c, `v2/region_crop_captions_prereg.md`; name precision s37d; activation-seeded segmentation DESIGNED `v2/activation_seeded_segmentation_prereg.md`, runs after the dictionaries cool and the caption lanes close) | s37b DONE 16:39 on e40: **13,579 / 32,693 atoms validated; core 93.5 % / 95.2 %** (RESULTS §8c; re-runs on conv) · s37c preparation DONE 21:48 on DISK_1: 2,071 core atoms, **205,387 crops on disk** (126 missing) from 99,851 frames, 200/200 crops byte-exact on re-derivation; region-index convention verified (sky atoms mean row 1.6 of 8, dashboard atoms 6.9); visual QC (`region_crops/qc_montages/`): concrete-wall and piste-pole atoms 16/16 crops show the element, the waterfall and tunnel atoms only partly — their aligned tokens carry scene context, which is exactly what the crop captions will separate | `s37b-validation` 40 G · `region-crops` 40 G | caption lanes + statistic on the CONVERGED region core | RESULTS §8c |
| **Patch stream → region axes / SAEs / terms** | COMPLETE (40-epoch dictionaries, terms, fill-free agreement) | — | — | RESULTS §7–8c |
| **Spatial leg** | pilot · national register · 2-m DSM · far-level node grid DONE; **streaming builder certified 09-15 12:03; pass 0 (W4) STOPPED 20:35 at cell 21,000 / 38,687 (resumable per cell; was paused 16:27 at the user's word, then stopped to free 11.6 GB on GPU 0 after the 7B seed-1 fit ran out of memory on the shared 4090)** | `spatial-record-w4` (20 G) → `spatial-lever-waiter` | pass 0 ≈ 19:40 → seven-site lever test → finer windows need the fetch path | RESULTS §6, `v2/spatial/` |
| **Partition & atlas** (NEW 09-16: user "get rid of the 1 km convention entirely" 12:05 / "go ahead, keep the 1-km squares on disk" 12:30; atlas strategy 11:50) | adaptive equal-count partition REGISTERED 12:15 (40,594 cells, min 200 frames, floor 12.5 m; `v2/partition/`, battery PASS) + geometry primitives certified; **content regions re-running on the partition** (`regions-partition`, CPU: s39 units done → s44 F3 regions at 150/200 nulls → FD next; 1-km roots untouched as the comparison layer); atlas figures P1 · D1 (from code inventories) · A1 axis maps · A2 regions · T1 vocabulary · C1 capture · S1 spatial delivered; interactive site served at 127.0.0.1:8765 | `regions-partition` (40 G, CPU) · `atlas-cell-samples` (thumbnails 146k/162k) · `atlas-site` | A2 on the partition when F3/FD regions land → s45/s46/s47/s49 + s39 regional atoms ported to the partition → atom sheets ONLY on the converged dictionaries (16:20 rule) | `v2/partition/`, `v2/atlas/{figures,layers,site,inventory}`, `outputs_v2_7b/{regional_atoms_P,content_regions_P}`, `v2/ATLAS_DESIGN.md`, RESULTS §5b + §6 |
| **Element Atlas** (capstone consumer) | code + battery PASS; registration names the FD lineages as the primary frame (09-12) | not launched | assemble only after BOTH dictionaries have converged and the two-witness names exist (sequencing audit 09-15 16:20) | `config/element_atlas_registration.yaml` |
| **Ops** | rebooted 09-15 09:57; DISK_2/DISK_3 remounted; DISK_1 mounted by the user 09-15 14:59; region convergence dirs moved to DISK_1 22:25 (`/media/jubooz/DISK_1/v2_region_sae_conv`, symlinked; user: "store it where it fits"); the 7B scene convergence files stay in `outputs_v2_7b/interrogation/` (stem-named files, ≤ 25 GB; a per-file symlink would be replaced by the checkpoint writer); root 114 G free | — | — | — |

Volumes (avail, 09-16 11:40, after the tier-1/2 deletions): root 269 G · DISK_1 510G · DISK_2 105G · DISK_3 94G · EXTERNAL_3 691G · EXTERNAL_4 92G · Data_1 844G · Data_2 0.

Dated state, one line each:
- **2026-09-17 14:50 ADOPTED: the fixed-key FD map (45 lineages, 97.5 % coverage)** replaces the 41-lineage map (user ruling); superseded-key outputs archived; five UGC-heavy lineages badged as failing split-half; downstream rebuilds (lineage atoms, profiles, caption selections, atlas registration) queue behind the converged dictionary.
- **2026-09-17 14:15 F19 impact measured:** fixed-key FD chain → 45 lineages / 97.5 % coverage (adopted 41 / 94.2 %); partition unchanged; 5 adopted lineages (10, 13, 19, 20, 36; UGC-heavy) lose their split-half verdict. **Awaiting the user's ruling** (adopt the fixed-key run or keep the 41 with the caveat). Random-dictionary baseline for the name validation running; buffered STL hold-out running; cooldowns running (7B seed 2 cooling at 3.3e-4 since 14:01).
- **2026-09-17 13:00 F18 + decisions 1/2/3:** the certified trainer ignored the resume learning rate (every "cooldown" ran at full rate — verified in the checkpoints); fixed, batteries re-PASS, four fit units relaunched 12:54 with real cooldowns (region ≈ 11 GPU h, 7B ≈ 12 GPU h). Seed derivation registered (`v2/native_decomposition_seeds_prereg.md`, native decomposition + SAM 3, staged, corpus pass on the user's go). Naming fixes before the caption lanes: shared word-level rule, rank-ordered leaders, second contrast set (batteries PASS), random-dictionary baseline running on CPU. Review material in `v2/review_2026-09-17/`; the rest parked in FUTURE_WORK §0b.
- **2026-09-17 10:30 UGC robustness + close-up shares DONE (user: "run all three measurements"):** regions without Flickr/Commons reproduce 33/41 lineages (94.8 % of lineage cells); the 8 failures are the roadless high-alpine lineages whose draw is 65–94 % UGC. Close-up subjects: 6 % of Flickr/Commons captions vs ≤ 1.4 % street-level. Name-precision instrument (s37d) battery PASS, runs when the crop captions land. RESULTS §10.
- **2026-09-11 17:16 ViT-L arm on the 40-epoch dictionary DONE (rc 0) and NAMED — the finding is now reproduced across three
  dictionaries (RESULTS §3f).** seed_stable 74 → 717 → 1,114 across e2/e20/e40, and zone-specific region atoms on the joint zones stay
  4 → 7 → 4 of 32,768 against 414 for the 7B scene atoms; element-level specificity is **biogeographic (557 atoms)** far more than
  cantonal (32) or zonal (4). Motifs rise with dictionary quality (12,765 / 1,626 / 49). Naming published only for the reproducible core
  (1,418 rows over 903 atoms, 284 capture-suspect badged) on the re-scored vocabulary (125,936 frames / 13,460 terms, provenance in the
  report): *glacial · proglacial · glacial retreat* and *cairn · rock formation* in the top altitude band, *young crop · vegetable ·
  active agriculture* in a biogeoregion, with channel A agreeing on content in different words (*ice · glacier*; *flower · wildflower*).
- **2026-09-14 09:30 — FULL TERM VECTORS DONE FOR ALL THREE FRAMES; ENVIRONMENT-AXES LANE CLOSED.** FD channel A re-run
  (full vectors) + channel B on CPU (GPU 0 is gemma4's); whole-vocabulary captions–regions agreement FD 0.24 (F3 0.26,
  FDt 0.22; FDt captions–direction 0.19, regions–direction 0.50). Note: the vocabulary was re-scored by the patch
  session (11,571 → 13,460 terms, 125,936 caption frames) between the F3/FDt runs and the FD run; every sheet records
  its own vocabulary sha, and the builder no longer assumes the current `vocabulary.parquet` (a length-mismatch failure
  at 09:16 was that). `env_axes/term_sheets/` is the deliverable; RESULTS §3f.
- **2026-09-14 03:30 — ATOM CAPTION PASS RUNNING ON BOTH CARDS.** Re-extraction to EXTERNAL_4 done 03:18 (238,372/240,819;
  2,447 missing = the unresolved expansion tar, as before); identity PASS (median 0.998, min 0.973, identical to the
  original store); molmo2 lane captioning on GPU 1 (1.33 frames/s ⇒ ~50 h) with a stall alarm; **gemma4 lane launched in
  parallel on GPU 0** (`captions-fd-atoms5-gemma4`, idle card) so the two families finish together (~2 days instead of 4).
  Store `targeted/fd_atoms/`; then the terms cache and the s39 lineage-atom naming re-run.
- **2026-09-13 23:03 — NATIONAL FAR-LEVEL NODE GRID DONE (rc 0, 72 min on GPU 0):** 2,824 nodes × L5–L13 (R 12.8 → 409.6 km),
  Utonia, cycle 2024, bf16, 300k-voxel budget; nine per-level files `v2/spatial/embed/utonia_national_c2024_L{5..13}_r*_national_nodes_amp.npz`
  (~27.5 MB each; L13 voxel 1,325 m, ~300k voxels/node, 0.14 s/node). This is the complete coarse spatial record at the far
  levels for every inhabited 4-km cell — the first national spatial artifact. Caption pass: strict re-extraction of
  240,819 images to EXTERNAL_4 in progress; FD full terms running.
- **2026-09-13 21:46 — MOVING (user: "we just need to get moving"; cannot replug EXTERNAL_3).** (1) Atom caption pass
  unblocked without the drive: stuck vLLM + client killed (client left as a zombie on the hung exFAT threads), image store
  repointed to `/media/jubooz/EXTERNAL_4/caption_targeted_fd_atoms_images` (ext4), extract / identity artifacts renamed
  `*_EXTERNAL3_hung_2026-09-13.*`, pass relaunched as `captions-fd-atoms5` (40 G; extract → identity → molmo2 on GPU 1 →
  gemma4 on GPU 0 → terms). (2) The approved national far-level node grid launched on GPU 0 (`spatial-node-grid`, 20 G;
  `v2/spatial/_run_national_node_grid.sh`: 2,824 nodes, L5–L13, Utonia, ~1.5 GPU-h, per-level npz resumable). (3) FD full
  term vectors queued (`env-axes-full-terms4`). EXTERNAL_3 stays hung until a replug; nothing else reads it.
- **2026-09-13 22:10 — SPATIAL LANE HANDED OVER (spatial session → local-axes): nothing in flight**, nothing on EXTERNAL_3
  (rasters on DISK_2, extent-test outputs under `v2/spatial/{field,embed}`). Three items wait on the user: (1) the 1.5 GPU-h
  far-level node grid (`encode_ladder.py --nodes euler/national_nodes_4km.csv --levels 5,…,13`, 2,824 nodes) on an idle card;
  (2) the two quality levers for the 5-GPU-day budget (near-field voxel at cloud spacing; stride R/2) → a seven-site re-test
  (~2 GPU-h) before adoption; (3) design-draft ownership (DECISIONS §8 vs the edit instruction). Euler: NE complete on
  scratch (purge ≈ 09-19), AG partial + a Geodatenshop order for the user to place.
- **2026-09-13 21:50 — TAKEOVER (user: "take over all of the current tasks on this computer") + EXTERNAL_3 HUNG.** Session
  local-axes now runs and records every lane; peer sessions asked to report in-flight work and launch nothing (messages to
  patch / Euler did not deliver at 21:45 — retry pending). Inventory at 21:32: one active unit, `captions-fd-atoms4` (the
  lineage ATOM caption pass, 240,819 frames, molmo2 via vLLM on GPU 1), **stalled since 09-12 22:07** — 0 requests to vLLM
  since, 0 captions written; its client threads sit in `exfat_lookup` / `folio_wait_bit_common`: **EXTERNAL_3 (exFAT USB SSD,
  the pass's image store) is a hung mount** (`ls` times out; mount still listed). Failed units on record: s36-refit-e20/e40,
  s47-profiles-fd, s51-stl-probe (all superseded by later successful runs per the dated lines), captions-fd-atoms3 (rc 1 →
  atoms4), env-axes-full-terms3 (oom-kill 09-09 during FD's channel-A recompute → relaunched 21:40 as env-axes-full-terms4,
  45 G). GPUs idle apart from the idle vLLM engine (20.7 GB on GPU 1). User pushed: physical replug of EXTERNAL_3, or OK to
  re-extract the atom image store to DISK_3 (94 G free).
- **2026-09-17 11:05 — ATLAS A3 (persistent lineages on the partition, F3 · FD · RAW) DELIVERED + site lineage layers.**
  FD: 32 lineages, 95 % of cells assigned (plateau, Jura, pre-Alps, Ticino, Graubünden / Engadin, Bernese Oberland, the
  Zürich / Aargau urban lineages); legend = rungs spanned, finest rung, cells, elevation, majority canton / biogeoregion.
  Fits still hold both cards; the lever remainder waits.
- **2026-09-17 03:15 — s49 ALL-ROUTES RUN DONE (rc 0): persistent lineages F3 32 · FD 32 · RAW 37 on the partition; STL
  check unchanged; PERMANOVA on atoms deferred.** The partition re-run of the region chain is complete except the
  atom-dependent parts (s39 regional atoms, s47 profiles, the STL PERMANOVA) and s46 (GPU), which wait for the
  converged dictionaries and the cards. Nothing of this session is on a GPU; the lever remainder waits for an empty 4090.
- **2026-09-17 02:40 — RAW ROUTE ON THE PARTITION DONE (rc 0): all three content-region routes now exist on the partition**
  (RAW working rung 32; split-half ARI 0.63–0.71 at K 8–16 vs 0.46–0.54 on 1 km). A2 RAW rendered; site re-exported
  with the RAW region layers; the all-frames s49 (lineages over F3 + FD + RAW, STL check) runs now.
- **2026-09-17 00:50 — s49 ON THE PARTITION DONE (rc 0): STL check reproduces the 1-km reading** (cell probe FD 0.60 /
  RAW 0.60 / F3 0.48 vs 0.60 / 0.61 / 0.44; typology lines z 25.5 vs 28.1); PERMANOVA on the atom composition deferred
  until the partition regional atoms exist (converged dictionary). RAW regions at 75/200 nulls (~02:50). RESULTS §5c.
- **2026-09-16 23:05 — s45 ON THE PARTITION DONE (F3, rc 0) + s49 persist DONE; STL check running; RAW frame running.**
  Boundaries: altitude lines visible (z 69), s44 region lines (z 167), canton / zone / biogeoregion lines below the
  null — identical reading to 1 km; boundary axes led by snow/ski vs canopy (0.20). Subspaces: long-range (18 axes,
  rung 32) carry the regions, short-range (17, rung 6) do not. Persistent lineages: F3 32 (23 over ≥ 2 rungs, coverage
  0.98), FD 32 (25, coverage 0.95) vs 41 FD lineages on 1 km. RESULTS §5c updated.
- **2026-09-16 22:35 — FD CONTENT REGIONS ON THE PARTITION DONE (chain END rc 0); s49 starts.** Working rung 32 (64 on
  1 km); split-half ARI 0.67–0.75 at K 6–16 (1 km: 0.61–0.72), ViT-L agreement 0.82 at K 16 (0.53); fewer regions pass
  sharper-than-smooth at K ≤ 12 (5/12 vs 9/12). RESULTS §5c updated; A2 FD K 12 / K 32 rendered; site re-exported
  with the FD region layers. s45 short-range subspace + types still running; s49 persist + stl launched by its waiter.
- **2026-09-16 19:40 — CELL SAMPLE THUMBNAILS DONE (6.6 h, 2,023 tars header-scanned): 161,875 / 162,376 thumbnails
  (501 members unresolved), every one of the 40,594 cells has its source-stratified 4-frame sample; site re-exported —
  the cell panel now shows the frames (`site/data/cells/<id>.json`, thumbs 320 px, gitignored bulk).**
- **2026-09-16 19:10 — s45 PORTED + LAUNCHED ON THE PARTITION (`s45-partition`, CPU, F3: boundaries → long/short-range
  subspaces → place types), FD regions at 25/200 nulls (71 s each → ~22:30).** s45's four lattice calls (contiguity,
  variograms, GRF null, first-order adjacency) now go through the units interface via `S44.make_units`; practical
  ranges reported in km. s49 (lineages + STL cell probe) follows once FD regions land; s46 (probe, GPU) and s47
  (profiles, atoms) wait for the cards and the converged dictionaries.
- **2026-09-16 18:30 — F3 CONTENT REGIONS ON THE PARTITION DONE (4.4 h of nulls); FD running.** 40,594 cells, working
  rung 16. Against the 1-km comparison layer the coarse regionalisation is more reproducible (K 6: split-half ARI 0.66
  vs 0.42, cross-backbone 0.71/0.71 vs 0.60/0.58, 95 % vs 73 % of cells in valid regions; K 12: 7/12 valid covering
  83 % vs 10/12 covering 73 %, cross-backbone 0.77/0.77 vs 0.69/0.58). RESULTS §5c holds the ladder; A2 rendered on
  the partition at K 12 and 16 and sent. FD regions next (~2 h with the threaded FFT).
- **2026-09-16 17:30 — SPATIAL PAUSED AT THE USER'S WORD (17:25 "Pause spatial and proceed on gpu1", via the pipeline
  session): `spatial-lever-w1` stopped mid site 7 (arm B of 2623-1096; 6 sites + arm A of the 7th on disk, resumable per
  arm file); GPU 1 → `s36-refit-conv` (~10 h), GPU 0 → the 7B scene seeds. No GPU work from this session until those
  finish; a waiter resumes the lever remainder (arms B/AB of site 7 + the field analyses + summary, ~1 h) on the 4090
  only when no dictionary-fit unit runs and the card is empty. CPU lanes (regions on the partition, thumbnails, site)
  continue. Peer note received: the 40-epoch region codes and 20-epoch 7B scene codes were deleted today (superseded);
  no atlas layer reads them; atom layers wait for the COOLED markers.
- **2026-09-16 13:55 — REGIONS CHAIN RESTARTED: GRF null lattice fixed at 150 m.** The null draws had run 36 min without
  reaching 25/200: the units module keyed the simulation lattice on the SMALLEST fitted range and one axis sat at the
  100 m floor → a 50 m national lattice (132 M-point FFT per axis per draw, ~30 h). Now a fixed 150 m lattice (finer
  than the median 256 m cell; correlation distortion ≤ 8 % below the lattice at the median 1.9 km range; nugget per
  cell) — battery re-PASS (planted 4 km range refit 3.6 km). Fields kept; regions F3 restart (~2 h), then FD.
- **2026-09-16 13:40 — ATLAS S1 (spatial leg on the partition) DELIVERED; image ↔ 3-D agreement measured.** The W4 pass-0
  record (3.71 M viewpoints) aggregated per partition cell in 28 min → 33,402 cells with ≥ 5 reads; PC1–3 explain
  0.237 / 0.125 / 0.080; RGB map + viewpoint counts + the image-axis agreement table: axis 2: ρ(PC1,2,3) = -0.09 / -0.17 / +0.60; axis 4: ρ(PC1,2,3) = -0.30 / +0.46 / -0.06; axis 1: ρ(PC1,2,3) = -0.39 / +0.19 / -0.04; axis 7: ρ(PC1,2,3) = -0.20 / +0.38 / -0.24; axis 6: ρ(PC1,2,3) = +0.37 / -0.29 / +0.04; axis 24: ρ(PC1,2,3) = -0.31 / +0.06 / +0.06. Registered in RESULTS §6.
- **2026-09-16 13:10 — ATLAS C1 (capture composition per partition cell) DELIVERED + site layers.** `build_capture_layer.py`
  (6 s over the manifest): frames per source, dominant source + share, source entropy, image-type mix per cell
  (`layers/capture_cells.parquet`; no capture-month column found in the manifest under the usual names — month coverage
  pending). Figure `C1_capture.png` (internal: sources named; public build drops it); site gains four capture layers
  (dominant source categorical, share, entropy, number of sources).
- **2026-09-16 13:06 — ATLAS T1 (vocabulary map) + A2 (region map, comparison layer) DELIVERED.** T1: s38c term
  coordinates of FDt (8,252 legible of 11,571 terms) laid out by UMAP (viewing only), colour = the 8 s38c term clusters,
  hollow = capture-nuisance terms, labels = each cluster's most legible terms verbatim (`T1_FDt_terms.png`). A2: the F3
  K 12 regions on the 1-km comparison layer (10/12 valid, failed tests named, extreme-axis terms verbatim, validity
  ladder) — `atlas_regions.py --root content_regions_P` renders the partition version when the chain lands.
- **2026-09-16 13:05 — INTERACTIVE ATLAS SCAFFOLD UP (`v2/atlas/site/`, served locally at http://127.0.0.1:8765 by the
  `atlas-site` unit).** Plain JS + static data (`export_site_data.py`: cells.json, squares.i32, axis_{F3,FD}.f32/json,
  per-cell JSON with thumbnails when extracted): canvas map of the partition with pan/zoom, layer switcher (cell
  size, frames per cell, every F3 / FD axis with its verbatim pole terms and s38 badges in the legend), click a cell →
  panel with its strongest axis means and its source-stratified sample frames. Cell samples: 162,376 frames (4 per
  cell) being extracted from 2,023 tars through `corpus_tars.open_tar` (`atlas-cell-samples`, thumbnails 320 px under
  `site/data/thumbs/`, gitignored). Region layers join when the partition regions chain lands.
- **2026-09-16 13:00 — ATLAS A1 DELIVERED: every environment axis as a map on the partition.** Layer built in 9.5 min
  (all 16,576,564 frames projected on F3 35 + FD 76 axes, aggregated per partition cell: `v2/atlas/layers/
  axis_cells_{F3,FD}.parquet` with mean, sd, n per cell). Figures `A1_F3_axes.png` (35 panels), `A1_FD_axes.png` (76),
  single-axis pages with Zürich / Genève insets at 10 m (`A1_F3_axis{0,1,2}.png`); titles = channel-A pole terms
  verbatim, badge strip = extent badge + range + capture / seasonal / source-bound flags from s38; cells under 50
  frames blank. Rendering = one raster lookup per pixel via the partition (cached). Sent to the user.
- **2026-09-16 12:52 — CONTENT REGIONS ON THE PARTITION LAUNCHED (`regions-partition`, 40 G gate) + ATLAS AXIS LAYER
  STREAMING.** Port: `PLACE_UNITS=partition` makes `s39.build_units` bind frames to the registered partition cells
  (gx/gy = centroid metres, centroid blocks; root `regional_atoms_P`) and `s44` run its unchanged algorithm through the
  units interface (`units.contiguity(3)` / `(1)`, `units.variograms` in metres, `units.grf_draw` on a 50–250 m lattice
  sampled at centroids; `LatticeUnits` = the old behaviour; root `content_regions_P`). s39 battery re-PASS (marker
  re-pinned); the driver re-runs the s44 battery first, then units → fields → regions for F3 and FD. 1-km roots
  untouched. Atlas: `build_axis_layers.py` streams all 16.6 M frames through the F3 (35) and FD (76) axes and
  aggregates per partition cell (`v2/atlas/layers/axis_cells_<frame>.parquet`, ~10 min); `atlas_axes.py` renders A1
  (one map per axis, channel-A pole terms verbatim as titles, s38 badges + extent as a strip) next.
- **2026-09-16 12:42 — ATLAS D1 PROCESS GRAPH REGENERATED FROM THE CODE (user: the hand-drawn version "missing all of
  the models and most of the processes and tests").** Two code surveys → `v2/atlas/inventory/steps.md` (230 step modules
  incl. ingestion, extraction, s01–s52, interrogation, element atlas, gates/dedup, and the spatial + partition modules
  added from their docstrings; each with purpose / inputs / outputs / tests / marker) and `inventory/models.md` (28
  models in 8 groups + 21 data sources). `atlas_process.py` builds the graph from them (edges = declared inputs naming
  a step or one of its artifacts, model consumers, the PIPELINE_FLOW edges, marker checkers): **336 nodes, 493
  edges**; outputs `figures/D1_process.html` (standalone pan/zoom SVG, hover = full record, click = edges), a print
  overview and 13 per-section pages, `process_graph.json`. Known gaps: 22 helper/test scripts have no resolvable
  edge (listed by the builder); models without a v2 consumer are v1-only or registry-only (correct). Inventories are
  drafts from the code, for the user's check.
- **2026-09-16 12:30 — PARTITION GEOMETRY PRIMITIVES CERTIFIED (`v2/partition/units.py`, battery PASS) + 1-km USAGE SURVEY.**
  Survey (all of s38/s39/s44–s49/s34/legc): the whole s44→s49 chain binds frames to cells ONCE (`s39.build_units`,
  cell_m from `element_atlas_registration.yaml`; one literal 1000.0 in s47), then every spatial primitive assumes the
  integer 1-km lattice — Chebyshev contiguity (s44 DILATE 3), variogram lags in cells, GRF null by circulant embedding
  on the lattice, torus shifts of class maps (ea_common.TorusNull), uniform-window Gi* hotspots (s39 win 5), 5/10-km
  blocks by index division (s46, s49, s47 shift_cells). s38 and s34 use their own 100 m / 500 m / 2 km lattices, not
  1 km. `PartitionUnits` replaces them on the partition: exact shared-edge / shared-corner adjacency between squares
  of any size (quadtree ancestor lookup; brute-force check 0 mismatches), (A+I)^k contiguity, metre-based variograms
  on centroids, GRF null simulated on a 50–250 m lattice and sampled at centroids (planted 4 km range refit 3.6 km),
  torus shifts by re-binning, distance-band Gi* weights, centroid blocks; `LatticeUnits` keeps the 1-km behaviour
  behind the same interface. Registered partition: one connected component, median degree 7, 94,233 squares.
  NEXT: port s39 build_units → s44 → s45/s46/s47/s49 behind a `--units partition` switch writing to `*_P` output
  roots (1-km roots untouched = comparison layer); atlas axis maps proceed on the partition from frame-level scores.
- **2026-09-16 12:15 — ADAPTIVE PLACE PARTITION BUILT + REGISTERED (`v2/partition/`, battery PASS)** per the 12:05 / 12:30
  rulings (no 1-km convention anywhere; 1-km products kept on disk as the comparison layer). Quadtree over LV95, minimum
  200 frames, split at 400, floor 12.5 m (leaf 16 m), children below the minimum merged into their densest sibling (a
  split whose densest child is below the minimum is undone): **40,594 cells over all 16,576,564 frames; frames per
  cell median 376 (p10 229, p90 632, max 9,442 in one 16 m hotspot), 0 cells under the minimum.**
  Sizes: 16 m: 2,595 cells / 7.5 %; 32 m: 2,845 cells / 7.2 %; 64 m: 4,999 cells / 12.3 %; 128 m: 6,096 cells / 15.1 %; 256 m: 6,312 cells / 15.7 %; 512 m: 7,597 cells / 18.8 %; 1024 m: 8,650 cells / 20.3 %; 2048 m: 1,263 cells / 2.8 %; 4096 m: 205 cells / 0.4 %; 8192 m: 28 cells / 0.1 %; 16384 m: 4 cells / 0.0 %. Stability: rebuilt on a 50 % frame subsample the partition agrees with the full one at adjusted
  Rand 0.653 (ids change where a leaf changes depth). Outputs: `cells.parquet` (id, level, size, count, members, bbox,
  centroid, area), `frame_cell.npy` (cell per canonical frame row), `meta.json`, `battery.json`, marker. First run had
  an operator-precedence bug in the parent key (siblings grouped wrongly → half the cells under the minimum); fixed.
  NEXT: consumers (s44–s46 regions + PERMANOVA, s39 regional atoms, s38 extent) take the partition; atlas scaffold.
- **2026-09-16 11:45 — W4 PASS 0 DONE (rc 0) → LEVER RE-TEST RUNNING ON GPU 1.** The first national stage-1 spatial
  record at the far field level: **38,687 1-km cells (one densest window each), 3,705,191 viewpoint rows, 1,224-d fp16
  + provenance, 41 GB in `EXTERNAL_3/v2_spatial/records/level_W4/cell_<cell>.parquet`** (+ `.reads.parquet` sidecars
  with n25/n50/n100 and the cell's window count; median 3,044 voxels per 100 m read, 5 windows per cell), 0 skipped
  windows, 0 empty reads in a 1-in-200 sample. Two halves: 5090 09-15 12:13–16:27 (21,000 cells, 0.72 s/cell) and 4090
  09-16 06:55–11:39 (17,602 cells, 0.96 s/cell beside the region scorer), both in env spatial3d_cu128, both identity-
  certified; the `code_sha1` column differs between halves (0362… / 4a98…) only because `encode_windows.py` gained the
  optional `--stride-div` flag between them — same instrument. Registered in RESULTS §6. Lever re-test launched 11:44
  on the idle 4090 (`spatial-lever-w1`, env cu128, arms base/A/B/AB × 7 sites, ~4 GPU-h) — GPU 0 stays with the seeds.
- **2026-09-16 06:56 — THE SPATIAL ENV IS THE INSTRUMENT, NOT THE CARD: `spatial3d` (torch 2.5 cu124) FAILS IDENTITY,
  `spatial3d_cu128` PASSES ON BOTH CARDS.** First resume on the 4090 used the card's env `spatial3d`: structure differed
  on 38,330 / 38,385 reads (voxel counts), pooled cos vs the cu128 references 0.8417 / p05 0.7152 — while matching the
  2026-09-04 files (made in spatial3d) at 0.93–0.97. Relaunched in `spatial3d_cu128` on the same 4090: pooled 0.9793 /
  0.9572, identical to the 5090 run → PASS 06:54; pass 0 continues on GPU 1 in cu128. Consequences: (1) every spatial
  driver now pins `ENV=${ENV:-spatial3d_cu128}` for both cards; (2) the 09-04 extent tests, the seven W1 FIELD_NOTES
  and the stage-0 spike files are spatial3d-era measurements — the lever re-test re-encodes its baseline in cu128
  (arm `base`, tag `_lvbase`) and compares arms against that, not the 09-04 files; (3) the national node grid
  (09-13, cu128) and pass 0 are one instrument.
- **2026-09-16 06:50 — PASS 0 RESUMED ON GPU 1** (`spatial-record-w4-r2`, 20 G gate, `GPU=1` → env spatial3d). The
  region dictionary converged 06:29 and the 4090 dropped to the region scorer (4 GB, 44 %); the 7B seeds keep the 5090.
  Pass 0 (17,687 cells left, ~3.5 h at the 5090 rate; the 4090 shared with the scorer will be slower) resumes per cell;
  the identity arm re-runs first on the 4090 (marker pins the code). The lever re-test stays queued behind the fits
  (`spatial-lever-waiter`: no pass-0 unit, no fit unit, no vLLM, GPU 0 < 8 GB). If the pipeline session needs the 4090
  for the user's chain, SIGSTOP/stop the unit as before — it resumes per cell.
- **2026-09-15 22:42 — spatial lane: still queued; the fits it waits on are now open-ended** (user 22:20 "until
  convergence": epoch caps removed on the 7B scene seeds and the region refit, both cards at ~100 %). Pass 0 (17,687
  cells left, ~3.5 h) and the lever re-test resume through `spatial-resume-waiter` the moment those units end and the
  5090 is free; no ETA until the curves stop.
- **2026-09-15 20:45 — PASS 0 STOPPED BY THE PIPELINE SESSION 20:32 (user: free GPU 0 for the 7B seed that OOMed on
  the shared 4090); LEVER TEST WITHDRAWN BEFORE START; SPATIAL LANE RE-QUEUED BEHIND THE FITS.** Pass 0 rests at
  21,000 / 38,687 cells (1.80 M rows, 42,170 shard files, resumable per cell). My lever waiter had fired on the freed
  card at 20:33 (queued in the gate, never started) — stopped 20:38: it would have put 3–4 GPU-h of forwards beside the
  seed fit the user just prioritised. New `spatial-resume-waiter` (`v2/spatial/_spatial_resume_waiter.sh`): when no
  `sae-scene-conv-7b-*` / `s36-refit-conv` unit runs, no vLLM server is up and GPU 0 is below 8 GB, it resumes pass 0
  (`spatial-record-w4-r2`, ~3.5 h) and then queues the seven-site lever re-test. Nothing of the spatial lane touches a
  card until then.
- **2026-09-15 17:20 — PASS 0 PAUSE ACKNOWLEDGED (user 16:27, via the pipeline session: SIGSTOP to regain time for the
  dictionary fits).** The builder process sits stopped at 21,000 / 38,687 cells (1.80 M rows written, resumable per cell
  either way) holding 11.6 GB on the 5090; both cards run the 7B scene seeds (GPU 0: seed 0; GPU 1: seeds 1/2 + the
  region refit). Not resumed by me; a watch reports when it is continued or its unit ends. The lever waiter stays
  armed (it fires only after the unit ends).
- **2026-09-15 16:30 — QUEUE OWNER ACKNOWLEDGES THE 16:20 SEQUENCING RULING (pipeline session acting on the user's
  direct instruction):** molmo2 lineage-atom lane and my `fd-closeout-chain` were stopped 16:08 — not relaunched; every
  atom-dependent pass waits for its converged dictionary. The close-out wiring (multi-store s39 terms, s47 join) stays
  in place and is marker-gated, so it applies unchanged to the re-selected caption pass when it lands. The spatial lane
  continues: pass 0 at 21,000 / 38,687 cells (0.72 s/cell, ≈ 20:00), sharing the 5090 with `s36-refit-conv` (8.7 GB);
  `spatial-lever-waiter` re-armed with a shared-card condition (pass 0 ended AND GPU 0 < 20 GB) instead of "card empty".
- **2026-09-15 12:22 — FD CLOSE-OUT CHAIN ARMED behind the molmo2 lane (`fd-closeout-chain`).** The atom-pass store
  `targeted/fd_atoms` had no consumer wiring: the s39 lineage terms step joined one store (`regional_atoms`) and s47
  only `fd_lineages`. Edits (pinned-module notice to the pipeline session, read-only since the takeover): (1)
  `s39_regional_atoms.step_terms --extra-caption-store` takes a comma-separated list (frames never double-counted across
  stores) → battery re-run 12:21 PASS 8/8, marker re-pinned (sha 63db0de6…); (2) `s39_fd_lineages.run` joins
  `fd_atoms` when its marker exists and forces terms + report under `S39_FD_FORCE_TERMS=1`; (3) `s47_region_profiles`
  joins `fd_atoms` beside `fd_lineages`. The chain waits for molmo2's DONE.json AND the store's terms cache + marker
  rebuilt after it (the caption driver does that), then gated `s39-fd-terms` (30 G; terms/report/montages) →
  `s47-profiles-fd4` (20 G; `--frame FD --persistent`). Log `v2_data/logs/fd_closeout_chain.log`. molmo2 at 12,000 /
  92,994 remaining (1.65 f/s, ≈ 13.6 h → chain ≈ 02:30 09-16).
- **2026-09-15 12:18 — SEVEN-SITE LEVER RE-TEST BUILT + QUEUED BEHIND PASS 0** (ruling 2026-09-05 (1): each lever
  "measured on the seven-site test before it is adopted"). `v2/spatial/_run_lever_test_w1.sh`: W1 (R = 100 m, local
  swissSURFACE3D clouds of the seven sites) × arms A (near-field voxel at the cloud spacing: budget 785k → 0.20 m vs
  0.32 m) · B (window stride R/2 = 50 m vs 70.7 m; new `encode_windows --stride-div`, default unchanged) · AB, then
  `field_analysis.py` per arm file and `lever_summary.py` → `LEVER_TEST_NOTES.md` (Δ coherence ρ and Δ image partial ρ
  vs the existing baseline notes, per site and radius, + cost). ~3–4 GPU-h. `spatial-lever-waiter` starts it through
  the gate once `spatial-record-w4` is inactive and the 5090 is below 2 GB (≈ 19:40). Log `v2_data/logs/spatial_lever_test.log`.
- **2026-09-15 12:14 — PASS 0 (W4) RUNNING AT THE PRICED RATE: 0.69 s/cell, ETA 7.4 h (≈ 19:40).** Identity re-certified
  with the GPU pooler (same pooled numbers: median 0.9793 / p05 0.9571 vs band 0.9789 / 0.9563; seven tiles in 100 s).
  38,687 cells (one densest window each); first 100 cells → 6,594 viewpoint rows. Records: `EXTERNAL_3/v2_spatial/
  records/level_W4/cell_<cell>.parquet` (+ `.reads.parquet` with n25/n50/n100 and the cell's window count/stride).
- **2026-09-15 12:11 — PASS 0 RESTARTED WITH GPU POOLING (unit stopped 12:08 after 180 shards, shards removed).** First
  pass-0 minutes ran at 3.3 s/cell (≈ 35 h), five times the priced 0.7 s/window: the certified `pool_grid.GridPool.discs`
  is a dense float64 mask (scenes × ~240k grid cells) @ (cells × 1,224) on the CPU, and pass-0 windows are the densest
  (hundreds of scenes) — 0.9–4.7 s per read batch. `record_stream.GridPoolGPU` does the same accumulate-once /
  masked-cell-sum arithmetic on the card (float64 mask, fp32 sums): counts identical, features within 6e-8 (sd 1) of
  the certified pooler, 0.03 s vs 2.8 s at 1,500 scenes. Also: skipped windows (n_points < 100 or CUDA OOM) are now
  logged + listed in `records/skipped_W4.log` (they were silent), and the driver's log filter is line-buffered.
  Identity arm re-runs first (the marker pins the builder's sha), then pass 0.
- **2026-09-15 12:03 — STREAMING BUILDER CERTIFIED (identity PASS) → PASS 0 (W4) RUNNING on GPU 0.** Run 2 (per-tile
  one-pair band): structure exact on all seven tiles (35/35 windows, 38,385/38,385 reads, 0 mismatches in n / offset /
  clipped / assignment); per-tile stream-vs-ref cos median 0.971–0.988 vs ref-vs-ref2 0.968–0.987 — 3/7 tiles fell
  0.001–0.011 outside a band that one reference pair cannot estimate at 0.005, so the gate pools every read.
  Run 3 (pooled, 38,385 reads): stream-vs-refs median 0.9793 / p05 0.9571 vs ref-vs-ref2 0.9789 / 0.9563 → PASS;
  marker `graph_pipeline/outputs_synthetic/spatial_record_battery/RECORD_STREAM_IDENTITY_CERTIFIED.marker` (pins
  record_build code sha + record_stream sha; report `.report.json` beside it with per-tile numbers). Pass 0 started
  12:03 in the same unit: 38,203 cells (densest window each), records to `EXTERNAL_3/v2_spatial/records/level_W4/`.
- **2026-09-15 11:55 — IDENTITY ARM FAILED ON ITS 0.99 GATE → CAUSE FOUND, GATE REBASED, UNIT RELAUNCHED.** First run:
  all seven tiles matched structurally (5/5 windows, every read present) but feature cosine vs the fresh encode_windows
  references was median 0.967–0.982, 0.2–8.7 % of reads ≥ 0.99. Forensics on one W4 window: two unseeded
  `encode_dense` calls on the SAME cloud give cos median 0.988 (min 0.979); seeded, they are identical to 1e-16 — the
  Utonia default transform's GridSample runs in `mode='train'` (random pick per grid cell), so the certified
  `encode_windows` (never seeded) is an unseeded instrument and every field/extent-test npz carries ~0.01–0.02 of
  RNG noise. Builder now seeds every window from (level, cx, cy) → records are reproducible. Identity gate rebased:
  structure exact (window count, assignment, n, offset, clipped) + stream-vs-reference median and 5th-percentile cosine
  no worse than the reference's OWN run-to-run band (a second unseeded encode_windows run, tag `_natdsm2b`) − 0.005.
  Raster-input effect (informational): stream vs the 09-04 site-0.5 m-raster files cos median 0.81–0.92 — the national
  2 m DSM is a materially different input at W4, so the 09-04 extent-test W4 numbers are site-raster numbers.
  Unit relaunched 11:52 (`spatial-record-w4`), same three steps.
- **2026-09-15 11:34 — STREAMING BUILDER WRITTEN + W4 PASS 0 UNIT RUNNING on GPU 0** (`spatial-record-w4`, 20 G gate,
  `v2/spatial/_run_record_stream_w4.sh` → `v2/spatial/record_stream.py`). The builder is the certified `encode_windows`
  loop (window grid, `scene_cloud`, one Utonia forward, `GridPool.discs` at 25/50/100 m) driven per 1-km cell in the
  `stratified_cells` order and written through `record_build.write_records`; the record feature is the r = 100 m read
  (1,224-d fp16), `n25/n50/n100` counts beside it. **W4 is a raster level: R = 800 m ⇒ national 2 m DSM + GLO-30
  (`NationalRasters`), no point clouds, no Euler, no fetch.** Three steps in one unit: (1) `encode_windows` re-run at W4
  on the seven extent-test tiles, tag `_natdsm2` (the 09-04 references predate the national DSM — 20:55 vs 23:36 — and
  sampled the per-site 0.5 m rasters); (2) identity arm: streaming reads vs those files, cos ≥ 0.99 on ≥ 99 % of reads,
  same window count → marker (the 09-04 files are compared too, as the raster-input effect, informational); (3) pass 0
  (densest window per cell, 38,203 windows, ~7.4 GPU-h) → `EXTERNAL_3/v2_spatial/records/level_W4/cell_*.parquet`,
  resumable per cell. W1–W3 (point levels) stay refused until the asset side exists. Log
  `v2_data/logs/spatial_record_build.log`; monitors armed (identity verdict, per-100-cell progress, molmo2 stall).
- **2026-09-15 10:45 — PASS 0 REFUSED BY ITS OWN GATE: no real-run path exists yet.** `record_build.py` plans, prices and
  writes the record format (battery-certified 09-11) but after the dry run it unconditionally raises "real runs are gated
  … before --dry-run is dropped": the streaming builder (fetch region → best-density asset → encode_windows → write →
  discard) was the Euler session's work in progress and died with that session. Pass 0 is therefore a BUILD task, not a
  launch. GPU 0 idle; `spatial-record-w4` ended rc 1 (nothing written).
- **2026-09-15 10:35 — SPATIAL PASS 0 (W4) LAUNCHED on GPU 0** (`spatial-record-w4`, 20 G gate; `v2/spatial/_run_record_build_pass0.sh`).
  The 09-13 21:39 spatial freeze ("until tomorrow 10 pm") lifted 09-14 22:00; the launch executes the 09-11 ruling ("ViT-L
  confirm chain and then spatial build"; chain landed 09-12). Dry run 10:05: W4 = 94,046 windows / 18 GPU-h; **pass 0 = 38,203
  windows, 7.4 GPU-h, covering 9.25 M frames**; ~18 GB of records to `EXTERNAL_3/v2_spatial/records/level_W4/`, resumable
  per cell; points fetched per region from the registry (national 2 m cloud fallback) and discarded. molmo2 resume is
  captioning on GPU 1.
- **2026-09-15 10:20 — POST-REBOOT STATE (local-axes, the takeover session).** The reboot cleared the EXTERNAL_3 exFAT wedge
  (`ls` answers; 353 G free; the atom-pass images that were stranded there are readable again — the pass runs from the
  EXTERNAL_4 copy regardless). molmo2 resume (`captions-fd-atoms-molmo2-r2`, pipeline session 10:01) is loading vLLM on
  GPU 1; 91,600 frames left (~19 h) → then the terms cache rebuilds with both families and `TARGETED_CAPTIONS_DONE`.
  The "Euler spatial build" that the reboot killed had written NOTHING beyond the 09-11 plan files
  (`EXTERNAL_3/v2_spatial/records/`: cell_order, cost_plan, window orders; 19 MB) — pass 0 (154,131 windows, 83.6 GPU-h)
  is a fresh launch, not a resume, and its point-cloud supply (Euler scratch → rsync) is Euler-session state I do not hold;
  asked the pipeline session for the exact launch. GPU 0 idle meanwhile. DISK_1 (NTFS) unmounted: needs the user's
  `sudo mount -t ntfs-3g`. Only one peer session survives the reboot (pipeline); spatial / Euler / patch sessions are gone.
- **2026-09-15 10:10 — REBOOT at 09:57 (all user units + peer sessions died).** Atom caption pass: gemma4 COMPLETE (238,372 captions, 09-15 07:07, store terms cache written); molmo2 was at 147,825 / 238,372 when the machine rebooted → resumed as `captions-fd-atoms-molmo2-r2` on GPU 1 (~19 h). Mounts: DISK_2 + DISK_3 remounted via udisks; **DISK_1 (NTFS) needs `sudo mount -t ntfs-3g` (user)** — patch stream shards 1–410 + 4×4 region scores live there; no lane of mine needs it today. Euler's spatial build died with the reboot (session gone; GPU 0 free). Volumes avail: root 124 G (97 %) · DISK_2 ? · DISK_3 ? · EXTERNAL_3 353 G · EXTERNAL_4 80 G · Data_1 844 G · Data_2 0 · DISK_1 unmounted.
- **2026-09-12 16:10 — lineage caption floor DONE (10,281 frames × molmo2 + gemma4; `targeted/fd_lineages/`); 41 lineage profiles regenerating on the enlarged union; atom pass (240,819 frames) relaunched with its image store on EXTERNAL_3** (root at 97 %); Euler session told the ViT-L chain landed → spatial build may take the 5090. Eight volumes (avail): root 131 G · DISK_1 276 G · DISK_2 105 G · DISK_3 94 G · EXTERNAL_3 406 G · EXTERNAL_4 119 G · Data_1 844 G · Data_2 0.
- **2026-09-12 14:27 — ViT-L CONFIRM CHAIN DONE (user: "make sure it finishes"): 0 / 297 candidate signatures; 10 cross-paradigm passers, all capture-confounded; 7B ↔ ViT-L Leiden AMI 0.64** (RESULTS §5). Fixes on the way: k = 200 Leiden oomd-killed (arm missing, documented), alignment map re-stamped, criteria reference tag added. All four backbones: 0 signatures. Idle cards → spatial build is next per the 09-11 ruling once the caption passes free the 4090.
- **2026-09-12 13:15 — Backfill on lineages DONE (items 1, 4, 5):** 1,060 lineage-specific atoms (27 lineages); extent 35/35 + 76/76 national; local axes 210 / 152 axes, 0 lineage-specific (RESULTS §10). Running: lineage caption pass (molmo2 serving), atom pass queued (240,819 frames), ViT-L chain (s11b). Profiles re-run on the lineages after the caption floors land.
- **2026-09-12 12:20 — STL discovery (s51/s52) DONE** (RESULTS §11): frame-level probe 0.37 linear / 0.43 MLP (coordinates 0.72, majority 0.14; 5/39 types ≥ 0.5 recall); subtypes admitted inside all 26 large types; merges = the plateau agricultural subtypes + Stadt/Siedlung + two alpine pairs; 168 regional-variant cells; 87 coherent failure patches (4,826 cells; registered validation scale-mismatched). Running: local axes on lineages (rung C), lineage caption pass (identity check), atom pass queued, ViT-L chain (s09c).
- **2026-09-12 09:25 — BACKFILL on the FD persistent set launched (ruling "Go ahead", Amendment 3 registered):** (1) `s39-fd` regional atoms with layer fd_region (own out-dir, s39 code untouched) → montages; (2) `captions-fd-lineages` two-family pass on 10,295 frames for the 24 lineages below the 1,000-caption floor (13 lineages capped by availability — every eligible frame captioned); then s43 / s34 / s38 on lineages and the Element Atlas registration. FD persistent profiles (41) DONE 09:20 → Drive `profiles_FD_persistent/`. ViT-L chain in s11–s13.
- **2026-09-12 09:20 — RULING adopted: fine map = FD persistent set (41 lineages), coarse layer = F3 K 12, zones kept as overlay/comparison** (DECISIONS). Profiles re-running on the FD persistent set (`s47-profiles-fd`, ~30 min). ViT-L confirm chain `vitl-confirm2` alive: s07/s08 done 08:56, s11–s13 running; monitored to completion.
- **2026-09-12 08:55 — Amendment 2 run (persistence + STL check):** persistent region sets F3 35 / FD 41 / RAW 48 lineages (93–100 % coverage); STL type recoverable from the cell field at 0.61 (raw embedding; 0.44 from the 35 shared axes; majority 0.12), AMI with STL 0.47–0.52 at K 96 (≥ biogeoregions); Mittelland agricultural subtypes are where the photographs blur. AWAITING RULING: fine map on RAW/FD persistent set + F3 coarse layer; profiles to be re-run on the persistent set.
- **2026-09-12 08:45 — ViT-L confirm chain: the k = 200 Leiden run was oomd-killed 2026-09-11 11:22 (5.18 B-edge CSR; host RAM), unnoticed for 21 h.** The chain's s06 artifact (k100 res sweep, seeds 0–4, k50) and `cluster_labels_leiden.parquet` exist; relaunched as `vitl-confirm2` — s06 skips, the k = 200 arm stays MISSING for ViT-L (documented deviation; the k-stability gate is inactive in v2, so no gate consumes it).
- **2026-09-11 23:20 — RUNG SELECTION (Amendment 1) run:** F3 working 6 / fine 24, FD 12 / 12, RAW none — the chain rule binds on single dips; rung-wise K = 12 passes all four in FD and three of four in F3. Zones under the same rule: no distinguished rung (curves monotone to 48). AWAITING RULING: adopt K = 12 (coarse) + 24 (fine, F3) for the atlas; keep or drop the chain rule.
- **2026-09-11 17:45 — CONTENT REGIONS step 2 DONE: 34 region profiles** (10 at K 12, 24 at K 48; identity · axes+terms · enriched atoms with two-channel annotations · caption-term clusters · geometry · 16-frame montage each; `content_regions/profiles/F3/README.md`; Drive `content_regions_2026-09-11/profiles_F3/`). Step 3 comparison tables exist (AMI ladder, PERMANOVA). OPEN: which region set the atlas adopts (K 12 vs 48; F3 vs FD), approval of any names.
- **2026-09-11 17:05 — CONTENT REGIONS: all six routes landed** (RESULTS §10). F3 / FD / RAW frames 10 / 9 / 10 valid of 12 at K = 12 (73–86 % of cells); seven F3 regions reproduce across all three frames (Ticino, Jura, Sottoceneri, Bernese Oberland, two ski regions, plateau in two); the urban/road corridor is F3-specific. PERMANOVA: content regions explain 28 % of atom-composition variance vs zones 19 %, altitude 16 %, cantons 13 %, biogeoregions 10 %. Long/short-range axes regionalise alike. NEXT: step 2 — one profile per surviving region (axes, atoms, words, montages, geometry, capture).
- **2026-09-11 16:05 — CONTENT REGIONS: first region map delivered** (RESULTS §10; maps + reports on the Drive `content_regions_2026-09-11/`). F3 K=12: 10/12 valid regions covering 73 % of cells (plateau, Jura, urban/road corridor, Ticino, Sottoceneri, three high-alpine, three ski); working rung 48 (24/48). Location probe: 7B places a frame within 30 km a third of the time (7.3 % top-1, 38× chance; AIM 2.6×); the plateau is not a discriminability region. Boundaries: altitude-band lines visible, canton/zone lines not; lowland divisions are gradients. Running: FD + RAW frames, subspaces, atom composition.
- **2026-09-11 13:10 — CONTENT REGIONALIZATION lane opened (s44; ruling ~11:45 "the deliverable is valid regions, characterised"; `v2/content_regionalization_prereg.md`).** Instrument built + battery PASS (planted regions 12/12 recovered, median boundary Jaccard 0.79, 11/12 valid; smooth fields rejected at 5.1 %; capture-only region removed): smoothed contiguity-Ward on the 1-km cell field of the F3-35 axes (three backbone views), K ladder 6–96, per-region tests = sharper than a variogram-matched smooth field · split-half by capture sequence · cross-backbone · capture badge. Fields F3 building (2,184,877 rows, halves 1.10 M / 1.08 M by drive); chain `_run_s44_content_regions.sh` (F3 → FD → RAW) next; output `outputs_v2_7b/content_regions/<frame>/report.md`.
- **2026-09-11 11:20 — plain-language v2 summary written** (`v2/V2_SUMMARY_2026-09-11.md`: per strand what was tested, what came out, what it means, what is weak; verdict = continuum established, 0 signatures on three backbones, 30–35 stable nameable axes, regions differ by position and scene/element frequency not by own directions, zone concepts as word clusters). Copied to the Drive results folder root and `v2_snapshot_2026-09-11/` (with RESULTS, DECISIONS, README, CAMPAIGN_STATUS) via the GVFS mount.
- **2026-09-11 10:20 RULING: the two-family targeted captions go into the region-term caption channel** (s37 channel A over the union
  caption set; the same power fix that took the 7B atoms from 13 to 222 names); no further region-dictionary training (80 epochs in
  reserve). Handed to the patch session.
- **2026-09-11 09:45 USER RULING "Vit-l confirm chain and then spatial build" — stage 1 BUILT and CERTIFIED the same morning, no card
  taken (EULER_PLAN §9.1).** `record_build.py` + `record_battery.py`, **battery PASS 6/6** (completeness, provenance, fallback-no-gaps,
  idempotence, resume, pass-0 order), marker sha-pinned; real runs refuse without it. The order now matches the ruling's words at
  WINDOW level: **pass 0 = one window in every inhabited 1-km cell nationally — 154,131 windows, 83.6 GPU-h (3.5 card-days) for a
  complete coarse record at all four scales, 9 % of the 921 GPU-h full build**; W4 alone (7.4 GPU-h, one night) already covers 9.25 M
  of 16.58 M frames. Records ≈ 70 GB on EXTERNAL_3. Waiting on the confirm chain before any GPU.
- **2026-09-11 09:45 RULING (idle cards): ViT-L clustering confirm chain now, then the national spatial build.** Chain driver being
  written on the trio's phase-3 recipe (`_run_wsf_v2.sh phase3` + the refill's env: SOFTMIX_KREF_FLOOR / MEDOID_MIN_SIZE /
  CLUSTER_MIN_SIZE 100, HDBSCAN_KNN_K 50); the Euler session builds stage 1 (battery) + the streaming builder meanwhile and takes the
  cards when the chain lands.
- **2026-09-11 08:49 TWO-FAMILY TERMS UNION DONE (Euler session; RESULTS §3f is the home):** with molmo2 + gemma4 on the targeted
  frames the min-over-models consensus is a real cross-model check — **222 of the 414 zone-specific atoms term-associated by the badge
  (BH q ≤ 0.01; 231 at p ≤ 0.01; 245 by z > null q99), 130 of them multi-drive**; 185 unnamed, 7 underpowered; 391 rest on the two
  targeted families, 16 on four. Fewer than the single-family 286 because two families must now agree; readings are cleaner (a6242
  *water · lake · boat*; a6050 *track · train · railway · station*; a3111 *power · tower · power line*; a5255 *crane · construction
  site*; a16277 *cyclist · bicycle · bike*). Over all tested atoms: 2,482 of 5,262 term-associated.
- **2026-09-11 08:10 REGION TERMS ON THE 40-EPOCH CODES DONE (patch, reg. 3):** channel B ranks all 32,767 atoms and 510 poles (bar
  vacuous — ranking only, as stated); **agreement with channel A: 0 of 30,554 atoms, Spearman median −0.47 (q05 −0.53, q95 −0.41)** —
  the SAME systematic negative correlation as the voided provisional run (−0.468 → −0.469) despite the hygiene amendment. Flagged to
  the patch session; **resolved 08:55 as the statistic's fill convention, not a sign flip:** the agreement Spearman fills each
  channel's missing terms to the tail, and pushing synthetic lists through that path gives −0.478 ± 0.035 for two DISJOINT top-lists
  (+0.38 for lists sharing 40 of 50) — the observed −0.469 sits on the disjoint value, i.e. the two channels' top-lists barely
  intersect (overlap@10 ≥ 1 for 232 of 30,554 atoms). **Closed 09:40 (`agreement_orientation.json`, RESULTS §8c):** fill-free,
  sign-sensitive Spearman over the full 11,571-term vocabulary on 20 sampled atoms −0.025 (range −0.09 … +0.04, 6 positive) — no
  systematic sign; fill-free intersection Spearman median 0.00 (only 50 atoms have enough shared terms; the two top-lists share a
  median of 1 term). Verdict: the caption and region-token channels are **unrelated at atom level, not opposed** — channel A has
  no atom-level power (12 significant of 30,554) and the text tower ranks a different part of the vocabulary; the ρ column is not a
  disagreement measure. Pole-level channel A (81 of 510) and atom-level channel B stand as separate products.
- **2026-09-11 08:49 TWO-FAMILY term union DONE (rc 0) — the cross-model check costs 22 % of the names and removes the caveat
  (RESULTS §3f).** With molmo2 + gemma4 both above the power floor on every targeted set: zone-specific atoms **222 term-associated**
  (286 single-family), 130 of them multi-drive (154), and **0 named atoms rest on one family** (299 did) — 217 named by the two
  families agreeing, 5 by all four. All atoms 2,482 (2,537). The surviving terms keep their specificity (*grapevine · agricultural*;
  *canopy · forest floor*; *city · brick · roof*; *highway · barrier*). Annex refreshed: 219 of 417 rows carry channel A beside the
  DINO.txt reading, the capture badge and the zone-concept line. The single-family run of 09-10 is superseded, not annotated.
- **2026-09-11 08:15 — amended channel B ready on the e40 codes (patch lane, REGION_TERMS_DONE 08:10); the ViT-L naming join is now a
  script (`s39h_vitl_naming.py`), not an ad-hoc step.** It enforces the two rules rather than remembering them: channel B is read by
  RANK (`ranked_terms` / `z_top`), never by its `n_sig` / `sig_terms` (that bar clears all 32,767 atoms — median 3,634 terms — because
  the null draws random region sets while atoms are co-activation-selected; selection-aware null registered, unrun), and **only the
  reproducible core (consensus_mutual_best or seed_stable) is published**, since outside it the rankings decay into generic caption
  vocabulary. Capture badges (nuisance_suspect 505 on e40, layout 15) travel with every row. Channel A stays power-limited at region
  level (12 of 30,554 atoms family-wise, flat across 2/20/40 epochs), so the A×B agreement badge of 0/30,554 is expected, not a
  contradiction. It runs when the e40 chain reaches its end (pooling now).
- **2026-09-11 03:05 ZONE CONCEPT PROFILES RE-RUN on the two-family set (RESULTS §4d updated in place):** 200 clusters, 115 zone-
  specific, cohesion 0.28, one capture-dominated cluster; the molmo2-only concepts stand and sharpen (zone 20 gains *glacier · ice ·
  crevasse*). Two-family terms union running (Euler, since 03:00).
- **2026-09-11 03:00 / 06:55 — both halves of the user's 18:35 ruling ("finish the 40-epoch chain and the terms union") are now
  RUNNING, both CPU-only, the GPU hold untouched.** (1) Term union re-run on the TWO-FAMILY store (molmo2 + gemma4, 139,930 caption rows
  over the same 69,965 frames): with both families above the power floor on every targeted positive set, the min-over-families consensus
  becomes a real cross-model check on the new frames — the question is how many of the 286 BH-named zone-specific atoms survive it.
  (2) ViT-L arm on the 40-epoch codes (`s39-vitl-e40`, config `..._s0_e40`, 267 GB on EXTERNAL_3): the refit doubled reproducibility
  (**seed_stable 1,114, was 717**; seed-pair T1 ≈ 2,820, was ≈ 2,400) and also raised **nuisance suspects to 505 (was 357)** — longer
  fits resolve more capture-correlated structure, so the badge stays prominent in every ViT-L reading. My e20 regional-atom outputs are
  wiped by the run (no stale results); the patch lane keeps its own e20 artefacts labelled superseded.
- **2026-09-11 02:54 GEMMA4 TARGETED CAPTIONS DONE:** 69,965 captions in 8.3 h on the 5090 (2.3 frames/s — four times the August rate);
  the store's term cache rebuilt with two families (molmo2 + gemma4, 139,930 rows), `TARGETED_CAPTIONS_DONE.marker` re-written.
  Handed to the Euler session for the two-family terms union; the zone concept profiles (s43) re-run now on the enlarged set.
- **2026-09-10 20:04 ViT-L GEOMETRY BATTERY DONE (fourth backbone; RESULTS §2 block):** ID consensus 15.2; H0 continuum-leaning (gap
  0.32, giant 99.97 %); density collapse; clusterability continuum-leaning 2 signals (297 effective Leiden communities); geodesics
  median distortion 3.67, folds 4.6 %; 7B↔ViT-L geodesic Spearman 0.77; s07l CKA 0.895, kNN-Jaccard 0.36, partition AMI 0.63. Every
  reading matches the trio's. The fourth backbone has now been through the whole apparatus except the clustering confirm chain (not
  queued). gemma4 lane at 2.3 frames/s (ETA ≈ 03:00); e40 link running; spatial held.
- **2026-09-10 19:00 count reconciliation with the pipeline lane (my correction).** I had been quoting the UNCORRECTED p; the file's own
  badge is the BH-corrected family-wise reading and it is the registered number. Zone-specific atoms: **286 term-associated (q ≤ 0.01)**,
  121 unnamed-though-tested, 7 underpowered; 305 at p ≤ 0.01, 302 by max-consensus-z > null q99, 297 with printable terms; **154 of the
  286 are multi-sequence**. All atoms: 2,537 at q vs 2,724 at p. RESULTS §3f now leads with the BH count and carries the p count beside
  it, criteria written out; the lane map cites all three and points at §3f.
- **2026-09-10 18:40 USER RULING (via the pipeline session): "No stop the spatial process. Finish the patch session's 40-epoch chain
  and the terms union."** Confirmed on this side: **no GPU job of mine is running or has been started** — the national build was never
  launched (it was quoted and designed only, EULER_PLAN §9), and nvidia-smi shows no compute processes for this session. The spatial
  leg is HELD: stage-1 battery and the streaming builder may be written as code, nothing runs on either card. CPU/disk work that
  finished before the ruling: the Aargau tile pull COMPLETED at 15:37 — **1,063 tiles, 358 GB, all on DISK_3** (94 GB free left;
  EXTERNAL_3 untouched at 406 GB), roots recorded in `out/ag_tile_roots.csv`; Neuchâtel stays on Euler for re-fetch as recorded.
- **2026-09-10 18:35 RULING: spatial build STOPPED (stage 3 held); priority = the e40 region-SAE chain + the terms union.** gemma4 caption
  lane launched now on GPU 0 (waiter cancelled; ~39 h → ≈ 09-12 morning; then the two-family union re-run); the e40 chain relaunch is
  the patch session's on GPU 1 (link stage oomd-killed 16:17 with 117 G free now); the ViT-L battery is in s05 (CPU) and its Leiden
  stage resumes on a free card after. **Terms union with the presence fix (04:59): 286 of the 414 zone-specific atoms term-associated by the file's badge (BH q ≤ 0.01;
  154 multi-drive) — 305 at uncorrected p ≤ 0.01, 302 by max consensus z > null q99; RESULTS §3f (Euler session) is the home and
  states the criterion.** 391 of the 414 rest on the single targeted family pending gemma4.
- **2026-09-10 02:20 RULING: the national spatial dataset build BEGINS in the background** (path-network extension parked). Stage 1
  battery + the streaming builder (fetch → COPC asset → encode windows → per-viewpoint records → discard) go to the Euler/spatial
  session now; the encode runs on GPU headroom (GPU 1 after the e40 chain, both cards after gemma4 ≈ 09-11), spatially stratified so a
  coarse complete layer exists early. Spike rate 0.75 s/scene ⇒ ~1,576 GPU-h for all scenes × the registered encoders — the
  session quotes the per-encoder and per-rung cost before the first region. DECISIONS §8.
- **2026-09-10 14:20 spatial coverage ruling executed (EULER_PLAN §8 + §8.1, DECISIONS §8; 6f9f939).** Order route dropped; buffers
  computed from our own ladder — **1 km for returns** (read to L4 = 800 m + 100 m pool) and **10 km for rasters** (L5–L7 discs, where a
  foreign 1–5 m DSM beats GLO-30); corpus at stake 4.3 % within 2 km of the border, 18.5 % within 10 km. Source inventory done
  (`neighbour_lidar_sources.md`): **France IGN LiDAR HD is the one high-density enumerable source** (≥ 10 pts/m², WFS), Liechtenstein is
  already inside swissSURFACE3D (widen the STAC bbox, no new lane), Bavaria and South Tyrol admitted; **Baden-Württemberg's cloud is
  e-mail-order + fee and Austria/Italy are order- or raster-only → excluded by the ruling**, their open rasters serve the raster buffer,
  so no viewpoint loses a record. Volume on our geometry ≈ **115 GB for the French returns strip** (not the 2–5 TB a 10–20 km strip
  would need), fetched per region (fetch → encode → delete). Cantonal pull running: Aargau 1,062 tiles → DISK_3 then EXTERNAL_3
  (`ag_tile_roots.csv`); Neuchâtel stays on scratch for re-fetch (929 GB fits nowhere, static STAC, no rate limit).
- **2026-09-10 02:00 RULING (spatial coverage):** consistent + exhaustive + no manual orders — cross-border high-res LiDAR from the
  neighbouring countries for the border buffer, the national 2 m cloud as the fallback wherever no higher resolution exists; the
  Aargau Geodatenshop order is dropped (its 73 municipalities default to the national cloud). DECISIONS §8; register amendment +
  execution with the Euler session.
- **2026-09-10 05:00 corrected term union DONE (rc 0) — the targeted caption pass WORKED (RESULTS §3f).** With the per-family power
  floor: 2,724 of 5,262 eligible atoms term-associated (1,880 under the defect); **zone-specific atoms named 13 → 286 of 414 at the registered BH bar** (305 at uncorrected p; 297 carry printable terms). Terms are specific and place-consistent for the 157 named atoms that are not single drives — zone 9
  *grapevine · countryside · majestic mountain*, zone 46 *street · city street · urban · bustle*, zone 38 *highway · concrete barrier ·
  overpass*, zone 0 *canopy · foliage · forest floor*. 391 rest on the single targeted family (flagged; gemma4 ≈ 09-11 makes it a
  two-family check). Annex refreshed: 300 of 417 rows now carry channel-A terms beside the DINO.txt reading and the capture badge.
- **2026-09-10 01:01 EXPANSION IDENTITY SCREENER COMPLETE:** all 1,330 expansion tars screened (ALL TARS DONE; per-tar parts on
  disk; pass@0.90 ≈ 0.97–0.99 throughout). The missing-member second pass fired on its own (80,249 member_missing rows across the
  tars, GPU 0). The gemma4 caption lane waits only for the ViT-L battery now.
- **2026-09-10 00:20 CORRECTION — last night's naming result was MY artefact, withdrawn and re-running.** The pipeline lane flagged the
  numbers as unreadable; reading ea05 confirmed the mechanism (their first diagnosis, "absence read as depletion", is wrong — the
  `present` mask already excludes uncaptioned frames): the consensus is the MIN z over families, and a family counted as present on any
  captioned positive, so the three families that never captioned the targeted frames entered the min at z ≈ 0 on ~9 positives and erased
  molmo2's signal. **The claim "the ceiling is the caption vocabulary, not the sample" is withdrawn** (RESULTS §3f). Fix committed
  (372675b): a family joins the consensus only with ≥ 30 captioned positives for that element; single-family elements are reported as
  such, never dropped; `models_used` / `models_underpowered` / `single_family` recorded per element; ea05's default is unchanged for
  other lanes. Battery re-passed 8/8, union re-running (≈ 6 h).
- **2026-09-10 00:40 TERMS UNION (Euler session) ENDED rc 0 — RESULT NOT USABLE YET:** the 414 zone-specific atoms are now tested at
  ~291 positives each (power fixed) but only 21 are term-associated and the unnamed ones sit at consensus z 0.66 vs a null bar of
  0.82 with `n_models = 4`. Diagnosis (pipeline session, corrected 00:55 after reading ea05): the step already excludes uncaptioned
  frames from a family's counts, but its consensus is the **MIN z over the models present**, and a model counts as present with any
  captioned positive — the targeted positives are molmo2-only except the ~9 main-campaign frames among them, so gemma4 / 26B / qwen35
  enter the min with ~9 positives and z ≈ 0, and the min erases molmo2's signal. Fix (theirs): a model is present for an atom only
  with ≥ min_positives (30) captioned positives; consensus over those; single-model atoms reported as such (T2-like), not dropped;
  re-run. s43 (zone profiles) uses the weighted Stouffer over captioned frames per family and is unaffected.
- **2026-09-09 20:31 7B term union DONE (rc 0) — NEGATIVE result on naming, recorded (RESULTS §3f).** On the enlarged caption set
  (106,480 frames) 5,262 member atoms were eligible and 1,598 term-associated; but of the 414 zone-specific atoms only **54 are
  term-associated and 14 carry a printable term** (13 before the pass), and those read generically (*mountain*, *mountain · snow*,
  *road · lane · car · vehicle · tree*). The pass removed the support excuse — coverage went from 40 to 377 atoms above the floor — so
  the ceiling is the caption vocabulary at this granularity, not the sample. DINO.txt still gives all 414 a specific reading; the annex
  carries both, plus the family flag. gemma4 (≈ 09-11) tests the single-family part of the ceiling.
- **2026-09-09 20:00 annex carries the ZONE CONCEPT line (pipeline lane's `zone_concepts/`, RESULTS §4d, user-ruled ~19:50).** Each
  zone section of `regional_atoms_annex.md` now opens with that zone's leading cluster of words verbatim, its above-null share, its
  capture share and how many zones share it — linked, not copied, so it follows the file's 09-11 re-run (e.g. zone 0 / Ticino: **stone**
  — stone · metal · stone wall · wall · mediterranean · italy · italian · railing · como, above-null 1.00). Read beside each atom's own
  DINO.txt and channel-A words, that gives the zone's vocabulary and the atom's side by side without inventing a name for either.
- **2026-09-09 20:19 ZONE CONCEPT PROFILES DONE (s43, ruling ~19:50 "a cluster of words"):** 53 zones × clusters of words from the
  union caption set (125,936 frames, 12,441 terms, torus null, A8 consensus) — 211 clusters, 122 zone-specific; woodland-and-lake
  (zone 0), ski resort (12), snow peaks (20), rural crops (30), steep hillside (5), highway zones (43, 50) …; convergence with the
  atom route reported per zone. RESULTS §4d; sheets `outputs_v2_7b/zone_concepts/zone_concepts.md`. Handed to the Euler session
  for the annex. Re-runs when gemma4 lands (≈ 09-11).
- **2026-09-09 19:05 RULING: gemma4 (the reference family) queued for the targeted caption pass on the 5090** — `targeted-gemma4-waiter`
  launches the lane once `VITL_GEOMETRY_BATTERY_DONE` exists and the screener is inactive (≈ midnight); ~39 h exclusive on GPU 0 →
  ≈ 09-11 afternoon; the store's term cache is rebuilt on landing and the terms union re-runs. Patch lane's e40 re-score must use GPU 1.
- **2026-09-09 13:45 ViT-L arm: a THIRD run is queued behind the user's "Extend to 40 epochs" ruling (patch lane, Amendment 4, ETA
  tomorrow morning).** No new code needed — `_run_s39_vitl_e20.sh` takes `S39_CONFIG`, so the e40 run is one launch that wipes the e20
  outputs (units step now precedes fields, so the wipe is safe) and re-runs pool → fields → chain → terms → consensus → naming.
  The e20 block in RESULTS §3f is labelled CURRENT-until-e40; the qualitative reading (elements recur, scenes carry the region) has now
  held across the 2- and 20-epoch dictionaries.
- **2026-09-09 ~14:00 RULING (user, via the patch session): region SAE extended to 40 epochs** — `s36-refit-e40` launched (3 seeds ×
  40 epochs ≈ 11 GPU h on GPU 1, then seed-cos diag = fifth curve point, re-score to EXTERNAL_3 with the e20 codes kept, panel, link,
  consensus, reg. 3; ETA 09-10 morning; Amendment 4). Everything e20 becomes superseded when the chain lands. GPU plan: patch fits on
  GPU 1, screener + the battery's Leiden on GPU 0 — no conflict.
- **2026-09-09 13:40 TARGETED CAPTION PASS landed (pipeline lane, 13:34) and the 7B term union is RUNNING (`s39-terms-union`, ≈ 5 h).**
  69,965 molmo2 captions over the 70,655 selected frames (690 frames had no tar member, recorded missing). Coverage of the 414
  zone-specific atoms, the point of the pass: captioned frames per atom **median 4 → 194**, atoms clearing the 30-frame floor
  **40 → 377 (91 %)**, every atom gained frames (median +180, cap 300 by the capture-sequence rule). Scope now covers all 6,634 member
  atoms; 5,262 of them are caption-eligible. Caveat carried in the outputs, not just the log: the new frames are ONE family (molmo2,
  per the ruling), so the annex marks any atom whose captioned frames are > 50 % targeted as `channel_A_single_family` — those term
  associations have no cross-model consensus behind them (564ccaa).
- **2026-09-09 13:34 TARGETED CAPTION PASS DONE:** molmo2 over the 70,655 selected frames — 69,965 captions (690 frames' tar members
  absent, recorded as missing), 14.7 h on the 4090 at 1.3 frames/s; term cache extracted (certified A5 extractor); store
  `v2_data/caption_campaign/targeted/regional_atoms/` + `TARGETED_CAPTIONS_DONE.marker`. Handed to the Euler session for the s39
  `terms --extra-caption-store` union on the 7B arm and the annex refresh. qwen35 / gemma4 lanes not run (your "if wanted").
- **2026-09-09 13:30 REGION-SAE SEED CURVE (patch session, RESULTS §8b):** atoms with a ≥ 0.8 seed partner per pair 130 → 336 → 560 →
  930 at 2 / 5 / 10 / 20 epochs (across all three seeds 80 → 216 → 371 → 647), held-out FVU 0.159 → 0.130, dead 0.20 → 0.39 — seed
  agreement was a fit-budget artefact, monotone and **still climbing at 20 epochs**. Per the 09-07 ruling the next lever is the one the
  curve points at (more epochs), not the m/k sweep; a 40-epoch fit is put to the user. Screener relaunched on GPU 0 13:30.
- **2026-09-09 09:45 s39 ViT-L arm COMPLETE (rc 0) and NAMED; annex refreshed with the zone-robustness column (RESULTS §3f).**
  Terms: channel A 2,016 of 6,669 eligible; amended channel B joined for all 13,392 member rows (`membership_named.parquet`).
  Reading: consensus atoms carry environmental content at altitude/biogeoregion scale (*glacial · retreating glacier · proglacial*
  in the top altitude band; *palm tree · subtropical · lake maggiore* in the south; *produce · young crop · growing season*), while the
  7 zone-specific region atoms are circumstantial (*overcast day*, *nighttime*, *boat*, *food*, *waste*, *railing*, *staff*) and none
  is in the consensus set. The 7B annex now carries each zone's best partner Jaccard + persistence badge, so "zone-specific" is read
  against how well that zone survives the backbone change (e.g. zone 0: ViT-L 0.43, AIM 0.52).
- **2026-09-09 09:00 8×8 REGION AXES: SHARED COUNT RESOLVED (patch session, RESULTS §8):** the 7B two-view cross-check (8th attempt,
  fp16 projections, 50 % of the 5 km blocks, rank cap 128) gives **K = 31 at the 0.8 bar** for the 8×8 lattice when the 7B view must
  co-reproduce each component — the earlier 128 / 127 was a single-view ceiling artefact; the cross-model-shared 8×8 structure is ~31
  directions, the same order as the 4×4 four-view frame once the per-view ceiling is gone. Reported-only; closes the "subspace-level
  cross-family standing of the 8×8 axes" item of the 09-06 completeness audit.
- **2026-09-09 08:25 ViT-L GEOMETRY BATTERY, first results:** H0 continuum-leaning (7 raw components, giant 99.973 %, gap ratio 0.32);
  HDBSCAN reference setting 7 EOM clusters / 0 noise (collapse); TwoNN 12.7, Levina–Bickel MacKay ≈ 10. kNN took 7 h (5 shards on the
  5090). Two chain fixes on the way: s02 skipped (no pt shards to fingerprint), `vitl_v2` added to `all_variant_output_dirs`.
- **2026-09-09 07:50 s39 multi-scale reading — DESCRIPTIVE result delivered, SIGNIFICANCE VOID, instrument gated off (RESULTS §3f).**
  Characteristic scale 1 km for 9,130 of 13,564 atoms, 2 km for 3,023, 5 km for 1,411 — censored at the cell size, matching Moran's I
  0.09 and the single-drive badge. The null failed both ways (peak z no power, p median 0.42–0.57; concentration 22.5 % false positives
  on smooth fields in the extended battery), so the marker is withdrawn, the p/q columns deleted and the fix registered (Moran spectral
  randomisation / variogram-matched surrogates). Also repaired in RESULTS §3f: an earlier edit of mine had duplicated the 7B tail bullets AND left the superseded 2-epoch ViT-L block in place — both deleted (no-stale-results rule); §3f now carries one 7B reading, the multi-scale bullet and one ViT-L (refit) reading.
- **2026-09-09 03:30 s39 ViT-L arm on the REFIT codes — membership/classify/motifs/consensus DONE (RESULTS §3f).** 19,083 members over
  14,097 atoms; joint zones 7 zone-specific vs 414 for the 7B scene atoms — the refit CONFIRMS that elements recur and scenes carry the
  region. Motifs 9,314 pairs / 1,028 class-specific / 39 sets. **Consensus reading (Amendment 2): structure concentrates in the
  reproducible atoms — structured atom × layer per atom 0.094 (all) → 0.150 (mutual-best) → 0.160 (seed-stable);** biogeoregion
  specificity rises 1.5 % → 5.2 %. Terms running (≈ 6 h), then the channel-B join + annex refresh (with the ViT-L zone-partner Jaccard
  as the family-robustness column). The 7B multi-scale reading (`s39f-multiscale`, gate 16 G) launched in parallel.
- **2026-09-09 00:15 s39 — consensus-atom reading BUILT and registered (design note Amendment 2, DECISIONS §5; `s39g_consensus_reading.py`,
  code path exercised on the synthetic outputs).** The patch lane's consensus pass finished rc=0 at 00:11: `consensus_mutual_best`
  1,586 atoms, `consensus_transitive` 1,184, `seed_stable` 717 (a strict subset; matched-pair r median 0.82). Both readings — all atoms
  and each reproducible subset, BH family recomputed within the subset — run right after the ViT-L chain (pooling at 700/2,028).
- **2026-09-08 23:40 ViT-L GEOMETRY BATTERY LAUNCHED (user: "we need the vit-l geometry battery"):** `vitl-geometry` (gate 60 G;
  `scripts/one_off/_run_vitl_geometry_battery.sh`, the trio's wsf recipe on `vitl_v2`/native1024): edge-ceiling preflight → s04 sharded
  GPU kNN k 50/100/200 (~50 GB host) → H0 k 50 + prefix k 5/10/25 → HDBSCAN density → s07j/s07m intrinsic dimension → s07n geodesics +
  7B↔ViT-L geodesic concordance (identity alignment, rows by 7B row) → reference graph + Leiden → s07g clusterability (floor 100) →
  s07l geometry concordance. GPU stages run on GPU 0 and pause the screener (per-tar resume). Waits for RAM (38 G available now).
- **2026-09-08 22:59 TARGETED CAPTIONS RUNNING (molmo2, GPU 1 exclusive):** the server needed three things the August logs held —
  `--trust-remote-code`, the campaign's final engine args (max_model_len 5120, enforce-eager, util 0.93, 4 seqs) and
  `VLLM_USE_FLASHINFER_SAMPLER=0` (without it vLLM JIT-compiles a flashinfer op, which fails here: no nvcc, and the pip cu13 nvcc is
  header-incompatible with flashinfer's bundled cccl). Wrapper carries all three now; 70,655 frames to caption at K = 6; rate in the
  lane log every 200 frames. Screener resumed on GPU 0 22:54 (`exp-screen-g0`, 1,218 parts done of 1,330).
- **2026-09-08 22:45 UNFREEZE — this session resumed in the recorded order.** (1) `s39-vitl-e20` relaunched (gate 40 G, CPU,
  single-threaded BLAS): the ViT-L regional arm re-runs end to end on the 20-epoch `_e20` codes (pool → untruncated streamed fields →
  chain → scoped terms; wipes the provisional 2-epoch outputs), ≈ 6 h. (2) Channel-B join + annex refresh follow when it lands, using
  `ranked_terms`/`z_top` only (never that table's significance flags). (3) The Gaussian multi-scale reading (battery 5/5) runs on the
  7B arm after the ViT-L pooling frees the disk lane. Targeted captions: relaunched by the pipeline lane, marker ≈ 09-09 afternoon,
  then the terms union + a second annex refresh.
- **2026-09-08 ViT-L zone tree (pipeline lane, RESULTS §4c) — to be folded into the annex as each zone's family-robustness column:**
  the ViT-L zone partition agrees with the 7B joint-K48 zones at AMI 0.77 / ARI 0.49 (AIM 0.63 / 0.27), AMI 0.91 at K = 193; per 7B
  zone the best ViT-L Jaccard is median 0.55 with 29 of 53 zones ≥ 0.5 (AIM 13) — `outputs_v2_vitl/variety_field/native1024/
  zone_partner_vs_7b.{parquet,json}` (per-zone Jaccard per partner + the s34 persistence badge).
- **2026-09-08 22:45 UNFREEZE (user: "assess current state and fix any problems"):** (1) **`vitl-fourth` DONE 01:45** — 7B ↔ ViT-L
  match 73.3 % / 79.3 % partnered (6,898 mutual-best) vs 11–23 % cross-family; ViT-L zone tree vs the 7B zones AMI 0.77 (K48) / 0.91
  (K193), 29/53 zones Jaccard ≥ 0.5 (AIM 13) → RESULTS §4c. (2) Screener died 22:34 09-07 on the 4090 (CUDA illegal memory access in
  the rope embedding after tar 001216, ~1,216 of 1,330 done) — relaunched as `exp-screen-g0` on GPU 0 (per-tar resume). (3) Caption
  lane: the molmo2 server needs `--trust-remote-code` + the campaign's final args (max_model_len 5120, enforce-eager, util 0.93, 4 seqs —
  the August log's first attempt failed identically before those were added); wrapper fixed, `targeted-captions` relaunched on GPU 1.
  (4) Patch lane's `s35-crosscheck` (5th oomd kill) and `s36-refit-e20` unit remain failed — theirs.
- **2026-09-07 13:15 USER RULING — FREEZE until 2026-09-08 22:00 (credits): "keep reporting and recording results but don't change
  anything".** This session records only: no launches, no relaunches, no code changes. State parked: `s39-vitl-e20` (ViT-L arm on the
  refit codes) is STOPPED — held at 11:05 for the s35 cross-check's 90 GB peak, nothing computed yet (pooling checkpoints at 0), driver
  `_run_s39_vitl_e20.sh` ready; the Gaussian multi-scale reading (`s39f_multiscale_reading.py`) is BUILT and battery-certified 5/5, run
  not started; the channel-B join and the annex refresh wait; the targeted caption pass cannot finish before 09-08 night (molmo2 wrapper
  bug in the pipeline lane, fixed at the unfreeze), so the terms union is planned around that.
- **2026-09-07 13:09 REGION_TERMS_DONE on the `_e20` codes (patch lane): the amended channel-B table (centered, hub-corrected) is ready
  for the ViT-L naming.** Carry-in for my join when the freeze lifts: use `ranked_terms` / `z_top` (rankings are specific now — atom 1
  = *ski run · slopes · ski lift · piste*, atom 0 = *noise barrier · billboard · high-voltage power line*); **do NOT use channel B's
  `n_sig` / `sig_terms`** — the bar does not discriminate (every atom clears it, median 3,606 terms) because the null draws random
  region sets while an atom's regions are co-activation-selected; a selection-aware null is in FUTURE_WORK, unrun. Channel A stays
  power-limited (14 of 29,878 atoms) and the A×B agreement badge is 0/29,877 — expected, not a contradiction. Watermark terms appear on
  some poles (capture artefact, badged). Per-region top-3 terms for all 1.06 B regions on EXTERNAL_4 (12 GB, symlinked).
- **2026-09-07 11:10 FREEZE (user): report and record only, no changes until 2026-09-08 22:00** — both this session and the patch
  session (instructed 11:20). Corrected state as of 13:20 (verified, not projected): **running** — `exp-screen-g1` (GPU 1, ≈ 09-08);
  `targeted-captions` (admitted 11:13, before the freeze reached the queue; waiting for GPU 1) and `vitl-fourth` (admitted 11:19; the
  7B × ViT-L match, CPU). **Finished** — `s37-region-terms` amended, rc 0 at 13:09, `REGION_TERMS_DONE.marker` written. **Dead, not
  relaunched under the freeze** — `s35-crosscheck` oomd-killed 11:11 (5th time, rank-256 whitening step; reported-only arm),
  `s36-refit-e20`; **stopped** — `s36-consensus`, `s36-epoch-curve`, `s39-vitl-e20`.
- **2026-09-07 11:00 TARGETED CAPTIONS: identity gate PASS** (200 re-embeds, median cos 0.9984, min 0.9829) on 69,965 extracted frames
  (690 exact members absent from three early expansion tars, reported). **The molmo2 lane then failed 5 attempts: vLLM 0.27.1 refuses
  `allenai/Molmo2-O-7B` without `--trust-remote-code` ("contains custom code which must be executed") — my serve wrapper omits that
  flag; the August campaign's recorded server args do not show it either, so the cause of the difference is NOT yet established.**
  CORRECTION: my 11:06 gate-log line blamed GPU sharing — wrong; the failures are all this validation error. The change I made on that
  wrong reading (single-card families pinned to GPU 1) is frozen in place and only delays the lane until the screener ends. Both the
  flag and the pin are to be revisited at the unfreeze.
- **2026-09-07 10:15 ViT-L DICTIONARY DONE (fourth backbone, overnight on GPU 0 05:59–07:55):** m 32768 / k 64, 20 epochs, matryoshka,
  n_train 9,251,679, **held-out FVU 0.115** (dead 0.13; seeds 1/2 at 5 epochs 0.120 / 0.121) vs 7B 0.180 · AIM 0.087 · V-JEPA2 0.032;
  full-corpus codes written (6.2 GB); feature stats + SAE battery PASS 07:57. The **7B × ViT-L match** started 07:57, was killed by my
  09:58 stop (I took the unit for idle) and is PAUSED with the whole chain until the e20 link stage ends (~11:40; its null phases spike
  to 121 GB). One fit attempt died on the display-GPU watchdog (launch timed out) and the retry succeeded — the known GPU-0 hazard.
- **2026-09-07 10:00 OVERNIGHT:** targeted-captions extracted 69,965 / 70,655 frames (690 exact members absent from three early expansion
  tars; reported), then FAILED 05:13 at the identity check — a driver bug (the card picker's waiting line was captured as the GPU id);
  fixed in both new drivers (log-only picker + host-RAM-aware waits, since the e20 link stage holds ~115 GB) and relaunched 09:59 with
  `vitl-fourth`. `s39-vitl` (ViT-L regional-atom arm, provisional codes) ended rc 0 at 07:10 (Euler session records). GPU 0 free since
  the e20 score ended; the link stage (host) runs to ~11:40; `s36-epoch-curve` (patch) queued at 40 G.
- **2026-09-07 01:00 RULING (region-atom discovery):** after the refit — diagnose (seed curve + co-firing match), consensus atoms; **if
  still weak: dictionary sweep m {4,096, 8,192} × k {32, 64}** (patch session); **Gaussian-kernel multi-scale regional reading at 1/2/5 km
  regardless** (Euler session; design-note amendment). DECISIONS §5.
- **2026-09-07 07:10 s39 ViT-L arm DONE (rc 0; PROVISIONAL; RESULTS §3f ViT-L subsection):** 22,162 members over 16,011 region atoms;
  joint zones 4 zone-specific / 1,387 shared; altitude the structuring layer (17,219 members); terms 2,017 of 7,598 tested atoms.
  Elements recur everywhere; scene atoms carry the regional signature. Re-run on the `_e20` codes when the patch lane pings
  (`_run_s39_vitl_e20.sh` ready, wipes this directory).
- **2026-09-07 00:20 s39 — DINO.txt reading folded (s42 atom pass, pipeline lane; RESULTS §3f/§4b):** `regional_atoms_annex.md` +
  `zone_specific_atoms_annotated.parquet` (417 atom × zone rows over all 414 zone-specific atoms: statistics, capture badge, channel A
  where associated (4), DINO.txt top-5 as an annotation, never a name) and the montage index per sheet (`s39e_regional_atom_annex.py`,
  0d58cd9). The reading also screens capture atoms (a4439 reads *dashboard camera · dash cam*). Refreshed after the targeted captions.
- **2026-09-07 00:08 DINO.txt ATOM PASS DONE (s42):** battery PASS on the fingerprinted matrices (planted-term rank median 14, 79 %
  top-100; AUC 0.77 = the bridge's; null calibrated) → run 4 min: 32,758 atoms read, **all 414 zone-specific atoms carry a DINO.txt
  top-5** (motorboat/sailboat · heavy snowfall · eiger/jungfrau glacier · lake como · railways · power lines · fog · camper van · cyclists);
  agreement with channel A 32 % above the decoy null, Spearman 0.21, exact-word overlap low (different words, same content).
  RESULTS §4b. Handed to the Euler session for the atlas / regional-atom report.
  Folded by the Euler session 00:40 (0d58cd9): `regional_atoms_annex.md` + `zone_specific_atoms_annotated.parquet` (417 atom×zone rows: statistics,
  capture badge, channel A where present, DINO.txt top-5 as an annotation column); the reading doubles as a capture screen (a4439 reads
  *dashboard camera · dash cam*) and Ticino atoms read Italian-lake place terms consistently.
- **2026-09-06 23:30 AUDIT F17 (found by the atom-pass battery):** `region_terms/vocabulary.parquet` was rebuilt 16:41 in a different
  row order while the text matrices were kept — beyond row ≈ 1,500 each text row is another term's embedding. s38c FDt/FDp names are
  VALID (pre-drift order verified); the voided 16:41 channel-B run was scrambled; the hygiene re-run must rebuild both matrices and
  `channel_b_reference.npz` first (patch session notified). Fingerprinted matrices for the atom pass are being built (`s42-textmatrix`,
  GPU 0 shared); `s42` refuses un-fingerprinted matrices. Forensics: `results_1_audit.md` F17.
- **2026-09-06 23:11 spatial leg — Aargau via the AGIS API is FINISHED on Euler: 121 municipalities fetched, 73 deferred (above the
  cap → the Geodatenshop order), 2 name variants the API does not know (Beinwil (Freiamt), Villmergen → added to the order); plus 9
  fetched locally. 1,062 km tiles / 629 GB on Euler scratch (purge clock ~09-19).** Everything the on-demand route can deliver is in
  the per-tile layout with provenance; the rest is the user's order.
- **2026-09-06 22:45 COMPLETENESS PASS LAUNCHED (user ~21:30 "Approved, let's do it"):** (a) **ViT-L fourth backbone** — variant
  `vitl_v2` added (config + loaders; rows by 7B row; `scripts/one_off/build_vitl_variant.py`), chain `vitl-fourth` (gate 45 G): build →
  CLS dictionary m32768/k64 20 ep + seeds (GPU, waits for a card) → feature stats → battery + **7B × ViT-L match** → variety field +
  zone tree → `s41_zone_partner_vitl.py` (fourth partner cut, K curves, badge extension; AIM check running as `s41-aim-check`);
  (b) **DINO.txt atom pass** `s42_dinotxt_atom_pass.py` registered (bridge annex 3; full-corpus frame level; photograph-content
  battery) — battery running as `s42-battery`, then `run` (CPU, 40 G). Geometry battery + confirm chain on ViT-L: low priority, not queued.
- **2026-09-06 22:20 s39 ViT-L arm — resumed after the reboot (user: "resume everything"), then rc=139 (segfault) at 22:13 in the
  provisional terms step at 6 BLAS threads beside the screener, the caption extraction and the s35 cross-check's projection pass;
  relaunched with 1 BLAS thread (driver 204edcf), held by the 40 G gate until RAM frees. Still provisional: stopped and re-run once
  on the `_e20` codes if they land first.**
- **2026-09-06 22:15 spatial leg — Euler Aargau small-set array 12966433 COMPLETE: 119 municipalities fetched (LAZ km tiles with
  provenance), 72 deferred (> 9.2 GB → the Geodatenshop order), 5 to sweep (2 unattempted incl. Baden, 1 retry, 2 name-variant 404s) —
  sweep array 13093830 (`ag_sweep.sbatch`, `out/ag_sweep_list.txt`). Locally 9 of the 9.5–11 GB tier. Scratch purge clock: the
  Euler tiles date from 09-04/05 → pull or re-fetch before ~09-19 unless the shop delivery supersedes them.**
- **2026-09-06 20:53 REBOOT (drive check) + RESUME; EMPTY DRIVES IN USE (user):** box paused 20:28, back 20:40 (all mounts up).
  Resumed: screener + waiter (GPU 1), targeted-captions (extract; images on **DISK_3**, symlinked), region-SAE refit on a new driver
  (`_run_s36_refit_e20_v2.sh`: no deletion of the 2-epoch codes, e20 codes → **EXTERNAL_3** `/media/jubooz/EXTERNAL_3/v2_patch_vitl`),
  cross-check queued (95 G), watchdog `chain-watchdog-e20`. User rule: DISK_3 (466 GB) and EXTERNAL_3 (932 GB, USB SSD) are used
  before any space warning. s39-vitl relaunched by the Euler session 20:50 (queued 40 G); ag-local stays down (remaining AG entries exceed the cap).
- **2026-09-06 20:28 REBOOT (M.2 swap; user) — all job units stopped by the pipeline session, mine included.** Euler session plan after
  the box is back: `s39-vitl` is NOT relaunched — its provisional terms step (ea05 at ~3,900 of 7,598 atoms, no intra-step checkpoint)
  is superseded within a day by the `_e20` refit re-run, on which terms run once; the ViT-L interim (membership / classify / motifs) is
  already recorded. `ag-local` is NOT relaunched — every remaining list entry is above the 11 GB cap (9 municipalities of the 9.5–11 GB
  tier fetched locally; the rest is the Geodatenshop order). First actions after the reboot: uptime -s, mounts (DISK_1 via ntfs-3g),
  Euler arrays unaffected.
- **2026-09-06 19:50 s39 montages DONE (76 sheets, 24 zones; `outputs_v2_7b/regional_atoms/montages/`) and a NEW capture badge:** the
  sheets exposed single-drive atoms (a4078 = one dashcam's motorway run), invisible to the source check; a capture-day × camera
  sequence proxy classifies the 414 zone-specific atoms as **215 sequence_concentrated / 199 multi_sequence** (RESULTS §3f). Consequence
  for the targeted caption pass: the top-300-by-activation selection must be capped per capture day × camera per atom, else it captions
  one drive (told the pipeline session). Real recurring content survives the badge (a5521 tram-rail streets, a1871 Ticino woodland).
- **2026-09-06 18:50 s39 ViT-L arm — the raw-cosine channel-B table is VOIDED by the patch lane (agreement 0/32,522; Amendment 2:
  centering + hub-corrected z + maxT bar applied 18:40, done-marker withdrawn).** My read-only join of it is DELETED (no stale results);
  the hub-dominated rankings I saw (*wide-angle, scan, remote village, mountain summit, lights* across unrelated atoms) were the defect.
  Region-atom naming waits for the amended registration 3 at the end of the `_e20` refit chain (REGION_TERMS_DONE ping).
- **2026-09-06 18:39 REGION TERMS (s37) PROVISIONAL RUN DONE:** channel A + channel B (raw cosine, uncentered, un-nulled) + agree:
  32,768 atoms / 510 poles, Ø audit clean; **agreement 0 of 32,522 atoms, channel-B rank-correlation median −0.49** — the hub
  artefact the approved hygiene re-run (per-modality centering + hub-corrected null, DECISIONS 17:40) exists to remove. NOT a
  result; nothing enters RESULTS until the hygiene re-run (patch session) lands. GPU 0 now carries only the region-SAE refit.
- **2026-09-06 18:15 TARGETED CAPTION PASS BUILT + SIZED (caption lane, pipeline session), NOT LAUNCHED:** registration
  `v2/targeted_caption_pass_prereg.md`; selector `s40_targeted_caption_select.py` (dry run 24 s): 414 zone-specific atoms → top 300
  in-zone firing frames each, scene-deduped, 418 already captioned excluded → **88,610 frames** (192 atoms reach 300; 4 below 30;
  top 150 → 54,997). Driver `_run_targeted_captions.sh` (select → extract → identity gate → molmo2 / qwen35 / gemma4 lanes on vLLM
  0.27.1 → terms cache) into its own store `v2_data/caption_campaign/targeted/regional_atoms/`; 26B excluded (needs both cards).
  19:50 amendment after the montage finding (215/414 atoms single-drive): ≤ 10 frames per (atom, capture day × camera) →
  **N = 300 → 70,655 frames** (121 atoms at 300, 44 below 30); N = 150 → 45,870; badge carried. Cost at 70.7k: molmo2 ≈ 15 h,
  qwen35 ≈ 36 h, gemma4 ≈ 39 h (5090 only). **LAUNCHED 20:17 as `targeted-captions` (gate 45 G) on the user's ruling ~19:55
  (DECISIONS: N = 300, molmo2 first)**: select → extract (CPU, now) → identity gate + molmo2 lane wait for a card with ≥ 22 GB free
  and no compute app (earliest the 4090 after the screener ~09-08) → terms cache → marker; qwen35 / gemma4 only on a further ruling.
  Consumer ready 18:40 (Euler session, defb7e5): `s39_regional_atoms.py terms --extra-caption-store <dir>` (opt-in, marker-gated,
  main-set dedup, selector rows only; ea05 untouched; scope in `terms_scope.json`); runs on the 7B arm when the pass completes.
- **2026-09-06 18:00 spatial leg — Aargau probe answered by the canton's manual (no API request spent):** the Geodatenshop manual
  (Juli 2024) states the direct download offers only the predefined perimeters *Kanton und/oder Gemeinde*; custom extents are ordered
  in the shop (coordinates / administrative boundaries / drawn polygon) and deliveries > 15 GB go by post on a customer-supplied
  drive (CHF 100, 5–7 working days; download link ≤ 15 GB in ~3 days). **Draft order** for the 36 large municipalities (≈ 740 GB)
  or the whole canton on the user's empty 2 TB drive: `v2/spatial/euler/out/ag_geodatenshop_order.md` — the user places it.
- **2026-09-06 17:40 USER RULINGS (four, via the Euler session's multiple-choice):** Aargau large set → probe a sub-municipal unit in a
  stream gap, then a data request to AGIS; ViT-L region SAE → 20-epoch refit + re-score (patch lane); channel B → hygiene re-run
  approved (patch lane); unnamed zone-specific 7B atoms → exemplar montages (Euler session) + wait for the ViT-L arm + a targeted
  caption pass over their firing frames (caption lane). DECISIONS §5/§7/§8.
- **2026-09-06 16:45 s39 ViT-L arm (PROVISIONAL) — membership + classify + motifs done:** 32,768 region atoms × 73 classes = 2,392,064
  pairs; 22,162 members over 16,011 atoms; presence-rule classes — joint zones **4 zone-specific** / 1,387 shared / 31,377
  unstructured; cantons 53 / 1,270; biogeoregions 499 / 1,255; altitude 52 / 10,028. Motifs 1,581 pairs, 98 class-specific, 14 sets.
  Contrast with the 7B CLS atoms (414 zone-specific): regional specificity sits at the scene level, elements recur everywhere — to be
  re-read after the refit. Terms (scoped, ≤ 8,000 atoms) running.
- **2026-09-06 16:16 REGION AXES SCORED + REGION SAEs DONE + REGION TERMS RUNNING (patch chain):** `REGION_AXES_DONE.marker`; corpus scores
  int8 @0.8 — 8×8 256 GB on DISK_2 (105 GB left), 4×4 166 GB on DISK_1 (276 GB left); s36 codes 266 GiB on DISK_1; `s37-region-terms`
  launched 16:14, OOM-killed at ~16:35 in channel A (a dense 117 GB cell-firing array; watchdog caught it), fixed by the patch session (sparse
  CSC + the maxT null as one GPU GEMM per condition, battery re-passed) and relaunched 16:41 on GPU 0 (channel B provisional — the naming fix is still unapproved); `s39-vitl` (relaunched 15:28 after an rc=1 at 15:25, owner-fixed) in
  its null pass; the 7B two-view cross-check (`s35-crosscheck`, reported-only) stays queued at 95 G until the box is quiet.
- **2026-09-06 15:27 s39 ViT-L arm: fields DONE (all 32,768 region atoms powered, 0 dead; within-cell R² median 0.0007; 81 min at 6
  threads); battery re-run PASS 8/8 (marker re-pinned after the hardening edits); membership running.** Amendment recorded: channel A
  scoped to geographic member atoms (cap 8,000). The two dead-ends of the day are recorded: top-64 frame pooling starves 26,520 atoms
  (fields now streamed untruncated); a silent child death at 13:51 with no memory event → BLAS thread cap 6 (host prior).
- **2026-09-06 13:35 s39 ViT-L arm RELAUNCHED with untruncated fields.** The frame-level top-64 pooling (s39b) left 26,520 of 32,768
  region atoms without any frame (all are live at the region level) — unit stopped at 13:24 before it computed fields on that. New
  `s39c_region_fields_stream.py` accumulates the 1-km cell fields for ALL atoms by streaming the shard codes once (per-frame max over
  the 64 regions, no truncation; the same FE-OLS residualization as `ea_common.cell_fields`, identity-tested on a 3-shard sample:
  means/incidence exact, residuals/betas ≤ 1e-10), writes elements + untruncated caption codes; the top-64 pooled codes serve only the
  motif step (recorded in fields_meta). ~100 min streaming + chain + terms.
- **2026-09-06 11:40 s39 ViT-L ARM LAUNCHED (unit `s39-vitl`, gate 40 G, CPU)** — REGION_SAE_DONE landed 11:35 (config
  lattice8_vitl_m32768_k64_s0, FVU 0.159, corpus codes complete: 2,028 shards / 265 GB on DISK_1). `s39b_region_codes_pool.py` pools each
  frame's 64 region rows to one frame code (max per atom, top 64 atoms, region count kept; per-shard identity check; read-only on the
  patch lane's codes) → `s39_regional_atoms.py --codes --out-dir --element-prefix vitl_region` runs the certified chain on the 7B anchor's
  selector/units. Outputs `outputs_v2_vitl/regional_atoms/`; log `v2_data/logs/s39_vitl.log`; ~2 h pooling + ~1.5 h chain + ~5 h terms.
  Channel B naming of region atoms (registration 3, s37) is the patch lane's step and is joined when it lands. **PROVISIONAL (patch
  session 11:50): the region SAE ran 2 epochs; only 74 of 32,768 atoms are stable across the three seeds (decoder cos median 0.13 ≈
  random) — a 20-epoch refit awaits the user's ruling; the ViT-L element table carries `seed_stable`, and a refit + re-score supersedes
  this arm (wipe + re-run, ~4 h + terms).**
- **2026-09-06 11:45 ViT-L ARM OF THE REGIONAL-ATOM TEST LAUNCHED (Euler session, per the 21:45 spec + 22:30 permission):** `s39-vitl` (40 G,
  CPU): step 1 pools the s36 region codes per frame (max over 64 regions per atom, top-64 atoms + region count; positional CSR, ~1.06 B nnz;
  read-only on DISK_1; per-shard identity check, checkpointed), step 2 = the s39 chain with `--element-prefix vitl_region` (7B anchor
  manifest/selector/units/zones; same torus family; ea05 channel A). Names from registration 3's channel B (s37, patch lane) joined when
  they land. ≈ 2 h pooling + 1.5 h chain + 5 h terms → `outputs_v2_vitl/regional_atoms/`. I/O note: shares DISK_1 (FUSE NTFS) with the
  4×4 score writer later today — sequential streams, acceptable.
- **2026-09-06 11:36 s36 REGION SAEs DONE (rc=0; int16/fp16 codes ≈ 266 GiB on DISK_1, 442 GB left there):** the post-score tail now
  launches the two axis-score invocations (8×8 int8 @0.8 → DISK_2, 361 GB free; 4×4 → DISK_1), then s37 region terms (channel B
  provisional unless the naming fix is approved). The ViT-L arm of the regional-atom test (s39 on the region codes) can run after the
  scores. **User decision pending (spatial lane, 08:15): Aargau — 36 large municipalities (≈ 740 GB, the urban centres: Aarau, Baden,
  Brugg, Zurzach, Rheinfelden …) are not fetchable through the AGIS API's 1,201-s stream cap; options (a) one careful sub-municipal
  tile probe, (b) a data request to AGIS, (c) accept partial coverage.**
- **2026-09-06 08:15 spatial leg — Aargau large set: BLOCKED on the API's 1,201-s stream cap (needs a decision).** The cap is absolute:
  a second request 15 min after a cut is cut again at 1,201 s (Gebenstorf 10.7 GB: 10.23 GB on attempt 2), so the "finished archive"
  hypothesis is dead; first attempts are additionally cut at ~1.09 GiB about half the time (Euler too, unthrottled). At the server's
  8–10 MB/s the deliverable size is ≤ ~10.5 GB per municipality: locally 6 done (Schupfart, Schmiedrued, Sarmenstorf, Dürrenäsch,
  Spreitenbach, Merenschwand), the driver now skips > 11 GB (`AG_MAX_BYTES`), Euler keeps ≤ 9.2 GB. **36 municipalities (Aarau 24.6,
  Baden 40.6, Brugg 51.9, Zurzach 78.4, Rheinfelden 29.1 … ≈ 740 GB) are not fetchable through this route.** Options for the user:
  (a) one careful probe of a sub-municipal perimeter (the API's `kachel_` prefix answered a structured 404 — tile ids may be the
  7-digit `<E>_<N>` member names), run only in a gap between streams; (b) a data request to AGIS for the large municipalities;
  (c) accept partial coverage — the overlay pass is "where cantonal clouds exist" by ruling 5, but the missing set is the urban centres.
- **2026-09-06 04:21 s39 REGIONAL ATOMS DONE (Euler session; RESULTS §3f final, 60e4c58):** terms 3,115/5,653 atoms term-associated; the
  414 zone-specific atoms are UNNAMED BY CONSTRUCTION — the caption sample is stratified over 193 zones (~300 scenes each), so a
  zone-concentrated atom meets a median of 4 captioned frames; 40 reach the 30-frame floor, 13 named (a1871 zone 0 Ticino: leaf · fall ·
  fallen leaf · canopy; a5248 zone 9: statue). Shared-enriched: 506/1,087 eligible, 272 named. Routes to names: (1) the ViT-L region-atom
  arm (s36 codes + the DINO.txt patch-term channel) — the Euler session runs s39 on them when they land; (2) exemplar montages of
  top-firing frames per zone-specific atom (no names; offered); (3) a targeted caption pass over those frames — **needs the user's
  ruling** (the 08-25 "no new caption campaign" was for axis labels). Atlas: "unnamed geographic member" stays a first-class row state.
- **2026-09-06 04:21 s39 REGIONAL ATOMS DONE (rc 0; RESULTS §3f final).** Terms: 5,653 atoms tested, 3,115 term-associated; **the 414
  zone-specific atoms are unnamed structure** — median 4 firing caption frames (40 reach the 30-frame floor, 13 term-associated), because
  the caption sample is stratified over 193 zones. Naming routes for them: the ViT-L region-atom arm (DINO.txt channel, valid there) when
  the s36 codes land; exemplar montages of their top-firing frames for visual reading (no names); a targeted caption pass over their
  firing frames would need a user ruling (2026-08-25 "no new caption campaign" was for axis labels).
- **2026-09-06 04:10 spatial leg — Aargau limit measured exactly: a stream is cut at 1,201 s** (Schmiedrued attempt 1: 9.43 GB); the
  second request 15 min later completed within the window (Schupfart 9.56 GB, Schmiedrued 9.58 GB at ~10 MB/s). Municipalities above
  ~12 GB need the "second request is served from the finished archive" behaviour (Aarau's 41-min stream) to hold — the driver's
  15-min retry spacing tests it on the next larger ones (Zeiningen 12.9 GB onward). Local pass 1: 2 of 45 done.
- **2026-09-06 02:30 spatial leg — Aargau, REVERSAL of the 00:15 reading: the throttle CAUSES the 1 GiB cuts.** Every throttled
  stream on both addresses died at 1.008–1.011 GiB (local Schupfart ×5; Euler Bergdietikon after the fetcher sync), as did the six-way
  Euler runs sharing one pipe; unthrottled single streams run to ~9.5 GB / ~20 min. A client reading slower than the server produces
  fills a ~1 GiB proxy buffer and the upstream is dropped. Throttle removed on both sides (`AG_MAX_RATE` default 0); the throttled Euler
  large-set array 12977121 CANCELLED; the small-set array continues unthrottled with deferral. The large set stays open: the local driver
  (resume 02:40) runs it unthrottled one at a time with 15 min × attempt retry spacing as the controlled test of the ~9.5 GB / 20 min
  limit (Aarau's 11.8 GB / 41 min stream on 09-05 21:04 says it is not absolute — possibly a cached archive served without the
  on-the-fly job limit); next lever if it holds: prime the archive, wait, then fetch.
- **2026-09-06 00:15 spatial leg — Aargau: the local address is PENALISED.** After Aarau's five cuts and Schupfart's rapid retries every
  stream to this machine is cut at exactly 1 GiB and delivered at ~1.3 MB/s, while Euler's address still gets 9.5 GB at 6–8 MB/s: the
  allowance behaves like a token bucket that shrinks after repeated cuts. `ag-local` PAUSED (resume timer 02:40, `ag-local-resume`), rate
  lowered to 2.5 MB/s, 10 min between municipalities, retries of large archives wait 15 min × attempt (`fetch_ag.py`
  AG_RETRY_SLEEP_LARGE, break diagnostics logged); Euler large-set array resubmitted as **12977121** at 3.0 MB/s after the
  small set. If the local allowance does not recover, the large set is Euler's alone (~3 days after the small set).
- **2026-09-05 23:45 s36 RE-RUN EXPLAINED (patch session):** the 23:25 re-entry was a deliberate operator stop, not a failure — the first run's
  fit grid finished 23:23, but its code stage would have written 531 GiB of int32/fp32 CSR codes (prereg assumed ~272 GB), breaking the
  4×4 score placement on DISK_1; store switched to int16/fp16 (266 GiB), both batteries re-pinned, relaunched; scoring at ~13 shards/min
  (≈ 2.7 h) → panel/link → END → the score tail proceeds. Lesson: a deliberate stop still deserves an END/STOP line for the watchers.
- **2026-09-05 23:30 s39 REGIONAL ATOMS — statistics DONE (22:28 → 23:04), terms running to ≈ 04:30 (Euler session; RESULTS §3f, 7138fc6):**
  family 990,172 atom × class pairs (13,564 atoms × 73 powered classes), 12,602 members over 7,321 atoms. Presence-rule classes: joint zones
  414 zone-specific / 1,087 shared / 12,063 unstructured; cantons 373; biogeoregions 1,769; **altitude bands the strongest layer (5,972
  members)**. Zone-specific pairs: median specificity 0.40, lift 3.9 log2, z 18.6. Caveats: per-zone counts track FRAME count (ρ 0.62), not
  cell count (0.09) — the four big lowland zones hold 255/414; source concentration > 2× the zone mix in 9 %. Motifs: 69,519 pairs, 16,546
  class-specific, 124 sets (largest 293). Capture hygiene: within-cell capture R² median 0.0001, one capture atom at 0.77 (badged).
  Outputs are ea02/ea04-shaped (`outputs_v2_7b/regional_atoms/`) — the CLS-atom leg of the four-leg atlas can consume them as they are.
- **2026-09-05 23:30 spatial leg — Aargau large set from both ends:** local `ag-local` walks `out/ag_local_list.txt` smallest-first at
  ≤ 4 MB/s (measured ~3.4 MB/s; Schupfart 9.6 GB running); Euler array **12974184** (`ag_big_array.sbatch`, 43 tasks %1, `--list --reverse`,
  AG_MAX_RATE 3.8 MB/s, AG_RETRY_DEFERRED) walks it largest-first and starts only after the small-set array 12966433 (dependency
  afterany; ~28 h) so the two Euler streams never share the canton's quota. The two ends meet in the middle (~42 h instead of ~60 h);
  a municipality fetched on either side lands in that side's per-tile layout, merged by the loader at the overlay pass.
- **2026-09-05 23:25 s39 REGIONAL ATOMS — first real-data numbers (RESULTS §3f):** 990,172-pair family, 12,602 members over 7,321 of
  13,564 atoms; **414 zone-specific atoms in the joint zones** (373 cantons, 1,769 biogeoregions, 257 altitude bands) where the linear
  per-zone search found 0 directions; median lift 3.9 log2, z 18.6; counts scale with zone frames (ρ 0.62), not area; 9 % source-
  concentrated. Motifs: 69,519 pairs, 16,546 class-specific, 124 sets. Terms (ea05, 5,653 atoms) running, ETA ≈ 04:30.
- **2026-09-05 22:45 spatial leg — Aargau cap CORRECTED: it is the canton's per-client transfer quota (~9.5 GB per ~20 min), not
  Euler's proxy** — a local stream with no proxy was cut cleanly at 9.50 GB ("short read"), the six-way Euler runs broke at ~1 GB each
  (one shared IP), and a 4.7 MB/s local stream ran 42 min past 11.8 GB untouched. `fetch_ag.py` now streams archives > 8 GB at
  ≤ 4 MB/s (half the quota); the 43 large municipalities (783 GB) run locally under `ag-local` at ~2.3 days; Euler keeps the
  ≤ 9.5 GB set at full speed one at a time and still defers the large ones (separate IP = separate quota; a throttled Euler share of
  the large set is the next lever if the local rate holds).
- **2026-09-05 22:27 REGIONAL-ATOM TEST RUNNING (Euler session, user permission 22:20):** `s39-regional-atoms` (gated 40 G, CPU, OMP 12;
  `graph_pipeline/s39_regional_atoms.py` c01235f; battery PASS 8/8, marker sha-pinned). Reuses ea_common cell fields + TorusNull/GPD/BH +
  ea05 verbatim; adds IndVal.g A/B with block-bootstrap CI, equalised phi, NPMI, best site-group unions, presence classes, Gi* hot spots on
  the 1-km lattice, Moran's I/Gini, co-firing motifs per class. Family = zone_k48 (53) + canton + biogeoregion + 8 altitude bands, 500 perms
  (5/10-km blocks are NOT torus classes — amendment recorded). Input = the existing full-data 7B codes; ViT-L arm later from s36's codes.
  ~2–4 h → `outputs_v2_7b/regional_atoms/`. No encode pass needed.
- **2026-09-05 22:27 REGIONAL ATOM TEST (s39) LAUNCHED — user 22:20 "Do the encode pass plus battery you have my permission"; 22:30
  "you have my permission to go ahead with the research agents' recommendations" (design note REGISTERED, DECISIONS §5).** No encode
  pass was needed: the full-corpus 7B codes exist (`interrogation/sae_native4096_m32768_k64_codes.npz`, 16,576,564 × 32,768, 2026-08-23).
  New step `graph_pipeline/s39_regional_atoms.py` reuses the atlas core verbatim (cell_fields → TorusNull/GPD/BH q 0.01, floor 0.5; ea05
  channel A) and adds the ecology statistics beside it (IndVal.g with specificity A / fidelity B + block-bootstrap CI, equalised phi,
  NPMI, best site-group union per atom × layer), the presence-rule classes (zone-specific < 20 % / shared / global ≥ 80 %; "present" = at
  or above the corpus incidence), Gi* hot spots on the 1-km lattice (BH per atom), Moran's I + Gini per atom, and co-activation motifs per
  class (hypergeometric pairs, BH within class, in- vs out-of-class NPMI, connected components). **Battery PASS 22:26 (8 arms: regional
  recovery 25/25, lattice hot spots 0.996 in / 0.002 out, global + hub 0 flagged, confound 0, null 0, unions Jaccard 1.0, motifs 3/3 with
  0 spill, planted terms 20/20)**; marker sha-pinned. Amendment recorded (22:25): 5-km/10-km blocks are NOT torus classes (family
  inflation → GPD extrapolation; battery recovered 1.5 %) — the lattice level is the Gi* hot-spot map. Units in the family: 53 joint
  zones, cantons, biogeoregions, 8 altitude bands. Unit `s39-regional-atoms` (gate 40 G, CPU, ~2–4 h; log `v2_data/logs/s39_regional_atoms.log`;
  outputs `outputs_v2_7b/regional_atoms/`). ViT-L arm waits for the s36 region-SAE codes.
- **2026-09-05 22:30 USER (to the Euler session): "Do the encode pass plus battery, you have my permission"** — the regional-atom test's
  first stage is the Euler session's, not this session's. **Correction:** no encode pass is needed — full-data CSR codes for ALL 16,576,564
  rows already exist (`interrogation/sae_native4096_m32768_k64_codes.npz`, 6.1 GB, 08-23, certified dictionary; ea02 loads exactly this
  file); my 21:45 line's "only summaries persisted" was wrong. Paths + selector provenance sent to that session; the battery is CPU-only
  and enters the gate behind tonight's RAM window. Open for the user: atlas-registration ownership; design-note §5 items; channel-B fix.
- **2026-09-05 22:15 COUPLING NARROWED (local-axes):** s38's marker now pins only the source of the four s37 primitives it imports, so other
  s37 edits no longer stale it; fdt-post (attribute → extent → names → report → channels B/C for FDt) queued at 45 G behind fdp (30 G).
  FDt preliminary (derive done): K@0.8 = 45, floor 67; subspace overlap with FD-51 = 45/45 principal cosines ≥ 0.8 (median 0.96) — the
  DINO.txt text-aligned head keeps the DINO-pair geometry; vs the trio F3-35: 19/35. Page update when attribution/names land.
- **2026-09-05 22:10 MARKER COUPLING, 2nd occurrence:** `env-axes-fdt` rc=13 — FDt derive done, `attribute` refused (s38 marker stale) because
  the patch session edited s37 tonight (channel-B provisional flag). Both lanes notified; recommendation: move the shared channel-A
  primitives into a module neither lane edits, or announce s37 edits before commit. FDt attribute/extent/names resume after the re-pin.
- **2026-09-05 22:20 REGIONAL-FEATURES DESIGN NOTE DELIVERED (Euler session; DRAFT, not registered):** `v2/regional_features_design_note.md`
  + briefs A–D in `v2/research_briefs/`. Changes it proposes for the ordered atom test: unit of replication = the PLACE CELL (1 km; 500 m
  urban; frames are pseudoreplicates); beside the registered ea02 lift/torus/GPD/BH machinery, community-ecology indicator statistics
  (IndVal.g specificity × fidelity with bootstrap CI, group-equalised phi, site-group COMBINATIONS as the continuum statistic), permutation
  within capture exchangeability blocks, n_eff + sample coverage, a capture-atom negative-control panel, BY-FDR. **Naming hygiene flag
  (verified in code, relayed to the patch session):** s37 channel B ranks terms by RAW cosine with no modality-gap centering and no
  hub-corrected null; decoder-direction naming valid only for ViT-L/region atoms. §5 of the note lists four items for the user's approval.
  Nothing runs until he approves; ownership of the S0 amendment draft still awaits his word.
- **2026-09-05 21:45 spatial leg — Aargau: Euler's proxy caps every stream at ~1200 s (≈ 9.5 GB), so 42 municipalities (783 GB of
  archives; Zurzach 78, Brugg 52, Rheinfelden 29, Aarau 25) can never finish there (all 57 Euler successes ≤ 9.5 GB / ≤ 1227 s; every
  larger one broke at 7.5–9.8 GB).** `fetch_ag.py` now DEFERS a municipality whose Content-Length exceeds the cap when a proxy is in the
  environment (`provenance.json.deferred`, no slot burned; the 1-at-a-time array 12966433 keeps retrying the ≤ 9.5 GB failures, 34 of which
  were pre-name-fix 404s). The 42 are fetched off-cluster by `v2/spatial/euler/_run_ag_local.sh` (unit `ag-local`, list
  `out/ag_local_list.txt`, no stream cap — Aarau at 11 GB after 39 min, ~9 MB/s; ≈ 1–2 days; 250 G free-space guard on `/`; LAZ lands in
  the same per-tile layout under `v2/spatial/euler/out/cantonal/ag_lidar2024/`). Merge rule: a tile's provenance lists its files whichever
  path fetched them; the overlay pass reads Euler tiles + local tiles by the same loader contract.
- **2026-09-05 21:45 USER RULING (via the Euler session, "Yes, do it") — REGIONAL-FEATURE TEST ON SPARSE FEATURES ordered; local-axes verdict
  narrowed to "no further LINEAR cross-model-stable zone-specific directions" (plain page 4d6de78).** Spec as proposed: (1) per-frame SAE
  codes for the selector rows with the certified m=32768/k=64 dictionaries (7B; ViT-L/DINO when region SAEs land); (2) atom ENRICHMENT per
  place unit — 53 joint zones AND cantons/biogeoregions, altitude bands, 1-km/5-km lattice — with the registered spatial null (self-masked
  torus shift + GPD, |log2 lift| ≥ 0.5, BH q 0.01 = ea02 machinery, no new instrument); (3) atom CO-ACTIVATION motifs per unit; (4) term
  labels through existing channels only (verbatim); (5) per-unit report: zone-specific (< 20 % presence rule), shared-but-enriched, motifs
  — characterize, never gate; battery first (planted regional atom recovered, planted global not flagged, hubs get no credit). Euler
  session fans out research agents on approaches beyond this and sends a consolidated design note for the prereg amendment.
  **Ownership: proposed to the pipeline/atlas lane — NOT started: lane work + heavy GPU/RAM jobs need the user's own word to this session;
  sequencing slot = after s36/scores (GPU) and behind the local-axes fdt/fdp window (RAM).**
- **2026-09-05 20:55 USER RULINGS (via the Euler session, c10a797):** (1) cantonal raw clouds are RE-FETCHED on Euler when the overlay pass
  is scheduled — scratch is a 15-day cache, no drive pull (Euler lane). (2) **Rewrite the Element Atlas registration for the four legs** —
  image (CLS + patch atoms) · language (caption terms, DINO.txt patch terms, patch-SAE co-localization, direction naming) · spatial form
  (2 m DSM + point-cloud field; interface until stage 1) · geography — then REGISTER and run LAST. Integration document across all lanes;
  the pipeline session proposes to own the registration text (no lane code) — awaiting the user's one-line confirmation.
- **2026-09-05 20:40 USER RULINGS:** (1) cantonal raw clouds are RE-FETCHED on Euler when the overlay pass is scheduled (no drive pull;
  scratch = cache); (2) **rewrite the Element Atlas registration for the four legs** → handed to the pipeline/atlas lane.
- **2026-09-05 20:50 STALL RESOLVED (patch session):** post-fix9 had been oomd-killed at 10:38 during the 7B two-view cross-check (105 GB
  memmap + rank-256 whitening) with no log line, so its tail waited 10 h for an s36 that never launched. Now: `s36-region-sae` launched
  20:35 (40 G gate, ~20 GB); post-score tail → score ×2 → s37; the cross-check re-queued as its own reported-only unit at 95 G (runs when
  the box is quiet); a chain-watchdog logs a STALL line every 10 min whenever an expected unit is dead without an END. Lesson for all
  lanes: watch unit state, not only logs — oomd leaves none.
- **2026-09-05 20:40 CRITICAL PATH STALL FLAGGED (patch chain):** `post-score` has waited for "s36 END rc=0" since 19:21, but no s36 was
  ever admitted through the gate (no s36 line in `gated_queue.log`); `park-postfix9` still active; a `post-fix*`/`s36*` unit shows
  "loaded failed"; GPU 0 idle since ~19:00. Alerted the patch session to check post-fix9's exit and launch s36 (40 G gate; 91 G avail;
  announced peaks tonight: local-axes fdt 45 → 25 GB, screener 27 GB).
- **2026-09-05 19:25 AARGAU: first pass stalled (57 ok / 90 failed; the old fetcher spent hours retrying >9 GB single streams that the
  proxy path drops at ~9.5 GB) → cancelled; rerun submitted with the fixed fetcher (name variants, 429 backoff, 5 retries, 2 concurrent),
  idempotent over the 57 done. Fallback under test: the same fetcher run LOCALLY (ETH LAN, no proxy) on Aarau's 24.6 GB archive — if
  large municipalities only complete locally, they are fetched here and the spatial session streams them from this box.
- **2026-09-05 17:10 TILE REGISTER FINAL:** `in_ch` from the DTM catalogue — 42,254 tiles in CH, 8,468 outside (5,088 scene tiles / 1,072,125 frames
  = 6.5 % of the corpus across the border, far field from GLO-30 only); 1,238 in-CH tiles without LiDAR (lakes/gaps → DSM near field);
  cantons final (nulled outside CH). `RESULTS.md` §6; `euler/out/tiles.parquet` committed.
- **2026-09-05 16:30 SCRATCH RETENTION IS 15 DAYS** (rules file; touch sweeps forbidden): NE (929 GB) purges ≈ 09-19/20, AG likewise. The
  overlay pass is 2–3 weeks out, so **user decision: pull to a drive before 09-18, or re-fetch on Euler when the pass is scheduled**
  (idempotent; NE ~1 day, AG ~1–2 days). Recommendation: re-fetch (scratch as cache) unless a persisted raw copy is wanted.
- **2026-09-05 16:01 NEUCHÂTEL FETCH COMPLETE on Euler: 859/859 corpus tiles, 3,436 parts (3,211 downloaded, 218 absent = outside the
  cantonal survey, 3 items without a COPC asset, 4 pre-existing), 929 GB lossless on scratch** with per-tile provenance (class legend,
  measured density 135–217 pts/m², sha1). No 2 TB drive is connected (EXTERNAL_3 has 932 GB free — too tight), so the raw set is NOT
  pulled wholesale: the local streaming pass pulls it per region from Euler scratch (rsync ~12 GB blocks, encode, delete — the
  transient-wave design), which needs no local staging; scratch retention (weeks) covers the window. Aargau first pass still running.
- **2026-09-05 13:10 EULER DATA LANE:** national DSM done (yesterday). **Neuchâtel** 782/859 tiles; the 3 retried regions failed again on a
  second unguarded lookup (an item without a COPC asset) → guarded, resubmitted (12950111). **Aargau** 52/196 municipalities fetched,
  609 km-tile LAZ files; 83 failures = 27 name mismatches (AGIS transliterates umlauts: Böttstein → `Boettstein`, drops "(AG)") + single-
  stream downloads of >9 GB archives breaking (IncompleteRead) + one 504; probing tripped the API's rate limit (429). Fetcher now tries
  name variants, backs off on 429, retries 5×, retries failed records on re-run; concurrency 3 → 2; the array is re-submitted automatically
  when the current one drains. **Tile register:** canton per tile filled from the geodata sidecar (frame majority; neighbour majority for
  neighbourhood-only tiles); the 5,678 no-survey scene tiles (1.13 M frames) are OUTSIDE Switzerland (no swissALTI3D item either — e.g.
  2549-1116 is in Haute-Savoie; the sidecar's canton is nearest-canton there) → an `in_ch` flag from the DTM STAC is being computed and
  cantons nulled outside CH. Scratch 1.4 TB / 2.5. The ~1 TB NE pull still needs the 2 TB drive.
- **2026-09-05 12:35 RAM PATTERN TEST CLEAN:** 32 GB × 3 passes × 5 patterns (zeros, ones, 0x55, 0xAA, per-chunk LCG) with 120 s dwell —
  **0 mismatching words** (`outputs_v2_7b/ram_pattern_test_20260905_1235.json`, 32 min, userland, no downtime). Negative evidence only
  (whatever pages the kernel handed the process), but it is consistent with the software reading of the s35 flips (a CUDA-process-only,
  high-byte write pattern). Ruling stands: no memtest86+ unless the permanent s35 guard (`host_bitflip_events.jsonl`) or this test ever
  shows a hit; guards stay on.
- **2026-09-05 12:25 SCORE PLACEMENT SPLIT (pipeline session's call within the user's rulings; override possible until the score step
  runs after s36):** at the 0.8 bar int8 the scores are 422 GiB (8×8 252 + 4×4 162 + scales 8) — ~50 GiB more than DISK_2 can hold above
  its 40 G floor. So: 8×8 scores → DISK_2 (~260 GiB), 4×4 scores → DISK_1 beside the SAE codes (~162 GiB; DISK_1 then ≈ 395 GB spare).
  Nothing dropped; both roots go into the score manifest.
- **2026-09-05 12:10 USER: score bar = 0.8 (registered convention), int8, DISK_2** — supersedes Option 2 (0.9). Relayed to the patch session
  (flag update + disk-guard confirmation). Clarified: "0.5" was the FLOOR the environment-axes extension counted the shared spectrum down
  to (K@0.5 = 35, published as a curve), never a change of the 0.8 operating bar.
- **2026-09-05 12:00 USER: SAE codes → DISK_1** ("Just use disk 1"); relayed to the patch session for the s36 manifest. Storage map for the
  patch downstream: scores int8 @0.9 → DISK_2 (~343 GiB); SAE codes → DISK_1 (~272 GB, FUSE NTFS, sequential writes).
- **2026-09-05 11:20 SCORE STORAGE SET (patch session):** `.s35_score_args` = int8, bar 0.9, root `/media/jubooz/DISK_2/v2_patch_vitl`;
  K(0.9): 4×4 raw 53 / centered 58, 8×8 raw 125 / centered 103 ⇒ ≈ 343 GiB on DISK_2 (441 free, 40 G floor). **Consequence for the
  user:** the region-SAE codes (~272 GB, s36) then do not fit DISK_2 and would default to DISK_1 (NTFS via FUSE, slow); root NVMe has
  641 GB free (ext4) — a ruling on the codes' home is needed before s36 writes.
- **2026-09-05 11:05 USER RULINGS:** (1) corpus region-axis scores = **Option 2** (both frames, 0.9 bar, int8, ~330 GB → DISK_2) — relayed to
  the patch session (flag `v2_data/.s35_score_args`); (2) RAM: **cheap check first** — `ram-test` unit (gated 60 G, niced): 32 GB × 3 passes ×
  5 patterns with 120 s dwell, reports mismatching words + bit positions → `outputs_v2_7b/ram_pattern_test_*.json`; memtest86+ only on a hit.
- **2026-09-05 10:40 HOST-RAM INTEGRITY SUSPECT (cross-cutting; user decision).** s35's host guard has logged 3 corrupt permutation draws
  since 08:05, all in the numpy `permuted` output of a 25 MB array inside a ~45 GB-resident process, each a VALID index with exactly ONE
  extra bit set (bits 56, 58, 24) — the signature of single-bit memory flips, not a stale-buffer bug (checked before any torch object
  touches the array; pure-numpy 20k-draw stress at small size clean). Box facts: no EDAC memory controller exposed (non-ECC RAM), no MCE/
  EDAC entries in the kernel log for 3 days, HardwareCorrupted 0 kB, 125 GB total. **Implication:** silent bit flips can corrupt any
  host-resident array in any lane without a guard; index arrays fault loudly, floats do not. **Recommendation:** run memtest86+ (several
  hours, full downtime — all units die; schedule it at a lane boundary) and check the BIOS memory profile (XMP/EXPO → JEDEC); until then
  keep every heavy job's host-side guards on and prefer memmap-backed (file, page-cache) arrays over long-lived anonymous buffers.
  Evidence file (permanent guard in s35's null: validate → log → redraw): `graph_pipeline/outputs_v2_vitl/host_bitflip_events.jsonl`.
  s35 derive itself is COMPLETE (4×4 raw K=84 / centered 80; 8×8 raw 128 ceiling / centered 127) → crosscheck → s36 → s37.
- **2026-09-05 10:10 SCREENER ETA CORRECTED:** measured 10 min 10 s per tar on the 4090 (part mtimes 09:21 → 09:31 → 09:41 → 09:51 →
  10:01), i.e. ~8 img/s for the 7B bf16 forward; 460 tars left ⇒ ≈ 09-08 midday (not "≈ 10:00 today"). It is ops, not a gate: nothing
  downstream waits on it except the final screen report. Stays on GPU 1 so the patch chain keeps GPU 0.
- **2026-09-05 08:05 ROOT CAUSE FOUND (patch session, with evidence): the s35 null's numpy permutation array is corrupt BEFORE upload** —
  the on-GPU guard tripped with a garbage int64 (host max 72057594040749292) where a row index belongs, ~1 draw in 10⁴; the CUDA
  kernel only reported a bad index honestly. Neither card nor torch is at fault. Now: every draw validated on the host, the offending
  generator step (block swap vs cell shuffle) logged, and the draw redrawn (`post-fix7`, GPU 0); a 20k-draw stress test (`perm-stress`)
  runs alongside to reproduce it in isolation. s32's CPU path (`Z[perm]`) would have raised IndexError, so the CLS runs are unaffected.
- **2026-09-05 07:40 CORRECTION (patch session): padding did NOT stop the assert** (recurred at k=18 on GPU 0 with 256-wide rows). What
  stands: host indices valid, both cards fault ⇒ torch-nightly index kernel (or on-device corruption), not hardware. Workaround now
  running (`post-fix6`, GPU 0): row gather routed through `F.embedding` (a different kernel) + every uploaded index tensor validated on
  the GPU right after upload for provenance. Rule revised: in the dinotxt env avoid advanced indexing on multi-million-row fp16 GPU
  tensors (use embedding/index_select), or validate indices on device.
- **2026-09-05 07:12 4090 EXONERATED — the s35 device-side asserts were a torch-nightly bug, fixed (patch session):** CUDA_LAUNCH_BLOCKING
  named torch's vectorized fp16 gather (IndexKernelUtils.cu) on GPU views 255 columns wide (a deflated null direction in the centered
  variant) → rows not 16-byte aligned; the 256-wide raw variant never faulted, BOTH cards fault on it, indices verified in range 1,500×.
  Fix: pad GPU views to a multiple of 8 columns + explicit index_select + slice back (statistic unchanged; identity gate re-passed).
  Chain relaunched `post-fix5` 07:12 on GPU 0; screener stays on GPU 1. **Rule for every lane on the dinotxt env (torch 2.11 nightly):
  fp16 GPU gathers need column width % 8 == 0.**
- **2026-09-05 05:26 SCREENER MOVED GPU 0 → GPU 1** (`exp-screen-g1`, resumes at 843/1,330) so the patch chain can run its s35 derive on
  GPU 0 as a CARD TEST: two CUDA device-side asserts on the 4090 (k=1 04:39, k=27 ~05:15) that did not reproduce in isolation, while 84
  components ran clean on the 5090. No Xid in the kernel log (12 h), no retired/pending pages on GPU 1. The screener's per-tar pass@0.90
  (≈ 0.997) on GPU 1 is the canary. **Environment axes DINO track COMPLETE 05:22** (local-axes session; numbers in `RESULTS.md` §3c/§3d).
- **2026-09-05 04:45 s35 REGION AXES — two overnight failures, chain relaunched (patch session):** 04:05 CUDA OOM on GPU 0 (screener +
  s38b held the card) → picker now takes the emptiest card; 04:39 a CUDA device-side assert in the nested null on an EMPTY GPU 1 that
  did NOT reproduce under CUDA_LAUNCH_BLOCKING (transient fault / rare state, recorded as such) → derive now retries, re-picks the
  card and resumes per lattice/variant. `post-fix4` on GPU 1 since ~04:45: three remaining variants ~3 h → crosscheck → score → s36 →
  s37 (≈ +3 h vs the roadmap). GPU 1 belongs to the patch chain from here; screener on GPU 0 until ≈ 10:00.
- **2026-09-05 03:57 CROSS-LANE MARKER COUPLING (sequencing hazard, recorded):** `env-axes-fd` ended rc=9 because s38's battery marker
  pins `s37_region_terms.py` (s38 imports its channel-A primitives) and the patch session edited s37 at 22:29 → the FD `extent` stage
  refused. Fixed by the local-axes session at 03:57 (battery re-run + re-pin; `env-axes-fd-post` queued at 40 G: extent → names →
  report → s34 FD; channel-B FD behind it at 35 G). Rule for all lanes: an edit to a module another lane's marker pins is a
  cross-cutting change — announce it before committing so the dependent battery is re-run first.
- **2026-09-04 23:36 NATIONAL 2 m DSM ASSEMBLED** (spatial session, from the 597 Euler blocks): 42,222 tiles, both bands 38.56 GB, round-trip
  vs the pilot 0.5 m mosaic |diff| max 0.050 m = quantisation → PASS. Numbers in RESULTS §6. Euler blocks kept locally until the next
  disk audit (56 GB).
- **2026-09-04 23:21 EULER: NATIONAL 2 m DSM BLOCKS COMPLETE + PULLED** — 597/597 regions (56 GB, `v2/spatial/euler/out/dsm2_blocks/`); handed to the
  spatial session for `fetch_dsm2_national.py --from-blocks`. Sidecars complete (register in RESULTS §6). NE retries + Aargau array still running.
- **2026-09-04 22:20 HOST-RAM WINDOW (sequencing):** s35 region-axes derive was oomd-killed 20:46 (its ~45 GB + the FD gather ~40 GB +
  screener + spatial); relaunched 22:14 at a 70 G gate, holds ~45 GB until ≈ 02:30, then s36 (~20 GB) overnight. Rule relayed to the
  local-axes and spatial sessions: any ≥ 30 GB job in that window enters `_gated_run.sh` at need ≥ 45 G. Both cards released after F16.
- **2026-09-04 22:08 F16 FULLY CLOSED — annotate re-run on the repaired images (rc=0):** 30/30 axes, mean frame overlap@15 4.73, median
  rank-corr vs caption T1 0.25 (unchanged from 09-02), 360,000 word→patch rows, 0 sides skipped. GPU 1 released to the spatial extent
  test and the patch chain (flag). Outputs `dinotxt_bridge/{certification.json,axis_cross_channel.json,axis_patch_terms.json,
  axis_patch_index.parquet,axis_term_scores.parquet,DINOTXT_BRIDGE_CERTIFIED.marker}`; 09-02 run under `PRE_F16_2026-09-02/`.
- **2026-09-04 22:15 EULER ROUND 2 STATE:** sidecars **200/200 chunks DONE** (pulling home); DSM2 blocks 397/597 (all 6 chunks submitted,
  ~8 s per region); Neuchâtel 770/859 tiles — 14/17 regions complete, 3 regions failed on a zero-point COPC (`StopIteration` inside the
  pool → guarded in both fetchers, tasks 4/10/13 resubmitted); **Aargau array submitted** (196 municipalities, ≤3 concurrent). Scratch
  891 GB / 2.5 TB. **Pull of the ~1 TB Neuchâtel raw needs the user's 2 TB drive connected** (root has 1.1 TB free but DSM2 + AG + local
  products also need room).
- **2026-09-04 21:48 F16 CLOSED — bridge re-certification on the corpus pixels PASSES, unchanged:** median frame AUC 0.7706 → 0.7753,
  75 % of terms > 0.55 (both), same 24 terms, all three gates; per-term ΔAUC median −0.0004 (min −0.006, max +0.109). Accepted with
  deviation annex 2 (`dinotxt_bridge_prereg.md`); captions stand (route (b) not needed); annotate re-running on GPU 1 (~25 min) for
  pixel-consistent axis annotations. **577 GB quarantine DELETED 21:49** (user: reclaim as soon as safe) — it lived on **DISK_1** (`v2_data/corrected_crops/mapillary_expansion` is a symlink to `/media/jubooz/DISK_1/v2_redownload/mapillary_expansion`), so DISK_1 went 192 → 707 GB free, not `/`. The structural guarantee
  (resolver + lint + hook) stays. Both other lanes cleared GPU 1 for this under the user's F16-first ruling.
- **2026-09-04 21:45 OWNERSHIP: the screener units (`exp-screen-resume-waiter`, `exp-screen-missing-waiter`) pass to the pipeline session**
  (it sequences the GPUs around the F16 certify OOMs); the Euler-for-Spatial session keeps the Euler lane only.
- **2026-09-04 21:07 F16 REPAIR DONE (rc=0, 3 h 43 min, USB-bound):** 17,409 caption frames checked against the tar their embeddings came
  from; **12,543 JPEGs replaced** — mapillary_expansion 10,399/11,812 differed (88.0 %; grey-level |diff| median 5.1, p90 18.8),
  mapillary_sequence 2,144/5,597 (38.3 %; median 5.6, p90 19.2) — higher than the diagnostic sample's 68 %/28 %. Old files in
  `caption_campaign/images_VOID_F16/`; audit `outputs_v2_7b/f16_caption_image_audit.{parquet,json}`; 0 unresolved, 0 tar errors.
  Bridge certify now launching on GPU 0 (gated 30 G) → comparison with the 09-02 certification.
- **2026-09-04 19:54 PATCH STREAM CERTIFIED** (patch session): `outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker`; gates A1 / A2 / B / D / F all
  PASS, C4 / C8 / E characterized (`certification/certification_report.json`, certified: true). Downstream (region axes s35, SAEs,
  terms) can start. My screener resume-waiter pointed at the marker's real location (outputs root) and re-armed → screener resumes
  on GPU 0 through the 65 G gate; missing pass chains after it.
- **2026-09-04 19:54 PATCH STREAM CERTIFIED** (`outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker`, code sha 9b6411af…, contract
  `vitl-patch8x8-int8-maxabs-v1`): gates A1 (7B glue identity) / A2 (ViT-L global vs bridge) / B (24-term language reproduction) /
  D (int8 vs reference) / F (batch invariance + throughput) all PASS; C4/C8 (cross-model region correspondence) and E (head effect)
  CHARACTERIZED; stream complete 2,027/2,028 stems (expansion-001330 unresolvable, the registered exception). **Unblocked by this
  one event:** s35 region axes → s36 region SAEs → s37 region terms (post-sweep chain, automatic), the DINO-frame environment
  axes (`env-axes-fd-waiter`), the screener resume (`exp-screen-resume-waiter`), and the two allowlisted tar-glob migrations
  (patch session). F16 repair at 1,100/1,422 tars → bridge certify on GPU 0 ≈ 20:15.
- **2026-09-04 19:25 SEQUENCING: 7B fit-sample passes DONE (g1 18:20, g0 19:08, helper g1b + final merge 19:23, all rc=0); patch chain on
  its CPU arms A1/C8 → marker pending. Both GPUs idle → the spatial session launched `spatial-extent-test` on GPU 1 (gated 16 G,
  ~1.5 h) under the user's own condition ("until the patch work finishes" — no patch/7B unit running); GPU 0 reserved for the F16
  bridge certify (repair 1,000/1,422 tars at 19:11 → ≈ 19:45).
- **2026-09-04 18:00 EULER ROUND 2 — two more cluster facts, both handled.** (1) My three round-2 sbatch files lacked the PDAL/`set -u`
  activation fix → every dsm2/ne task died in 7 s; fixed (commit 16c3197), stale arrays cancelled, resubmitted. (2) The public share
  enforces a per-user SUBMITTED-jobs limit (array tasks count): the 597-task DSM2 array was rejected (`QOSMaxSubmitJobPerUserLimit`)
  while ~217 tasks were queued; a 100-task chunk was accepted at 257 queued. DSM2 now goes in 100-region chunks, the next one submitted
  automatically when the queue drops below 160 (local submitter loop). Live: sidecars 60+/200 chunks done, sp_ne 17 regions pending,
  sp_dsm2 chunk 0–99 pending. Aargau (196 tasks) waits for NE to be pulled.
- **2026-09-04 17:50 EULER ROUND 1 VERIFIED — IDENTITY CHECK PASS on both tiles.** The Euler fetch/prep path (fetch_pilot_data.py +
  prep_rasters.py on a compute node through the proxy, 4 min for both tiles) reproduces the local pilot inputs exactly: Montreux
  2559-1142 **129/129 windows**, Rorschach 2757-1260 **109/109 windows** — point counts, class histograms, voxel counts and raster
  samples all with zero difference (`euler/out/identity/identity_*.json`). Sidecar array running (chunks landing on scratch).
  **Round 2 submitted:** `sp_dsm2` (597 regions → national 2 m DSM blocks) and `sp_ne` (17 Neuchâtel regions, ~1 TB raw, lossless);
  Aargau (`sp_ag`) follows once NE is pulled, to stay inside the 2.5 TB scratch. None of round 2 depends on the max-extent GPU test
  (no thinning is applied on Euler; the encoders stay local).
- **2026-09-04 17:30 EULER PROXY VERIFIED FROM A COMPUTE NODE** (job 12849385: `module load eth_proxy` → proxy.service.consul:3128; swisstopo
  STAC 200, SITN STAC 200). Round 1 resubmitted with the proxy preamble: `sp_identity` (Montreux + Rorschach inputs) and the 200-task
  `sp_sidecars` array. Next: pull, run identity_check.py locally on the Euler tiles vs the pilot → PASS releases round 2 (DSM2 blocks, NE, AG).
- **2026-09-04 17:05 EULER (Euler-for-Spatial session owns execution from 16:25):** round 1 (sidecars 12847278, identity 12847281) had
  started — every task failed its STAC calls with `Cannot assign requested address`: **Euler compute nodes have no direct internet**;
  login nodes reach data.geo.admin.ch (HTTP 200). Both jobs cancelled; all five sbatch scripts now `module load eth_proxy` (fallback:
  explicit proxy.ethz.ch:3128 exports) before any network call; a compute-node proxy test job (12848857) is queued on priority.
  Resubmission of round 1 waits for that test to show the STAC endpoint reachable from a compute node.
- **2026-09-04 16:25 EULER ROUND 1 HANDED TO THE "Euler for Spatial" SESSION (user).** State at handoff: jobs 12847278 (`sp_sidecars`,
  200-task array) + 12847281 (`sp_identity`) PENDING on priority; env `$HOME/envs/spatial_cpu` built (Miniforge under `$HOME/miniforge3`,
  symlinked `miniconda3`); package at `$HOME/landscape_signatures`; sbatch activation fix committed 3c352f2. Owed by that session:
  confirm the first task logs pass activation; on completion `pull_from_euler.sh` → local `identity_check.py` (129 Montreux windows +
  Rorschach) → PASS releases round 2 (national 2 m DSM: `pilot/fetch_dsm2_national.py` + a block-emitting sbatch, `SUBMIT_RASTERS=1`).
  Plan: `v2/spatial/euler/DEPLOY_PLAN.md`. The pipeline session keeps sequencing/records only; its Euler queue monitor is stopped.
- **2026-09-04 16:20 EULER ROUND 1 RESUBMITTED as 12847278 (`sp_sidecars`) + 12847281 (`sp_identity`).** First `sp_identity` (12845977)
  FAILED in 8 s: the env's PDAL `activate.d` script references an unset variable and the sbatch ran `conda activate` under `set -u`;
  fixed (activation outside `set -u`, `PDAL_DRIVER_PATH` defaulted; commit 3c352f2), resynced, the untouched sidecars array cancelled
  and both resubmitted. Both PENDING on priority.
- **2026-09-04 16:04 EULER ROUND 1 SUBMITTED (user approved 16:00; key installed by the user).** Probe OK (eu-login-20, empty queue,
  scratch mounted); package synced (~2 MB) to `$HOME/landscape_signatures`; Miniforge + `envs/spatial_cpu` built; **jobs 12845975
  (`sp_sidecars`, 200-task array) and 12845977 (`sp_identity`, Montreux + Rorschach)** submitted, both PENDING on priority.
  `sp_rasters` withheld (round 2 = the national 2 m DSM job). Log: `v2/spatial/euler/` + Euler `/cluster/scratch/jubooz/spatial/logs`.
- **2026-09-04 16:40 EULER DATA-QUALITY LANE: NE + AG fetchers tested; GE dropped (user: no manual extraction; no scriptable route).**
  Neuchâtel 135–217 pts/m² (815 scene tiles, ~1 TB raw); Aargau measured **76 pts/m² (53–114 per tile)** on Wiliberg, 196 municipalities /
  2.24 M frames, per-tile layout with source_id + year provenance (loader authority); national 2 m DSM block builder verified against the
  spatial session's reference (0.05 m bound); sidecars + identity check ready. All arrays committed; nothing submitted to Euler yet.
- **2026-09-04 15:51 QUARANTINED (user: "reclaim the 577 GB as soon as it is safe"):** `v2_data/corrected_crops/mapillary_expansion/native`
  → `_NONCANONICAL_QUARANTINE_F16` (1,330 tars, 577 GB; 0 open handles; every basename has a canonical copy in the index).
  Reversible rename now; **deletion when the bridge re-certification on the repaired images is accepted** (proof that no consumer
  needs those pixels). `corpus_tars.build` now ignores `*QUARANTINE*` and `_hold_native` paths as candidates.
- **2026-09-04 16:50 CANONICAL TAR INDEX REBUILT with the candidates file** (`outputs_v2_7b/canonical_tar_candidates.parquet`: 5,988 copies
  of 3,900 basenames across 6 roots; sha1 spot-check 8/8). Non-identical duplicates = exactly the F16 culprits: `v2_data/corrected_crops/
  mapillary_expansion/native` (1,330 tars ≠ the embeddings' tars), `mapillary_sequence/_hold_native` (37; standing rule: never audited —
  excluded by the resolver, left untouched) and 3 Data_1 expansion tars whose canonical copy is `expansion_crops/qc_retained_sample`.
  The DISK_1/DISK_2 offload copies are byte-identical mirrors (identity verified). **Quarantine proposal (needs user go):** rename
  `v2_data/corrected_crops/mapillary_expansion/native` → `mapillary_expansion/_NONCANONICAL_QUARANTINE_F16` so no stale glob can
  ever find those pixels again; nothing else moves.
- **2026-09-04 16:20 USER: "delegate work to Euler asap" → deployment prepared, blocked only on Euler access.** `v2/spatial/euler/deploy_to_euler.sh`
  (one shot: rsync the built package — code, region/tile tables, registry; no rasters/LiDAR — build the CPU env, submit `sp_sidecars`,
  `sp_rasters` (582 regions), `sp_identity`; idempotent) + `pull_from_euler.sh`. None of these jobs depends on the max-extent verdict
  (that gates only the encoder pass, which is local). **Blocker: `ssh euler` → "Permission denied (publickey,keyboard-interactive)"** —
  this box has no key on Euler; the user must complete the ETH login once (`ssh-copy-id jubooz@euler`), then the deploy runs.
- **2026-09-04 15:55 USER: use Euler wherever it raises spatial data quality.** Next build: cantonal dense-cloud fetchers (NE STAC COPC,
  AG per-municipality API, GE SITG extractor) → per-tile LAZ in a documented class schema + provenance, thinned only where denser than
  0.16 m spacing (spatial contract); routes being probed now. Recorded in DECISIONS §8.
- **2026-09-04 15:40 TAR MIX-UP GUARANTEE IN PLACE (user order).** (1) `corpus_tars.open_tar/verify_identity`: size + mtime_ns/sha1
  checked against the extraction record at every open; secondary copies refused (self-test). (2) `lint_no_tar_globs.py` +
  `config/tar_reader_allowlist.yaml` (74 reasoned entries; new files never exempt) in the versioned pre-commit hook
  (`core.hooksPath=scripts/git-hooks`) with the secret scan. (3) s30 / screener / missing pass migrated to the resolver; the bridge
  fallback + the patch extractor's glob fallback migrate after `PATCH_STREAM_CERTIFIED` (sha-pinned). Candidates file for the
  quarantine list being rebuilt. F16 repair: ~2,500 caption JPEGs replaced so far; the expansion tars stream from the USB drive at
  ~55 MB/s ⇒ repair ≈ 19:00, then certify on the idle 5090. `results_1_audit.md` F16 guarantee section; `DECISIONS.md` §10.
- **2026-09-04 15:40 EULER SPATIAL PREP — BUILT + LOCALLY TESTED** (`v2/spatial/euler/`): region grid (582 × 10 km; 50,722 tiles);
  regional 0.5 m DSM / 2 m DTM mosaic builder — **byte-identical to the pilot rasters** over the Montreux overlap (5,000 samples, max
  diff 0.0 m); per-tile sidecar builder (surveys, latest year, generation, COPC header density via HTTP range — 27.2 pts/m² measured
  on a gen-2 tile; nominal for gen-1 zips); identity-check script (129 Montreux windows: point count, class histogram, voxel count,
  raster samples) — A-vs-A self-test PASS 129/129 in 25 s; SLURM arrays for all three + the CPU env. Nothing submitted to Euler yet: waits for
  the max-extent GPU test (user ruling) and Euler access.
- **2026-09-04 15:30 USER: the pipeline session keeps the pipeline and tasks in order; it does not write the Euler-for-spatial
  scaffolding** (`build_scene_asset.py`, `identity_check.py`, CPU env) — that stays with the Euler/spatial lane sessions; the
  EULER_PLAN §1 line "the pipeline session writes …" is superseded. Pipeline session's open work: F16 route (a) (repair running →
  certify → compare → deviation or route (b) → annotate → consumer audit/quarantine proposal), lane sequencing, records.
- **2026-09-04 15:25 F16 HANDOFF TAKEN (pipeline session) — route (a) running.** `scripts/one_off/f16_repair_caption_images.py`
  (unit `f16-repair`, gated 20 G, CPU): for the 17,409 caption frames of mapillary_expansion + mapillary_sequence it resolves the tar
  the EMBEDDINGS came from (`corpus_tars.resolve`, never a glob), extracts the exact member bytes, and where they differ moves the
  old JPEG to `caption_campaign/images_VOID_F16/` and writes the corpus pixels in place — the DATA is repaired, the marker-pinned
  bridge module is untouched (the patch chain's sha pin on it stays valid). Audit → `outputs_v2_7b/f16_caption_image_audit.{parquet,json}`
  (per source: fraction differing, grey-level diff, replacements). Smoke: 40 sequence frames, 90 % differed. Next: re-run the bridge
  `certify` (GPU 1, ~15 min) on the repaired images → compare with the 09-02 gates (median AUC 0.771; 75 % > 0.55) → accept with a
  dated deviation or escalate to route (b); then re-run `annotate`; then the consumer audit + quarantine proposal for the secondary roots.
- **2026-09-04 16:10 F16 HANDOFF → pipeline session (user: "this task belongs to the pipeline session").** What the Euler branch
  established before stopping: (i) every 7B CLS shard's `rows.json` records tar_path + size + mtime_ns + sha1 at extraction — the
  embeddings' own provenance; (ii) aim (07-24), vjepa2 (07-28) and 7B (08-02) all read the ORIGINAL expansion tars, which were replaced
  on 08-05 by the re-corrected Data_1 tree (no on-disk copy matches the recorded sha1; the screener certified Data_1 as equivalent,
  median cos 0.9985); (iii) google/apple/… duplicates across `v2_data` and the DISK offloads are byte-identical mirrors (sha1 =
  recorded); (iv) SIZE ALONE IS NOT IDENTITY — expansion-001104's Data_1 copy has the recorded size and a different sha1, so identity
  must be size + (mtime_ns or sha1); (v) the caption images match the SECONDARY copies. Draft resolver `graph_pipeline/corpus_tars.py`
  (uncommitted, first version — its size-only rule is wrong per (iv); no index written). User rulings: route (a) then (b); origin of the
  two trees, canonical = rows.json tar_path per source, consumer audit, then quarantine/delete only with explicit go.
- **2026-09-04 15:20 F16 — caption images ≠ corpus pixels for ~40 % of caption frames (Mapillary).** Found by the patch session's
  certification arm A2; verified + root-caused here: the 08-13/14 caption extraction read the SECONDARY tar roots (pre-fix first-wins glob,
  same defect class as the screener's voided 9 %); captions for 68 % of mapillary_expansion / 28 % of mapillary_sequence frames describe a
  sibling image version (mean |diff| 2–18 grey levels on my sample). Inherits: caption corpus, axis pole concepts, DINO.txt bridge ground
  truth, §18 naming. **User decision:** (a) measure first — re-embed the affected frames from canonical tars, re-run the bridge frame-AUC
  against the existing captions (~30 min GPU), accept with a deviation if the gates hold; or (b) re-extract + re-caption ~22k frames × 4
  models (GPU-days). `results_1_audit.md` F16.
- **2026-09-04 14:22 PATCH STREAM SWEEP COMPLETE: 16,576,564 / 16,576,564 rows over 2,028 shards** (patch session; started 15:02
  09-02, TF32 from 22:15, one reboot). Post-sweep chain running: certification arms → 7B fit-sample 8×8 pass (GPU 0) → marker → region
  axes / SAEs / terms. Screener resume-waiter re-armed 14:25 to block until the certification marker exists (closes the gap before
  certify-1 is admitted).
- **2026-09-04 13:15 SPATIAL STORAGE RESOLVED without a purchase (spatial session's design, adopted):** the FIELD is the artefact, the
  national LiDAR is a transient input streamed by 10×10 km region (~12 GB, ~2 min each), encoded once, deleted; persisted outputs ≈ 200 GB
  (field cells + scene reads + class pools) fit the 2 TB drive. Euler's role shrinks to CPU preprocessing (regional DTM/DSM mosaics,
  provenance sidecars, pre-cut windows for the dense cantonal clouds). Two-tile identity check unchanged (129 Montreux window centres
  dropped in `spatial/euler/`). `spatial/EULER_PLAN.md` §5b revised.
- **2026-09-04 12:55 SPATIAL ASSET FOOTPRINT MEASURED — it does not fit.** Frames occupy 38,683 of the country's 1-km tiles; with the 3×3
  neighbourhood the lossless COPC asset needs 50,722 tiles ≈ 5.1–7.6 TB (2 TB drive, Euler scratch 2.7 TB, local free 1.5 TB). Options
  put to the user in `spatial/EULER_PLAN.md` §5b: transient waves (encode-then-delete, embeddings persisted), buy ~8 TB, or a registered
  coarser thinning (~3 TB, still too big). Screener resume-waiter re-armed to block only on vitl-patch*/certify-1/7b-sample/certify-2.
- **2026-09-04 USER: Euler share = 48c/128G/no GPU/24 h/2.5 TB scratch; asset home = an empty 2 TB drive; wait for the max-extent GPU
  test; GO on the two-tile identity check.** Recorded in DECISIONS §8 and `spatial/EULER_PLAN.md` §5–6; spatial session asked who owns the
  asset builder (tile → COPC with the §2.2 law); Euler-side scaffolding (CPU env, sbatch array, fetch loop, identity check) is this session's.
- **2026-09-04 EULER PLAN (designed, not executed; user: public share = 48 cores / 128 GiB / no GPUs).** `v2/spatial/EULER_PLAN.md`: Euler
  takes the spatial leg's download + CPU half — pull the ~3 TB / ~41k swissSURFACE3D tiles and build the national COPC scene asset
  (LoD thinning per §2.2 baked in, provenance per tile) as a SLURM array of ~110 geographic batches (~4–8 h wall-clock + queue);
  one ~1 TB transfer back; local GPUs then run the ~850k window forwards (~1 day). Encoders, SLFM, SAEs and MCCA nulls stay local
  (no GPUs on Euler). Rigor: two-tile identity check vs a local build before any national batch. Four items open for the user (§5).
- **2026-09-03 15:11 DISK RECLAIM (user approval 15:05):** deleted the v1 secondary-backbone outputs on `/` (`graph_pipeline/outputs_vith16plus`,
  `outputs_vjepa2`; 388 G) and the regenerable intermediates of the synthetic scene/sequence-collapsed M2/M4 runs (21 memmap/kNN/MST
  files; reports, JSON and markers kept — 61 files remain). **`/` free: 537 G → 1.1 T** (plus 141 G from caches earlier today).
  NOT deleted, and the earlier candidate list was wrong about it: `EXTERNAL_4/hf_cache_main` is the user's MAIN Hugging Face cache
  across projects (~40 models with no other copy); `DISK_2/hf_cache` is only the dinotxt-era project override. Recorded in memory.
- **2026-09-03 14:45 (pipeline session) after the 14:38 reboot:** patch stream DOWN (last shard 412/2,028 at 14:28; relaunch is the
  patch session's); both GPUs idle; DISK_1 mounted via ntfs-3g/FUSE (ntfs3 refused: dirty flag) — writes slower, 1,638 patch files intact;
  **user decision: ntfsfix / chkdsk on DISK_1 before trusting the kernel driver again.** My waiters re-armed: `exp-screen-resume-waiter`
  (now waits for the patch stream to be ACTIVE then inactive; 30-min fallback) and `exp-screen-missing-waiter`. Monitor re-armed.
- **2026-09-03 13:10 WORKSPACE + DISK + COMMIT.** Root cleaned (broken `baukultur_vpr` symlink removed; stray extract logs → `v2_data/logs/`;
  v1 test record → `v1/`; `.bak` drafts → `v2/archive/`; `__pycache__` purged). **Reclaimed 141 GB on `/`** (pip 89 GB + uv 62 GB + conda
  pkgs 5 GB caches; no env touched): 379 → 520 GB free. `.gitignore` hardened (training data, checkpoints, embeddings, `.npz/.pt/.bin`,
  scratch, vendored model repos). **A Mapillary API token was hardcoded in three ingestion scripts** (never committed; now read from the
  gitignored `.env`) — rotate it. **Committed `69c5080`** (882 files: consolidated records + every instrument fix + lane results).
  Reclaim candidates NOT deleted (user decision; consumer audit in the 13:10 report): v1 secondary-backbone outputs on `/`
  (`outputs_vith16plus` 193 G + `outputs_vjepa2` 195 G); synthetic-battery intermediates (`outputs_synthetic/{scene,seq}_collapsed_7b`
  mmaps + kNN ≈ 130 G — reports/markers must stay); duplicate HF cache `EXTERNAL_4/hf_cache_main` 222 G (`HF_HOME` is `DISK_2/hf_cache`);
  `~/.cache/torch/hub` 41 G (hub weights — keep). KEEP: `training_data_v2_*` (699 G; the patch stream and certification read the CLS
  shards), `Data_2/Shards` (1,001 original v1 scrape tars — source, never delete), `DISK_1/v2_redownload` (source tars).
- **2026-09-03 02:41 LOCAL AXES DONE** (A 20 / B 130 / C 179 axes over 45 / 38 / 13 zones): almost all are **global-missed** (shared across
  ≥80 % of zones — structure the K=30 frame did not reach), essentially none zone-specific; B14 closure median 0.084 (local axes close
  ~8 % of the adequacy gap); **140/281 axes nuisance-suspect, capture source dominating (η²_source medians A 0.422, B 0.137, C 0.087).**
  Characterized, not gated. `RESULTS.md` §3.
- **2026-09-13 21:39 spatial leg — FROZEN by user ruling (record + report only) until the usage credits reload ("tomorrow at 10pm").** Nothing in flight; hand-over sent to the local-axes session (holds all machine tasks from 21:30). Open for the user after the reload: far-level node grid on a card (1.5 GPU-h) · the two quality levers → seven-site re-test (~2 GPU-h) · design-draft ownership · Euler: NE scratch purge ≈ 09-19 (drive or re-fetch), AG Geodatenshop order.
- **2026-09-05 16:02 spatial leg — Neuchâtel 2022 cloud complete on Euler** (859/859 corpus tiles, 3,436 COPC parts, 929 GB lossless, provenance + sha1 per part; Aargau following). Agreed with the Euler session: the cantonal OVERLAY pass (ruling 5) streams per region from Euler scratch (rsync → encode → delete), no local staging; open point = scratch retention vs the 2–3 week wait behind the patch lane + national run (touch-sweep or a user-chosen drive). Register: canton refilled by frame majority (NE 1,063 / AG 2,037 / GE 800 tiles) with an in_ch flag being added so out-of-CH tiles (nearest-canton artefact) are nulled — use canton only where in_ch.
- **2026-09-05 15:40 spatial leg — national rasters moved to DISK_2** (ruling 6): `glo30_national` 9.4 GB + `dsm2_national` 77.1 GB copied byte-exact to `/media/jubooz/DISK_2/landscape_signatures/spatial/` (rsync 1.04 GB/s, 77 s), `pilot/data/{glo30,dsm2}_national` are now symlinks; root copies removed after the reader check. `encode_ladder.py --nodes` built + CPU dry-run PASS (fill 1.00 at L5–L13); CH-wide far-level node set `euler/national_nodes_4km.csv` = 2,824 nodes (4 km cells containing an in-CH scene tile per the final `in_ch` flag; 33,595 such tiles / 15.50 M frames) → 25,416 forwards ≈ 1.5 GPU-h; analysis `national_ladder_analysis.py` written (decay curve, feature-kNN geography, level CKA). Register note: the canton column is null throughout (Euler asked for a refill).
- **2026-09-05 15:36 spatial leg — six user rulings recorded (DECISIONS 2026-09-05 ~15:30):** 5 GPU-days on both cards for quality · Utonia only nationally · national far-level node grid approved · run after the patch lane · cantonal clouds as an overlay pass · DSM/GLO-30 to DISK_2. In motion: DSM + GLO-30 copy to DISK_2; `encode_ladder.py --nodes` (CH-wide node grid) being built; quality-lever proposal for the extra budget goes to the user before any re-test.
- **2026-09-04 23:37 spatial leg — NATIONAL 2 m DSM ASSEMBLED + VERIFIED** (`fetch_dsm2_national.py --from-blocks`, 597 Euler blocks → `v2/spatial/pilot/data/dsm2_national/`, mean + max bands 38.6 GB each, 42,222 tiles = every corpus tile the 0.5 m raster STAC has; 2.5 min). Round trip vs the Montreux pilot mosaic: 12.25 M cells, coverage 1.0000, |diff| max 0.050 m on both bands = quantisation only, PASS. Coverage 0.545 of the bbox (CH = 0.535 → complete); heights 193–4,596 m; tile years 2019–2025 (2020 10,213 · 2024 10,813 the modes). Two assembler fixes on the way (env with pyproj; clip blocks overhanging the grid edge). The far-field supply for the national field is now complete: GLO-30 (CH + 410 km) + 2 m DSM national + per-tile point clouds via the Euler register.
- **2026-09-04 23:02 spatial leg — MAXIMUM-EXTENT TEST COMPLETE** (unit `spatial-extent-test` END rc=0 23:00; GPU 1 released). Seven sites × W1–W4 + L5–L13 (409.6 km), Utonia, cycle 2024, bf16 — 57 files under `v2/spatial/field/` + `embed/`; write-up `v2/spatial/EXTENT_NOTES_utonia_c2024.md` (`extent_analysis.py` fixed to accept the bf16 files and extended to the field levels). Result: the far-field SUPPLY reaches every site at every level (fill 1.00 through L12, 0.98–0.99 at L13 = mosaic border), sources hand over as designed (DSM2 → DSM/DTM at L7 → GLO-30 from L8), no OOM, 0.2 s per far node. What seven sites cannot measure: whether the far levels order places by distance (1 node per site from L9; ρ on 21 pairs swings −0.36…+0.31) — that needs a wide site sample, cheap with the ladder (national L8 grid ≈ 16 k nodes ≈ 1 GPU-h). Field levels: between/within 1.13–1.18 (cells within a site nearly as diverse as across CH); encode W1/W2/W3/W4 = 0.99/2.06/4.06/0.70 s per window (W2–W3 ran at 657 k/811 k voxels above the fp32-era 375 k cap without OOM in bf16). Next: register the field (stage 1) and pick the site sample for the far-level ordering measurement.
- **2026-09-04 22:51 spatial leg — extent test: Scuol + Chiasso complete through L13, Zermatt W1 landed (W2–W4 + ladder running, then `extent_analysis.py`).** Per-site W1 measurements added (`FIELD_NOTES_utonia_2719-1081_…`, `…2623-1096_…`): coherence ρ(sep) r = 25/50/100 — Chiasso +0.32/+0.34/+0.41 · **Zermatt +0.44/+0.55/+0.71** (the strongest of the seven; alpine relief); image partial ρ — Chiasso +0.29/+0.22/+0.18 · Zermatt +0.19/+0.22/+0.16 (nulls ~0.00). Image space's own place-structure ρ(sep, d_img): Chiasso +0.17, Zermatt +0.24 — Zermatt sits below that bound (geometry coherent, photos moderately place-structured, relation modest), so the bound is an upper limit, not a predictor. Field: Zermatt's correlation length is longer (d/global 0.42 at 0–30 m and still 0.94 at 250–600 m vs ≈1.0 elsewhere); Chiasso like the lowland sites (0.52 → 1.00). Class pools distinct at both (within 26–48 vs 49–55 between; Chiasso vegetation the least compact, 48). W4 has 0 class reads at every site by design (R = 800 m > POINTS_MAX_R → raster source, no classes).
- **2026-09-04 22:10 spatial leg — extent test RESUMED on GPU 1** (pipeline session's certify PASS 21:48, annotate done 22:08; card free). Driver skips the 18 files written; remaining Scuol W2–W4 + ladder, Chiasso, Zermatt, then `extent_analysis.py` → `EXTENT_NOTES_utonia_c2024.md`.
- **2026-09-04 22:09 spatial leg — national per-tile register landed from Euler** (`v2/spatial/euler/out/sidecars_national.parquet`, 50,722 tiles: latest survey year/item/href, generation, header-measured density, canton, registry candidates). Facts: 41,016 tiles have a swissSURFACE3D survey (gen-1 27,582 · gen-2 13,434; gen-2 density median 31.6 pts/m², p10 18.9 / p90 53.8 — confirms the registry's 32); the CH/non-CH split is the register's `in_ch` flag (final 2026-09-05, from the swissALTI3D catalogue): 8,468 tiles outside CH — 5,088 scene tiles / 1,072,125 frames (6.5 % of the corpus) → far levels from GLO-30 only, no near field (W1–W4 undefined); 1,238 in-CH tiles without a swissSURFACE3D survey — 590 scene tiles / 60,651 frames (lakes/gaps; VD 402 · TI 243 · TG 204) → near field from the 2 m DSM. `canton` = frame-majority canton inside CH, null outside — lane facts, not gaps. Scene-tile latest years: 2019 2,044 · 2020 7,436 · 2021 2,696 · 2022 3,469 · 2023 4,866 · 2024 9,600 · 2025 2,846. The national loader will read asset URLs + latest year from this register instead of STAC at build time. Euler: DSM2 blocks 397/597 (all submitted), NE 770/859 tiles, AG array (196 municipalities) submitted.
- **2026-09-04 21:41 spatial leg — per-site field measurements, five sites (W1 reads, `FIELD_NOTES_utonia_<tile>_…md`).** Coherence ρ(sep) at r = 25 / 50 / 100 m — Montreux +0.27/+0.34/+0.43 · Geneva +0.10/+0.15/+0.21 · Basel +0.27/+0.31/+0.39 · Rorschach +0.32/+0.42/+0.46 · Scuol +0.44/+0.50/+0.59 (nulls ~0.00). Image partial ρ — Montreux +0.34/+0.31/+0.26 · Geneva +0.17/+0.15/+0.13 · Basel +0.31/+0.33/+0.34 · Rorschach +0.37/+0.43/+0.46 · **Scuol −0.02/−0.02/−0.04 (= null)**. Field smoothness alike everywhere (d(0–30 m) 0.44–0.54 of global → 1.0 by 250 m); class pools distinct at every site (within 24–41 vs 50–56 between). The site-to-site spread of the image relation (Rorschach +0.46 vs Scuol 0.00) is the kind of variation the extent test exists to expose — a per-site MEASUREMENT, not a finding; Checked: the spread mirrors how spatially structured the IMAGES themselves are per site — ρ(separation, image distance) is +0.38 at Rorschach, +0.17 Montreux, +0.14 Scuol, +0.10 Geneva, with ordinary source mixes everywhere (Scuol: expansion 495 / google 204 / apple 172) — so the geometry's partial relation is bounded above by the image space's own place-structure; where photos barely vary with place, geometry cannot relate to them beyond proximity. A property of the test on 1 km² tiles, not of the encoder.
- **2026-09-04 21:39 spatial leg — extent test PAUSED for the pipeline session's F16 bridge certify** (my windows burst to ~21 GB on GPU 1 and OOM'd it twice). Stopped at the end of Scuol W1 (18 files written: Montreux W1 bf16 + fp32, W2–W4, L5–L13; Geneva, Basel, Rorschach complete; Scuol W1). Resume on GPU 1 when their ~6 min certify ends (their remaining GPU 1 job is ≤ 4 GB and shares); GPU 0 is the busy card (screener + s35 for ~4 h). Per-site field analyses for Geneva / Basel / Rorschach / Scuol W1 running on CPU meanwhile.
- **2026-09-04 20:30 spatial leg — FIELD MEASURED on Montreux (W1, bf16 and fp32; `FIELD_NOTES_*.md`).** (1) Window-pooled r = 100 m vs disc-encoded R = 100 m on the same 1,814 scenes: cosine median 0.901 (p10 0.871), kNN@10 overlap 0.66, CKA 0.92; no edge effect (cosine 0.904 at 0–25 m offset vs 0.899 at 25–50 m) — the field read is a close, contextualised relative of the disc embedding, not a copy. (2) Reads through the instruments: r = 25 m PCs@90 % 44 / coherence +0.265 / image partial **+0.339**; r = 50 m 28 / +0.336 / +0.312; r = 100 m 16 / +0.426 / +0.258 (nulls ~0.00) — same support trade-off as the ladder; r = 100 m read sits slightly below the disc encoding (+0.275 / +0.461). (3) Field cells: 1,151 at 25 m; cell distance 0.50 of global at 0–30 m rising to 1.00 at 250–600 m — a smooth field with ~100–200 m correlation length. (4) Class pools (r = 50 m): within-group median distance 27–36 vs 51–54 to other groups — ground / vegetation / roof / façade are clearly distinct element-family embeddings. (5) bf16 vs fp32, paired per scene (1,801–1,803 common reads): cosine median 0.996 / 0.998 / 0.999 at r = 25 / 50 / 100 m (min 0.973 / 0.985 / 0.990), field cells 0.996 — and that includes exact-vs-2 m-grid pooling; population statistics identical to the 3rd decimal. fp32 could not fit 3 of 129 windows at the 375k cap on the 4090; bf16 fits all ⇒ **bf16 is the production precision**. Note: the bf16 W1 file's `clipped` column comes from the first (slow) pooling code's wrong formula — cosmetic, regenerate at the end. Site loop (W1–W4 + far ladder × 7 sites) running on GPU 1.
- **2026-09-04 20:01 spatial leg — first field file + a pooling fix.** Montreux W1 (bf16): 129 windows, 1,151 field cells, 5,439 scene reads, 7,134 class reads, encoder 1.18 s/window — but 27 min wall, ~90 % of it Python pooling (radius queries over ~340k voxels × 1224-d per read). Replaced by `pool_grid.GridPool`: voxels accumulated once on a 2 m grid via sparse matmul (~2 s/window CPU), every pool an O(cells) masked sum; self-test vs exact voxel pools: worst deviation 0.71 % of the feature scale (2 m boundary on 25–100 m discs). National CPU cost ≈ 850k × 2 s ≈ 470 CPU-hours (overlappable with the GPU). Run stopped and relaunched 20:01 with the fix (bf16 W1 kept as the reference file; fp32 W1 re-runs in ~5 min).
- **2026-09-04 19:25 spatial leg — MAX-EXTENT GPU TEST LAUNCHED on GPU 1** (`spatial-extent-test` via `_gated_run.sh 16`), after verifying at 19:24 that both cards were idle and every 7b-sample/patch unit had ended rc=0 (only CPU certification + screen waiters running) — the user's hold ("until the patch work finishes") lapsed by its own condition; GPU 0 untouched; stoppable/resumable per file. Sequence: Montreux W1 bf16 → W1 fp32 (delta) → field analyses vs the disc embeddings → 7 sites × W1–W4 windows + far ladder L5–L13 → `extent_analysis.py`. Euler round 1 identity PASS on both tiles; round 2 (DSM2 blocks) running; sidecars 60+/200.
- **2026-09-04 18:15 spatial leg — measured densities in the registry; Geneva off the table.** AG measured on Wiliberg (6 tiles): municipality 76.3 pts/m², per tile 53–114 (registry 70; AGIS stated 85 ± 65). NE 135–217 (registry 175). **GE 2025 marked unusable** — SITG offers only an interactive extractor, no scriptable route, and the user declined manual extraction ⇒ GE scenes stay on the swissSURFACE3D floor. `canton_source_assignment.csv` regenerated. Asset layout for cantonal sources: `<root>/cantonal/<source_id>/<tx>-<ty>/<file> + provenance.json` (loader reads it).
- **2026-09-04 17:55 spatial leg — Aargau route confirmed (Euler session, 380a2e9):** AGIS delivers LAZ 1.4 km tiles named `<E>_<N>.laz`, classes 1/2/3/6/7/64; per-file provenance (footprint, measured density, class histogram, sha1) + a km-tile index; first density read may be well below the registry's 85 (to be measured and taken into the registry like NE). Loader made robust: file keys from swisstopo names or from the tile's `provenance.json` (year, source_id → class map) — re-verified on Montreux + Zermatt.
- **2026-09-04 17:45 spatial leg — DSM ROUND TRIP CLOSED.** The Euler session's `build_dsm2_region.py` (562bdc4; imports this lane's aggregate/encoding) produced the 2550-1140 block (98 tiles, 7.4 s); `fetch_dsm2_national.py --from-blocks` assembled it into the national grid; against the pilot dsm05 4×4 mean over 6.0 M overlapping cells |diff| max 0.050 m = the dm bound → PASS. `dsm2_array.sbatch` covers 597 regions; the 0.5 m mosaic builder is retired. Remaining for the DSM: run the array (round 2, after sp_sidecars + sp_identity, user approval), assemble, done.
- **2026-09-04 17:35 spatial leg — NATIONAL 2 m DSM JOB WRITTEN + LOCAL TEST PASSED** (`pilot/fetch_dsm2_national.py`; per the pipeline session the job script is this lane's, Euler runs it as round 2 of `euler/DEPLOY_PLAN.md` after sp_sidecars + sp_identity). Contract fixed with both sessions: 4×4 MEAN of valid 0.5 m cells (+ MAX band), uint16 decimetres offset −500 m (0 = nodata; int16 cm would overflow above 327 m), one national LV95 km-aligned grid (x0 2,485,000 / y_top 1,296,000 / 2 m / 174,500 × 110,500 = 38.6 GB per band), latest survey per tile with `tile_years.json`, idempotent (`tiles_done.txt`), meta in the glo30_national contract + scale/offset (reader updated), Euler region blocks assembled by `--from-blocks`. Test: Montreux 7×7 km, 49 tiles, 12.25 M cells vs a 4×4 mean of the pilot dsm05 mosaic → |diff| max 0.050 m (= the dm quantisation), coverage 1.0000. The 0.5 m tiles stream through a bounded cache and are never kept.
- **2026-09-04 17:00 spatial leg — RASTER PRODUCTS REDESIGNED (pipeline session's sizing check: per-region buffered mosaics = 3.5 TB, withheld).** New rule in `scene_cloud.source_for(voxel, R)`: every window with R ≤ 400 m (W1–W3, 0.32/0.65/1.3 m voxels) is cut from the streamed LiDAR returns (the 3×3 block serves it; returns keep vertical structure); W4–L8 (2.6–29 m voxels) read ONE national 2 m DSM (to be aggregated on Euler from the 0.5 m surface tiles over the 50,722-tile footprint, ~77 GB; the 0.5 m tiles stream through, never kept); L9+ read the national GLO-30 mosaic (done). No 0.5 m national product, no DTM (the field has no viewpoint datum). Dry runs: Montreux W1/W2/W3 = 129/42/18 point windows, W4 = 5 windows (site DSM fallback until the national 2 m DSM exists), L5–L8 dsm2, L9+ glo30. Registry: NE density corrected to the MEASURED 135–217 pts/m² (Euler sidecars); NE class 31 has no published legend (SITN asked) → 'other'.
- **2026-09-04 16:10 spatial leg — Euler-side builds landed (pipeline session, commits 6a25041 / 56e1581, user ruling 15:55 "use Euler wherever it raises spatial data quality"):** regional 0.5 m DSM / 2 m DTM mosaic builder (byte-identical to the pilot rasters on the Montreux overlap), per-tile provenance sidecars (surveys, latest year, generation, COPC header density), `identity_check.py` (A-vs-A 129/129 PASS on the W1 centres), Neuchâtel SITN 2022 fetcher (3,218 COPC parts; 815 corpus tiles / 143,993 frames; measured density 135–217 pts/m² vs the registry's 120; custom class 31 ≈ 1 %). This lane: **cross-schema class rule** in code — codes map by meaning into the 10 groups, noise removed first, unmapped → 'other' (pooled, never a named pool), absent groups simply absent; maps for NE/AG/GE written, NE 31 pending the SITN legend; `PointBlock(source_id)` records the raw class histogram. Read-time-only 0.16 m thinning confirmed (raw fetch lossless). AG's API is slow (probe running); **GE's cloud can only be ordered through SITG's interactive extractor — a manual order by the user.**
- **2026-09-04 spatial leg — STORAGE: the LiDAR is transient, the FIELD is the artefact.** The pipeline session measured the true footprint: frames sit in **38,683 distinct km tiles**, 3×3 neighbourhoods ⇒ **50,722 tiles ≈ 5.1–7.6 TB** — beyond the 2 TB drive and Euler scratch, so a persisted national LiDAR asset is impossible on owned storage. This lane's answer (sent): persist the field, not the cloud — 25 m cells ≈ 80 GB fp16 (16 GB at PCA-256), scene reads ≈ 55 GB, class pools ≈ 75 GB ⇒ ~200 GB total; stream LiDAR by ~10×10 km blocks (download ~2 min per block, hidden under GPU), encode the block's windows, delete the LAZ; GPU-bound at ~5–6 s per tile ⇒ ~60 4090-hours ⇒ ~1.5–2 days on both cards. Buying 8 TB buys nothing the pipeline needs; a coarser registered thinning cannot go below the W1 voxel (0.32 m) and saves only ~40 % anyway. Euler's CPU role becomes preprocessing without GPU: regional DSM/DTM mosaics for W3–W4 + far levels, provenance sidecars, and pre-cut window clouds for the dense cantonal sources. `PointBlock.from_asset` verified (mock asset from the Montreux tiles: identical 168,135,346 points). Decision on the option set is the user's (being put to him by the pipeline session).
- **2026-09-04 spatial leg — EULER hand-off agreed with the pipeline session.** Per the user's rulings relayed by that session: Euler (CPU, SLURM array) builds the NATIONAL SCENE ASSET (per-km-tile COPC + provenance) → `v2/spatial/EULER_PLAN.md`; the build waits for the max-extent verdict; a two-tile identity check (Montreux + one gen-2 site, Euler-built vs local) goes first; an empty 2 TB drive is the asset's home. Division: the pipeline session writes `euler/build_scene_asset.py` + sbatch + CPU env; this lane reviews thinning against §2.2 and provides the reader. Contract sent: lossless COPC preferred (the §2.2 law is a READ-time voxelisation, W1 = 0.32 m); if the 2 TB home forces thinning, keep-one-per-0.16 m-cell nearest-centre, only where the source is denser, recorded; per-tile provenance (registry source, per-tile latest survey year, measured density, class schema, thinning, noise classes removed); layout `<asset>/<tx>-<ty>/<swisstopo name>.copc.laz`; identity = identical counts/class histograms (lossless) or < 1 % at 0.32 m + pooled W1 cos ≥ 0.999 once a GPU is free. Built here: `PointBlock.from_asset` (3×3 from the asset layout, per-tile-latest rule) and `encode_windows.py --asset/--export-centres` (Montreux W1 centres exported to `field/windows_2559-1142_W1.csv` for the check).
- **2026-09-03 17:20 spatial leg — field pipeline CPU-VERIFIED + grid-sharing loss MEASURED.** Montreux tiles into **129 windows for 1,814 scenes** (stride 70.7 m, ~10 scenes/window, max offset 49 m, 341k voxels/window, point supply 0.07 s) — 14× fewer forwards than per-scene on a dense urban tile. Grid-sharing loss (`GRID_SHARING_NOTES.md`, R = 100 m embeddings): assigning a node's embedding at 25 m spacing keeps cosine 0.997 but only **0.59 kNN@10 overlap** and moves each scene 0.22 of the global scene-to-scene distance (50 m: 0.44 / 0.27; 100 m: 0.23 / 0.39) — fine-scale place structure varies within 25 m, which is exactly why the FIELD reads each scene at its own position instead of sharing a node vector; node-sharing is retained only for the far ladder levels (≥ 1.6 km). `_run_extent_test.sh` rewritten for the field edition (W1–W4 windows per site + far ladder levels + fp32/bf16 delta + window-vs-disc on Montreux); HELD.
- **2026-09-03 17:00 spatial leg — THE FIELD (windows) IS NOW THE PRIMARY ARTEFACT (user ruling; "start there, deepen if necessary").** Built: `encode_scenes.encode_dense` (per-voxel features + voxel centroids + majority LiDAR class per voxel), `encode_windows.py` (one forward per window at stride R/√2, windows only where scenes exist; outputs field cells on a 25 m grid, per-scene pools at 25/50/100 m with offset + clipped fraction, per-scene CLASS pools ground/vegetation/roof/façade at 50 m; bf16 default; resumable; `--dry-run`), `field_analysis.py` (window-vs-disc on the same scenes incl. edge effect; reads through the spike instruments per radius; field smoothness; class-pool separation). Cost model: ~850k window forwards nationally ≈ ~60 4090-hours ≈ **~1 day on both cards**; the bottleneck becomes LiDAR streaming (~3 TB footprint, download-bound). Ruling in `DECISIONS.md` §8. GPU still held (cards busy).
- **2026-09-03 16:30 spatial leg — SPEED LEVERS ADOPTED (user: "3–4 weeks is too long; adopt everything short of renting GPUs").** Cost model: per-scene levels at ~3.3 s/scene × 7.57M = ~6,900 4090-hours (~105 days on both cards) as first built. Adopted: grid-share every level above L0 (node spacing 25/50/100/200 m for L1–L4, R/8 above; scenes assigned to the nearest node, distance recorded; nodes restricted to cells that hold scenes), 300k-voxel budget (hard cap 375k), bf16 default with one fp32 reference run, L1-first staging. Code: `scene_cloud.py` (BUDGET), `encode_ladder.py` (SHARE_SPACING, --budget, --amp/--no-amp), `_run_extent_test.sh` (adopted config + fp32 delta run), `measure_grid_sharing.py` (loss at 12.5/25/50/100 m from the existing tile embeddings → `GRID_SHARING_NOTES.md`; run pending — the shell safety classifier is down at 16:30). Projection: L1 national ~4–5 days, full ladder ~2 weeks on both cards. GPU test still awaits the user's word on the idle cards.
- **2026-09-03 15:40 spatial leg — MAX-EXTENT TEST FULLY PREPARED: 7/7 sites** (swisstopo STAC back; Chiasso [2020] + Zermatt [2021 + 2022 re-flight] fetched). Loader rule fixed: **per 1-km tile the latest survey** (a site may mix years — Zermatt 8×2021 + 1×2022, Rorschach 8×2018 + 8×2024 gen-2; `years_used` persisted); empty-scene guard (lake surfaces). CPU dry runs clean at all seven sites; L13 fills 98–100 %. Only the GPU run (`_run_extent_test.sh`, ~1.5 h one card) remains — HELD pending the user's ruling on the idle GPUs.
- **2026-09-03 15:05 spatial leg — max-extent DATA: 5 of 7 sites ready** (Montreux, Geneva [LiDAR 2019 + gen-2 2025], Basel [2023], Rorschach [2018 + gen-2 2024], Scuol [2020]); national GLO-30 LV95 mosaic built (38,966 × 34,700 cells at 30 m, int16, CH + 410 km); CPU dry runs from Scuol/Geneva/Montreux: L13 (409.6 km) fills 98–100 % of the 600k budget from the national mosaic, L0–L2 at 96k–749k voxels. Loader now resolves each site's latest survey year (`cycle_actual` in provenance). **Chiasso + Zermatt blocked by a swisstopo STAC outage** (HTTP 500 'connection failed' on v0.9 and v1, 15:00) — an auto-retry watches the endpoint and refetches. GPU test driver still HELD (user ruling; GPUs idle since the reboot — user asked which).
- **2026-09-09 08:50 FULL TERM VECTORS: F3 + FDt DONE** (FD running, ~3 h). Whole-vocabulary Spearman per pole — F3
  captions–regions median 0.26; FDt captions–regions 0.22, captions–direction 0.19, regions–direction 0.50; every pair
  rises with the containment bar (0.95-bar poles 0.32 / 0.29 / 0.65). Sheets + full parquets in `env_axes/term_sheets/`.
  RESULTS §3f.
- **2026-09-09 02:40 F17b — STALE PROFILE CACHE CAUGHT.** Channel B caches a frame × term profile matrix (built 09-04 under
  the OLD vocabulary order); after the 09-06 16:41 vocabulary re-sort (F17) it was reused unchanged, so today's F3
  channel B re-run (02:22) read scrambled term labels (cached vs fresh profile corr 0.18; language_agree fell 18 → 9/70).
  Caught by the drop, verified by recomputation; `env-axes-full-terms` stopped before FDt's channel B. The cache is now
  keyed by `vocab_sha1` (stale file deleted), batteries re-pinned; relaunched as `env-axes-full-terms2` (channel B F3 →
  full terms FDt → FD). The 09-05/09-06 channel-B results (F3 rerun2, FD, FDt) predate the re-sort and stand; F3's 02:22
  channel_b.parquet is VOID until the re-run lands. Lesson recorded: every derivative of an ordered vocabulary carries
  its sha.
- **2026-09-08 23:40 FULL TERM VECTORS (user "Go": more than top-20).** Channels A and B now persist the whole-vocabulary
  vector per pole (`channel_a_full.npz` z/p, `channel_b_full.npz` contrast; channel C already had all terms in
  `term_coordinates.parquet`); batteries re-pinned. The sheet builder adds whole-vocabulary Spearman agreement per pole
  (A–B, A–C, B–C) and writes `term_sheets/<frame>_full.parquet` (one row per term × pole, capture flag). Queued as
  `env-axes-full-terms` (45 G): channel A re-run + channel B for F3 → FDt → FD (~4–6 h on the shared box). Interim
  sheets with C at top-20 rebuilt: FDt poles with a word shared by all three channels 51/134 (was 35 at top-5).
- **2026-09-08 23:15 TERM SHEETS (user: "include them, top terms … to mask capture nuisance terms and triangulate
  meaning/concepts").** Per axis pole and frame: channel A top-20 (z, FWER *), channel B top-20 (contrast), channel C
  top-20 (corr, *; s38c TOP 5 → 20, battery re-pinned, FDt/FDp direction re-run), capture-class terms marked, words
  shared by all channels listed — `O7/env_axes/term_sheets/<frame>_terms.{md,parquet}` (builder
  `scripts/one_off/env_axes_term_sheets.py`). Read-only freeze (user 2026-09-07) ended 22:00; first change after it.
- **2026-09-06 (afternoon) F17 GUARD IN s38b/s38c.** The patch session's 16:41 s37 relaunch re-sorted `region_terms/
  vocabulary.parquet` while the cached text matrices kept the old row order (defect F17, found by the pipeline session);
  the pipeline session verified my channel-B / channel-C runs are VALID (term_coordinates recorded the order they saw).
  s38b/s38c now refuse a text matrix whose meta `vocab_sha1` differs from the vocabulary in use (warn + record if the
  meta has no sha); batteries re-pinned. Rebuilt matrices (with sha) are the patch session's `text-matrices` unit.
- **2026-09-06 04:04 AMENDMENT 3 COMPLETE.** FDt characterized (64/67 environment, all national), channel B 21/134, channel C
  (covariance-weighted correlation, Amendment 3b) → three-channel triangulation: 20/134 poles share a word across
  captions, region tokens and direction; agreement tracks the bar (0.95-bar poles 41 % fully triangulated, ≤ 0.60 bar
  3–8 %). Direction naming adds place / crop / infrastructure specificity (zermatt · furka, cornfield · rapeseed,
  swiss plateau, black forest, electric train · tram); disagreements reported. FDp (patch-space, fit sample): K 22 /
  34, direction names coherent on the strong axes. RESULTS §3e. Nothing of this lane is running.
- **2026-09-05 22:10 FDt DERIVED — K@0.8 = 45, floor 67; the DINO.txt global head keeps the DINO-pair geometry (45/45
  principal cosines ≥ 0.8 vs FD-51, median 0.96; vs the trio 19/35).** Its attribute stage was refused by a stale marker
  (a peer edit of s37 again); the s38 pin is now narrowed to the source of the four s37 primitives used, battery
  re-pinned, `env-axes-fdt-post` queued (45 G) for characterization + channel B + channel C; `env-axes-fdp` (patch-space
  frame on the fit sample) admitted 22:09. RESULTS §3e.
- **2026-09-05 20:35 AMENDMENT 3 STAGE fdt OOM-KILLED at 10:36:58 (5 min after the FDt views loaded; nothing written) and
  RELAUNCHED** (gate raised 45 → 60 G; `env-axes-a3-waiter`, ManagedOOMPreference=avoid). Nine hours lost; ETA FDt ≈ 00:00,
  FDp ≈ 01:00 (2026-09-06).
- **2026-09-05 10:15 AMENDMENT 3 REGISTERED + BUILT + ARMED (user "Go ahead": triangulate terms in the shared DINO
  image–text space; rulings "top 5", "keep everything, no flags").** New frame FDt = 7B CLS × ViT-L DINO.txt global
  vector (s38 `--frame FDt`; global-field gather of all 16.6M rows running, ~40 min); the 11,571 terms are being
  embedded in the same global space (`text_full_matrix.npy`, GPU 0, ~25 min); `s38c_direction_naming.py` (battery 8
  gates PASS: planted term named at z 5.9, hub term not credited, coordinates, patch-space localization) = channel C
  (direction naming with a hub-corrected null), term coordinates + legibility + clusters, triangulation A/B/C; frame
  FDp = 7B CLS × mean aligned region token on the 200k fit sample with direction-based localization. Waiter
  `env-axes-a3-waiter` runs stage `fdt` (45 G) then `fdp` (30 G) when the two inputs land; ETA FDt ≈ 14:00, FDp ≈ 15:00.
- **2026-09-05 05:22 CHANNEL B FD DONE — DINO TRACK COMPLETE (all registered stages).** Agreement with the caption channel
  27/152 poles (81/152 share ≥ 1 word); one capture pole (axis 38: vehicle-mounted camera). Cross-channel agreement
  tracks the containment bar in both frames (bar 0.95 poles: 75–100 % share a word; bars ≤ 0.65: ~30 %) — the bar
  measures axis reality. Nothing of this lane is running; names for both frames await the user's approval (§9.3).
- **2026-09-05 05:04 DINO LOCAL AXES DONE (s34 on FD).** 209 within-zone axes (trio: 329), rung C median 9 (trio 14), all
  global-missed again; nuisance-suspect 68/209 (trio 140/329). **B14 adequacy: FD frame alone 0.426, +local 0.500, vs
  trio 0.185 / 0.264 and the pooled-PCA reference 0.551** — the DINO pair closes ~77 % of the local-adequacy gap by
  itself, ~91 % with its local axes. RESULTS §3d. Channel-B FD at ~60/76 axes; then the consolidated report.
- **2026-09-05 04:09 FD CHARACTERIZED — 76 axes: 73 environment / 3 apparatus-suspect / 5 seasonal / 0 source-bound /
  76 national (median range 4.4 km).** The DINO tail carries content the trio frame never surfaced: larch, glacier–
  crevasse–moraine, waterfall–stream, lake–reservoir, vineyard–cornfield, chalet–balcony–stone wall, fence–post, railway–
  catenary, gondola, tunnel–underpass, fog, hedge, scree, cliff faces, plus captioned place terms. RESULTS §3d. A second
  code fix on the way (family tags had 51 rows for 76 axes; report now extends them). s34 `--frame FD` (DINO local
  axes) and channel-B FD running.
- **2026-09-05 03:57 FD CHAIN RESUMED after a marker refusal.** FD attribution finished 03:55 (3/76 apparatus-suspect, 0/76
  capture-content, Ø clean); the extent stage then refused because the s38 marker pins s37's sha and the patch session
  edited s37 at 22:29 (its own marker valid). s38 battery re-run (PASS, re-pinned); `env-axes-fd-post` queued (40 G):
  extent → names → report → s34 `--frame FD`; channel-B FD armed at 35 G behind it.
- **2026-09-05 01:50 CHANNEL B (ViT-L patch-term evidence) DONE FOR F3** — word-level agreement with the caption channel
  18/70 poles (47/70 share ≥ 1 word); capture poles by channel B: axis 0 pos (dashcam), axis 29 both poles
  (watermark / wiper); localization maps place sky at the top rows and ground/field at the bottom (row 0 = top).
  Amendments recorded (word-level agreement; within-frame localization; `dirt` dropped from the capture list). RESULTS
  §3c. FD channel A at ~40/76 axes; FD channel B armed (35 G gate).
- **2026-09-04 22:35 FD DERIVED — K@0.8 = 51, floor K@0.5 = 76 (trio: 30 / 35); agreement ≥ 0.87 to the stop, stability
  binds.** Subspace overlap with the trio frame: 14 of 35 principal cosines ≥ 0.8; 13/30 registered axes inside the FD-51
  span; per-axis tags 3 general / 48 DINO-specific (rotation-sensitive — the subspace numbers are the statement). About
  35 axes at the convention (~55 at the floor) are DINO-pair structure the cross-family frame does not carry. RESULTS §3d.
  Attribution/extent/names of the 76 + s34 `--frame FD` running inside the same unit.
- **2026-09-04 21:15 FD DERIVE RUNNING (gather complete: 16,576,564/16,576,564 rows, 0 missing, 0 key mismatches).**
  k=0: λ 1.990 / pair 0.990 / containment 0.983 — the DINO pair agrees far more tightly than the trio. Instrument caveat
  recorded (RESULTS §3): the s32 null moves only 25.5 % of rows at n = 1M (equal-size block classes), so it is weak at
  the corpus scale; never the binding gate; fix listed in FUTURE_WORK.
- **2026-09-04 20:25 CHANNEL B BUILT + CERTIFIED (`graph_pipeline/s38b_channel_b.py`, 5 gates PASS: planted term recovered,
  absent from the opposite pole, localization cells exact with z > 5 vs < 3 elsewhere, Ø static).** Per axis pole: ViT-L
  region × term contrast over the 200k fit frames (fit8 gather, patch session 20:17), 8×8 localization z vs a block null,
  env share (channel B), overlap@10 with channel A → `language_agree`. Separate module so the running s38 lane stays
  sha-pinned. Waiter `env-axes-channel-b-waiter` armed: runs F3 when the text-term matrix lands (patch session building
  it on GPU 1), FD after FD's channel A. FD gather at 800/2,028 shards.
- **2026-09-04 19:58 FD (DINO-PAIR) STAGE STARTED.** `PATCH_STREAM_CERTIFIED.marker` landed 19:54:58 (patch session; five
  gating arms PASS); the 7B fit-sample 8×8 pass is complete (2,023 stems). The gather now resolves each sidecar through
  `patch_stream_index.json` (410 stems on DISK_1, 1,618 on EXTERNAL_4 after the reboot; battery re-pinned); waiter
  fired → `env-axes-fd` in the gated queue (40 G): gather 2,028 cls sidecars → derive FD (GPU 0 null) → family tags →
  attribution/extent/names/report → s34 `--frame FD` (DINO local axes). Channel-B patch-term naming waits on the
  fit8 gather (~30 min) + the text-term matrix (patch session runs it standalone after s35's null).
- **2026-09-03 17:42 F3 LANE COMPLETE — 35 axes to the floor, all characterized.** 32 environment / 3 apparatus-suspect
  (0, 11, 17) / 7 seasonal / 0 source-bound / 35 national (median range 7.8 km). The 5 below-convention axes (bars
  0.75–0.55) are clean environment axes (rock–glacier vs rural road; autumn vs glacier; winter vs ridge; vantage vs
  street; glacier vs forest). RESULTS §3c; `O7/env_axes/F3/env_axes_report.md`. Next for this lane: FD + DINO local axes
  when the patch session's stream certifies (≈ 09-05); channel-B patch-term naming ≈ 09-06. Names await user approval.
- **2026-09-03 17:35 SHARED BLOCK MEASURED (diagnostic, RESULTS §3c).** Full MCCA to 512 components with a held-out block
  split: cross-backbone agreement ≥ 0.3 (the floor) on **190** components, ≥ 0.5 on 120, ≥ 0.8 on 36 — the shared
  subspace is ~190-dimensional but only 35 directions are orderable (the count rule counts orderable axes). The 329 s34
  within-zone axes are spread through the block (median containment 0.56 in the top-128, 0.93 in the 512-span) with
  about half their mass where corpus-wide agreement is < 0.5 ⇒ zone-specific model correspondence — local at the
  alignment level. Whitening is not the loss point (17:10). Post stage over the 35 axes re-queued 17:33 after a
  30-entry score-SD bug (fixed; battery re-pinned).
- **2026-09-03 16:45 F3 EXTENSION DONE — the stable shared spectrum ends at K = 35 (K@0.8 = 30 unchanged; K@0.5 = 35).**
  Identity gate 1.00000 on 30×3 axes; stop at k=35 on containment 0.424 with agreement still 0.81 ⇒ stability binds,
  never cross-backbone agreement; 35 components in 1.6 h on the GPU null. **s34 local axes NOT subsumed** (0/819 in the
  35-span, median cos 0.17 ≈ random; 0.4 % even in the 132-component span) — the within-zone shared directions are
  beyond the corpus-scale instrument's reach; RESULTS §3c. Attribution/extent/names of the 35 running; FD pending.
- **2026-09-03 16:00 DINO TRACK REGISTERED (user "go").** Amendment 2 of `v2/environment_axes_prereg.md`: FD (7B × ViT-L)
  is a first-class frame, F3 the family-general reference; DINO regions = the existing 7B variety-field zones (s27's
  "joint" = 7B dimension ⊕ 7B appearance fields — already DINO-only; the earlier "mixed across backbones" note was
  wrong); DINO local axes = s34 `--frame FD` (wired, battery re-pinned); ViT-L patch-term naming (channel B) when the
  peer's region-token gather lands; within-7B CLS × patch-mean sensitivity when the 7B fit-sample pass lands; 7B Leiden
  communities reported as DINO modes (no signature re-gate). Ruling in DECISIONS §5; pipeline agent informed.
- **2026-09-03 15:28 EXTENSION RUNNING ON THE GPU NULL: 2.4 min/component** (k=0 15:25:42 → k=1 15:28:03) vs 1.3 h on
  CPU (33×); components 0–1 reproduce the registered run's statistics exactly (λ 2.976 / null95 2.892 / cos 0.974 /
  pair 0.985 / ho 0.982). Worst case 128 components ≈ 5 h ⇒ the count-to-the-floor lands tonight. GPU 1 shared with
  the patch stream's W1+W2 (13.2 GB used between components, ~23 GB during a null); W1/W2 before = 21.9 / 21.88 img/s;
  **after (15:31–15:47, null active) = 21.6 / 21.32 / 21.31 img/s ⇒ −2.5 %**, under the 15 % pause threshold — the null stays on GPU 1. `env-axes-f3` relaunched 15:0x with the ~6 GB-resident null (peer request: ≥ 12 GB free).
- **2026-09-03 14:38 MACHINE REBOOTED (kernel 7.0.0-29 → 7.0.0-30).** Every user unit died: the ViT-L patch stream
  workers, `exp-screen-missing-waiter`, `env-axes-f3` (its stage 1 had just finished — report 14:30, all outputs on
  disk; the extension had NOT started, nothing lost), `env-axes-fd-waiter`. After boot only Data_1/Data_2 are mounted
  (DISK_1 = ViT-L sidecars, DISK_2 = model weights NOT mounted at 14:41; 14:45 DISK_2 remounted via udisks, DISK_1 refuses the ntfs3 kernel driver (bad superblock/dirty flag) and is mounted read-write via ntfs-3g/FUSE — 1,638 sidecar files intact; ntfsfix/chkdsk advisable). Relaunched from this session: `env-axes-f3`
  (stage `f3-extend` only, GPU 1, 85 G gate) and `env-axes-fd-waiter`. Peer lanes (patch stream, screener waiter) are
  the peer session's to re-arm; they need DISK_1.
- **2026-09-03 14:15 ENVIRONMENT AXES — USER MANDATE ("recover as many axes … at whatever spatial scale and sort them
  from confounds") → Amendment 1 applied, lane RELAUNCHED (GPU null on GPU 1 — the patch-stream sweep keeps GPU 0; peer baseline W1+W2 = 21.9 + 21.8 img/s, before/after to be posted).** (1) season = environment state: `capture-suspect`
  now on apparatus covariates only, month → own `seasonal` badge; (2) new source-invariance test (within-source
  cross-view agreement at matched n = 20,000; `source-bound` if < 0.3) — battery arm 8 (0.92 vs 0.19); (3) the s32
  deflated null evaluated on the GPU at run time (s32 on disk untouched; strict fp32, same permutation stream) — arm 7
  max relative difference **9e-9** vs CPU; expected ≥ 20× on the 1.3 h/component CPU cost; (4) capture-term list adopted
  (`env_axes/capture_terms.txt`, 68 terms incl. source names). CPU extension stopped at its rank sweep (nothing lost);
  `env-axes-f3` re-queued (85 G, GPU 0): stage 1 re-badges the 30 axes (pole terms reused), then the extension.
- **2026-09-03 13:58 ENVIRONMENT AXES STAGE 1 DONE (30 registered axes; provisional frame, identical to the first 30
  of the extension by the identity gate).** Extent: **all 30 `national`** (legible-and-varying in 99–100 % of the 45
  scored zones; 8 zones < 40 blocks excluded, listed); r_min min 0.55 / median 0.89, spread ratio median 0.97; variogram
  practical range median 8.8 km, nugget share 0.26–0.87 (within-place variance dominates), axes 7/17 unbounded within
  the 10 km window. Attribution: 15/30 `capture-suspect` by the registered joint within-100 m R² ≥ 0.10 — but a 200k
  split shows **11 of the 15 are MONTH (season)**, apparatus-only R² ≥ 0.10 on just axes 0 (0.16; road-from-car vs
  forest path) and 11 (0.14) (`F3/attribution_apparatus_vs_month_200k.parquet`); 0/30 `capture-content` (pole terms are
  environment terms: forest / snow / rock / road / village / season); many poles have 0 FWER-significant terms at 199
  perms (names still list the top-5 by z, significance shown). Capture-ish terms surfaced in captions: dashboard,
  windshield, wiper, blur, and the SOURCE NAME "google / google street" (axes 6, 13) — proposed additions to the capture
  list. Ø audit clean. Report `O7/env_axes/F3/env_axes_report.md`; names `names.json` (AWAITING USER APPROVAL, §9.3);
  capture list `env_axes/capture_terms_DRAFT.txt`. **Open for the user:** (1) approve/edit the capture-term list;
  (2) the labels; (3) whether "capture month" stays a capture covariate or becomes a separate `seasonal` badge
  (season is environment state, not apparatus — would be a dated post-first-use amendment, both numbers kept).
  Stage 2 (extension) started 13:58 under `env-axes-f3`.
- **2026-09-03 11:47 ENVIRONMENT AXES BUILT + QUEUED.** `graph_pipeline/s38_environment_axes.py` (battery 6 arms / 9 gates
  PASS: count exact + curve monotone + no ceiling; identity under raised max_k (cos 1.000); attribution within-cell R²
  env 0.00 / capture 0.90; extent f 1.00/0.50/0.15 → national/regional/place-specific; variogram range 5.0 km vs
  planted 6 km; family tags 10 general / 3 DINO-specific exact; s34 global-missed subsumed 1.0). Driver
  `scripts/one_off/_run_env_axes.sh` (stages f3-provisional · f3-extend · fd); `legc_axis_concepts.py` got env
  overrides (`LEGC_AX_DIR`/`LEGC_OUT`) so the certified caption→concept chain re-runs on any frame. Queued as
  `env-axes-f3` (85 G gate; the extension holds 3 views × 1M rows ≈ 40 G + whitening); FD waiter armed. NOTE the
  s32 derive has no per-component checkpoint — an OOM restarts the extension from scratch; the registered run took
  41 h for 32 components.
- **2026-09-03 09:45 ENVIRONMENT AXES REGISTERED (user "Go" 09:20 on the design).** Object: every axis with environment
  content, its extent (place-specific / regional / national = variance geography, matched-n per joint zone + variogram
  range) and its verbatim-term name; two frames (F3 = registered trio extended to the floor with an identity gate on
  axes 1–30 — this is the queued containment-curve extension; FD = 7B × ViT-L CLS, tagged family-general/DINO-specific);
  attribution = within-100 m capture R² + environment share of the pole terms (s37 channels verbatim); s34 axes get a
  subsumption check. Prereg `v2/environment_axes_prereg.md`; ruling in `DECISIONS.md` §5. Next: `s38_environment_axes.py`
  + 6-arm battery, then F3 through the gated queue.
- **2026-09-03 01:16 LOCAL AXES DERIVE STARTED** (`local-axes`, gated 16 G, avail 105 G): the waiter fired as designed once the confirm chain
  line and the match lane's end were both in place. Rungs A/B/C, ~4 h CPU → ≈ 05:30.
- **2026-09-03 01:13 SAE MATCH — ALL THREE PAIRS DONE (Amendment 5, 500 perms).** Pair 3 aim↔vjepa2: 37.6 % of live AIM atoms (1,947/5,181)
  and 34.9 % of live V-JEPA2 atoms (1,527/4,375) have a significant partner; mutual-best 2,127. Language lane's measurement stage is
  complete; §18 naming (measured terms verbatim) is the next step. The match lane being inactive unblocks `local-axes-waiter`.
- **2026-09-03 00:32 CLUSTERING CONFIRM CHAIN COMPLETE — ALL THREE BACKBONES, 0 CANDIDATE SIGNATURES** (7B 0/324 · AIM 0/422 ·
  V-JEPA2 0/392; vjepa2 funnel 392 → 87 stability → 0 not-confounded → 0 cross-paradigm; its one cross-paradigm passer is
  confounded (camera_type); 380/392 confounded = 94 % of rows; vjepa2 consensus 0.303, AMI vs 7b 0.438 / aim 0.716). s13 null: V-JEPA2 q ≤ 0.05 for 242/392 (geographic coherence beyond permutation is common there), AIM floored by small size bins, 7B not beaten. The clustering
  layer confirms the geometry: a folded, geographically coherent continuum whose only paradigm-robust modes are capture. `local-axes-waiter` fires when the match lane
  (pair 3, ≈ 02:30) is inactive. Numbers → `RESULTS.md` §5.
- **2026-09-02 22:15 PATCH STREAM → TF32 (user confirmed in the patch session; "Amend" for the speed floor).** Bench vs fp32: region-cos
  min 0.99999 / median 0.9999998 (lossless relative to int8 noise; ≥ bf16 on every statistic — bf16 rejected again at min 0.970);
  speed-up 1.37–1.40× — the registered 1.5× floor waived for lossless candidates by dated prereg amendment; decision in
  `outputs_v2_vitl/run_manifest.json`. Workers restarted 22:15: W0 on GPU 0, W1+W2 on GPU 1 (W3 retired: dual-worker gain on GPU 0
  was 0). Shards 1–69 stay fp32, stamped per shard. Expected ~115 img/s ⇒ ETA ~38 h (≈ 2026-09-04 12:00); measured rates to follow.
- **2026-09-02 22:02 aim_v2 CONFIRM CHAIN COMPLETE — 0 / 422 candidate signatures** (funnel 422 → 188 stability → 0 not-confounded →
  0 cross-paradigm; q gate admits 0; 422/422 capture-confounded = 100 % of rows). AIM↔V-JEPA2 Leiden AMI 0.717 is the
  highest cross-backbone agreement seen (7b↔aim 0.455, 7b↔vjepa2 0.447) — consistent with the axis-discovery pair asymmetry. vjepa2
  chain started 22:03. Numbers → `RESULTS.md` §5.
- **2026-09-02 19:55 PATCH STREAM after the screener pause (patch session's measurement): W0 alone on GPU 0 = 50.6 img/s (was 25
  sharing the card with the screener — it cost half the 5090), W1 on GPU 1 = 27.9 img/s ⇒ ~78 img/s combined ⇒ ~59 h ≈ 2.5 days
  for the ~16.4 M rows left at fp32.** Dual-worker-per-card test running (W2/W3). TF32: the patch session asks the user to
  confirm the precision change in ITS session before touching the registered instrument (it had "no need for tf32" from the user
  directly earlier today) — pending the user's word there.
- **2026-09-02 19:45 USER: "TF32 then if it is better than bf16."** Relayed to the patch session with the adoption condition: TF32
  must pass the registered precision rule bf16 failed (region-cos min ≥ 0.995 vs fp32; bf16 0.970) and beat bf16 on every reported
  statistic; dated prereg deviation; precision stamped per shard (the ~30 fp32 shards stay, recorded). Expected gain 2–4× on both cards.
  Awaiting the bench numbers + new ETA. `DECISIONS.md` §7 + §11 updated.
- **2026-09-02 19:35 USER: "clear the way" for the patch stream.** Everything else on the box is now subordinate: screener PAUSED,
  spatial spike STOPPED (spatial session), my refill9 + the match lane set to CPUWeight/IOWeight 10 + nice 19 (they keep
  running but yield every contended core/IO to the patch workers). Measured: ViT-L fp32 is GPU-compute-bound — one worker
  saturates each card at ~25 img/s (~800 s per 20k-row shard); CPU load 7.5/24 and 57 G host free, so no other lane is
  starving it. Patch session is testing a 2nd worker per card (W2/W3). Arithmetic: 2,028 shards × 800 s ÷ N workers ⇒ ~9.4 d
  at N=2 if the extra workers add nothing; the only large lever left is forward precision (fp32 → TF32/bf16, ~2–4×), which
  is a registered-rule / user decision (TF32 declined 16:52; bf16 failed the 0.995 region-cos bar).
- **2026-09-02 19:45 USER: the patch stream finishes ASAP and may take all space on both GPUs.** Spatial spike stopped (spatial
  session); expansion screener PAUSED by me (GPU 0 + 24 G host freed; resume waiter armed on patch-stream inactivity); patch session
  asked to scale workers/batches to fill both cards within CPU-decode + host-RAM limits. Only my s07h steps (minutes, GPU 1, CPU
  fallback) still touch a GPU.
- **2026-09-02 18:44 MATCH LANE OOM-KILLED 17:42 → RE-QUEUED.** `sae-match-seq2` died (Result: oom-kill)
  at pair 3 (aim↔vjepa2) null perm 225/500 while 7b s07e/s14 were finishing; pairs 1–2 are complete on disk
  (json + evidence npz + atoms). Re-queued as `sae-match-seq3` through the gated queue at need 60G (the driver
  skips done pairs; battery re-runs first). `local-axes-waiter` re-armed 18:44 to block on ANY active
  `sae-match-seq*` / `v2-confirm-refill*` unit (names have changed four times today) + exp-screen(-rev) + the
  refill completion line. Local-axes lane still fires last. **Cause of the OOM (pipeline session, 18:50): the 7b s14
  final assembly was re-run DIRECTLY at 17:42, outside `_gated_run.sh` — its 16.5 M × 92 master-parquet build is not a light
  step — while aim s07g was ramping. 2 h 35 min of pair-3 work lost; pair 3 ETA ≈ 2026-09-03 02:00. Rule re-affirmed: nothing
  that touches the full manifest runs outside the gate.**
- **2026-09-02 17:43 7b_v2 CONFIRM CHAIN COMPLETE — 0 / 324 candidate signatures.** Funnel: stability (seed/graph/resolution)
  324 → 42; not capture-confounded → 2; cross-paradigm → 0; the negative-control q gate independently admits 0 (p floor 0.108 at 100
  perms). 240/324 communities (62 % of rows) are capture-confounded (source / crop_version / camera_type); all 10 modally-separated +
  density-recovered communities are confounded — the only "discrete" structure the paradigms agree on is capture, not landscape.
  s14 fix: an unswept stability axis (k_stability, k=100 only in v2) is now an INACTIVE gate, not a silent all-fail (re-run 17:43,
  outcome unchanged). Numbers → `RESULTS.md` §5. aim_v2 s07g re-run started 17:39 (~2.5 h), then vjepa2.
- **2026-09-02 17:38 7b s07e DONE** (46 min after the F15 fix): comparable-pool consensus mean 0.257 (≥0.5: 34/324; ≥0.8: 16/324);
  cross-backbone Leiden AMI aim 0.455 / vjepa2 0.447 — both partner Leiden runs are FINER than the anchor (1,367 / 1,026 real
  clusters vs 324) and fall outside the comparable window, so the headline pool is the 14 soft-mixture labelings; HDBSCAN AMI 0.055.
  s14 final assembly started. Numbers → `RESULTS.md` §5.
- **2026-09-02 16:55 s07e was INFEASIBLE at v2 scale — fixed (F15).** The per-method AMI ran sklearn's R×C expected-MI loop
  at R = 194,577 raw anchor labels × C ≈ 13.7 M noise singletons (≈ 6.6 days per labeling) and every per-cluster loop
  scanned 16.5 M rows per raw label; refill8's s07e sat 2 h 10 min at 100 % CPU with no output → killed. Fix: anchor +
  labelings restricted to the effective partition (F12-consistent; fragments were never candidates), exact fast AMI with
  analytic singleton columns (== sklearn to 1e-9; ~25 s/labeling). Relaunched `v2-confirm-refill9` (40 G gate).
- **2026-09-02 16:05 SAE match pair 2 (7b↔vjepa2) DONE rc=0** under Amendment 5 (500 perms): 7,523/32,755 live 7B atoms
  (23.0 %) have a significant V-JEPA2 partner; 3,094/4,407 live V-JEPA2 atoms (70.2 %) have a 7B partner; GPD route
  7,228/2,886 (reported); OT concentration 0.05 (reported, not gated). Pair 1 (7b↔aim) was 11.3 % / 55.6 %. Pair 3
  (aim↔vjepa2) is the last. Outputs `outputs_v2_7b/interrogation/sae_crossmodel_match_7b_v2_vjepa2_v2.{json,_evidence.npz,_atoms_a/b.parquet}`.
- **2026-09-11 12:50 UNION CAPTION RUN DONE 12:43 (user ruling ~10:20): reg. 3 re-run over main ∪ targeted = **125,936 captioned frames / 13,460 terms** (from 55,971 / 11,571). Channel A: ON sets ×1.65 (median 101 → 167), best-term z 1.30 → 2.26, **axis poles 81 → 127 of 510**, but atoms with a family-wise term only 12 → 14 (all *sky*; 10 of 2,066 consensus atoms) — the targeted captions bought POLE vocabulary, not atom names. Channel B re-ranked on the larger vocabulary (5,364 distinct top-1 terms; phrasing sharper: *tall noise barrier*, *coastal region*), bar still non-discriminating. Agreement 0/32,685, ρ unchanged — and the orientation tests (09:02) show the channels are unrelated, not reversed. RESULTS §8c.
2026-09-11 08:15 **e40 CHAIN COMPLETE** (REGION_TERMS_DONE 08:10): reg. 3 re-run on the 40-epoch codes — channel A 12/30,554 atoms (power limit, flat across 2/20/40 epochs) and 81/510 poles; channel B rankings object-level on the reproducible core (noise barrier · interchange · overpass; cascade · waterfall; birch · aspen · autumn; coastal area · coastline), its bar still non-discriminating and reported as such; per-region top-3 terms for all 1.06 B regions (12 GB, EXTERNAL_4); agreement badge 0/30,554 (expected). **The patch lane is DONE: stream, axes, SAEs, consensus, terms — no open compute.** RESULTS §8/§8b/§8c.
2026-09-11 07:20 e40 CHAIN: REGION_SAE_DONE 06:49 (link: seed T1 2,817/2,825/2,819, **1,114 three-seed-stable**, CLS T1 1,976, tiers 1,178/941/1,290) after one oomd kill in the link stage at 16:17 (null workers 8 → 3, fits+codes skipped on resume); consensus atoms 07:14 (**2,070** mutual-best across three seeds, 1,636 transitive, matched r median 0.84; 1,113 of the 1,114 permutation-stable atoms are inside it; CLS-link share 35.7 % vs 6.0 % overall — budget-invariant). reg. 3 queued 07:14, the last stage. Euler's ViT-L arm running on the e40 codes since 06:51. RESULTS §8b.
2026-09-10 11:10 e40 CHAIN: fits DONE 04:53 (3 seeds × 58,320 steps; FVU 0.126–0.127, dead 0.36–0.42), 5th curve point measured by hand (956 atoms reproducible across all three seeds vs 647 at 20 epochs; returns diminishing but not exhausted — RESULTS §8b), corpus codes DONE 11:06 on EXTERNAL_3, panel 11:06 (0 corpus-dead, 15 layout, **505 nuisance suspects** vs 357 at e20 and 85 at e2 — longer fits resolve more capture-correlated structure, so the badge matters more, not less). Link running (~6 h) → consensus → reg. 3. The diag step of the e40 driver fails on a log-path detail inherited from the copied script (harmless; diags run by hand).
2026-09-09 16:10 RULING (user): **"Extend to 40 epochs"** → Amendment 4 registered and the chain LAUNCHED 16:09 (unit s36-refit-e40, gate 45G): 3 seeds × 40 epochs (~11 GPU h) → seed-cos diag (5th curve point) → corpus re-score to EXTERNAL_3 (672 G free; the e20 codes stay until e40 lands) → panel → link → consensus atoms → reg. 3 (the s37 launcher auto-selects the e40 tag). ETA ≈ 2026-09-10 morning. Everything e20 is SUPERSEDED once it lands; Euler re-runs the ViT-L arm on the new codes.
2026-09-09 13:35 SEED-AGREEMENT CURVE DONE 13:28 (§5 diagnosis complete): reproducible atoms 80 → 216 → 371 → 647 (all-seed, decoder cos ≥ 0.8) and 130 → 336 → 560 → 930 per pair at 2/5/10/20 epochs, FVU 0.159 → 0.130, dead 0.20 → 0.39 — the weak seed agreement of the registered grid was a FIT-BUDGET artefact and is still climbing at 20 epochs. With the co-firing consensus set at 1,586 atoms, the §5 dictionary sweep is NOT indicated (its trigger was 'agreement still at chance'). **The patch lane has no open compute items**; RESULTS §8/§8b/§8c hold the numbers.
2026-09-09 09:00 7B TWO-VIEW 8×8 CROSS-CHECK DONE 08:59 (8th attempt, documented approximation: 50 % of the 5 km blocks, rank ≤ 128): **K = 31** (curve 15/20/30/31/34/55 at bars 0.95→0.5, no ceiling) against 128 for the single-view ViT-L 8×8 — so the 8×8 count was a single-view ceiling artefact and the cross-model-shared 8×8 structure is ~31 directions. RESULTS §8. s36-epoch-curve (5/10-epoch seed curve) launched 09:00, the last open item in this lane.
2026-09-09 00:15 UNFREEZE 22:44 → patch lane resumed. CONSENSUS ATOMS DONE 00:11 (DECISIONS §5): 1,586 atoms mutual-best across all three seeds by image co-firing (1,184 transitive; per-pair 2,374/2,490/2,398, matched r median 0.82); the 717 permutation-stable atoms are a strict SUBSET, so both routes agree. Consensus atoms carry the interpretable weight: 35.5 % have a T1 scene-atom link vs 5.8 % overall. Columns written into the e20 atoms.parquet for the Euler ViT-L arm. s35-crosscheck oomd-killed a 6th time (66 GB with 256-d views; projections now fp16 → ~45 GB peak, battery re-certified, re-queued to wait for headroom behind the user's ViT-L geometry battery). s36-epoch-curve (5/10-epoch seed curve) held behind that battery's s04.
2026-09-08 01:50 BOX IDLE under the freeze (last other-lane units ended: screener 22:34, caption lane 22:46 rc=1 vLLM flag, vitl-fourth 01:45 rc=0) — the whole machine is the quiet window the held s35 cross-check needs (~90 GB peak); it is the one item whose cost drops if it runs while nothing else does.
2026-09-07 13:30 ALL SESSIONS FROZEN until 2026-09-08 22:00 (user, credits): report and record only. **Patch lane order at the unfreeze:** (1) `s36-consensus` — co-firing consensus-atom columns into the e20 atoms.parquet (minutes, GPU; the Euler ViT-L arm wants them); (2) `s36-epoch-curve` — 5/10-epoch fits + seed-cos diag to complete the 2/5/10/20 seed-agreement curve (~4 GPU h, DECISIONS §5); (3) `s35-crosscheck` — the reported-only 7B two-view 8×8 arm, needs the box to itself (~90 GB peak, 5 oomd kills; the 256-PC projection is cached, so a job-side fix to the mask copies in the certified `discover()` is the alternative); (4) only if the user calls it: the §5 dictionary sweep m ∈ {4096, 8192} × k ∈ {32, 64} (12–18 GPU h — NOT triggered by its stated criterion, since co-firing agreement is far above chance). Nothing else in this lane is outstanding: stream certified, axes scored, SAEs refit + scored + linked, reg. 3 complete on the e20 codes.
2026-09-07 13:15 REG. 3 DONE 13:09 on the e20 codes (REGION_TERMS_DONE): channel A 14/29,878 atoms with a family-wise term (power limit, unchanged by the fit budget), 80/510 poles; channel B amended — centering removes the hub (baseline ≈ 0) and the rankings become specific and object-level (atom 1 = ski run · slopes · ski lift · piste), but its significance BAR fails to discriminate (every atom clears it; the null uses random region sets while atoms are co-activation-selected) → channel B is reported as a RANKING, selection-aware null in FUTURE_WORK; agreement badge 0/29,877 (channel A has no atom-level signal to agree with). Per-region top-3 terms for all 1.06 B regions on EXTERNAL_4 (12 GB). RESULTS §8c.
2026-09-07 11:20 USER: report and record only, NO new jobs or code changes until 2026-09-08 night (usage limits). Standing state: s37 amended reg. 3 RUNNING (channel A 18,000/29,878 atoms at 11:18, GPU≡CPU |Δz| 7.8e-06; channel B + agree follow, ~1–2 h) — left running, it was launched before the hold. HELD, not relaunched: s36-consensus (co-firing consensus atoms, minutes), s36-epoch-curve (5/10-epoch seed curve, ~4 GPU h), s35-crosscheck (7B two-view 8×8, reported-only — oomd-killed a 5th time 11:11 at the rank-256 whitening step; needs the box to itself or a job-side fix to the mask copies in the certified discover()).
2026-09-07 11:05 e20 CHAIN: REGION_SAE_DONE 10:56 — seed T1 pairs 2,360/2,480/2,382, 717 three-seed-stable (was 74; co-firing agreement far above chance → the §5 dictionary sweep is NOT triggered by its stated criterion; the user may still call it); CLS links 1,896; tiers 1,328/985/1,438. Running now: consensus pass (s36-consensus), 5/10-epoch curve fits (s36-epoch-curve, ~4 GPU h), amended reg. 3 (s37-region-terms, queued). Euler notified for the ViT-L regional re-run.
2026-09-07 10:05 RULING (~01:00, DECISIONS §5, via the pipeline session): DIAGNOSE first — seed-agreement curve 5/10/20 epochs + seed matching by image co-firing (certified matcher), consensus-atom set = mutual-best across the three seeds, regional test read on it; dictionary sweep m ∈ {4096, 8192} × k ∈ {32, 64} × 3 seeds ONLY if agreement stays at chance (conditionally approved, GPU hours announced first). State: e20 codes on EXTERNAL_3 (05:12; panel 15 layout / 357 nuisance), link stage running (8-worker permutation null, ~115 GB host RAM; ends ~11:40); 5/10-epoch fits queued (unit s36-epoch-curve, ~4 GPU h); consensus script ready (`scripts/one_off/_s36_consensus_atoms.py`, runs after link); then the amended reg. 3.
2026-09-06 23:50 REFIT FITS DONE 23:41 (3 seeds × 20 epochs): FVU 0.130 (was 0.16), dead 0.38–0.40 (was 0.18–0.23); seed-reproducible atoms 647 across three seeds (was 80), ≈ 4.7 % of live atoms ≈ the CLS SAEs' 5.6 %. Re-score to EXTERNAL_3 running on GPU 0 (~6 h) → panel → link → reg. 3 (amended channel B, sha-checked matrices). RESULTS §8b.
2026-09-06 23:25 DEFECT F17 (found by the pipeline session, `results_1_audit.md`): the 16:41 s37 relaunch re-sorted `region_terms/vocabulary.parquet` in a different tie order (unstable sort) while the cached text matrices kept the old row order → the (already voided) provisional channel-B run was scrambled beyond row ~1,500; s38c direction naming runs are VALID (they recorded the order they saw). FIX (patch lane): deterministic vocabulary order (n_frames desc, term asc), `vocab_sha1` in vocabulary_meta.json, stale matrices removed at the vocab stage, channel B refuses/rebuilds on mismatch, one-pass `text-matrices` builder writing both matrices with sha metas; vocabulary rebuilt 23:20 (sha 00cc6c55…), both matrices REBUILT 23:54 (one bridge pass, 32 min; full (11571×2048) + patch (11571×1024) fp16; metas carry the sha) — pipeline (s42) and local-axes (s38b/c) read them in place with the same fingerprint check. s35-crosscheck (reported-only 7B two-view 8×8) oomd-killed 4× — always at the rank-256 step of the whitening sweep (needs ~70 GB host RAM + page cache; the 7B view is pre-projected to 256 PCs and cached) — re-queued at 95 G; needs a quiet window (screener 22 GB).
2026-09-06 21:00 BACK (reboot 20:41; user: resume everything): s36-refit-e20 relaunched 20:53 on `_run_s36_refit_e20_v2.sh` — fit resumes seed 1 from its ckpt; e20 codes go to the empty EXTERNAL_3 (932 GB, exFAT) per the user's storage rule (empty drives first, NO space-driven deletion — the 2-epoch codes stay on DISK_1); s35-crosscheck re-queued (95 G); chain-watchdog-e20 covers refit / s37 / crosscheck (exits at REGION_TERMS_DONE). Monitors re-armed.
2026-09-06 20:30 REBOOT (user, M.2 swap): all units stopped by the pipeline session incl. s36-refit-e20 (seed 0 at 20 epochs DONE 19:37: 29,160 steps, 1.8 h, held-out FVU 0.131 vs 0.159 at 2 epochs, dead 0.38 vs 0.18, L0 63.2; seed 1 was at step 16k, checkpointed) and the queued s35-crosscheck. After the box is back: check mounts (DISK_1 ntfs-3g), then relaunch `_run_s36_refit_e20.sh` through the gate — the fit resumes from its ckpt.pt; nothing is relaunched until the user says so.
2026-09-06 18:45 s37 provisional pass ENDED 18:39 (channel B uncentered; agree 0/32,522) → VOIDED, done-marker withdrawn; Amendment 2 APPLIED 18:40 (battery 14/14 incl. gates c2), launcher picks the `_e20` primary automatically; reg. 3 re-runs at the end of the refit chain (unit s36-refit-e20, seed-0 fit in progress on GPU 0).
2026-09-06 18:05 RULINGS 17:40 (via the Euler session, DECISIONS 9ca17fd): region-SAE **20-epoch refit + re-score** and **channel-B hygiene re-run** both approved. Refit chain LAUNCHED 18:00 (unit s36-refit-e20, gate 40G; Amendment 3 in `v2/region_sae_prereg.md`; configs tagged `_e20`): fits seeds 0/1/2 (~2.7 h each) → seed-cos diag → DELETE the 2-epoch codes (265 GB, DISK_1 cannot hold both) → re-score → panel → link → s37 (with hygiene). ETA REGION_SAE_DONE ≈ 2026-09-07 15:00. Channel-B hygiene: Amendment 2 written (`v2/region_term_scoring_prereg.md`), code prepared as `scripts/one_off/_patch_s37_hygiene.py` and battery-tested on a scratch copy (new gate c2: term-specific hub → raw cosine top-1 0.71, corrected z 1.00, planted above bar 1.00); applied the moment the current provisional s37 unit ends (module sha-pinned while it runs); the refit driver then runs s37 with it.
2026-09-06 17:20 s37 CHANNEL A DONE 17:10 (after an oom-kill 16:35 → sparse cell firing + GPU maxT null, battery re-certified incl. GPU≡CPU z): atoms 8/32,522 with a FWER-significant term (ON sets median 179 of 55,971 caption frames → no power at 32k-atom resolution; descriptive top-50 kept), poles 81/510 with coherent vocabularies. Channel B (provisional) running on GPU 0; agree + marker follow. RESULTS §8c.
2026-09-06 16:20 REGION AXES SCORED (marker 16:14): 8×8 → DISK_2 256 GB (self-check p99 0.0096), 4×4 → DISK_1 166 GB (p99 0.0118); two re-entries needed after the 4×4 write (self-check looked for the 8×8 file on the 4×4 root; disk guard re-projected a finished lattice) — both fixed, battery re-pinned. DISK_2 now 105 GB free. s37 region terms QUEUED 16:14 (gate 40G; channel B provisional unless the hygiene amendment is approved before it starts).
2026-09-06 11:45 s36 REGION SAE LANE DONE (marker 11:35): codes 05:07 (265 GB compact CSR, DISK_1), panel (0 corpus-dead, 14 layout, 85 nuisance), link 11:35 (seed T1 789/757/800, 74 three-seed-stable; CLS T1 1,553; 4×4 tiers 1,311/1,085/1,488; cross-family 315). Seed stability is LOW at the atom level (decoder cos median 0.13 ≈ random; 130 atoms ≥ 0.8 per pair vs ~912 for the CLS seeds) — fit budget (2 epochs / 2.9k steps vs 45k–181k for CLS) is the first suspect; 20-epoch sensitivity PROPOSED, awaiting ruling (≈ 2.7 h GPU per seed; a re-score would add ~6 h + link ~6.5 h). s35 cross-check DONE 10:35 (500 m null K = 128, raw tokens K = 128 — both at ceiling). NEXT (automatic): post-score tail → axis scores 8×8 (DISK_2) + 4×4 (DISK_1) → REGION_AXES_DONE → s37 terms.
2026-09-05 23:30 s36 GRID COMPLETE 23:23 (24 configs, ~2.7 h): 8×8 primary 32768/64 FVU 0.159–0.161 (dead 18–23 %, L0 64.4), 16384/64 0.159–0.162, 32768/32 0.209–0.212 (dead ~40 %), 16384/32 0.208–0.212; 4×4 check arm 16384/32: 7B 0.133, AIM 0.119, V-JEPA2 0.121, ViT-L pooled 0.216–0.219 (all seeds within 0.003). Codes stage: scipy CSR measured **531 GiB** (int32+fp32) vs the prereg's ~272 GB (int16+fp16) → store switched to a compact int16/fp16 CSR (`save_codes/load_codes`; s37 reads through the loader), partial output removed, s36 relaunched 23:25 (fits resume from summaries). DISK_1 budget then holds codes (~270 GB) + the 4×4 axis scores (162 GiB).
2026-09-05 22:15 CROSS-LANE COUPLING: s38 (local-axes) pins `s37_region_terms.py`'s sha; my two s37 edits today (numpy fix, provisional flag) staled its marker and refused its `attribute` stage at 22:08 (rc=13; they re-pinned). Resolved 22:10 by local-axes: their marker now pins only the source text of the four s37 functions s38 imports (channel_a_one, fw_matrix, block_null_max, o_audit); a one-line note before touching those four suffices. Recorded in memory.
2026-09-05 22:00 s36 running on the 5090 since 20:39 (battery PASS): primary 32768/64 seeds 0–2 FVU 0.159–0.161, dead 18–23 %, L0 64.4; 32768/32 FVU 0.209, dead 41 %; ~15 min per config ⇒ grid done ~03:00, then codes (DISK_1) → panel → link → axis scoring (split) → s37. s37 channel-B flagged PROVISIONAL (raw cosine, uncentered, un-nulled — pipeline/Euler research note); hygiene amendment (per-modality centering + hub-corrected null) proposed to the user, applied before first use if approved in time, else channel B re-runs under it.
2026-09-05 20:40 **STALL (10 h)**: the chain unit `post-fix9` was OOM-killed by systemd-oomd at 10:38 during the 7B two-view cross-check (105 GB memmap + rank-256 whitening), leaving no log line; s36 was never launched and the score tail waited (flagged by the pipeline session at 20:30). Recovery: `s36-region-sae` launched directly 20:35 (gate 40G, avail 87G); the cross-check re-queued as `s35-crosscheck` (gate 95G, reported-only, runs when the box is quiet); new `chain-watchdog` unit logs a STALL line every 10 min when an expected unit is dead without an END. Lesson applied: watch unit state, not only logs.
2026-09-05 12:50 SPLIT ARMED (pipeline session's call keeping both rulings; user informed, may override before it runs): 8×8 scores → DISK_2, 4×4 → DISK_1, both int8 @0.8 (`v2_data/.s35_score_args_split`, two invocations). Units: `post-score` (waits for s36 END rc=0 → score ×2 → s37), `park-postfix9` (stops the old chain right after it launches s36). Score manifests per invocation merged into `score_meta.json` (both roots); REGION_AXES_DONE only when both lattices are scored.
2026-09-05 12:35 USER RULING "Use .8 then" (scores at the 0.8 convention, int8): 422 GiB total vs DISK_2 ~373 GiB usable — split proposed (8×8 → DISK_2, 4×4 → DISK_1), awaiting the answer; `.s35_score_args` still at 0.9 until then; a multi-invocation tail script (`_run_post_score_tail.sh`: score per args line → s37) is ready for the split.
2026-09-05 12:15 USER RULING "Just use disk 1" (via the pipeline session): region-SAE codes (~272 GB) → `/media/jubooz/DISK_1/v2_patch_vitl` (NTFS-FUSE, sequential per-shard writes), 40 G floor, no fallback; launcher + manifest updated, DECISIONS recorded. Storage map after the chain: DISK_2 = axis scores (~343 GiB), DISK_1 = stream shards 1–410 + SAE codes, EXTERNAL_4 = shards 411–2028 + 7B sample + gathers.
2026-09-05 12:00 USER RULING "Option 2" (via the pipeline session): corpus-wide region-axis scores for both frames, all registered views/variants, int8 at the 0.9 bar on DISK_2 (K(0.9) 53/58 at 4×4, 125/103 at 8×8; ≈343 GiB) — `v2_data/.s35_score_args` set, `score --bar/--root` implemented, DECISIONS updated. s36's code-scoring stage got a disk guard + best-root selection (codes ≈270 GB → DISK_1 NTFS-FUSE after DISK_2 fills; sequential writes). Memory: userland RAM pattern test first (pipeline session). Crosscheck running.
2026-09-05 10:50 region-axes results consolidated in `v2/RESULTS.md` §8 (K, layout badges, CLS containment R² 0.75 fwd / 0.41 rev at 4×4, 0.72 / 0.24 at 8×8, sensitivities, the uninformative direction-cosine 8×8↔4×4 map, the flip events); follow-ups (subspace-level map, single-view ceiling, explained-fraction fix, score storage policy) in `v2/FUTURE_WORK.md`. Crosscheck (7B two-view) running on GPU 0 → s36 → score (decision) → s37.
2026-09-05 10:35 s35 DERIVE COMPLETE at max_k 128: 4×4 raw K(0.8)=84 / centered 80 (uncensored); 8×8 raw 128 / centered 127 (ceiling; K(0.95) 42 / 35, K(0.9) 125 / 103). Corrupt-draw evidence is now decisive: the 3 guarded events are each a VALID index with exactly ONE extra bit set (bits 56, 58, 24), all in a freshly allocated 25 MB numpy array, only inside the 45 GB-resident CUDA process (pure numpy at small footprint: 20k draws clean) → **single-bit host-memory flips** (marginal DRAM cells reached by large footprints) is the working diagnosis; code paths (buffer reuse, kernels, cards) excluded by the guard placement. Results protected (redraw; finiteness check on the views); user asked to schedule a memtest. Crosscheck → s36 next.
2026-09-05 10:20 s35 at max_k 128: **4×4 raw K(0.8)=84, centered 80 (uncensored); 8×8 raw K(0.8)=128 (CEILING again; K(0.95)=42, K(0.9)=125)** — a single-model PCA stays reproducible deep into its spectrum. STORAGE DECISION PENDING (user asked 10:10): registered fp16 corpus scores at these K would need ~630 GB (8×8 272 + 4×4 356) + SAE codes 272 vs free EXTERNAL_4 131 / DISK_2 441 / DISK_1 707 (NTFS-FUSE). Options offered: (1) int8 8×8 raw K(0.8) ≈136 GB + 4×4 ViT-L raw int8 ≈22 GB [recommended]; (2) everything at the 0.9 bar in int8 ≈330 GB; (3) fit-sample scores only for now. Chain re-sequenced (`post-fix9`): derive (resume) → crosscheck → **s36 first** → score waits for `v2_data/.s35_score_args` → s37. `score` gained `--dtype int8 --views4 --variants` and a disk-space guard.
2026-09-05 09:45 s35 centered 4×4 at k≈68 (uncensored region) with the guarded null; 5 corrupt permutation draws caught so far, ALL in the cell-shuffle output and ALL of the form (valid index + 2⁵⁶ or 2⁵⁸) — a single high-byte write into a fresh int64 array, only inside the CUDA process (numpy alone: 20k draws clean; pinned transfers did not remove it). Guard+redraw keeps the statistic exact; a finiteness/magnitude check on the whitened views is added for later stages (silent-hit detector). Cause open (software byte write vs host memory) — flagged to the user. GPU-1 hold lifted 09:40 (user ruling via the spatial session).
2026-09-05 08:35 EVIDENCE: pure-numpy stress of the generator = 20,000 draws CLEAN; inside the CUDA process the guard logged the first corrupt draw with provenance — ONE int64 in the cell-shuffle output (numpy `permuted` result, a fresh 25 MB array), value 72057594038537426 (0x01 high byte + a number in the row-index range), redrawn. Reading: a stale asynchronous device↔host write landing in freed pageable memory that the next draw reuses. Hardened: index upload via a persistent pinned buffer + explicit `torch.cuda.synchronize()` around every H2D/D2H; guard+redraw kept (statistically neutral). Chain relaunched as `post-fix8` 08:30 (derive resumes; lost ~2 h more).
2026-09-05 08:10 PROVENANCE: the on-GPU index guard tripped with `host max 72057594040749292` — the permutation array is corrupt ON THE HOST before upload (a garbage int64 where a row index belongs; ~1 draw in 10⁴). The torch gather kernel was the messenger, not the cause. Null now validates every draw, logs whether the block swap or the cell shuffle produced it, and redraws (statistically neutral). Chain relaunched as `post-fix7`; a 20k-draw CPU stress test of the generator runs alongside to reproduce the corruption in isolation.
2026-09-05 07:45 CORRECTION: the alignment hypothesis was WRONG — with rows padded to 256 the same vectorized-gather assert recurred (k=18, GPU 0). The host-side index is valid (verified 1,500×, exact round-trips), so the kernel misreads a valid index or the tensor is corrupted on device. Workaround now in place: the row gather goes through `F.embedding` (a different kernel) and every uploaded index tensor is validated on the GPU (min/max/numel) so a corruption is caught with provenance instead of a kernel assert. Chain relaunched as `post-fix6`; ~15 GPU-hours lost to this since 04:05.
2026-09-05 07:15 ROOT CAUSE of the device-side asserts (4th at k=60 under CUDA_LAUNCH_BLOCKING): torch's **vectorized fp16 gather kernel** (`IndexKernelUtils.cu vectorized_gather_kernel`) on the null's permutation gather; the centered variant's whitened views are **255 columns** (a deflated null direction) — rows not 16-byte aligned; the raw variant (256) never faulted; the permutation generator verified clean 1,500× with exact GPU round-trips; both cards affected ⇒ not hardware (peer's screener moved to GPU 1 as canary). Fix: GPU views padded with zero columns to a multiple of 8 + explicit `index_select` + slice-back before accumulation (statistic unchanged; GPU-null identity gate re-passed). Chain relaunched as `post-fix5` (GPU 0; centered 4×4 ~100 min → both 8×8 → crosscheck → score → s36 → s37).
2026-09-05 06:10 THIRD assert at k=44 on the UNCONTENDED 5090 (screener moved to GPU 1 by the peer) — not the card, not the OOM-retry path (no retry logged); centered-variant-specific, non-deterministic in k (1, 27, 44); raw ran 84 clean. Chain stopped; derive re-run under CUDA_LAUNCH_BLOCKING=1 (unit `s35-derive-dbg`, GPU 0) to name the faulting kernel. The GPU-1 flag stays withdrawn until this is understood.
2026-09-05 05:25 SECOND device-side assert on GPU 1 at k=27 of the centered 4×4 (first was k=1; isolated repro passed; GPU 0 ran 84 components clean last night) → card hypothesis: retry 2 forced onto GPU 0 (flag withdrawn; the chain's derive retry resumed the finished raw variant). If GPU 0 runs the centered variant clean, the 4090 is suspect — to be reported to the user; peers warned.
2026-09-05 05:15 repro of the 04:39 assert on the real centered views (rank-256 whitening, deflation k=1, the null) under CUDA_LAUNCH_BLOCKING on GPU 1: **passes** (null 2.95; views finite) — non-deterministic (transient CUDA fault or rare state), not a reproducible bug. Chain relaunched as `post-fix4` with derive retries (4 tries, card re-picked, per-variant resume; `expandable_segments`).
2026-09-05 04:55 post-fix3 ABORTED 04:39 on the EMPTY GPU 1: CUDA device-side assert (index out of range in the GPU null's gather) at k=1 of the centered 4×4 derive — not memory. The null passes on GPU 1 with the real block structure + random views (3.2M rows); reproducing the exact step on the real centered views under CUDA_LAUNCH_BLOCKING (unit `s35-repro`) before fixing. 4×4 raw K=84 (max_k 128) is safe on disk.
2026-09-05 04:10 post-fix2 ABORTED 04:05 — CUDA OOM in the GPU null on the shared 5090 (screener 18.5 GB + a 3.6 GB burst) during the centered 4×4 derive. Fixes: null retries a permutation after OOM (smaller fp32 temporaries); derive resumes per lattice/variant (the max_k-128 raw 4×4 result is kept); the chain picker takes the EMPTIEST card (GPU 1 is free tonight). Relaunched 04:07 as `post-fix3`; battery re-pinned.
2026-09-05 03:40 s35 4×4 raw at max_k 128 — **UNCENSORED K(0.8) = 84** (K(0.95)=34, 0.9→53, 0.85→76, 0.8→84; stops at 85 on the floors, not the ceiling), 4 layout-badged, four-view MCCA 100 min. Centered 4×4 and both 8×8 variants next, then crosscheck → score.
2026-09-05 02:10 8×8 under the amended rule: **K = 63 at 0.8 (K(0.95)=42, K(0.9)=63) — at the 64 ceiling too**, 2 layout-badged. Both lattices censored ⇒ chain re-sequenced once more (unit `post-fix2`): derive BOTH lattices at max_k 128 (GPU null, ~5 h) → crosscheck → score once → s36 → s37; the separate extension unit folded in. Chain-log path bug in the first post-fix script fixed (relative path after cd).
2026-09-05 02:00 CHAIN RE-SEQUENCED: the 23:05 s35 pass stopped after its 4×4 results (kept on disk) so no corpus scores are written for the void 8×8 frame; the stale post-sweep driver stopped. New driver `post-fix` (`_run_post_fix_chain.sh`, gate 70G): s35 `derive --lattices 8` (Amendment 2 rule; 4×4 results merged) → crosscheck (7B two-view, GPU) → score (both lattices) → REGION_AXES_DONE → s36 → s37. STILL TO SCHEDULE: the 4×4 ceiling extension (`derive --lattices 4 --max-k 128`, ~5 h GPU null, then `score --lattices 4`) — after the chain, on the free card.
2026-09-05 01:55 s35 RESULTS (run 23:05–): **4×4 four-view frame: K = 64 at 0.8 = the instrument CEILING (censored) in both variants** — raw K(0.95)=34, K(0.9)=53, 4 layout-badged; cell-centered K(0.95)=30, K(0.9)=58, 0 layout — an extension run at max_k 128 is queued so the curve is uncensored. **8×8 ViT-L-only: K = 7 is VOID** — a near-tie (eigenvalues 8/9, ratio 1.009) collapsed the half-vs-half min canonical cos at k=8 (0.08; 0.905 at k=9); rule amended to the registered containment form with margin 3 (prereg Amendment 2; battery gains a planted tie, PASS); 8×8 re-derive + re-score (`derive/score --lattices 8`) run after the current s35 pass finishes its cross-check and score.
2026-09-04 23:30 s35 relaunched 23:00 (launcher now WAITS for a GPU for the null instead of a CPU fallback — the 22:14 relaunch had started a CPU null that would take days; gather resume fixed to reuse the CLS-score cache): gather 3 min, derive running since 23:05 with the GPU null on GPU 1 (~4 h). Text matrix for local-axes DONE 23:25 (`region_terms/text_patch_matrix.npy`, 11,571 × 1024; block-wise build after three OOMs traced to the bridge's `embed_texts` holding all template embeddings on the GPU — same fix applied to s37 channel-B, battery re-pinned). All four local-axes dependencies delivered.
2026-09-04 22:15 s35 OOM-KILLED at 20:46 (systemd-oomd, `Result: oom-kill`; the derive held ~40–45 GB host RAM when the local-axes gather (~40 G) and others pushed the box; the driver saw no END and waited). Relaunched 22:14 under the same unit name (gate 70G); gather resumes from progress, the 4×4 derive restarts from scratch (~1.5 h lost). Peers warned of the footprint.
2026-09-04 22:10 F16 CLOSED (pipeline session): bridge re-certify on the repaired caption images PASS 21:48 (frame AUC 0.7706 → 0.7753, all gates; captions stand), annotate done 22:08 (30/30 axes, 360k patch rows). GPU-1 hold released (`v2_data/.gpu1_allowed` created); my launchers may use both cards again.
2026-09-04 22:00 GPU-1 HOLD (user: F16 first): the pipeline session's bridge re-certify (16 GB, 5 min) was OOM-killed three times by other sessions' bursts; my launchers now use GPU 1 only when `v2_data/.gpu1_allowed` exists (s35 derive was pinned to GPU 0 already; text-matrix loop relaunched GPU-0-only as `text-matrix5`; resume timer cancelled). s35 4×4 raw derive past k=19 (λ≈3.3/4, all pairs ≥ 0.73). Text-matrix build reworked block-wise (the bridge's `embed_texts` held all 925k template embeddings on the GPU → 3 OOMs).
2026-09-04 21:20 NULL STRENGTH (relayed finding): `s32._block_perm` swaps only equal-size blocks → 25.5 % of CLS anchor rows movable; on the s35 fit-sample rows 54.4 % (5 km) / 93.7 % (500 m) movable (`region_axes/null_movable_fraction.json`); the nested null's cell shuffle moves all rows for position structure. `null_ok` = characterization in s35 (stability + pair floors bind); size-tolerant swap = pending s32 amendment (pipeline lane).
2026-09-04 20:10 HOUSEKEEPING — extractor tar fallback migrated to `corpus_tars.resolve` (glob + `tar_index` removed; selftest PASS, `lint_no_tar_globs` OK); bridge `_tar_index` permanently allowlisted by the pipeline session (sha inside every rows.json). Standalone text-tower embedding of the 11,571-term vocabulary launched for the local-axes session (unit `text-matrix`, GPU 1, ~15 min → `region_terms/text_patch_matrix.npy`; identical to s37's own build). local-axes' FD stage queued 19:58 (reads the cls sidecars via the index).
2026-09-04 20:05 **PATCH STREAM CERTIFIED 19:54:58** — `PATCH_STREAM_CERTIFIED.marker` written by certify-2 after A1/C8; all five gating arms PASS, three characterize arms done; consolidated in `v2/RESULTS.md` §7 (superseded lines removed). Post-sweep driver launched **s35 region axes** (admitted 19:57, gate 60G): gather → derive (GPU null) → crosscheck (7B two-view) → score. local-axes and pipeline sessions notified (marker, 7B index; text matrix on request). Resolver migration: extractor glob fallback → `corpus_tars` (now); bridge `_tar_index` deliberately NOT touched (its module sha is inside every rows.json `model_shas`).
2026-09-04 19:55 CERTIFICATION — arm C8 CHARACTERIZED (fit sample 8×8, 7B vs ViT-L, 99,464 held-out frames, 5 km-block-parity split): model-free Gram-profile same-region rank of 64 = 1.33 (null 34.0), top-1 0.78; within-image Gram CKA ViT-L-raw↔7B 0.978, aligned↔7B 0.882 (the dino.txt head is what moves it). Cross-space Procrustes (PCA-whitened 256-d, fitted on the parity-0 half): **raw ViT-L → 7B identifies the exact 8×8 region at top-1 0.998** (rank 1.00, held-out cos 0.77 = fit cos 0.775, no overfit); aligned ViT-L → 7B top-1 0.957 (cos 0.56). Region-level framing identity between the patch primary and the 7B backbone holds at 8×8 on the fit sample.
2026-09-04 19:35 CERTIFICATION — **arm A1 PASS** (glue identity, 7B side: the 7B fit-sample 8×8 pooled 2×2 → the pinned sparse projection reproduces the stored Layer-A 7B sidecars): 200,000 frames / 3.2M regions, cos median 0.99999, p01 0.99998 (the p00 = 0 are the missing-member rows), every source present (min per source ≥ 0.9994 excl. missing rows); 7B CLS recomputed from the stored JPEG bytes vs the corpus CLS shard p01 0.99979. **All five gating arms PASS (F, A2, B, D, A1)**; C8 (characterize) running → marker.
2026-09-04 19:20 7B FIT-SAMPLE 8×8 PASS COMPLETE: 2,023 sidecars (all stems with fit-sample rows; ~200k frames × 64 × 4096 fp16, `/media/jubooz/EXTERNAL_4/v2_patch_vitl/patch_sample_7b/`), 15:42–19:09 on both cards (5090 ~11 img/s, 4090 ~8); CLS identity vs the corpus CLS shards ≥ 0.999 on all but ~35 of 200k rows (min 0.9975; bf16 tail). INCIDENT: the 5090 worker ran the pre-lock code (loaded 15:42, before the lock-safe index landed) and its plain index writes dropped the 4090 worker's entries (1,263 listed vs 2,023 files) — the driver's final sweep began recomputing 790 stems; index rebuilt from the sidecars on disk under the lock at 19:15 (2,023 entries); the sweep skips the rest. The reverse-order helper on the 4090 (18:22–) duplicated ~45 min of work for the same reason (identical outputs; no data harm). Next: certify-2 (A1, C8) → marker.
2026-09-04 18:25 CERTIFICATION — **arm C4 CHARACTERIZED on ALL 16,576,564 rows** (cross-model 4×4 region correspondence, ViT-L pooled regions vs the Layer-A tokens of every backbone, per-image Gram profiles, within-image shuffle null): same-region top-1 **7B 0.882 / V-JEPA2 0.728 / AIM 0.683** (null 0.03–0.04); mean rank of 16 = 1.15 / 1.41 / 1.55 vs null ≈ 8.8; Gram CKA median 0.885 / 0.812 / 0.787; per source top-1 spread narrow (7B 0.859 mapillary_expansion … 0.910 pano); AIM edge regions weaker than center (1.68 vs 1.19), 7B/V-JEPA2 flat. Framing identity across the four token streams holds corpus-wide — the 09-02 provisional reading confirmed. All characterize arms done (E, C4); gating F ✓ A2 ✓ B ✓ D ✓; A1 next.
2026-09-04 16:10 CERTIFICATION — arm E CHARACTERIZED on the full sample (20,240 frames, 200k tokens): the dino.txt head re-embeds tokens globally (aligned-vs-raw linear CKA 0.44; cross-image kNN Jaccard@10 median 0.11, @50 0.18) while preserving within-image spatial geometry (Gram CKA median 0.875, Spearman 0.82) — the provisional 09-02 reading confirmed; element identity is read in the aligned space, raw-vs-aligned disagreement is a channel finding.
2026-09-04 16:05 CERTIFICATION — **arm D PASS** (int8 storage vs the fp16 fit-sample references, ALL 12.8M fit tokens, 2,023 shards): token cos median 0.99994, p01 0.99965, 99.51 % ≥ 0.999 (the 0.49 % at 0 are the rows whose tar members were missing — zero tokens on both sides, matching the 0.48 % missing rate); term-score Spearman across the 418-term vocabulary median 0.99987 (frame max-64) / 0.99994 (per token). Gating: F ✓ A2 ✓ B ✓ D ✓ · A1 after the 7B pass (both GPUs running since 15:59). E, C4 (characterize) running on CPU.
2026-09-04 16:00 CERTIFICATION — **arm A2 PASS** on identical pixels: 58,790 frames (38,562 s30 jpgs of the six pixel-identical sources + 20,228 fit-sample frames from stored tar bytes incl. 13,300 mapillary_expansion), cos median 1.0, p01 1.0, min 0.99999, 100 % ≥ 0.999 — the persisted global IS the certified bridge's forward. Mapillary s30 finding (report): 2,000-frame sample median 0.9996, 45 % < 0.999 (partly repaired in place by the pipeline session mid-sample). **arm B PASS** (amended bar). Gating status: F ✓ A2 ✓ B ✓ · D running (CPU) · A1 after the 7B pass. 7B pass: g0 on the 5090 at ~11 img/s (cls identity ≥ 0.9975 on all rows so far), g1 waiting for the 4090 (freed by A2 now).
2026-09-04 15:50 CHAIN RESTRUCTURED for GPU use: certify-1 held an idle 12.7 GB CUDA context on the 5090 through its CPU arms (E; C4 streams all 2,028 shards, hours) — ended after F/A2/B; D/E/C4 re-run CPU-only (unit `certify-DEC4`); the post-sweep driver moved on and launched the 7B fit-sample pass on BOTH cards at 15:37 (`7b-sample-g0` GPU 0 parts 0,1/3 batch 16; `7b-sample-g1` GPU 1 part 2/3 batch 8; gated 45G each). Arm re-runs in flight: `certify-A2` (GPU 1) and `certify-B` (amended bar). Pipeline session committed the canonical tar resolver (`graph_pipeline/corpus_tars.py` + pre-commit lint, 8b43465); my two sha-pinned tar fallbacks (extractor glob, bridge `_tar_index`) migrate to it after the marker (allowlisted until then).
2026-09-04 15:45 CERTIFICATION — **arm B first run FAIL on one registered bar** (region-max > 0.55 for 16/24 terms vs the 0.75 fraction; the bridge itself 15/24 at patch-max; frame-level bars PASS, per-term reproduction of the bridge within 0.01 for 22/24). User "yes": bar replaced by a reproduction bar (prereg amendment 15:40; DECISIONS 2026-09-04); arm B re-running (unit `certify-B`). Pipeline session is repairing the 17,409 mapillary caption jpgs in place (F16 → `images_VOID_F16/`), then re-certifies the bridge on GPU 1 (~10 min).
2026-09-04 15:20 CERTIFICATION — arm F PASS; **arm A2 first run FAIL** (82.6 % ≥ 0.999) → diagnosed to the two mapillary sources' s30 caption jpgs ≠ corrected tar members (pipeline session root-caused: caption extraction read the SECONDARY tar tree; F16). A2 amended (prereg §6 amendment 15:05): gate on identical pixels (s30 jpgs of the six pixel-identical sources, 38,562 frames + 20k fit-sample frames from stored tar bytes); mapillary s30 discrepancy REPORTED (17,409 caption frames affected). A2 re-running (unit `certify-A2`, GPU 1) while certify-1 runs B/D/E/C4. USER RULING (DECISIONS 2026-09-04): resolve the duplicate tar trees — origin, canonical = CLS rows.json tar_path, consumer audit, quarantine/delete after audit with explicit go — assigned to the pipeline session.
2026-09-04 14:30 PATCH STREAM — **SWEEP COMPLETE 14:22** (=== ALL DONE ===): 2028/2028 shards, **16,496,270 rows persisted, 80,294 (0.48 %) recorded missing** (members absent from the source tars, concentrated in the mapillary_expansion shards at ~40–100 per 5,000, plus the 45 rows of the tar-less shard — per-shard `missing_rows` lists in rows.json); shards 1–69 fp32, the rest tf32 (per-shard `precision` in rows.json); placed DISK_1 (1–410, NTFS via ntfs-3g) + EXTERNAL_4 (411–2028). Wall time ≈ 47 h from the 09-02 15:02 first shard (incl. the 4 h deadlock + the reboot). Post-sweep chain running (unit `post-sweep`): certify-1 (arms F,A2,B,D,E,C4) → 7b-sample-g0/g1 (both GPUs) → certify-2 (A1,C8) → marker → s35 → s36 → s37.
2026-09-04 14:20 PATCH STREAM — **99.3 % by rows** (16.45M / 16.58M; 2002/2028 shards at 14:02; my 09:15 '72 %' was a stale FUSE read) — finishing now, ~6 h ahead of the projection. User: "can both cards be leveraged for the 7B process?" → YES, implemented: `extract_7b_patch_sample.py --part residues/N` (static 2:1 stem split, lock-safe shared index via `X._Locked`), launcher takes <GPU> <PART> [batch]; post-sweep driver now runs `7b-sample-g0` (5090, parts 0,1/3, batch 16) + `7b-sample-g1` (4090, part 2/3, batch 8) concurrently, then a final single pass; expected ~2 h instead of ~3.5. local-axes asked to move its 6 GB GPU-1 null to GPU 0 for that window. Driver re-armed 14:16.
2026-09-04 13:05 PATCH STREAM — 1900/2028 shards at 12:50 (~13.2M rows), three workers steady, no incidents since the 22:06 restart; finish expected this evening. POST-SWEEP CHAIN ARMED (unit `post-sweep`, `scripts/one_off/_run_post_sweep.sh`): waits for ALL DONE, then through the gate in order — certification arms F,A2,B,D,E,C4 → 7B fit-sample 8×8 pass (GPU 0) → arms A1,C8 → PATCH_STREAM_CERTIFIED.marker → s35 region axes → s36 region SAEs → s37 region terms (launchers `_run_s36_region_sae.sh`, `_run_s37_region_terms.sh` written; each refuses without its predecessor's marker). GPU-0 sequencing with the pipeline session's screener requested (7B pass first).
2026-09-03 22:30 PATCH STREAM — user: "max out both cards". Both at 100 % util; remaining kernel-level knobs benched on GPU 0 (tf32, arm-F shard): batch 64 = batch 32 (34.4 = 34.4 img/s); `torch.compile` backbone = 32.3 img/s (SLOWER than 34.4; accuracy lossless) → not adopted (opt-in flag kept, default off; run_manifest restored). Nothing further: worker count (0 gain), batch (0), compile (−6 %), bf16 (fails precision). Configuration stands: W0 (5090, 71 img/s) + W1+W2 (4090, ~44). W0 restarted 22:06 after the deadlock and completed the suspect shard normally.
2026-09-03 22:10 PATCH STREAM — **W0 DEADLOCK** (flagged by the local-axes session at 22:01): no W0 shard since 17:50, stuck on `native__corrected-mapillary_sequence-000010` with all threads in futex/pipe waits, tar readable, GPU 0 at 1 % — a decode-pipeline deadlock, not I/O. Killed 22:02 (rc=137); the launcher loop restarts it; the stale claim is taken over. NEW: `scripts/one_off/_vitl_watchdog.sh` (unit `vitl-watchdog`) kills any worker holding a claim > 45 min and lets the loop restart it. W1/W2 ran throughout (~682 shards). Cost ≈ 4 h of the 5090 (~1M rows) → ETA ≈ 09-04 ~21:00.
2026-09-03 17:15 PATCH STREAM — 500/2028 shards, 8.76M rows (52.8 %) at 17:01; W0 70 img/s (5090), W1+W2 ~22 each (4090, peer's low-duty env-axes null costs −2.5 %, accepted). DEPENDENCY NOTED: the local-axes session's DINO track (env-axes prereg Amendment 2) waits on four of this lane's artifacts — PATCH_STREAM_CERTIFIED.marker, region_axes/gather/fit8_aligned.npy, region_terms/text_patch_matrix.npy, patch_sample_7b_index.json; I notify per artifact. Expected: sweep ends ≈ 09-04 evening → 7B pass + full certification ≈ 09-05 morning → s35 gather same day → text matrix standalone on request (~10 min GPU) else ≈ 09-06 with s37.
2026-09-03 14:55 PATCH STREAM — **MACHINE REBOOTED 14:38** (kernel update → 7.0.0-30): all user units died (410/2028 shards, 5.78M rows, 34.9 % done at 14:28). DISK_1 turned out to be **NTFS** (990 PRO 2TB; my earlier 'ext4' reading was wrong — `df` shows both 2 TB drives as 1.9T); ntfs3 refused its dirty flag, a peer session remounted it read-write via ntfs-3g/FUSE — all shard files intact and readable (rows.json of shard 412 verified). Placement amended (extractor ROOTS): new shards → EXTERNAL_4 (ext4, 860 G ≥ the ~780 GB remaining) > DISK_2 > DISK_1 (read only in practice). Stream RELAUNCHED 14:52 (W0 GPU 0; W1+W2 GPU 1; tf32 on record; stale claims cleared). NTFS repair (ntfsfix/chkdsk) left to the user. ETA now ≈ 2026-09-04 ~18:00. Memory note written (`reference_disk1_is_ntfs`).
2026-09-02 23:10 PATCH STREAM — TF32 measured: **W0 alone on the 5090 = 71.2 img/s** (1.41× its fp32 50.6). User asked for more workers: re-tested under TF32 — 5090 dual = 37.5+33.9 = 71.4 (gain 0 → W3 retired 22:52); 4090 triple = 17.7+14.5+14.5 = 46.7 ≈ dual (gain 0, and it starved the peer's s07h of VRAM → W4 retiring at its boundary). FINAL: W0 (5090) + W1+W2 (4090) ≈ 71 + ~46 ≈ **117 img/s ⇒ ~37 h** remaining (81/2028 shards). Both cards are compute-saturated; the worker count is not a lever beyond this — only another GPU or bf16 (rejected on precision) would be.
2026-09-02 22:20 PATCH STREAM — **TF32 ADOPTED** (user: "Yes to tf32" + "Amend"): bench min cos 0.99999 / median 0.9999998 (lossless vs int8 noise; ≥ bf16 everywhere), speed-up 1.37–1.40× (< the 1.5× floor, which is WAIVED for lossless candidates — prereg §8 amendment 22:20); bf16 re-rejected (min 0.970). Workers restarted 22:15 under tf32 (W0 GPU 0; W1+W2 GPU 1); shards 1–69 fp32, per-shard precision in rows.json + precision_history in run_manifest. Expected ≈ 70 + 45 ≈ 115 img/s ⇒ ~38 h remaining. s36/s37 dry-run 3 DONE rc=0 (link stage + s37 vocab + channel-A plumbing pass on partial data).
2026-09-02 21:10 PATCH STREAM — dual-worker re-measured with FULL overlap: GPU 0 (5090) 24.3+24.3 = 48.6 img/s vs 50.6 single ⇒ no gain (W3 retired at its shard boundary, unit `retire-w3`); GPU 1 (4090) 16.4+~16 ≈ 33 vs 28 ⇒ +18 % (W2 KEPT). Aggregate ≈ 84 img/s ⇒ ~53 h remaining (52/2028 shards). TF32 still awaits the user's direct word in this session. s36 Amendment 2 (OT arm skipped on region links — reported-only arm, 8.6 GB temporaries killed the dry-run link stage); s36/s37 dry-run 3 running (`s36-dryrun3`: link → s37 vocab → channel-a). Registered vocabulary artifact built: `outputs_v2_vitl/region_terms/vocabulary.parquet` (11,571 terms, per-model counts, bridge-top-400 flag).
2026-09-02 20:05 REGION TERMS — `graph_pipeline/s37_region_terms.py` battery CERTIFIED (9/9) after one battery-forced amendment (channel-A significance = maxT block-permutation FWER 0.05 per condition; BH on permutation p-values is infeasible at V=11.6k — 0/20 → 20/20 planted recovered, 0 false). Vocabulary measured: 11,571 terms ≥50 frames (7,015 multi-word) — prereg note added. Stages vocab → channel-a → channel-b → agree implemented (not yet dry-run; they need reg. 1+2 outputs). s36 dry-run chain running as unit `s36-dryrun`.
2026-09-02 19:50 PATCH STREAM — dual workers per card KEPT: GPU 0 W0+W3 = 32.6 + 24.2 ≈ 57 img/s (+12 % vs 50.6 single), GPU 1 W1+W2 ≈ 31 (+10 %); aggregate ≈ 88 img/s ⇒ **~51 h remaining** (fp32; 33/2028 shards done). Four workers, ~5 G host each, claims-coordinated.
2026-09-02 19:35 PATCH STREAM — user: "finish as soon as possible; take all space on both GPUs". Peer PAUSED its exp-screen screener (it was taking half of GPU 0's compute): W0 alone on the 5090 = **50.6 img/s** (was 25); W1 on the 4090 (spatial encoder stopped) = 27.9 img/s ⇒ ~78 img/s ⇒ ~59 h remaining (fp32). Both cards compute-bound at ~100 % with one worker each (VRAM is not the limiter). Testing a second worker per card (units `vitl-patch-W2` GPU 1, `vitl-patch-W3` GPU 0; `_run_vitl_extra_worker.sh`; gated 30G at the peer's request — real footprint ~5 G/worker); kept only if aggregate img/s rises. TF32 relayed by the peer as a new user ruling — awaiting the user's direct confirmation here before benching (rule unchanged: min region-cos ≥ 0.995, ≥ bf16 on every statistic, per-shard precision stamped).
2026-09-02 19:30 REGION SAE — `graph_pipeline/s36_region_sae.py` battery CERTIFIED (6/6: nested atoms recovered median cos 0.96, layout badge fires only on the planted position atom, co-firing children 21/21 linked at T1 with 0 false links, 2×2 max-pool link 40/41 planted atoms; gate per PLANTED atom because split SAE atoms can't both be mutual-best). Amendment 1 (L2-normalized rows; certified trainer served the region memmap through `iio.load_rows`) recorded. Real stages fit/score/panel/link: next.
2026-09-02 19:20 PATCH CHAIN REGISTRATIONS 2+3 REGISTERED (user decisions). Reg. 2 region SAEs: k same as CLS (64/32), dict matched 32768/16384, Layer-A 4×4 check SAEs FIT, FULL top-64 codes (~272 GB). Reg. 3 terms: vocabulary = full ≥50-frame inventory primary + bridge top-400 as reported subset; localization inherited AND direct; per-region top-3 bridge terms persisted; agreement badge + distributions. Next: build + certify the batteries (region-SAE, region-terms) while the stream runs.
- **2026-09-02 19:10 **PATCH CHAIN REGISTRATIONS 2+3 DRAFTED (awaiting user decisions; nothing runs): `v2/region_sae_prereg.md` (TopK region SAEs on the fit-sample 8×8 tokens, registered CLS grid, position/nuisance badges, region↔CLS atom links by image co-firing through `sae_match`, 4×4 three-backbone check via Layer-A SAEs; 4 decisions) and `v2/region_term_scoring_prereg.md` (two language channels — Ø caption terms localized through atoms/axes with block-shuffle FDR, and DINO.txt region×term similarity corpus-wide — agreement badge, disagreement tables, Ø audit; 4 decisions).
- **2026-09-02 18:00 **REGION AXES — s35 COMPLETE + battery-certified (19/19 incl. GPU-null identity): stages battery→gather→derive→crosscheck→score, launcher `scripts/one_off/_run_s35_region_axes.sh` (gate 60G; GPU null when ≥8 GB free). Plumbing dry-run on the 19 shards present (labelled, deleted after): 4-view λ≈3.9/4 vs null 1.35, position badge fires on raw (5) and is quiet on cell-centered (0), corpus score path reproduces the derive path at p99 rel. err 0.004 (int8 level). Caught + fixed: Layer-A rows follow their OWN backbone's shard order (aim ≠ 7B/ViT-L) — score joins by uid, never position. Waits for PATCH_STREAM_CERTIFIED + the 7B pass.
- **2026-09-02 17:46 **REGION AXES — `graph_pipeline/s35_region_axes.py` battery CERTIFIED (22/22; marker written) after two battery-forced amendments recorded in the prereg (Amendment 1): 8×8 single-view rule uses MIN canonical cos (mean over-counted K 16 vs 12); nested-row null = block-permute frames + within-frame cell shuffle (plain block null saturated at 2.98/3 under a position factor — nothing certifiable past k=1; amended null ≈1.2, recovers 6 frame + 3 position, exactly 3 badged). 4-view / 2-view / single-view / containment / pooling arms all exact. gather/derive/score (real data) NOT yet implemented — next.
- **2026-09-02 17:15 **REGION AXES — REGISTERED (user decisions: 5 km blocks; 8×8 frame = ViT-L only via the single-view reproducibility rule, 7B 8×8 = reported cross-check; both position variants, RAW default; 4×4 scored through all four views). `v2/region_axis_discovery_prereg.md`. Runs after PATCH_STREAM_CERTIFIED + the 7B pass; battery (`s35` battery, n_views 4/2 + single-view + nested rows + containment) BEFORE real data.
- **2026-09-02 17:05 **REGION AXES — registration 1 of the patch downstream chain drafted: `v2/region_axis_discovery_prereg.md` (s32 MCCA + the registered dimension rule, K as a curve; 4×4 four views ViT-L + Layer-A 7B/AIM/V-JEPA2 with the 7B↔V-JEPA2 cross-family requirement; 8×8 two views ViT-L × 7B fit-sample, within-family; position R² badge + cell-centered variant; CLS-frame containment both directions; battery §7 extended to n_views∈{2,4} + nested rows + containment). Four open questions (§9) for the user; status DRAFT — nothing runs.
- **2026-09-02 16:52 **PATCH STREAM — SPLIT ACROSS BOTH GPUs (user decision; fp32 kept, TF32 declined). Extractor now multi-worker: O_EXCL per-shard claims (stale pid → takeover), flock-merged index + run manifest, index re-read per stem, `--worker-tag`, `--yield-to-unit` (exit rc=75 between shards when a named user unit is active); selftest extended (claims exclusive / stale takeover / live-peer refusal / lossless merge) PASS. Launcher rewritten (unit stopped first; 15 finished shards kept): W0 = GPU 0 always; **W1 = GPU 1 only while the user's `spatial-leg-spike` is INACTIVE** and yields the moment it returns — the encoder peaks at 20.75 GB of 24.5, leaving 3.8 GB, so co-tenancy is not possible without risking the user's job (`ALLOW_COTENANT=1` override = batch 8 at the user's risk, not enabled); final single sweep on GPU 0 → ALL DONE. Bench skipped when a precision decision is on record. Relaunched 16:37:52 → admitted 16:39:22 (avail 25G); W0 running on GPU 0 (6.5 GB) from shard 16; W1 waiting on the spatial encoder.
- **2026-09-02 16:25 **PATCH STREAM — 14/2028 shards (~100k rows) at a steady 24.8 img/s; 73 KB/row measured → ~1.21 TB corpus vs 1.99 TB across the three SSD roots (fits). Certification module shaken down on REAL shards (CPU arms, `--*-max-*` SUBSAMPLE mode, marker untouched): **arm F PASS** (invariance cos_min 0.9999998; fp32 decided AND running). **Arm E (head effect, 1,106 fit-sample frames, provisional):** the dino.txt head re-embeds tokens GLOBALLY (aligned-vs-raw linear CKA 0.44; cross-image kNN Jaccard@10 median 0.18) but PRESERVES within-image spatial geometry (Gram CKA median 0.87, Spearman 0.82) — patch-level element identity must be read in the aligned space; raw-vs-aligned disagreements are a channel finding, not noise. **Arm C4 (cross-model 4×4 correspondence, 12,202 google rows, provisional):** ViT-L regions identify the SAME region in the Layer-A tokens of 7B / AIM / V-JEPA2 at top-1 0.90 / 0.67 / 0.73 (null 0.03–0.04); mean rank of 16 = 1.12 / 1.57 / 1.41 vs null ≈ 8.8; Gram CKA median 0.88 / 0.79 / 0.81; AIM edge regions weaker than center (1.70 vs 1.19 — its coarser 16×16 native grid), 7B/V-JEPA2 flat. Framing identity across the backbones holds at the region level. Both arms re-run on ALL rows at stream end (registered). Two module fixes (arm F read the extractor's `bench.invariance` dict; report dir created). Arm C8 IMPLEMENTED (fit-sample 8×8, 7B vs ViT-L aligned+raw: Gram-profile rank of 64 + per-model PCA-whitening→orthogonal Procrustes fitted on the uid-parity FIT half, ranked on the HELD-OUT half, random-other-region null; synthetic known-answer in `--selftest` PASS) — PENDING until the 7B pass. Full-certification launcher `scripts/one_off/_run_certify_patch_stream.sh` written (dinotxt env, GPU picker, gate need 30G) — run after ALL DONE.
- **2026-09-02 15:05 **PATCH STREAM — CORPUS PASS RUNNING** on GPU 0 (unit `vitl-patch-stream`, admitted 14:58:00 at avail 26G). Second bench OOM at 14:55 (GPU 1 read free between the spatial encoder's cycles, then pid 1635960 took 20.6 GB) → picker hardened (3 samples over 40 s per GPU, min, prefer the larger min; bench ≤10 / run ≤30 attempts). Extractor now captures the fit-sample rows' RAW JPEG bytes in the sample sidecar (`jpeg`; ~20–30 GB total) so the 7B 8×8 pass never re-scans the tars — done before any shard was written. Arm F: lint/selftest PASS; batch invariance cos_min 0.9999998; **registered precision rule picked fp32** (bf16 region-cos median 0.99995 but min 0.970 < 0.995; int8-vs-fp32 min 0.9991); 23.7 img/s measured while SHARING GPU 0 with the exp-screen screener at 100 % util → 194 h projected, expected to fall once the screener drains. First shard landed 15:02:07 → `/media/jubooz/DISK_1/v2_patch_vitl` (693 G free). 7B fit-sample pass script `scripts/archive_ingestion/extract_7b_patch_sample.py` (lint clean, CPU selftest PASS: 32×32→8×8 exact, 8×8→4×4 == Layer-A) + launcher `scripts/one_off/_run_7b_patch_sample.sh` (baukultur_vpr, GPU 0, waits for ≥20 GB stably free; gate need 24G) — NOT launched: runs after the ViT-L sweep finishes and GPU 0 is free. `certify_patch_stream.py` A1 now reads `patch_sample_7b_index.json` and reports the 7B cls_cos identity check.
- **2026-09-02 14:58 PATCH STREAM — first launch OOM'd** on GPU 1 (bench, arm F) at 14:48: the user's spatial encoder (`spatial-leg-spike`, spatial3d env, ~19 GB) occupies the 4090; GPU 0 has ~12.7 GB free beside the exp-screen screener. Launcher amended (unit was stopped first): GPU picked dynamically (≥11 GB free; prefer GPU 1, else GPU 0; polls every 120 s), `expandable_segments`, and the corpus `run` loops on failure (re-pick GPU, resume by rows.json; ≤30 attempts). Relaunched 14:53:35 through the gate (need 16G). Certification module WRITTEN: `scripts/archive_ingestion/certify_patch_stream.py` (arms F, A2, B, D, E, A1, C4, C8; CPU selftest PASS — the seeded CAND reproduces the bridge's 24 terms exactly; gates A1/A2/B/D/F, characterize C/E; marker only on the COMPLETE stream; A1/C8 PENDING until the 7B fit-sample 8×8 pass). Prereg §6B wording corrected (positives = caption-content, not "geodata-grounded"). Peer session informed.
- **2026-09-02 14:45 PATCH-LEVEL STREAM — REGISTERED + LAUNCHED.** User decisions: **int8** (per-token max-abs
  scale + fp16 scale; cos ≈ 0.9999 vs fp16) and fit-sample rule confirmed. `v2/patch_stream_prereg.md` →
  REGISTERED 14:30 (amendments before first use: precision by measured rule fp32-vs-bf16 on the first shard;
  placement DISK_1 → EXTERNAL_4 → DISK_2 SSD roots, 40 GB floors, `/` unused). Fit sample REBUILT on the
  current manifest: `training_data_v2_7b/patch_fit_sample_uids_2026-09-02.txt` (200,000; 11,410 source×5 km
  strata; 08-02 list renamed `VOID_…`). Extractor `scripts/archive_ingestion/extract_vitl_patch_stream.py`
  (dinotxt env; driven by the 2,028 7B CLS shards — positional identity; source tar = the CLS shard's own
  rows.json tar_path; bridge loader imported; forward decomposition asserted against
  `encode_image_with_patch_tokens`; 33→8 fractional-area pooling f32 on GPU; fp16 aligned+raw 8×8 captured
  for fit-sample rows in the same sweep) — pyflakes clean, selftest PASS (1 shard of 45 rows has no tar on
  disk: `…expansion-001330`, recorded as missing). Launcher `_run_vitl_patch_stream.sh` (lint → selftest →
  bench arm F → run) queued 14:40 as unit `vitl-patch-stream` (need 16 G, GPU 1) — log
  `v2_data/logs/vitl_patch_stream.log`, manifest `graph_pipeline/outputs_v2_vitl/run_manifest.json`.
  NEXT: certification arms A–F module after the first shards land; 7B fit-sample 8×8 pass on GPU 0 after the
  clustering chain drains.
- **2026-09-02 14:27 refill6 OOM-killed 13:39 (7b s07e; sae-match trio ≈114 G RSS + screener 24 G).** A
  concurrent session (`pipeline`) re-queued it as refill8 (need 40 G, started 14:37) and owns the
  confirm-refill / local-axes / sae-match lanes; this session owns the patch stream only.
- **2026-09-02 13:40 PATCH-LEVEL STREAM — USER DECISION + PREREG DRAFT** (superseded by 14:45). User: patch level is
  as important as CLS for the atlas; must be corpus-complete and aligned across models; 24 TB / two-week 7B
  re-pass excluded; **primary = dino.txt-aligned DINOv3 ViT-L/16, corpus-wide, 8×8 lattice, native 1024-D**
  ("yes, we will do it this way"); 7B 8×8 on the matched-block fit sample only; three-backbone check at 4×4
  via Layer A. Prereg `v2/patch_stream_prereg.md` (lattice operator, persisted products, 6 certification arms,
  ordering). Open for the user: int8 (1.06 TB, fits) vs fp16 (2.17 TB, new SSD); fit-sample list must be REBUILT
  (08-02 list has 0 Flickr/Commons rows). Est. ViT-L pass ~2–3 d on GPU 1.
- **2026-09-02 13:00 ELEMENT ATLAS REFRAMED (user): the atlas is the CONSUMER AT THE END of the patch-SAE,
  DINO.txt-atom and spatial-record lanes — "everything not done gets done rigorously and exhaustively before the
  element atlas".** Per-element record with pluggable channels: inventory (CLS atoms + PATCH atoms) · geography
  (every zone frame + partition; "certified" = passed its own synthetic battery, NOT user-approved — never one frame)
  · language (caption terms + DINO.txt patch terms + patch-SAE co-localization) · form (LiDAR spatial record +
  its language; interface only until stage-1) · cross-channel agreement. Gap inventory 13:00: Layer-B full-grid
  tokens = **21,525 / 200,000 rows (10.8 %), fov90+fov_capped only, and PROJECTED 256-D — the SAE design §2
  specifies RAW Layer-B tokens** (decision open: raw-streaming refit vs projected reference); Layer A complete
  (2,028/2,028 shards × 3 backbones); patch SAEs NOT fitted (sae.py has no token data path); DINO.txt bridge
  annotates the 30 axes only (atom pass = scoring extension of its prereg §4); spatial stage-1 not designed
  (user-owned draft). Atlas code/battery stand; registration stays DRAFT.
- **2026-09-02 12:30 ELEMENT ATLAS — DESIGN + CODE + BATTERY DONE (no real-data run).**
  `graph_pipeline/element_atlas/` ea00–ea06 + `run_atlas.py` + launcher `_run_element_atlas.sh` (gated,
  48 G); registration `config/element_atlas_registration.yaml` is `status: DRAFT` (ea04+ refuse until
  REGISTERED); battery PASS 4/4 arms (marker sha-pinned). Null amended before any real use: per-pair
  SELF-MASKED torus shift + GPD tail (pooled |z| null was not exchangeable — battery v1/v2). Design pass +
  the six answers: `v2/ELEMENT_ATLAS_WORKFLOW.md`. Only ea00 (input inventory) ran on real data.
- **★ 2026-09-02 09:35 CLOSE-OUT PLAN EXECUTING (user "Go" 09:15).** Critical path = clustering.
  - *s07h OOM root cause FIXED* (`s07h_cross_paradigm.py`): the k-means tessellation diagnostic held
    ~4 transient copies of the 1M×4096 float32 fit block (gather + cast + quotient + float64 null ≈ 60 GB)
    and the HDBSCAN parquet read pulled two unused 16.5M-row string columns. Now ONE preallocated block,
    in-place L2, chunked float32 null draws (bit-identical stream), label columns only — verified
    byte-identical on a synthetic memmap. Peak ≈ 20–25 GB.
  - *Refill driver checkpointed* (`_run_v2_confirm_refill.sh`): s07g/s07h/s07e have NO internal skip
    guard (the driver's "self-skips" comment was false — a re-arm relaunched the finished 7b s07g);
    the driver now skips a step whose output exists and voids only PRE-fix (< 09-01 23:50) s07g reports.
    The good 02:43 7b report was restored from VOID. Running as `v2-confirm-refill5` behind a 45 GB gate:
    7b s07h STARTED 09:31 (GPU 1) → s07e → s14, then aim (s07g re-run) → vjepa2 (s07g re-run).
    ETA all three backbones ≈ 2026-09-03 afternoon.
  - *Fragment-floor consumer audit*: s07b/s11/s11b/s11c/s12/s12b/s13 emit per-cluster rows for all
    194,577 raw labels (harmless — per-cluster stats are family-independent); the only GATED family
    statistic (s13 q) is re-run over the effective family in s14; `binom_q` in s12b/s11b is reported
    over the raw family and NOT gated (nuisance rule = effect-size thresholds). `MEDOID_MIN_SIZE` /
    `SOFTMIX_KREF_FLOOR` / `CLUSTER_MIN_SIZE` are all 100 in the driver env — reconciled.
  - *FINCH* (`s09b_aux_comparators.py`): `_centroids_streamed` now returns the read-only memmap
    (no 69 GB in-RAM copy); caller drops the scratch file via `_drop_scratch`. FINCH stays DROPPED
    (user 2026-07-31) — code fix only, no run.
  - *Screener*: forward walker restarted 09:19 with a per-tar on-disk recheck; a REVERSE-order
    worker (`SCREEN_ORDER=reverse`, GPU 1, unit `exp-screen-rev`) is queued behind the 45 GB gate and
    the two meet in the middle (≤1 duplicate tar; reverse never logs "ALL TARS DONE"). Missing-pass
    waiter re-armed to require BOTH screener units inactive. 714/1330 tars done at restart.
  - *Language*: `sae-match-seq2` untouched, pair 1 in progress (~7 h/pair; all 3 ≈ 2026-09-03 06:00).
  - *dino.txt*: delivered 00:45; no action. *Open for user*: Data_2 100 % full.
- **2026-09-02 11:30 LOCAL-AXIS LANE BUILT + QUEUED (user 10:xx: "discover the local axes not described
  by the global axes … from the smallest or most stable discovered regions"; ruling "joint zones").**
  Prereg `v2/local_axis_discovery_prereg.md` (registered before battery/real run; one dated amendment,
  arm-4 closure gate → ratio-to-planted-ceiling). Regions = 7B joint zones K=48 (53 labels; ladder
  persistence over K=20..48 ranks them, 8 badged `stable` ≥0.5 — a badge, never a filter). Frames =
  selector-kept ∩ confident, uid-joined (9,487,962). Matched-n ladder from measured coverage:
  rung A 40 blocks×10 / B 150×20 / C 1,000×20 (500 m equal-size blocks ⇒ complete block permutation);
  residualize each backbone on its global-30 span, then the UNCHANGED s32 instrument. Tests: not-global
  classification, B14 adequacy closure (rank-matched), nuisance η² badging. Script
  `graph_pipeline/s34_local_axes.py`; battery (5 arms) **PASS** 11:2x, marker sha-pinned (derive refuses
  without it). Smoke: the three smallest zones (5/19/40: 8/5/16 blocks available) are EXCLUDED even at
  rung A — listed, never padded, as pre-registered. Driver `scripts/one_off/_run_local_axes.sh`
  (lint → battery → derive A B C); waiter unit `local-axes-waiter` ARMED 11:29 (fires on refill
  completion line + sae-match-seq2/exp-screen/exp-screen-rev/refill6 inactive → gated queue need 16G).
  CPU-only, ~4 h; outputs `outputs_v2_7b/local_axes/`.
- **2026-09-03 14:38 MACHINE REBOOT — every user unit died** (campaign GPU lanes incl. patch stream / exp-screen / SAE match, and the spatial data fetches). Spatial: GLO national was at 25/189 mosaic tiles (all 189 tiles on disk), sites 3/6 done (Geneva, Basel, Rorschach); both relaunched 14:45 (resumable; mosaic rewritten to reproject per-tile windows). The campaign units are NOT restarted from this session (not this lane). GPUs idle at 14:45.
- **2026-09-03 spatial leg — MAXIMUM-EXTENT TEST PREPARED (user: test at max extent before the actual run).** L13 = 409.6 km added (ruling: radius = true horizon; 204.8 km fell short). Pilot scripts generalised to `--tile`; six extreme sites chosen by scene count (Geneva 2500-1117, Basel 2611-1266, Rorschach 2757-1260, Scuol 2817-1186, Chiasso 2719-1081, Zermatt 2623-1096) + Montreux; **downloading now** (units `spatial-glo-national`: GLO-30 CH + 410 km → one LV95 30 m int16 mosaic, ~160 tiles; `spatial-test-sites`: local LiDAR/DSM/DTM stacks per site, ~5 GB each). `encode_ladder.py` now persists per-target source mix + fill fraction; `extent_analysis.py` measures per level: fill/coverage per site, between-vs-within-site distance, ρ(site-mean distance, geographic distance) — the radius where that flattens is the measured reach of place context. Driver `_run_extent_test.sh` (7 sites × 14 levels × 200 scenes, ~1.5 h one card) written and HELD for the GPU. Dry run confirmed L13 on the site-only GLO box fills 285k/600k → the national mosaic is required.
- **2026-09-03 spatial leg — RADIUS LADDER BUILT (CPU-verified, GPU runs held).** User asks: capture beyond 200 m; derive embeddings without OOM. Built: `scene_cloud.py` (point supply for any R; voxel = max(spacing, R·0.00229) ⇒ ~600k voxels, hard cap 750k; sources returns/DSM 0.5/DTM 2/GLO-30 by voxel with NaN fallback), `encode_ladder.py` (13 levels 50 m → 204.8 km; scale = grid/voxel; levels ≥ 1.6 km once per grid node at R/8, nearest-node assignment recorded; bf16 + sharding; `--dry-run`), `ladder_analysis.py` (per-level structure/coherence/image partial + cross-level CKA + SATURATION readout: var/var(L0) and distance-by-separation). Dry run on 20 scenes: L0–L4 per-scene at 169k–686k voxels (max 743k); L5 = 36 nodes at 1.6 km … L12 = 1 node at 204.8 km; point supply 0.01–0.4 s. NEXT (after the hold lifts): one-scene GPU smoke on levels 0/3/9, then the full ladder on the tile (~3 h, one card), then `ladder_analysis.py` → `LADDER_NOTES_*.md`.
- **2026-09-02 19:45 spatial leg — STAGE-0 SPIKE COMPLETE (9 runs) + GPU HOLD.** Granularity: voxels saturate at the cloud spacing (0.5/0.2/0.1/0.05 m → 260k/657k/729k/733k voxels; 0.30/0.75/1.62/3.31 s; 4.7/10.8/14.1/21.2 GB); PCs@90 % 16/18/17/13, coherence +0.459/+0.461/+0.475/+0.417, image partial +0.212/+0.275/+0.299/+0.305; CKA to 0.2 m: 0.903/—/0.947/0.824 ⇒ **operating point voxel ≈ cloud spacing (scale 0.05 for 15–40 pts/m²; 0.1 for ~100)**; 0.05 m collapses + OOMs. Radius: R=50 PCs@90 % 31 / coherence +0.346 / image partial **+0.319**; R=100 18 / +0.461 / +0.275; CKA 0.766 ⇒ both in the ladder; **R=200 @ 0.2 m OOMs (2.5–4.5 M returns) ⇒ voxel ∝ R**. 5090 path READY (`spatial3d_cu128`; cross-card cosine 0.996–0.999). User ruling ~19:30: patch stream takes BOTH cards, spatial GPU work HELD (bf16 delta + R=200 deferred). Full table `v2/spatial/SPIKE_NOTES.md`.
- **2026-09-02 16:45 spatial leg — survey stability + outdoor variant MEASURED.** Utonia 2018-cloud vs 2024-cloud on the same 1,813 scenes (11.6 vs 18 pts/m², different class schema, 6 years apart): kNN@10 **0.750**, CKA **0.861** — the highest agreement of any run pair, above any two encoders on one survey (0.70–0.72 / 0.76–0.82) ⇒ the embedding sees the PLACE, not the survey; 2018 run: PCs@90 % 26, coherence ρ +0.476, image partial +0.247 (vs +0.274 on 2024), 435k voxels, 0.58 s. `concerto_large_outdoor` (automotive-pretrained) is worse on every measure (PC1 0.44, PCs@90 % 10, coherence +0.367, CKA 0.76 to default Concerto) ⇒ dropped. Runs 6–8 (voxel 0.5/0.1/0.05 m, R 50/200) still encoding.
- **2026-09-02 16:20 spatial leg — three-encoder comparison MEASURED** (identical 0.2 m voxel, R = 100 m, cycle 2024, 1,814 scenes, mean-pooled upcast vector): Utonia 1224-d PC1 0.24 / PCs@90 % 18 / PR 7 / coherence ρ +0.465 / image partial ρ +0.276 / 0.75 s; Concerto 1536-d 0.33 / 12 / 6 / +0.458 / **+0.317** / 0.68 s; Sonata 1088-d 0.37 / 10 / 5 / +0.414 / +0.295 / 0.55 s; every null ~0.00. Cross-encoder kNN@10 0.702–0.723, CKA sonata~utonia 0.816 > concerto~sonata 0.795 > concerto~utonia 0.755 — the place structure is representation-general and Concerto sits nearest the image space, as its DINOv2 distillation predicts. Pooling: levels 3–4 carry the upcast vector (kNN@10 0.86–0.87), level 0 is a distinct space (0.63–0.64) ⇒ keep both. **Verdict so far: Utonia = leg of record (richest, most coherent); Concerto's excess image agreement is the measurable inherited part; the hand-built panorama record is retired.** — `v2/spatial/SPIKE_NOTES.md`.
- **2026-09-02 15:40 spatial leg — v0.4 design DECIDED + spike running.** User ruling: the spatial leg is a FROZEN 3-D foundation encoder over the place-based point cloud → one vector per scene, an equal leg beside image and language (Utonia primary / Sonata control / Concerto image-aligned probe; rendered record demoted to an interpretation aid; stages 0–6 sequenced; six §15 decisions open) — `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §2A/§12, `DECISIONS.md` §8. Spike runs 1–3 embedded, run 4 running; run 1 measured: coherence ρ(sep) +0.460 [null −0.009], image-leg partial ρ +0.275 [null +0.003], PC1 0.24, PCs@90 % 18, PR 7, pooling kNN@10 L0 0.64 → L4 0.87, 0.75 s/scene ⇒ ~1,576 GPU-h.
  ρ(sep) +0.460 [null −0.009], image-leg partial ρ +0.275 [null +0.003], PC1 0.24, PCs@90 % 18, PR 7, pooling
  kNN@10 L0 0.64 → L4 0.87, 0.75 s/scene ⇒ 7.57 M scenes ≈ 1,576 GPU-h. Run 2 (Sonata control) in progress;
  user-owned lane. The two 15:05/14:58 patch-stream lines above are the peer session's (bulleted 15:40).
- **2026-09-02 14:37 s07e MEMORY FIXED + refill RUNNING NOW** (`v2-confirm-refill8`, 40 GB gate, admitted
  14:37 at 45 GB avail; 7b s07e started). Root cause of the two s07e OOMs: it held all 62 aligned
  labelings TWICE (full + `sample_idx` copy), stacked them a third time into an (R, m) int64 matrix per
  co-association pool (8 GB each), and kept six 16.5M-row id-string arrays alive for the whole alignment
  loop. Now: paradigm labelings stream one parquet at a time (id + label columns only, entry dropped
  after alignment), the full-membership path indexes views (no copy), and co-association is computed
  one labeling at a time (`_coassoc_streamed`; `rigor.py` untouched — battery-pinned — equivalence
  asserted to 1e-12 by `scripts/one_off/test_s07e_streamed_coassoc.py`, 5/5). Same values, ~20 GB peak.
  refill7 (70 GB gate) superseded. GPU 1 is currently held by `encode_scenes.py --encoder utonia`
  (spatial3d env — not this lane).
- **2026-09-02 11:06 refill5 OOM-KILLED** during 7b s07e (3 sae-match procs ~37 GB each + screener
  ~23 GB); 7b s07h had completed OK 10:28. Re-queued as `v2-confirm-refill6` at need 55G (driver skips
  finished 7b s07g/s07h; s07e re-runs). `exp-screen-rev` re-queued at 60G. Both behind the match lane.
- **★ 2026-09-02 AUDIT OF THE 08-31/09-01 WORK (user request) — three lanes re-run on corrected
  instruments; forensics F12–F14 in `results_1_audit.md`:**
  - *Clustering* (F12): sub-floor fragment rows (label −1) wrapped onto cluster K−1 in s07g's gap
    statistic / s07h / s14 (NumPy negative-index wrap); s07e ran without `CROSS_VARIANT_ALIGNMENT`.
    Fixed (mask ≥0 everywhere, `fragment_floor` provenance block). 7b_v2 s07g re-run COMPLETE 02:43
    (K=324 kept, 206,312 fragment rows excluded+reported; gap 0.443, verdict unchanged:
    continuum-leaning); s07h then **OOM-killed 03:08** (host RAM — the screener holds 22 GB and the
    match lane is live), so the refill is re-armed 08:40 as `v2-confirm-refill2` behind the 70 GB
    memory gate (`_gated_run.sh`; every step self-skips, so it resumes at 7b s07h).
    Voided: `outputs_v2_7b/VOID_fragment_fold_2026-09-01/`.
  - *Language / SAE match* (F13, §8c Amendment 5): GPD route anti-conservative (unclamped shape ⇒ exact
    0 p-values) + float32 OT overflow (NaN read as "1 partner / 0.0 concentration"). Pooled-standardised
    permutation p is now PRIMARY (BH q=0.01 over live family), GPD/empirical reported, OT float64 +
    NaN-emitting, evidence npz + per-atom parquets persisted, marker pins rigor.py; battery 12/12.
    Pair-1 json VOID (`VOID_pre_amendment5_2026-09-02/`); all 3 pairs re-running sequentially
    (`sae-match-seq2`, ~26 s/perm ⇒ ~7 h/pair, ETA all pairs ~2026-09-02 21:00).
  - *dino.txt bridge* (F14): 09-01 run embedded the SAME random frames for every pole (position-vs-row
    index bug), uncertified, raw tokens, threshold below noise floor. Module rewritten (certify→marker→
    annotate; photograph-content AUC gate; Meta geometry 528/33×33/80 templates; head tokens;
    contrastive stats; pilot scope = 55,971 caption frames' deciles from disk, 500/pole; rule-5
    overlap@10 + Spearman; word→patch index). `dinotxt-bridge` unit running certify on GPU 1 (00:18);
    **DELIVERED 00:45**: certification PASS (24 terms, median frame AUC 0.771, 75 % > 0.55, all 3
    gates), annotate rc=0 — 30/30 axes, median embedded-pole separation 3.54 sd, 360,000 word→patch
    rows. Cross-channel agreement is DIRECTIONAL, not term-for-term: mean overlap@10 = 2.7/10,
    median Spearman vs caption T1 = 0.25 (axis01+ dinotxt traffic/highway/two-lane vs caption
    car/lane/vehicle; axis01− trail/hiking/woodland vs forest/dense/path) — reported as a finding,
    not reconciled. Prereg deviation annex appended. Voided: `dinotxt_bridge/VOID_index_bug_2026-09-02/`.
  - *Ops*: the screener's 1.2 % `member_missing` is EXPLAINED — the re-download's tar membership drifted
    vs the original scrape (recorded 2026-08-05: "all joins must go by sample_key"), so those frames sit in
    a NEIGHBOURING tar; verified on tar 000131 (214/214 resolve through the re-download status ledger to
    tars 000130/000132). Second pass written (`scripts/one_off/screen_expansion_missing_pass.py`:
    ledger-resolved relocation + a report keeping ok / ok_relocated / confirmed-missing / no_tar as
    SEPARATE classes) and armed behind the main screener as `exp-screen-missing-waiter`. Parts so far:
    3,167,735 ok (pass@0.90 = 1.000, median cos 0.9985), 37,265 member_missing, 45 no_tar.
    (FINCH copy + screener sharding closed 09:35, above; **Data_2 100 % full** open for the user;
    `_exp_screen_waiter.sh` is no longer live — it hard-codes GPU 1, launch the screener directly.)
- **SPATIAL (LiDAR) STAGE-0 PILOT — DELIVERED (2026-08-26 15:45, user go):** design draft → v0.3 (§2.2
  resolution law: constant angular sampling s*(r)=β·r·tan δθ, source ladder, COPC LoD, regime = provenance);
  one-tile real-data pilot `v2/spatial/pilot/` (Montreux 2559-1142, 1,814 scenes × 2 LiDAR cycles; points
  <300 m + 0.5 m DSM → 2 m DTM → GLO-30 to 250 km). Deliverables: `out/STUDY_NOTES.md`,
  `out/record_compact.npz` (157 KB/scene/cycle), `out/figures/`. Measured: 2.3 s/scene single core
  (~4,900 core-h national, sweep = 81%); K=8 W1 0.15 unoccluded / 0.08 first-layer; β ≲ 1/8–1/16;
  2 m DTM under-reads the mid-field skyline ~0.6–1° (⇒ DSM overviews, never DTM); 2024 class 26 = façades;
  horizon-max is density-fragile ⇒ stage-1 needs a robust first-layer horizon statistic. Measurements only —
  no findings; nothing beyond stage 0 authorized.
- **★ AXES DERIVED (2026-08-24 17:58): DISCOVERED K = 30** (registered cos bar 0.8;
  K@0.7 sensitivity = 32; ceiling NOT reached — the rule stopped itself). n=1M uid-joined
  stratified rows × 3 backbones, rank 512 (held-out-selected; score still rising at the
  sweep edge — recorded sensitivity item), 2,123 5-km blocks, 100 perms/component,
  stepwise-deflated null. Binding gate = half-vs-full STABILITY (cos 0.798 at k=30),
  never agreement (pairwise 0.84–0.93 at the stop) nor the null (2.75 vs 2.60) — more
  shared structure exists but is not axis-identifiable at n=1M. Pair asymmetry:
  aim~vjepa2 agreement HIGHEST throughout (0.92–0.99), 7b~aim lowest. Report + axes:
  `outputs_v2_7b/axis_discovery/` (axes npy carry 68 cols — slice [:, :30]).
  Prereg v0.1 + Amendments 1–4; battery PASS 12/12. v1 "32" was a convention; 30 is
  measured. NEXT: B14 frame-adequacy (gates ALL interpretation/labels) on this frame.
- **SAE grid**: frontier recipe certified at production fidelity; 7B block DONE (primary
  FVU 0.180 / 7.9% dead); AIM block running on GPU 0; V-JEPA2 + 131k anchor queued.
  Registered matcher upgrades (OT arm, subspace seed stability) land BEFORE match stage.
- **Geometry**: Control C transduction DONE (tunnel frames express discreteness, top
  community 43×); B6 detection floor CLOSED (scope extended: unequal-mass +
  anisotropic arms; nothing tested reproduces the real collapse signature). Remaining:
  M3 · per-boundary nuisance badging · subordination · corpus-wide expansion
  screening (GPU, behind grid) · Controls A/B (GPU, behind grid) · closeout report.
- **Language**: 26B is the weighted 4th family (criteria yaml amendment 2026-08-23;
  re-roll closed at 0.254%, 7 cells quarantined); corpus-wide content gate REGISTERED
  τ=0.20 (user montage ruling) and applied to the SAE diet; chain build #56 (A2
  bake-off + A4 battery + A5 extraction + weighted-Stouffer consensus) is next CPU work
  after the axis derive frees cores; A7 human audit sheet to prepare; axis labels come
  from pole contrast sets over the EXISTING 223,884 captions — no new campaign.
- **Clustering**: step-6 Leiden COMPLETE on all 3 backbones (33 runs); confirmation
  phase (s07/s07b/s08 + rigor finish) queued after axis/SAE GPU+CPU pressure clears.
- **★ B14 DELIVERED (2026-08-25 ~00:50)**: instrument battery-certified (5/5 after 7
  battery-forced amendments incl. the disjoint-chart-holonomy-telescopes catch and the
  measured descope of the holonomy fire-gate) + real run complete (402 five-km cells,
  780,807 rows). Verdict field: 30-axis frame adequacy skill median **0.184** (100% of
  cells < 0.7); pooled variance-optimal PCA-30 reference **0.551** — decomposition: (a)
  ~half of local top-30 variance is place-specific (no global frame reaches it), (b) the
  discovered axes trade ~2/3 of achievable global variance capture for cross-model
  agreement (agreement-optimal, not variance-optimal — measured, matches construction).
  Holonomy diagnostic WITHIN its noise floor (2.05 vs 3.42; no path-dependence claim
  licensed). Interpretation gate SATISFIED: axis labels proceed with the adequacy map
  published beside every axis-level claim. `outputs_v2_7b/b14/`.

- **★ AXIS POLE CONCEPTS DELIVERED (2026-08-25 06:23)**: all 30 axes annotated with
  tiered pole concept lists via the CERTIFIED caption→concept chain (battery PASS 10/10
  twice; corpus cache 223,884 captions; top/bottom-decile contrasts n=5,597/pole;
  T1 ≥ 3 lineages; measured weights gemma4 1.0 / 26B 1.0 / molmo2 0.875 / qwen35 0.75).
  Axes read coherently (axis01 road-corridor vs forest; axis03 alpine-open vs built;
  axis06 winter vs lush-road; axis07 rural vs steep-mountain; axis08 clear vs overcast).
  `outputs_v2_7b/axis_discovery/axis_concepts/`. NAMES remain approval-gated (A1 scored
  naming + A2 labeled set `v2/A2_LABELED_SET_DRAFT.md` AWAITING USER SIGN-OFF).

- **A2 APPROVED (user, 2026-08-26, condition: generalizable beyond English — folded in
  as binding §5)**: the collapse instrument is the v0.3 MEASURED merge structure (no
  hand labels; interchangeability measured via cross-model swap rates + language-
  neutral geodata grounding + within-model consistency; embedder selected by fidelity,
  reported per language class). A1 naming is PROMPTLESS by user ruling (labels = top-k
  measured terms verbatim; verification via A2-space distances vs shuffled-label
  nulls; NO instrument text left needing approval). Language chain now fully
  unblocked: merge-structure instrument build -> battery -> measurement -> embedder
  pin -> labels -> §18.


---
Older dated entries (2026-07-14 → 2026-08-25): [`archive/CAMPAIGN_LOG_2026-07-14_to_2026-08-25.md`](archive/CAMPAIGN_LOG_2026-07-14_to_2026-08-25.md).
