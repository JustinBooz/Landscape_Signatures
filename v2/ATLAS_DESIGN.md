# v2 Atlas — visualization strategy (design note, 2026-09-16)

**Status (2026-09-16 19:45): BUILT AND LIVE INTERNALLY.** Delivered: P1 partition · D1 process graph (from the code
inventories, 336 nodes) · A1 axis maps (F3 35, FD 76) · A2 region maps (partition F3 K 12/16 + the 1-km comparison
layer) · T1 vocabulary map · C1 capture composition · S1 spatial layer (+ the first image ↔ 3-D agreement) · F1 cell
pages; interactive site (`site/`, served at 127.0.0.1:8765) with cell size / counts / every axis / capture / spatial /
region layers and per-cell sample frames (161,875 thumbnails). Step 0 re-runs: F3 regions done on the partition, FD
running, s45 running, s49 ported; s46 (GPU) and s47 + regional atoms (dictionaries) pending by the 16:20 rule. User ruling 2026-09-16 (~11:50): audience now = the user
(see, understand, assess the v2 results); later the same material replaces the website content and feeds
publications. Image sources are canonical — they are the data — and appear in full; **sources are never attributed
publicly** (a `public` build strips source, licence and attribution fields). The spatial leg enters as it produces
results. The website itself stays frozen until v2 concludes (standing rule); this atlas is built beside it in
website-ready form so the swap later is wiring, not rework.

## 1. What is being visualized (the four blocks)

| block | what | primary sources (today) |
|---|---|---|
| **A. Geographic structure** | region maps (F3 K 12 valid regions; FD 41 persistent lineages; RAW-frame regions), per-cell environment-axis scores with extent badges (place-specific / regional / national, variogram range) and confound badges (capture_suspect, seasonal, source_bound), regional-atom hotspots, local-axis verdicts, the location probe, PERMANOVA shares; the spatial leg as its own layer (node grid L5–L13, W4 pass-0 record) | `outputs_v2_7b/content_regions/{F3,FD,RAW,composition,k_selection}`, `env_axes/{F3,FD,FDt,FDp}` (extent_profile, attribution, names), `regional_atoms/`, `local_axes*/`, `v2/spatial/embed/*national_nodes*`, `EXTERNAL_3/v2_spatial/records/level_W4` |
| **B. Dictionaries** | patch (region) atoms and scene (CLS) atoms as browsable objects: what fires where in an image, names from channels A / B / C with statistics, incidence maps, badges, lineage membership; the word side: the 13,460-term vocabulary in the shared embedding space (term coordinates, clusters), per-term maps | region SAE (converged 09-16 06:29) + `s39*` atoms/terms/montages, `s42` DINO.txt atom terms, `s38b/s38c` channel B / C, `term_sheets/`, 7B scene SAE (converging) |
| **C. Frames and captions** | frame page: image, patch-atom overlay, caption terms per family, axis scores, cell; cell page: montage, top terms, region membership, axis profile | caption stores (main 55,971 · targeted atoms 69,965 · lineages 10,295 · lineage atoms 238,372+), terms cache, patch stream, per-frame projections |
| **D. Provenance** | the process graph of v2 lanes (finished / running / built / designed) so every figure links to how it was made | `v2/CAMPAIGN_STATUS.md` lane map, `RESULTS.md` provenance lines, battery markers |

## 2. Data model (one home for every fact)

Two keys: the **place cell of the adaptive partition** (ruling 2026-09-16 "get rid of the 1 km convention entirely": a
quadtree over LV95 split until a cell falls below a minimum frame count — dense urban areas resolve to tens of metres,
sparse terrain stays coarse; registered once as `v2/partition/` with ids, minimum count, bounds, provenance; no
fixed-grid layer exists anywhere) and the **frame** (`image_uid`).
Relations: frame→cell · frame→atoms (patch codes; scene codes) · atom→terms (channels A/B/C, z, FWER) · axis→terms ·
axis→cell score · region→cells · region→profile (axes, atoms, words, montages, geometry, capture) · viewpoint→cell
(spatial record) · node→level embedding. Every layer is **pre-aggregated to partition cells** (16.6 M frames are never drawn at once; frame points appear at high zoom),
carries its `vocab_sha1` / code sha / marker provenance, and has a `public` flag column set on sources and attributions.

## 3. Medium: two layers from one build

1. **Figure set** (`v2/atlas/figures/`): static, reproducible, one script per block (`atlas_maps.py`, `atlas_dicts.py`,
   `atlas_frames.py`, `atlas_process.py`), PNG + PDF, publication-ready styling; every figure names its inputs and
   markers in its caption sidecar (`.json`).
2. **Interactive atlas** (`v2/atlas/site/`): self-contained static HTML (no server; the same shape the webapp serves:
   plain JS + data files) — a map view with switchable cell layers (regions, axes, hotspots, spatial), atom sheets,
   term sheets, frame and cell pages, the process graph — all linked by the two keys. Data as compact parquet→JSON /
   PNG tiles under `v2/atlas/site/data/`. The website swap later = point the frozen webapp at these data files.

Labels are measured terms verbatim (channels A/B/C); no invented names, no prompts. Every view shows the badge
(capture / seasonal / source-bound) next to the thing it qualifies — characterize, never gate.

## 4. Build order (proposed; assessment value first)

0. **Adaptive partition** (`v2/partition/`): build, register (minimum count, split rule, cell ids), battery (equal-count
   check, coverage, stability under frame subsampling); then **re-run every cell-based analysis on it** — content regions
   + PERMANOVA (s44–s46), regional atoms (s39), extent / legibility (s38) — so maps and tests share one unit.
0b. **Process graph** (D) — cheap, from the lane map; gives the reader the frame for everything else.
1. **Partition layer + region maps + axis maps** (A) — the core question (where is there structure, and is it environmental
   or capture?); F3 / FD / RAW regions, every F3 / FD axis with extent + confound badges, hotspots, location probe.
2. **Cell and frame pages** (C) — the data as evidence under each map: montages, terms, axis profiles.
3. **Dictionaries** (B) — region atoms first (converged), scene atoms as their curves stop; term coordinates and maps.
4. **Spatial layer** (A, spatial) — W4 pass-0 record per cell (PCA/kNN colouring, agreement with the image layers),
   node-grid ladder; grows with W1–W3 and the lever result. Later spatial passes encode every window (pass 0 sampled
   one window per former 1-km cell; its per-viewpoint rows stay valid, the shard naming is storage only).

## 5. Constraints carried over

- Website unchanged until v2 concludes; this lives under `v2/atlas/`, never `webapp/`.
- Sources shown in full internally; `public` build strips source / licence / attribution fields (ruling 2026-09-16).
- CPU aggregation jobs go through the memory gate; no GPU needed for blocks A, C, D.
- Superseded figures are deleted, not annotated; every figure carries its provenance sidecar.
