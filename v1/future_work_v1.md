> **FROZEN v1 RECORD** (moved 2026-09-02). The v1-era future-work index (WS1–WS5 + the 2026-08/09 forward items). Forward items were extracted into [`v2/FUTURE_WORK.md`](../v2/FUTURE_WORK.md); this file is NOT a live document.

# Future Work — Swiss Visual Landscape Manifold

**Single source of truth for forward-looking analysis built _on top of_ the 14-step clustering
pipeline.** The pipeline itself (`graph_pipeline/`, s01→s14 + standalone rigor steps) is
feature-complete, checkpoint-driven, and **must not be rewritten** (see CLAUDE.md). Everything
here is downstream analysis or modelling that _consumes_ pipeline outputs.

---

## 0. The object, and what is already established

All workstreams are views of one object: the **raw DINOv3 (and V-JEPA 2.1) visual manifold of
Switzerland**, over 7,215,142 street-level images.

Current state of the manifold (the premise all projected work builds on):

- **It is a low-dimensional continuum, not an archipelago** — now triangulated by four
  independent instruments, all reading continuum, none archipelago. Intrinsic dimension **~25 /
  ~20 / ~13** (7B / ViT-H / V-JEPA2; bias-robust `s07m` DANCo+PH consensus — the earlier
  neighbour-MLE ≈ 7–13 sat pinned at the Eckmann–Ruelle resolution ceiling, a saturation artifact);
  dip statistic ≈ 0.004–0.005 (≪ 0.01, unimodal); H0 persistence gap-ratio ≈ 0.03–0.04
  (continuum); HDBSCAN noise ≈ 63%; and the **certified density-mode-persistence gap (V2)** finds
  **0 persistent modes on all three backbones, both representation families** (7B gap −12.49, vith
  −14.31, vjepa2 −15.61) — the modal energy is below even a flattening null. Temperature-calibrated soft-assignment
  ambiguity ≈ 89–98%. The structure is **modes within a gradient**, with ≈ 0 robustly-discrete
  signatures; report the cross-paradigm sensitivity curve, not a single candidate count.
- **The structure is model-robust across backbones.** The two DINOv3 backbones share manifold
  geometry (linear CKA 0.899, SVCCA top-32 0.968, Procrustes m² 0.258 vs null 0.999,
  pair-distance Spearman 0.909; full-data kNN-overlap J@100 0.309 vs within-model DR ceilings
  0.657/0.699 — global shape shared, fine local neighborhoods partly model-specific) and
  substantially agree on the Leiden partition (AMI 0.684, ARI 0.512, ≈ 76% of the
  within-backbone seed ceiling).

The organizing principle that follows from these facts:

> **The continuum is the object. Discrete Leiden communities are anchors / a partition of it,
> not the end product. Characterize the continuum, interpret what its structure consists of,
> optionally learn it as a queryable field, then visualize it.**

This document is ordered by that principle. The single highest-value gap in the current plan is
the **interpretation layer (Workstream 3)**: the geometry and field probes tell you the *shape*
and *distinctiveness* of the manifold, but not *what its structure consists of*. Closing that gap
is what turns "a robust 13-D continuum" into "these named axes / archetypes / concepts of visual
landscape variation."

---

## 1. Engineering contract (inherited by every workstream)

- **No DR is ever promoted.** The raw native tag (`native4096` / `native1280` / `native1664`) is
  canonical. PCA (128/256/512/1024) and UMAP/PaCMAP are diagnostic baselines only. Probes
  condition on the raw embedding, never a reduced one.
  - **Known gap — the existing nonlinear (UMAP/PaCMAP) baseline is not raw-fed (a fresh run is
    implemented + ready).** It ran **only on 7B, once (2026-05-31)**, on a **`pca1024` front-end —
    not raw `native4096`** (`s03b`'s *convenience* path PCA-whitens for `EMBEDDING_DIM > 1536`). So
    the surviving `umap128`/`pacmap128` Leiden runs (234 / 169 clusters) are PCA-compressed-input
    diagnostics, **not** a genuine raw-embedding nonlinear baseline; their heavy artifacts (reduced
    mmaps, kNN, graphs, label `.npy`) were reclaimed — only the `.meta.json` +
    `dr_method_comparison.csv` records remain. **vith never ran nonlinear DR at all.** Do not cite
    the May 31 7B numbers as a raw-embedding result.
    - **The genuinely-raw path is now feasible and coded** (`s03b --precomputed-knn`, 2026-06-06):
      UMAP only uses the embedding through its kNN, and s04 already built that kNN on the raw native
      tag, so UMAP runs from the raw-derived graph (umap-learn `fuzzy_simplicial_set` →
      `simplicial_set_embedding`) with **no PCA front-end, no subsample, no 4096-D materialize** —
      smoke-tested. The earlier "impractical / structurally PCA-fronted" framing was wrong: it only
      applied to the naive full-matrix `fit_transform`. **Dropped from the active workflow
      (2026-06-08):** the raw-fed `--precomputed-knn` UMAP baseline was deprioritized off the
      critical path when axis-naming + VLM characterization took priority — nonlinear DR is a
      demoted diagnostic; the script is retained if ever wanted. PaCMAP has no clean precomputed
      path (re-derives its own Annoy pairs), so it stays sample-fit / best-effort.
- **Checkpoint-driven, resumable, configurable, skippable.** Each new step honors
  `active_reduction_tag()` and per-variant output dirs, and is **not** wired into
  `run_pipeline.STEPS` — a buggy probe must never halt an auto-resumed clustering run. Invoke
  explicitly.
- **Full-data for any topology / geometry / clusterability verdict.** Never a token subsample.
  The only permitted sampling is the repo's ≤ 1000-points-per-cluster rule for O(n²) *spatial*
  metrics and TwoNN neighbor sampling. Never N×N, never all-pairs geographic distance.
- **Cross-variant alignment contract.** Any cross-backbone comparison MUST translate through the
  verified row map (`outputs/cross_variant_alignment.parquet`, `confident` rows only); `image_id`
  is positional and is not a cross-variant key.
- **Leakage discipline.** Read-only probes are leakage-free by construction. For the learned model,
  image→location conditions on the frozen image embedding only; geodata/LABES/STL are
  location-derived and belong to location→signature / aux targets only.
- **Pre-registration.** Decision thresholds and nulls are written down *before* the run
  (`config/candidate_signature_criteria.yaml` + s13-permutation ethos), replicated across all
  backbones.
- **No heavy/GPU/long jobs without explicit OK.** Concurrent GPU work runs on this box; force
  CPU-only for small checks. Heavy steps launch detached (`setsid nohup`) so an IDE/session crash
  does not SIGHUP the run.

### Cross-cutting validation principle
Because the two DINOv3 backbones share geometry (CKA 0.90), **every field, axis, and archetype below
should report cross-backbone agreement through the alignment map.** Given the shared geometry,
expect high agreement; a characterization that *also* holds on the V-JEPA 2.1 third backbone (a
different representation family) is **representation-general**, the strongest claim available and
the bar for headline results.

---

## 2. The gate: canonical native runs

Nothing downstream is defensible until the canonical raw-graph clustering + rigor tail has run
end-to-end on the raw tag for **both DINOv3 backbones**, ideally with the **V-JEPA 2.1** third
backbone for the representation-generality check.

**Status: the gate is met for all three backbones.** `native4096` complete; `native1280` complete
(post-repair refresh of `s11b`, `s11c`, vith `s13`, and both `s14` masters landed 2026-06-05);
**`native1664` (V-JEPA 2.1 ViT-G/16@384) complete** — extraction (4989/4989 shards, 2026-06-07)
and the full clustering + rigor tail (`VJEPA2_CHAIN_DONE.marker` 2026-06-07; MST repair
`VJEPA2_MST_REPAIR_DONE.marker`). The full-data `s07l` pass (7B↔ViT-H + both within-model DR
ceilings) completed 2026-06-06, and the **cross-FAMILY DINO↔JEPA `s07l` ladder is in** (the
continuum is representation-general — §0). The DINOv3 pair is closed (corrected `s07e`, full
`s07l`, candidate-correspondence c110↔c93 J=0.958, `s07f` scoreboard). The closing sequence —
vjepa2 `pca1024` regen → `s07e` ×3 → `s20` ×2 → `s19` 7B nesting → `s07k` ×3 → `s14` ×3 → the
VLM characterization — **completed 2026-06-10** under ONE strict-sequential driver
(`graph_pipeline/_finish_all_sequential.sh`, systemd unit `finish-all`,
`FINISH_ALL_DONE.marker`; the earlier parallel lanes were killed for mis-sequencing +
GPU-contention crashes — `results_1_audit.md` F9). The per-backbone gap-verdict refresh is
complete (all three backbones continuum). Full status: `pipeline_run_summary_1.md` STATUS.

---

## 2a-0. ⭐⭐⭐ TERMINAL GOAL — SLFM: the Swiss Landscape Foundation Model
> Seed spec: [`v2/SLFM_SPEC.md`](v2/SLFM_SPEC.md) (2026-08-14, v0.1-DRAFT). User: "a Swiss
> landscape foundation model is where I want to land at the end of all of this and within the
> next few weeks." Design pass + pre-registered evaluation BEFORE training; rigor beats the
> schedule if they conflict (stated in the spec).

Own encoder + joint field trained on the frozen 16.6M corpus: multi-teacher distillation
(teacher forwards ALREADY ON DISK — the decisive cost fact), SigLIP-style image↔location↔
caption towers on the campaign's own Ø corpus, structured subspaces + source adversary.
**Instrument, never evidence** — no v2 finding is ever re-derived from it; validity is
measured by the certified apparatus (geometry battery must reproduce the continuum; s07l
concordance; zone/axis recovery; field metrics; nuisance panel). ~4-week plan against the
live GPU queue in the spec §5. The Element Atlas's host space (2a) is decided AFTER its
eval §4.6.

## 2a. ⭐⭐ CAPSTONE — The Element Atlas (patch elements × language × cultural geography)
> Seed spec: [`v2/ELEMENT_ATLAS_SPEC.md`](v2/ELEMENT_ATLAS_SPEC.md) (2026-08-14, v0.1-DRAFT).
> **Status 2026-09-02: design pass + code + battery DONE, real-data run NOT started.**
> `graph_pipeline/element_atlas/` ea00–ea06 + `run_atlas.py` (checkpointed), battery 4/4 arms PASS
> (self-masked torus-shift + GPD-tail null — the pooled |z| null was retired as non-exchangeable),
> design + the six answered questions in [`v2/ELEMENT_ATLAS_WORKFLOW.md`](v2/ELEMENT_ATLAS_WORKFLOW.md);
> registration `config/element_atlas_registration.yaml` is **DRAFT** (ea04+ refuse to run on it).
> **User reframe 2026-09-02 13:00: the atlas is the CONSUMER AT THE END** of the patch-SAE (§2a-2),
> DINO.txt-atom and spatial-record (§2a-1) lanes — "everything not done gets done rigorously and
> exhaustively before the element atlas". Prerequisites still open: Layer-B tokens 21,525/200,000 rows
> and projected 256-D vs the RAW spec; patch SAEs not fitted (`interrogation/sae.py` has no token path);
> DINO.txt atom pass; spatial stage-1 design (user-owned). "Certified" = passed its own synthetic battery,
> never user approval; no zone frame is privileged. Runs LAST.

The programme's capstone synthesis: patch-level SAE elements bound to verified language
(A1-scored names, Rodewald indicator tiers) and to geography (full-corpus activation fields,
Plate-I machinery), then read against landscape signatures (zone rungs + final clustering)
and a PRE-REGISTERED cultural-geography layer set — an interpretable atlas of the
environmental elements that support landscape signatures and their graded membership in
cultural geographies. Continuum-honest by contract (graded support fields, never categorical
belonging). Two new registrations required (cultural-layer set; atlas deliverable); six open
design questions and four named risks recorded in the seed spec.

## 2a-1. ⭐⭐ LiDAR panoramas — the latent space as visual × linguistic × SPATIAL
> Registered 2026-08-16 (user-directed). **Status 2026-09-02: designed to v0.4 (user-owned
> [`v2/SPATIAL_ANALYSIS_DESIGN_DRAFT.md`](v2/SPATIAL_ANALYSIS_DESIGN_DRAFT.md) — do not edit or
> execute it from an agent) and in a stage-0 ENCODER SPIKE.** §2A ruling: the spatial leg = a FROZEN
> 3-D foundation encoder over the point cloud around each scene position (place-based radius, no
> heading/view window — heading metadata is bad) → one vector per scene, an equal leg beside image and
> language. Spike (`v2/spatial/encode_scenes.py` + `spike_analysis.py`, driver `_run_spike.sh`, unit
> `spatial-leg-spike`, GPU 1, env `spatial3d` built by `tools/build_spatial3d_env.sh`): Utonia (primary,
> the only candidate pretrained on airborne LiDAR) vs Sonata (control) vs Concerto (image-aligned probe),
> Montreux tile 2559-1142, cycles 2018/2024, R ∈ {50,100,200} m, 8 runs; measurands = scale sweep,
> frozen-feature structure, spatial coherence vs shuffle null, partial relation to the image leg,
> cross-encoder/scale/cycle agreement, pooling, cost. Run 1 (Utonia c2024 r100): coherence ρ +0.46
> [null −0.01], image partial ρ +0.28, PCs@90 % 18, 0.75 s/scene ⇒ ~1,576 GPU-h national. Notes →
> `v2/spatial/SPIKE_NOTES.md`. §15 of the draft lists six decisions still open (storage, K/grid/β,
> heading materialization, C4 timing, prereg amendments, sequencing authority). The stage-0 one-tile
> pilot of 2026-08-26 (`v2/spatial/pilot/`) stands as the measurement record beneath it.

**The proposal, in the user's terms:** take panoramic samples from the official national
LiDAR surveys, and build the latent space as a **visual, linguistic, and spatial**
representational space — geometry joining imagery and language as a first-class modality
rather than a covariate.

Why it belongs above the other future work (motivation, not design):
- **Capture-artifact-free by construction.** Rendered geometry has no provider, camera,
  season, exposure, UGC status, or crop history — the entire nuisance family this project
  has spent v2 fighting (source effects, the crop distortion that forced the rebuild,
  viewing-direction dominance in axis 1) is simply absent.
- **Coverage-unbiased by construction.** A national survey is not "where vehicles drove" —
  it speaks directly to the standing landscape-vs-coverage question and to the off-road
  census motivation.
- **Paired samples come free.** LV95 is the shared coordinate system: a panorama rendered
  at a frame's position and heading yields an aligned (image, geometry) pair — the natural
  training signal for a cross-modal space, and a way to ask which parts of a visual
  signature are *form* and which are *surface*.
- **It extends both registered goals:** a third tower for SLFM (§2a-0) and a physical
  substrate for Element Atlas elements (§2a) — an element could be grounded in terrain and
  massing, not only in pixels and words.

Open before anything is built (each a decision, none taken): which survey products and
their licence terms; rendering (point splat / mesh / depth-normal, resolution, viewpoint
sampling); data volume and storage siting; whether geometry is an encoder input, a separate
tower, or a prediction target; how it enters — or is kept out of — the leakage contract;
and whether any of it touches the registered v2 finding or stays a forward instrument.

### 2a-1.1 Approach registered 2026-08-16 (user-directed) — IMPORTANT NEXT STEP after the
### language campaign. **HOLD: no engineering until the user's Fable credits reset
### (2026-08-18 22:00 Europe/Zurich). Recording only until then — no code, no downloads,
### no benchmarks.**

**Sampling.** Viewpoints at **20 m intervals snapped to the path network** (swissTLM3D
roads, tracks, forest/farm roads, ~65,000 km marked hiking trails, alpine/ski routes) at
eye level = DTM + 1.6 m. ~7.5–12.5M viewpoints — same order as the 7.57M scenes. **User
ruling: this is a coverage IMPROVEMENT, not a bias** — the trail network reaches terrain
no vehicle corpus can, so it strictly dominates the road-biased 16.6M-frame corpus. (The
earlier "path bias" framing in this file's motivation is superseded by this ruling.)

**Radius = the true horizon, not an arbitrary cap.** Geometric horizon at 1.6 m is 4.5 km
(4.8 with refraction); a 4,000 m peak stays visible to ~230 km (~245 km refracted).
Consequence: the visible skyline is continental, so **cross-border terrain is required** —
swissALTI3D stops at the border; a global DEM (Copernicus 30 m) covers the far field.

**Occlusion — the registered reframe.** Occlusion accuracy = SURFACE-MODEL accuracy, so
all error lives in the model, not the rasterizer; at 25 pts/m² (20 cm spacing) points
subtend 5.7° at 2 m, which no render resolution rescues. Two routes were discussed; the
user's preferred direction is the second:
1. *Class-aware hybrid scene* — ground TIN + swissBUILDINGS3D LoD2 meshes + vegetation as
   a volumetric extinction field + water/bridge primitives; exact ray-cast per shell.
2. **PREFERRED: no occlusion modeling at all.** Bin every point by (azimuth, elevation)
   and store the **distance DISTRIBUTION per bin** (nearest return, counts, spread) rather
   than a single depth. Properties that motivated the choice: occlusion returns as a
   DERIVED readout (nearest cluster = first surface, measured not reconstructed);
   vegetation transmittance is measured rather than modeled (tight cluster = solid, wide
   spread = canopy, bimodal = sampling gap); and the descriptor CARRIES ITS OWN
   UNCERTAINTY where a depth map would silently report a wrong number. Precedent:
   occlusion-free directional terrain measures (topographic openness, horizon-angle
   fields) are established and valued for being parameter-free.
   **Named cost:** unoccluded aggregates describe terrain CONTEXT, not visibility — a
   forest behind a ridge enters the descriptor and not the photograph; visibility must
   therefore enter at READ time as a query against the richer record.

**Resolution layering by information content (not by occlusion convenience).** Full-
resolution points out to a few hundred metres (~3M points/viewpoint at 200 m; ~10^13
touches nationally, GPU-feasible); beyond ~1 km the height field is already sub-pixel at
any panorama resolution, so DSM/DEM directional statistics are the CORRECT resolution
there, not a compromise. Literal "all points to the horizon" is ~10^16 pairs — recorded
as arithmetically impossible, and the reason the aggregation above is the actual idea.

**Storage — scene as asset, viewsheds as views.** Materialising 4096×2048 depth panoramas
for 8M viewpoints is 134 TB (infeasible). The national scene model is ~1 TB once (0.5 m
DSM ≈ 660 GB + classification + LoD2 buildings + sparse vegetation density field), and a
viewpoint renders in 10–100 ms. Persist per viewpoint only: high-angular-resolution
horizon profile (3,600 bins ≈ 7 KB; 58 GB nationally), the scalar columns the existing
statistical machinery consumes, and optionally a coarse 256×128 multi-channel panorama
(~400 GB). Re-render/compute full-resolution descriptors on demand and cache. Rasterising
source tiles to a 0.5 m DSM + class raster cuts source storage ~8.3 TB → ~830 GB.

**Alignment (load-bearing).** Existing frames are 90° crops relative to the VEHICLE, not
cardinal directions. Heading sources, in order of reliability: Mapillary `compass_angle`
where harvested; bearing from consecutive sequence positions (fails when stationary); the
crop `suffix` as an offset from panorama orientation; and — better than a fallback —
**skyline registration**: cross-correlate the photograph's extracted horizon against the
rendered 360° horizon profile to solve heading directly, with the correlation residual as
both quality flag and geometry validation (decisive in Alpine views, degrades in enclosed
or flat forested ones). **Storage consequence: keep 360°, never the 90° window** — then
alignment is a crop lookup and a corrected heading costs nothing. Bonus: with geometry the
field of view is known exactly, so viewing direction (81% of within-place axis-1 variance)
becomes a MEASURED covariate instead of a blindly-residualised nuisance.

**First empirical question when work resumes:** does the distance-distribution descriptor
predict image content BETTER than a clean depth map, precisely because it keeps the
ambiguity instead of resolving it? A single tile answers it. Also pending: the one-tile
benchmark (load a tile, 100 viewpoints, all shells) that converts every estimate here into
a measurement.

## 2a-2. ⭐⭐ Patch-level stream — the corpus-wide element substrate (REGISTERED + RUNNING 2026-09-02)
> Prereg [`v2/patch_stream_prereg.md`](v2/patch_stream_prereg.md) (v0.1, registered 14:30). User rulings:
> patch level is as important as CLS for the atlas; must be corpus-complete and aligned across models; a
> 24 TB / two-week 7B re-pass is excluded; **primary = dino.txt-aligned DINOv3 ViT-L/16, corpus-wide, one
> shared 8×8 lattice on the 518-px centre square, native 1024-D, int8 per-token max-abs (+fp16 scale)**;
> DINOv3-7B 8×8 only on the 200,000-uid matched-block fit sample (rebuilt 2026-09-02 on the current
> manifest; the 08-02 list is VOID); three-backbone check at 4×4 via Layer A. Forward precision fp32 by
> the registered measured rule (bf16 min region-cos 0.970 < 0.995). Extractor
> `scripts/archive_ingestion/extract_vitl_patch_stream.py` (dinotxt env; driven by the 2,028 7B CLS shards
> for positional identity), certification `certify_patch_stream.py` (arms A1/A2/B/D/F gate, C/E
> characterize; marker only on the COMPLETE stream), 7B pass `extract_7b_patch_sample.py` (after the sweep).
> Storage SSD roots DISK_1 → EXTERNAL_4 → DISK_2 (`v2_patch_vitl`, ~1.06 TB); index/manifest in
> `graph_pipeline/outputs_v2_vitl/`. Running as unit `vitl-patch-stream` on GPU 0 (~194 h while sharing).
> Feeds: region axes, patch SAEs (the open `sae.py` token path), region↔term scoring, the Element Atlas.

## 2a-3. ⭐ Local axes — structure the 30 global axes miss (s34; battery PASS, queued 2026-09-02)
> Prereg [`v2/local_axis_discovery_prereg.md`](v2/local_axis_discovery_prereg.md). Motivation B14: the
> global-30 explain a median skill of 0.184 per cell (all 402 cells < 0.7 vs pooled-PCA 0.551). Regions =
> the certified 7B joint zones at K=48 (53 labels; ladder persistence over K=20..48 ranks them; `stable`
> ≥0.5 is a badge, never a filter). Each backbone is residualized on its own global-30 span, then the
> UNCHANGED s32 instrument runs per zone on a matched-n ladder (rung A 40 blocks×10, B 150×20, C 1,000×20;
> 500 m equal-size blocks, complete block permutation; zones below a rung's block count are excluded and
> listed, never padded — 5/19/40 at rung A). K published as a curve over cos bars 0.95–0.5, K@0.8 the
> operating convention; never compare K across rungs. Tests characterize, never gate: not-global
> classification (global-missed / shared-local / zone-specific), B14 adequacy closure, nuisance η²
> badging. `graph_pipeline/s34_local_axes.py`; battery 5 arms PASS 11:28 (marker sha-pinned; derive
> refuses without it). Waiter `local-axes-waiter` fires on the confirm-chain completion line with the
> match/screener units inactive → `_gated_run.sh 16` (CPU, ~4 h) → `outputs_v2_7b/local_axes/`.

## 2b. ⭐ NEXT WORK TO FINISH — Image-level known-answer control (transduction fidelity)
> Spec: [`graph_pipeline/image_level_control_spec.md`](graph_pipeline/image_level_control_spec.md)
> (moved into the repo 2026-07-03 with a binding repo-grounding addendum). Status: spec'd, nothing run.

The synthetic battery (`methods_summary.md` §6b.8) certifies the verdict statistics **on
vectors**; this control certifies the **transduction** — that the embedding pipeline maps a
discrete-by-construction IMAGE corpus to embeddings the verdict battery reads as archipelago.
Deliverables: a pass/fail verdict table (Control A), an image-level detection curve — the
image-level analogue of the vector MDE (Control B), and an in-corpus island check (Control C).
Priority order if time-constrained: **C → A (7B only) → B near-domain**.

- **Control C (run first — hours, existing artifacts only):** do tunnel/gallery-interior images
  concentrate in specific Leiden/HDBSCAN structures? Primary identifier = the TLM3D `kunstbaute`
  (Tunnel/Galerie) attribute in `geodata/SWISSTLM3D_2026_LV95_LN02.gpkg` (on disk, never
  extracted — one filtered layer read + buffer join); captions confirm a sample only (bare
  "tunnel" grep is contaminated by tree-canopy phrasing and covers ~40k images). Labels already
  in the master parquet; stats = `rigor.categorical_enrichment` + BH-FDR + PERMANOVA.
- **Control A (headline, 1–2 days):** ~100k stratified Swiss rows (reuse `stratified_subsample`;
  note the spec's "50 km grid" doesn't exist — project convention is 5 km; coord-dedup upstream)
  + K = 6 alien classes ≈ 8k each. Swiss rows come straight from the existing mmap (no
  re-embedding); aliens are packed into the WebDataset tar convention so
  `extract_7b_embeddings.py` runs byte-unmodified. Inject via the battery's `write_dataset`
  mechanism (`SYNTH_OUT`, `SYNTH_DIM=4096`, `REDUCTION_TAG=native4096`), run the same CPU-forced
  real-step subprocesses; n ≈ 148k matches the battery's 150k so MDE comparability holds. PASS
  iff all four instruments (dip, H0, HDBSCAN per-regime, gap-V2 exact mode count) flip.
- **Control B (dose-response, ~1 week wall-clock, acquisition-dominated):** alien fraction
  f ∈ {0.5…50}%, far- + near-domain. Embed each alien pool ONCE; every (f, seed) cell is
  row-sampling + one battery run (serialized, capped BLAS threads). **Near-domain aliens must be
  provider-matched** (s24: provider statistics are model-intrinsic) — e.g. Mapillary non-Swiss.
  Flip-point table + figure via the `s21_equivalence_mde.py` pattern (`rigor.detection_bracket`).

One design decision to pin before building: composition of the 100k Swiss base (recommended:
dedup-by-coords + one frame per location, logged as the only intentional composition delta —
addendum item 10). On completion, add one line to §5 of `LANDSCAPE_SIGNATURES_RESULTS.md`
referencing the control.

---

## 3. Dependency graph and sequencing

```
            ┌──────────────────────────────────────────────┐
            │  GATE: canonical native runs end-to-end        │
            │  (native4096 / native1280 [+ native1664]) +    │
            │  rigor tail (s07g/h/i, s09/b/c, s07e/f/l)      │
            └───────────────┬────────────────────────────────┘
                            │
      TIER 1 (read-only, full-data, training-free, run in parallel)
        ┌───────────────────┴───────────────────┐
        ▼                                         ▼
 ┌────────────────────┐                  ┌────────────────────┐
 │ WS1  Geometry &    │                  │ WS2  Continuous    │
 │ nested dimension   │                  │ fields:            │
 │ (adaptive ID,      │                  │  • localizability  │
 │  subspace nesting) │                  │  • gradient/edges  │
 └─────────┬──────────┘                  └─────────┬──────────┘
           │ (provides axes to interpret)          │ (provides extremes to name;
           │                                       │  doubles as WS4 coverage gate)
           └──────────────┬────────────────────────┘
                          ▼
              TIER 2  (the highest-value missing layer)
            ┌────────────────────────────────────────┐
            │ WS3  Interpretation & semantics         │
            │  • axis discovery + naming              │
            │  • archetypal analysis                  │
            │  • CLIP-SAE Discover-then-Name          │
            │  • causal validation (insertion/ablate) │
            └───────────────┬────────────────────────┘
                            │ (informs architecture; localizability corroborates §6.3 gate)
                            ▼
              TIER 3  (high-risk / high-reward, gated)
            ┌────────────────────────────────────────┐
            │ WS4  Bidirectional model                │
            │  gated by eval_field.py go/no-go probe  │
            └───────────────┬────────────────────────┘
                            ▼
              TIER 4  (continuous / last)
            ┌────────────────────────────────────────┐
            │ WS5  WebApp & visualization             │
            └────────────────────────────────────────┘
```

**Sequencing rationale.**
- **WS1 and WS2 are Tier 1** — both are read-only probes over existing s04 kNN / PCA artifacts,
  neither trains anything, and they answer complementary questions (geometry of *distributions by
  scale* vs. per-location *fields*). Run them in parallel. WS2 is the cheapest thing in the whole
  plan and is immediately useful.
- **WS3 is Tier 2 and is the most consequential new work**, but it depends on Tier 1: you
  interpret the axes WS1 finds, and you name the extremes WS2 surfaces. Within WS3, archetypal
  analysis and the CLIP-SAE dictionary can start independently; the *profiling* and *causal* steps
  wait on the axes/archetypes/fields.
- **WS4 is the most resource-intensive and failure-prone piece** and is correctly gated: it does
  not train until `eval_field.py` confirms the field is landscape-driven rather than
  coverage-driven, and WS1 decides its architecture (flat sphere vs. scale-aware/hyperbolic).
  Running Tier 1–2 first de-risks it and tells it what shape to be.
- **WS5 is continuous** — it visualizes whatever the others produce; start with the localizability
  raster (cheapest, model-free).

---

## WS1 — Geometry & nested intrinsic dimensionality
> Detail: [`embedding_structure_experiment.md`](embedding_structure_experiment.md).

**Question.** Clustering answers *which communities exist and are they robust*. It does not answer
how the manifold is **organized by geographic scale**. Two hypotheses:
- **H1 (adaptive dim):** a geographic area is described by an *adaptive* number of DINO directions
  — monotonous places occupy a thin, low-rank cloud; complex places span many more.
- **H2 (nested subspaces):** larger areas may be describable by a *smaller subspace all their
  sub-areas share* — a regional common mode plus child-specific residuals. *Intersection* (parent
  = the few directions all children share) vs. *union* (parent = the sum of distinct child
  characters) is the headline.

**Method spine** (each move neutralizes a validity threat by construction):
- A single **global low-rank measurement frame** (rank `r`, a *ruler, not a representation*),
  bridge-validated against raw-4096 on the large units where raw is estimable.
- Nested **Global / Regional / Local variance decomposition** (G removed first ⇒ common-mode
  control is intrinsic); H2 becomes one variance-fraction ratio.
- **Sample size as a measured axis** (rarefaction; compare units only at common n′) — disentangles
  ID-vs-coverage from ID-vs-geography.
- A **spatial-shuffle null** for every subspace claim (s13 ethos; ≥ 100 perms, FDR).
- **Per-community geometry:** tie the partition to the geometry — a Leiden community with high
  local ID that HDBSCAN calls noise is a quantified fragile gradient slice.
- **Linear/nonlinear gap as curvature** (MDL/PCA-rank vs. TwoNN) — a third substantive result.

**Sequence.** Admin-hierarchy pilot (canton → Bezirk → Gemeinde; needs a BFS-Nr/Bezirk sjoin) →
H3 resolution-free ID-vs-scale ladder → full-data cross-scale nesting (Grassmann dendrogram of
regional residual subspaces) → topological triangulation against `s07i` H0 / `s07g`.

**Why it runs first in Tier 1:** it tells WS4 what shape to be (nested-adaptive ⇒ scale-aware /
hyperbolic; flat-with-dominant-common-mode ⇒ flat sphere + multimodal density head), and it
produces the dimensions WS3 then interprets.

**Status: ✅ COMPLETE on all three backbones.** `s17_admin_units` → `s18_global_frame` →
`s19_unit_geometry` (pre-reg `config/ws1_preregistration.yaml`); s19's nesting/null linear
algebra ported to a **validated batched-GPU path** (`s19_gpu.py`) on 2026-06-08 after the CPU
path proved inoperable. Read-only, full-data, training-free. **Verdicts: adaptive
dimensionality (H1) supported** — per-unit local-ID dispersion far exceeds the spatial-shuffle
null at every level (IQR 3.2 canton → 18.3 across reference Leiden communities vs ≈1.9 null,
p≈0.01) — and **Grassmann nesting (H2) rejected: local frames ROTATE rather than nest**
(shared dims 0, principal angles ≈20–38°), on all three backbones. Detail + deviations:
[`embedding_structure_experiment.md`](embedding_structure_experiment.md) §9; verdict doc:
`WS1_SCALE_DIMENSIONALITY_RESULTS.md`.

---

## WS2 — Continuous fields (localizability + geographic gradient)
> Localizability detail: [`graph_pipeline/s15_localizability_spec.md`](graph_pipeline/s15_localizability_spec.md).
> Gradient field: [`graph_pipeline/s16_gradient_field_spec.md`](graph_pipeline/s16_gradient_field_spec.md).

Two per-location fields, both computed model-free from the raw embedding-kNN, both density-
corrected, both with a permutation negative control. They answer different questions and should
not be conflated.

### WS2a — Localizability (`s15_localizability.py`)
**Measure.** For each image, the **inverse of the geographic dispersion of its appearance-nearest
neighbors**. Tight neighbor geography ⇒ distinctive/localizable; scattered ⇒ generic. The native
operationalization of *distinctiveness* as a field, not a clustering.

- **Core (k ∈ {50,100,200}):** raw embedding-kNN from s04 (raw native tag, **not** the SNN-Jaccard
  graph) → mask same-sequence / near-duplicate / few-meter neighbors (reuse s07j dedup masks) →
  geographic spread of survivors (`standard_distance` primary, `median_pairwise`, `radius_p90`) →
  `localizability_raw = -log(standard_distance)`.
- **Density correction (make-or-break), two methods that must agree:** (a) residualize
  `log(standard_distance)` on `log(local_density)` — the negative residual is *tighter than
  coverage predicts*; (b) density-equalized resampling (cap images/cell, recompute, confirm
  correlation).
- **Negative control:** permute coordinates across images ⇒ localizability must collapse to the
  density baseline; the real field must exceed the null.
- **Multi-scale:** `multiscale_slope` = how spread grows with k (tight-small-k / spread-large-k =
  locally distinctive but globally ambiguous).

### WS2b — Geographic gradient field (`s16_gradient_field.py`, new)
**Measure.** For each location, the **local rate of change of manifold position per unit
geographic distance** — estimated from the embedding difference between a point and its
*geographic* neighbors, normalized by geographic distance. High gradient = sharp transition =
**perceptual edge**; low = homogeneous region.

- Distinct from localizability: localizability is *distinctiveness of a point*; the gradient is
  *how fast character changes across space*. A region can be highly localizable yet low-gradient
  (uniformly distinctive) or low-localizable yet high-gradient (a generic-looking but abrupt
  boundary).
- **Nugget correction (make-or-break, the WS2b analog of WS2a's density correction).** Embedding
  distance between geographic neighbors is floored by *within-site appearance variance* (viewpoint,
  season, camera at the same spot), so a naive estimator paints viewpoint-diverse places as edges.
  Frame the estimator as a local **variogram** γ(h): estimate the h→0 nugget from same-pano /
  same-burst pairs (the repaired `pano_id`) and read the gradient as the **slope above the
  nugget**, never the raw ratio.
- Same artifacts and safeguards: built on the s04 kNN + coordinates, density-corrected (steep
  apparent gradients can be a coverage artifact at sampling boundaries), permutation negative
  control, cross-backbone agreement.
- **Output:** a CH-wide raster of landscape-change rate; extract the steep-gradient zones as an
  **edges map**.

**Outputs (both):** `localizability_per_image.parquet`, `localizability_grid.parquet`,
`gradient_field_grid.parquet`, plus per-community / per-archetype columns.

**Validation hooks:** cross-backbone grid-cell Spearman of each raster (grids are geographic, so
cell-level comparison needs no row map; only per-*image* comparisons translate through the
alignment map) — a *continuous* model-invariance test, more meaningful than partition AMI, expect
high given CKA 0.90; STL distinctiveness / LABES (sprawl, naturalness) rank-correlation; sanity
(urban cores + alpine landmarks high localizability; canton/biome borders high gradient).

**Why Tier 1:** cheapest work in the plan, immediately mappable, and WS2a **doubles as the
model-free coverage gate for WS4** (its density-correction + negative control *is* the
"beat-the-coverage-baseline" test). If localizability fails to beat coverage, the learned field
will too.

**Status: ✅ COMPLETE on all three backbones** (`s15_localizability.py` +
`s16_gradient_field.py`; rasters `localizability_grid.parquet`, `gradient_field_grid.parquet`,
`localizability_per_image.parquet` per variant). Both reuse s04 kNN + s07j masks + s13
permutation harness; not in `run_pipeline.STEPS`. The cross-backbone grid-cell Spearman of each
raster (the continuous model-invariance test) is in; the s15 field also feeds the webapp
localizability plate and the WS4 spread↔localizability deliverable (phase-4: −0.43).

### WS1×WS2 — STL concordance across representation scales (`s20_stl_concordance.py`, implemented 2026-06-06)
**Question.** Does the manifold's structure correspond to the *published expert typology*
(STL), and at WHICH representation scales — the coarse common mode, the mid-rank shared
subspace, or the fine model-specific tail?

Five components — all CPU, checkpointed, every input optional with graceful skips,
**curve-only reporting** (no DR/rank is ever promoted; the curve is the result):
1. **Partition sweep** — chance-aware AMI + per-cluster enrichment of the reference Leiden
   clustering of EVERY reduction tag on disk (pca128→1024, native, umap/pacmap when present),
   all seeds → the AMI-vs-DR-scale curve (`stl_partition_sweep.parquet`).
2. **Geometry spectrum** — STL separability η²(r) over nested rank prefixes of the **s18
   global frame** (one full-data streaming pass) plus the full-native endpoint; per-component
   Δη² localizes WHICH directions carry STL alignment (prime WS3 naming candidates), and the
   c_G split ties it to the s19 G/R/L decomposition (`stl_geometry_spectrum_{tag}.parquet`).
3. **kNN STL purity** — full-data same-type fraction among the s04 k=100 neighbors (the local
   counterpart of η²'s global statistic).
4. **Edges vs boundaries (WS2b hook)** — do s16 perceptual-edge cells coincide with STL
   polygon boundaries? Torus-shift null on the 1 km lattice.
5. **Localizability by type (WS2a hook)** — descriptive s15 stratification per STL type.

**Null (pre-registered `config/ws1_preregistration.yaml` → `s20_stl_concordance:`):**
cell-mosaic permutation at 10 km (= `SPATIAL_NULL_CELL_M`) — STL types and the embedding field
are both spatially autocorrelated, so i.i.d. shuffles overstate significance; the null permutes
the cells' majority types (mosaic granularity preserved, placement destroyed, embedding field
untouched), with exact point labels for the observed statistic and `*_cellmode` reported for the
apples-to-apples delta. The per-image STL label is coordinate-derived and identical across
variants, so the same curves on 7B / ViT-H / V-JEPA answer whether STL-aligned structure lives
in the **shared** subspace (representation-general) or the model-specific tail. Known-answer
`--selftest` passes (aligned ≫ mosaic null; detached ≤ null; the null sits well above i.i.d.
chance — exactly the inflation it exists to absorb). Wired into `_run_ws12_after_vjepa.sh`
after s19, per backbone.

---

## WS3 — Interpretation & semantics
> Detail: `graph_pipeline/vlm_characterization_spec.md`, `graph_pipeline/axis_naming_spec.md`;
> results context: `embedding_structure_experiment.md`, `LANDSCAPE_SIGNATURES_RESULTS.md` §3.4.

WS1 and WS2 give the manifold's *shape* and *distinctiveness*; they do not say **what its
structure consists of**. WS3 closes that gap by converting native geometry into named,
human-readable structure. Two principles govern it:

1. **Measure in the native space; use language only as a label.** Axes and archetypes are computed
   from DINO / V-JEPA directly. A language model (CLIP/VLM) is never the measurement substrate,
   only a way to attach human-readable names to structure already fixed in the native embedding.
   This avoids substituting one model's representation for another's.
2. **Lead with quantitative external semantics; treat language naming as secondary and
   self-diagnosing.** Precise meaning comes from regressing structure on geographic variables;
   language naming is layered on top and trusted only where it demonstrably discriminates.

### WS3a — Extract the native structure  *(no language model)*
- **Axes:** recover the principal directions of the manifold (ICA for maximally independent,
  interpretable directions; PCA and graph-Laplacian/diffusion coordinates as cross-checks),
  targeting roughly the WS1 intrinsic-dimension count. Record each axis's + and − pole exemplars.
  *(ICA requires whitening — a global linear frame. This is the same "ruler, not representation"
  license WS1 §3.1 establishes, not a violation of the no-DR rule; cite it.)*
- **Archetypes:** run archetypal analysis (Cutler and Breiman) on the raw embeddings (or WS1
  intrinsic coordinates); find K archetypes at the extremes of the convex hull and represent every
  image as a convex mixture of them. This is the honest continuum analog of clustering:
  interpretable poles (the purest urban / alpine / agricultural configurations), not hard bins,
  with the per-image mixture vector as a continuous signature. Choose K by explained variance plus
  archetype stability across seeds and backbones. *(Compute plan: AA at 7.2M×4096 needs a
  mini-batch / Frank–Wolfe variant, or fit on a large spatially-uniform sample and assign the
  full data to the fitted archetypes.)*

Cross-backbone: confirm axes and archetypes correspond across backbones through the alignment map.
Correspondence is a strong model-invariance result and is expected given the shared geometry.

### WS3b — Quantitative semantics via external-variable probing  *(primary, language-free)*
Regress each axis, and profile each archetype, against geographic variables: elevation, built
density, distance-to-{urban, road, water, forest}, land-cover class, LABES indicators. This yields
precise, defensible, native semantics ("axis 3 loads on built density and inversely on elevation")
with no language model in the loop, and is the part most resistant to representation mismatch. It
is the interpretation layer's backbone; language naming decorates it.

### WS3c — Language naming  *(secondary; one consistent battery across all axes)*

> **Sequencing decision (2026-06-08).** The battery splits into a **generative-first** phase
> (do now) and an **expert-vocabulary scoring** phase (deferred, high-priority dependency):
> - **Now — generative captioning, open vocabulary, NO fixed term list.** Caption the pole
>   exemplars / mode cores / community medoids with a current generative VLM (Qwen2-VL /
>   InternVL2 / Molmo class) at **both image and patch level**, and let the terms emerge — do
>   not constrain them. Run the battery across **axes + modes + communities** in one pass (the
>   archetype sets already exist: `outputs/axis_atlas/axes.json` extremes,
>   `clusterability_report_manifoldnull.json` `mode_roots_pooled_top50`, persistence-atlas
>   medoids). Spec: `graph_pipeline/vlm_characterization_spec.md`. Independent of LABES
>   (location-derived) and of DINOv3/JEPA (no language) → a genuine third modality.
> - **⭐ HIGH PRIORITY, not-yet — solicit a landscape-character term list from Raimund Rodewald**
>   (the leading Swiss landscape expert). His taxonomy — NOT a vocabulary we invent — anchors
>   (i) the **contrastive concept-distribution scoring** below (SigLIP-2 zero-shot over the same
>   archetypes) and (ii) the **WS3b external-variable probing**. Generative captions run without
>   it; the quantitative/contrastive scoring waits for it. **Action: contact Rodewald for the
>   term list now** so the scoring phase isn't blocked when we reach it.

Naming an axis or archetype is an aggregate task, not a per-image one, and aggregation is where
language naming succeeds. Apply the **same naming battery to every axis and archetype**; do not
switch instruments by axis, because mixed resolutions and modes make the resulting names
incomparable and break the interpretive layer's internal consistency. The battery, identical for
every axis:
- **Dense / region-level language alignment.** MaskCLIP-style dense features, open-vocabulary
  segmentation, or a region-CLIP variant (pick one current best and hold it fixed), so sub-scene
  structure is captured for every axis rather than only the ones a pooled global vector happens to
  describe. If a sparse autoencoder is used for naming, train it on these dense features and
  auto-name atoms by text-embedding alignment (DN-CBM-style). *(Scale note: the dense pass runs on
  the pole-exemplar sets only — thousands of images per axis battery, not the full 7.2M; this is
  NOT another extraction-scale GPU job.)*
- **VLM captioning of pole exemplars.** A detailed compositional description produced for every
  axis from one fixed exemplar protocol.

Both descriptors are applied identically across axes:
- **Aggregate, never per-image.** Over many images at the poles, so idiosyncrasy averages out and
  the shared property dominates.
- **Contrastive.** The concept distribution at the + pole minus that at the − pole, which cancels
  the coarse common-mode (sky, road, generic scene gist) and leaves only the axis-discriminating
  content.
- **One axis isolated.** Select top/bottom-N on the target axis while holding the others near their
  median, so the differential is attributable to one axis and not a correlated one.
- **Tested against a random-split null.**

The +/− differential strength is then a **per-axis nameability score, a confidence annotation
rather than a method switch.** Every axis receives the full battery; the score says how far to
trust the linguistic name. A weak score flags a **sub-linguistic axis** (a textural or geometric
property language has no clean word for), whose interpretation rests primarily on the WS3b
quantitative semantics and its exemplars while still carrying the low-confidence battery output for
completeness. Holding the instrument fixed across all axes is what keeps the names comparable as a
set; aggregation reduces noise but cannot manufacture signal the descriptors do not encode, which
is precisely what the score surfaces.

Output: a per-axis / per-archetype table with the **same columns for every axis** (dense-concept
differential, VLM caption, WS3b external correlates, exemplars, nameability score), so the axes are
described by one instrument and read side by side.

### WS3d — Causal validation  *(the guard on every name)*
**Implemented 2026-07-07** as `graph_pipeline/ws3d_causal_ablation.py` (standalone instrument,
read-only w.r.t. the pipeline). For each named axis pole, the top pole-defining concepts from
`pole_terms.json` are localized in QC-passed pole-member images by **SAM3 text-prompted
segmentation** (probe-calibrated prompt per concept), masked, re-embedded through the canonical
7B path (518 crop → L2-normed CLS → `(e−mu)@projector`), and the axis score must shift in the
**predicted direction** (toward the opposite pole) significantly more than a **matched-area
random-translated-mask control** — Wilcoxon signed-rank + one BH-FDR family over all 625
part-concept tests (MCCA + ICA batteries), effect sizes in full-data axis σ. A second arm ablates
the **Stage-B saliency regions** themselves (2,404 regions covering all 32 axes) against the same
control, testing whether the patch-attribution is causally load-bearing. Pre-registered ablation
operator: ImageNet-mean fill in [0,1] space (≡ zeros post-normalization), with a Gaussian-blur-fill
sensitivity battery on a 10% subset; concepts a detector cannot localize are reported
`NOT_LOCALIZABLE` (global-form terms like "curving" are outside the region-ablation gate by
design), and no planned test is silently dropped. Verdicts per name: CAUSAL_CONFIRMED /
NOT_CONFIRMED / UNDERPOWERED / NOT_LOCALIZABLE. Insertion (adding the concept) remains unbuilt —
ablation is the survival gate per this section's original criterion.

**Status:** *WS3a (native structure) + WS3c (generative naming) DELIVERED and refreshed
2026-07-04; WS3b previewed; **WS3d DELIVERED 2026-07-08** (battery auto-fired behind the bidir
chain at 02:38, 57,458 DINOv3-7B ablation forwards; `outputs/ws3d/ws3d_causal.json` +
`ws3d_report.md`, verdicts merged into `pole_terms.json` via
`scripts/one_off/merge_ws3d_causal.py`).* **Results:** arm 1 — **20/32 axes
SALIENCY_CONFIRMED** (the Stage-B attributed regions are causally load-bearing; e.g. axis08
0.56σ, axis05 0.45σ, axis31 2.19σ; the not-confirmed remainder are mostly the finer high-index
axes; axis28 underpowered). Arm 2 — of 625 planned concept tests, 296 were localizable + powered;
**69 CAUSAL_CONFIRMED (23%)** at median effect **0.47σ** and median specificity **4.1×** (the
target axis moves ~4× more than the median other axis); **50/125 poles carry ≥1 causally
confirmed defining concept** (23/63 MCCA, 27/62 ICA). Top survivors are content words — axis31+
field/agricultural ≈2.5σ, ica11+ mountainous 3.4σ, ica14+ forest 3.2σ, ica28+ architecture 2.0σ,
axis24+ mountain 1.7σ — while 185 terms were NOT_LOCALIZABLE (global-form/adjectival vocabulary,
outside the region gate by design) and 227 localized concepts did NOT beat the matched random
control: descriptive but not causally load-bearing, exactly the distinction the gate exists to
draw. Blur-fill sensitivity: r=0.71 vs the mean-fill effects, 11/71 verdict flips (fill is the
pre-registered primary). 16/32 MCCA 7b projections were empirically anti-aligned with the
consensus orientation and corrected per pre-registration (recorded in the sign table).
Insertion (adding a concept) remains unbuilt. The cross-model **axis atlas** (`outputs/axis_atlas/`
— now **32 shared axes**, expanded 16→32 on 2026-07-02, axes 1–16 reproducing the registered v1
exactly; per-axis agreement 0.98→0.76; via MAXVAR multi-set CCA over the three backbones'
whitened top-128 subspaces, already named + externally grounded against LABES/geodata, with
`axis_projectors.npz` for patch grounding — the axes are **EMBEDDING-INTRINSIC**: built from the
cross-model whitened subspaces ONLY, fixed before any covariate is loaded; LABES/STL/geodata
correlate post-hoc to *name* them, never define them; the v1 axes 11–16 sat at ρ≤0.13 vs every
covariate ⇒ no leakage)
and the cross-backbone **persistence atlas** (`outputs/persistence_atlas/` — 13 STRONG / 23
MODERATE of 116 communities surviving across both other backbones) are **in**; WS3b
external-variable probing is effectively previewed by those correlate tables. The generative-VLM
characterization (`caption_archetypes.py`, two independent-lab VLMs, `vlm_gemma4` env; spec
`graph_pipeline/vlm_characterization_spec.md`) was **fully REFRESHED 2026-07-04 from QC-cleaned
samples** after the v1 names proved capture-artifact-contaminated (`results_1_audit.md` F10):
**300 parts** (32 axes ×2 poles + 32 ICA ×2 poles + 48 AA archetypes + 116 communities + 8 mode
candidates), Stage A **109,441 good
captions**, Stage B re-grounded on the 32-axis projectors → **136,215 region captions**,
cross-backbone agreement **0.430**, consensus concepts `pole_terms.json` (287 parts) —
superseding the v1 image-level pass and the v1 Stage B (76 parts / 183,023 captions / 0.42),
both deleted. Read-only w.r.t. the pipeline; the only optional new training component is a
dense-feature SAE for naming. Not in `run_pipeline.STEPS`.

---

## WS4 — Bidirectional model  *(learned, queryable continuous field — gated)*
> Detail: [`overview.md` §6](overview.md), `bidirectional_model/AUDIT_2026-07-06.md`, `project_bidirectional_model` memory.

> **Status (2026-07-06): a first field is TRAINED (baseline); the adaptive-latent redesign below is
> still the target.** The dual-encoder has been trained end-to-end through **phase-4**
> (`bidirectional_model/checkpoints/phase4_field/best_val_nll.pt` = model of record) on the
> *fixed* 256-D sphere; a 2026-07-06 audit fixed a spatially-leaky split, and on the leak-free
> split the §6.3 landscape-vs-coverage test is **GO (+1.14 nats raw / +2.08 trained at phase-3;
> phase-4 joint +2.00, saturated)**, phase-4 MDN density gain **+1.73 nats**, mode-localization
> median 20.2 km. The co-association term (§6.7) is now trained (weight 0.2, native tag) and the
> WS2a spread + WS2b edge terms are wired in. **Still to build:** the WS1-parameterized
> adaptive-rank latent (phase-4 is still fixed-width), density calibration (cov@90 0.70 —
> overconfident), and the load-bearing `v_texture` channel (extraction stopped at a resumable
> checkpoint, 20,096/108,314 frames; chain units inactive).

A learned representation of the landscape manifold, queryable both ways (image → `p(location)`;
location → expected signature). Most of what was built predates the continuum and
adaptive-dimensionality findings, so this workstream is as much a **correction of inherited
assumptions** as a build. Three things govern the rework: purge the discreteness baked in at
inception, set representational capacity from the WS1 geometry rather than a fixed hyperparameter,
and consume the WS1–WS3 artifacts as supervision and validation instead of re-deriving everything.

### Goal (corrected)
A continuous, **locally-adaptive-dimensional** representation binding visual character to geographic
position. The manifold is a low-dimensional continuum whose *local* intrinsic dimension varies by
place (WS1): the model must represent simple, monotonous places in a thin subspace and complex
places in as many dimensions as their local structure requires, rather than forcing every location
onto one global fixed-width latent. "Differentiable" means smoothly queryable, not over-smoothed:
multimodal densities and the sharp transitions measured in WS2b (Röstigraben, lakeshores,
urban-rural edges) must survive. Not a geolocation product, not a discrete classifier; Leiden
communities are interpretable anchors, never the primary output.

### Inherited assumptions to retire (explicit)
- **The fixed 256-D joint sphere.** A single global latent width imposes uniform effective
  dimensionality, contradicting the WS1 adaptive/nested-dimension finding. Replace with a
  representation whose effective local rank is set by WS1 (below).
- **The Leiden cluster head and `predict → cluster-probability` output as primary.** These encode
  discreteness the data does not have. Demote to an optional interpretive overlay; anchors, not the
  prediction.
- **PCA-built co-association.** The partition-ensemble is PCA-only today; a co-association built now
  biases toward PCA-space structure. Rebuild on the raw native tags first.
- **A single fixed-capacity density head.** Let the density head's effective rank / component count
  adapt to local complexity rather than a global K.

### Architecture is downstream of WS1, not a free choice
WS1's per-region local intrinsic dimension and subspace-nesting results **parameterize** the
representation; they are not merely a flat-vs-hierarchical switch.
- **Flat continuum with a dominant common mode:** an **ordered / nested latent**
  (nested-dropout-style ordered dimensions) with a **location-conditioned active rank**, so the
  model uses as many leading dimensions as the local intrinsic dimension requires and truncates
  elsewhere. This is the direct realization of "as many local dimensions as necessary."
- **Genuine subspace nesting:** a **hierarchical latent** mirroring the G/R/L decomposition (a
  shared regional common-mode subspace plus per-region residual dimensions of adaptive rank), or a
  **hyperbolic / Poincaré latent** if the nesting is strongly tree-like (`overview.md` §6.7
  option 2). Reserve hyperbolic for demonstrated nesting; do not adopt it by default.

In both cases the representational dimensionality is a measured quantity from WS1, not a tuned
hyperparameter.

### Artifacts the model must consume (leverage everything upstream)
- **WS1 (local/nested ID).** Sets the latent's adaptive-rank structure, as above.
- **WS2a (localizability).** Not a separate head. Localizability is the spread of
  `p(location|appearance)`, i.e. a summary statistic of the density head's own output. Use it to
  **supervise and validate the density head**: the learned density must be tight where
  localizability is high and diffuse where it is low, and the predicted spread field must reproduce
  the measured localizability field. This is also the model-free realization of the §6.3 coverage
  gate, so it doubles as the pre-training check.
- **WS2b (gradient field / edges).** An **edge-preservation supervision and validation signal** on
  the location→signature map: penalize smoothing across measured perceptual edges and require the
  learned map's geographic gradient to track the measured one. Retain high-frequency
  positional-encoding capacity in the location tower so the edges are representable. This is what
  operationalizes "not over-smoothed."
- **WS3a archetypes.** Express the **location→signature output in archetype-mixture coordinates** (a
  bounded, continuous, interpretable signature) alongside or instead of a raw-embedding target. WS3a
  axes are a **latent-alignment validation**: the learned latent should linearly encode the named
  axes.
- **WS3b external semantics.** Auxiliary prediction targets and linear probes (elevation, built
  density, distance-to-X, land-cover, LABES) so the latent retains interpretable,
  externally-grounded structure rather than drifting into an opaque code.
- **WS3c named concepts + nameability.** Name and audit the learned latent dimensions with the same
  battery, so the learned representation is interpretable on the same terms as the native one.
- **Partition-ensemble co-association + stability head (coded).** Rebuilt on native tags, the
  robustness-weighted co-association is a continuum-appropriate SupCon soft target that dissolves
  the arbitrary-K problem; the per-image core-vs-boundary head is the transition signal and should
  reconcile with localizability and the gradient field (boundary-ness, low localizability, and high
  gradient should agree).
- **Cross-backbone shared geometry + V-JEPA.** Train and validate per backbone; the shared geometry
  (CKA 0.90) means the learned field should largely agree across backbones, and V-JEPA tests
  representation-family generality. Consider targeting backbone-shared structure (geometry /
  co-association) so the model is not idiosyncratic to one extractor.

### Outputs (continuous and interpretable; discreteness is never primary)
- image → continuous `p(location)` whose spread reproduces the localizability field and whose
  multimodality is preserved.
- location → expected continuous signature in archetype-mixture / WS3a-axis / WS3b-external
  coordinates.
- per-image transition / boundary-ness field, reconciled with localizability and the gradient field.
- (optional overlay) Leiden anchor probabilities, for interpretation only.

### Codebase today (refactor against the above, do not discard)
- **Dual-encoder + symmetric InfoNCE + optional geo-Gaussian soft targets.** Keep the dual-encoder
  and contrastive backbone; swap the fixed 256-D sphere for the WS1-parameterized adaptive latent;
  make the geo-Gaussian kernel localizability-adaptive (tighter where localizability is high).
  `feature_spec.py` stays the context-tower source of truth.
- **MDN density head** (`model.MDNHead`, `loss.mdn_nll`), `z_img`-only. Keep; give it adaptive
  rank/component capacity; supervise and validate against localizability.
- **Partition-ensemble** (`ensemble.py`, `loss.coassociation_contrastive_loss`,
  `model.StabilityHead`). Keep; rebuild `C[i,j]` on native tags; B×B within-batch, leakage-safe.
- **Leiden head / cluster-probability `predict`.** Retire as primary; expose only as the optional
  anchor overlay.
- **`eval_field.py`.** The go/no-go probe (conditional−prior log-likelihood gain vs. a
  coverage-prior KDE, neighbor-vs-random geo distance, anchor/LABES/STL neighbor agreement). **Run
  (GO)** on the leak-free spatial split with an ε-prior floor; evaluates both the raw embedding and
  the trained joint sphere.
- **⚠️ Split-leakage caveat (F8, 2026-06-05 + the 2026-07-06 audit).** BOTH the phase-1 retrieval@1
  ≈ 0.50 and the phase-2 i2c@1 0.339 were **place-recognition leakage**: `burst_aware_split` — even
  after the F8 `pano_id` repair — is not spatially independent (~61% of rows share a 50 m cell with
  another burst, so co-located captures leaked across train/val). **Fixed:** the default is now a
  **buffered spatial-block split** (2 km blocks / 1 km buffer ring dropped). On the clean split the
  raw-space probe first NO-GO'd (mean −0.762; kNN-KDE unbounded log-loss), then an ε-prior floor
  gave **GO (+1.14 nats raw / +2.08 trained at phase-3; +2.00 at phase-4 — saturated)** and the
  honest val i2c@1 is ≈0.03 (~70× chance). The
  pre-audit +1.68/+1.74-nats and 0.339/0.50 figures are forensic only.

### Gating / order of operations
1. Canonical native runs land first (the co-association must be native-tag, not PCA).
2. **WS1 parameterizes the architecture** (adaptive local rank; flat-ordered vs. hierarchical vs.
   hyperbolic). Do not finalize the latent before WS1.
3. **WS2a and WS2b land first as model-free targets**, so density-spread and edge-preservation
   supervision exist before training and corroborate the coverage gate.
4. Run `eval_field.py` and **do not train until it confirms the field is landscape-driven, not
   coverage-driven.**
5. **Leakage contract per new target:** image→location conditions on the frozen image embedding
   only; geodata/LABES/STL and the gradient field are location-derived and belong to
   location→signature / auxiliary targets only. Localizability is a statistic of the density head's
   own output and carries no new leakage.

### Phases (updated)
A. Consolidate the joint manifold, rebuild native-tag co-association, run `eval_field.py` (decision
point). B. Adaptive-latent representation + mixture-density heads both directions, supervised by
localizability (spread) and the gradient field (edges), output in archetype/axis coordinates,
coverage-corrected heatmaps. C. Euclidean ℝ² conditional flow matching, escalation only if the
mixture density under-fits sharp multimodal structure. D. Webapp + API + cross-backbone / V-JEPA
generality benchmarks.

**Smoke tests:** `conda run -n baukultur_vpr pytest bidirectional_model/tests/`.

### Representation fusion (spec'd 2026-06-10; gated into this workstream)
> Detail: [`bidirectional_model/fusion_spec.md`](bidirectional_model/fusion_spec.md).

Merging the DINOv3-7B and V-JEPA 2.1 spaces to leverage measured complementary strengths
(7B: external decodability + richer geometry; V-JEPA: smoother field, stronger edge lift,
compactness). Four phases, decision-driven: **F0** AJIVE-style shared/private decomposition (the
cheap diagnostic gate — do the strengths live in private subspaces, or is fusion pointless?),
**F1** whitened-concatenation baseline as `LANDSCAPE_VARIANT=fusion`, **F2** graph-level fusion
(weighted SNN-edge merge → Leiden; pipeline-native), **F3** learned fusion in the dual-encoder
image tower (per-image trust weights as a deliverable map). Hard contracts: F8 confident rows
only, `outputs_fusion/` isolation, fusion is a fourth comparison axis (never crowned), evaluated
only by a pre-registered non-circular criterion matrix vs BOTH parents on identical rows.

### Texture & architecture as deliberate signatures  *(2026-06-19 reframe; gate run; extraction checkpointed, chain stopped)*
> Detail: [`overview.md` §6.8](overview.md), `methods_summary.md` §9b, `dataset_expansion_spec.md`,
> `texture_architecture_signatures_spec.md`, `texture_channel_design.md`.

Make vegetation composition ("texture") and architectural character **deliberate, load-bearing
signature parts** — not residuals to partial out — via a λ-knob reduction tag
`z_repr = [z_img ; λ_f·v_texture ; λ_a·v_arch]` run through the *existing* s04→s07 pipeline (λ=0 ⇒
the canonical clustering is byte-identical/untouched), reported *alongside* the emergent clustering,
never crowned. Frame = **establish + decompose**, never "inject"; channels are visual/image-intrinsic
only (GBIF composition, GWR building metadata, STL, LABES are targets). The recoverability gate has
**run**: texture is recoverable as a decomposition target but largely topography — the whole-scene
aux head recovers only ~12% of null out-of-block, so the load-bearing route is the texture-pixels-only
**`v_texture`** descriptor (crop-and-re-embed), which ran against its pre-registered within-band
acceptance test (`config/texture_channel_prereg.yaml`; on FAIL, do not train the grounding head)
and is **stopped at a clean resumable checkpoint (20,096/108,314 frames, 2026-07-06)**. For
architecture, the 2026-07-06 re-gate finds **building year the strongest beyond-geography signal
(skill 0.24–0.33)** — `v_arch` is now **built (untrained)**: building-pixels extractor
(50,956 candidates), ARCH_AXES aux (1,595,242 supervised rows), within-band acceptance,
`--arch-head`; extraction + phase-5 training are queued in the currently-stopped autonomous chain
(`bidir-vtexture` → `bidir-varch` → `bidir-phase5`). The CLIP × controlled-vocabulary scoring
variant stays pending the Rodewald term list.

---

## WS5 — WebApp & visualization  *(the observatory for the whole stack; continuous / last)*
> `webapp/serve.py` (static, :8765), `webapp/prepare_data.py`, `webapp/inference_server.py`
> (FastAPI, :8766).

WS5's remit is the **entire process, from the clustering pipeline through to the bidirectional
model**, not only the downstream fields. Every analytical stage should be inspectable, and the
relationships between stages should be visible (a field overlaid on the partition, an axis projected
onto the map, a single place traced through all of it). It stays the last / continuous workstream:
each panel comes online as its upstream artifact lands, cheapest first.

**Built today.** A **presentation-grade 7-view atlas** (Finding · Atlas map · Communities · Manifold
· Evidence · Predict · Documents; vanilla JS + deck.gl, hand-rolled SVG charts, Swiss-editorial
design), rebuilt 2026-07-02 with a layer-stack Atlas rework 2026-07-06, over compact JSON/binary in
`webapp/data/`, plus a FastAPI server loading DINOv3 + the **phase-4 model of record**
(`POST /predict`; `BIDIR_CHECKPOINT` overrides). `prepare_data.py` bridges `graph_pipeline/outputs/` →
`webapp/data/` (+ `prepare_extras.py` for the photo galleries); it must be extended to export each new
artifact below, and `webapp/data/` regenerated from the canonical outputs before serving.

### Two shared canvases (everything renders onto one or both)
- **Geographic canvas.** A map of Switzerland; every raster, partition, axis, archetype, and learned
  field projects onto it. The common substrate, since the whole project is geographically anchored.
- **Representation canvas.** A manifold scatter (UMAP or diffusion-map projection, diagnostic only)
  with points colored by whatever layer is active, so structure reads in embedding space as well as
  on the map.

### Stage panels (clustering → geometry → fields → interpretation → learned field)
- **Clustering & anchors (pipeline).** Leiden communities on both canvases with a resolution slider
  (0.25 → 4.0) and the medoid image per community; the robustness view (seed/k/graph ARI/NMI); and,
  crucially, the **clusterability evidence shown inline** (dip, H0 barcode, HDBSCAN noise, the
  cross-paradigm sensitivity curve) so a viewer sees the partition is a slice of a continuum, not
  discrete bins. Cross-backbone agreement (AMI + geometry concordance) under the backbone toggle.
- **Geometry & dimensionality (WS1).** A **local intrinsic-dimension map** (the adaptive-dimension
  view), the intersection-vs-union variance-fraction map across the admin hierarchy, ID-vs-scale
  curves, the Grassmann dendrogram of regional residual subspaces, and per-community local ID (crisp
  signature vs. gradient slice).
- **Continuous fields (WS2).** The coverage-corrected localizability raster and the gradient /
  perceptual-edges raster, each with per-image overlay, the coverage-baseline / negative-control
  view, and the cross-backbone agreement toggle.
- **Interpretation & semantics (WS3).** An **axis explorer** (scrub each named axis pole-to-pole with
  exemplars, projected onto both canvases, annotated with its **nameability score** and WS3b external
  correlates so confidently-named and sub-linguistic axes are visibly distinguished) and an
  **archetype explorer** (archetype-mixture map, purest exemplars, per-region dominant archetypes /
  concepts), each carrying the causal-validation status of its names (which survived ablation).
- **Learned field (WS4, Phase D).** image → coverage-corrected `p(location)` heatmap with
  multimodality preserved (live inference on an uploaded image); location → expected signature in
  archetype / axis coordinates (click a location); the **adaptive local-dimensionality view** (how
  many dimensions the model uses per place, the WS4 headline made visible); and the transition /
  boundary-ness field shown alongside localizability and the gradient field so the three agree.
  Cross-backbone / V-JEPA agreement of the learned field.

### Trace-through-the-stack mode
A single mode that ties the panels together: pick any place or image and see, in one view, its
community and medoid, its local intrinsic dimension, its localizability and gradient, its scores on
each named axis, its archetype mixture, and the learned `p(location)` and predicted signature. This
is what makes WS5 an observatory of the whole process rather than a set of disconnected panels, and
it is the literal realization of "clustering straight through to the bidirectional model."

### Cross-cutting controls
- **Backbone toggle** (7B / vith16plus / V-JEPA 2.1) wired through the alignment map for every
  cross-backbone panel; `confident` rows only.
- **Layer compositing.** Overlay any field (localizability, gradient, an axis, transition) on the
  partition or the map, so cross-stage relationships are directly visible.
- **Reporting-language guard.** UI copy says "communities stable across the robustness checks are
  treated as candidate signatures," never "Leiden discovered signatures"; all density and field maps
  are shown relative to the coverage prior, with the continuum framing explicit.

**Status:** the presentation-grade 7-view atlas + inference server are **built** (2026-07-02
redesign); the deeper analytical panels above (adaptive-dimension map, per-image field overlays, the
trace-through-the-stack mode, the live learned-field query) are the ongoing build, each gated on the
artifact that feeds it. `prepare_data.py`/`prepare_extras.py` and `inference_server.py` grow one
exporter or endpoint per artifact as it lands.

---

## Status snapshot

> **Orchestration note (2026-07-06):** the strict-sequential `finish-all` driver
> (`graph_pipeline/_finish_all_sequential.sh`, systemd unit `finish-all`) **completed** 2026-06-10
> (vjepa2 `pca1024` regen → `s07e` ×3 → `s20` ×2 → `s19` 7B nesting → `s07k` ×3 → `s14` ×3 → VLM),
> followed by the s21–s24 statistical-bounds extension (2026-06-10), the VLM characterization refresh
> (2026-07-04), and the bidirectional phase-2→3→4 arc (2026-07-06). The old parallel lanes
> (`backbone-parity`, `ws12-tier1`, `_deferred_*`, `_rebuild_*`, …) were killed for mis-sequencing +
> GPU-contention crashes (`results_1_audit.md` F9) — do NOT relaunch them.

| WS | Workstream | Artifact state | Gated on | Next concrete action |
|----|-----------|----------------|----------|----------------------|
| 0 | Canonical native runs | native4096 + native1280 done (incl. 2026-06-05 post-repair refresh); full `s07l` 7B↔ViT-H + candidate-correspondence + `s07f` scoreboard done 2026-06-06; **V-JEPA 2.1 complete (`VJEPA2_CHAIN_DONE` 2026-06-07) + cross-FAMILY `s07l` ladder in** (continuum representation-general). *Nonlinear DR baseline not raw-fed*: existing umap/pacmap = 7B-only, `pca1024`-fronted; the genuinely-raw `s03b --precomputed-knn` path is coded but the lane was **dropped 2026-06-08** (demoted diagnostic, off the critical path — §1) | — (met) | **✅ complete** (finish-all 2026-06-10): vjepa2 `pca1024` regen, `s07e` ×3, `s20` ×2, `s07k` ×3; all 3 backbones continuum, representation-general |
| 0b | **Image-level known-answer control** (transduction fidelity, §2b) | **spec'd 2026-07-03** (`graph_pipeline/image_level_control_spec.md` + repo-grounding addendum); nothing run | — (battery + canonical runs done) | **⭐ NEXT WORK:** Control C (hours; TLM3D `kunstbaute` extraction + enrichment vs existing labels) → Control A on 7B (~148k union battery run) → Control B near-domain sweep (provider-matched aliens) |
| 1 | Geometry & nested dim | **✅ complete (all 3 backbones)** (`ws12-tier1`): `s17_admin_units` → `s18_global_frame` (rank-r ruler, c_G) → `s19_unit_geometry` (per-unit covariances, MDL/TwoNN/curvature, G/R/L + dim(R) + shuffle-null + BH-FDR, Grassmann; **GPU path `s19_gpu.py`**, validated vs CPU) + **`s20_stl_concordance`**. **Result: adaptive-dim (H1) supported** (local-ID dispersion ≫ shuffle null at every level); **nesting (H2): NOT cleanly nested — local frames rotate** (shared dims 0, angles ≈20–38°) | — (gate met) | ✅ done; local ID shrinks with area but frames rotate (`WS1_SCALE_DIMENSIONALITY_RESULTS.md`); bias-robust ID anchor ~25/~20/~13 (s07m) |
| 2a | Localizability (`s15`) | **✅ complete (all 3 backbones)**: masking (dup-tol/pano/geo), 3 spread stats, density corr 3a+3b, per-n_used permutation null, multiscale slope, grid + per-structure outputs | — (gate met) | consumed by WS4 (phase-4 spread↔localizability Spearman −0.43) |
| 2b | Gradient/edges field (`s16`) | **✅ complete (all 3 backbones)**: tile-blocked variogram with **nugget correction**, density-corrected, pool-permutation null, edges raster | — (gate met) | consumed by WS4 (phase-4 edge-survival +0.15); s20 edges-vs-STL in |
| 3 | Interpretation & semantics | **✅ VLM refresh COMPLETE 2026-07-04** (health-gated; v1's F10-contaminated names superseded + deleted): QC instrument + **32-axis atlas** (1-16 identity-gated) + 32 ICA + 48 AA + 116 communities + modes = 300 parts, 109,441 good captions, **136,215 region captions re-grounded on 32 axes (agreement 0.430)**, consensus concepts (`pole_terms.json`, 287 parts), lens audit clean (no radial signature, any provider) | WS1 axes + WS2 fields | **Rodewald term-list CLOSED (user ruling 2026-08-23): the terms currently in use — the 31 registered indicators + the pole_terms data-driven vocabulary — ARE the vocabulary; the draft letter is moot and will not be sent**; **WS3d causal gate DELIVERED 2026-07-08** (69 concepts CAUSAL_CONFIRMED across 50/125 poles; 20/32 axes saliency-confirmed; verdicts merged into `pole_terms.json`); then WS3b probing on the expert vocabulary |
| 4 | Bidirectional model | **✅ TRAINED through phase-4 (2026-07-06 → `bidirectional_model/checkpoints/phase4_field/best_val_nll.pt` = model of record)**. A same-day audit fixed a spatially-leaky split (phase-2's i2c@1 0.339 / §6.3 1.741 nats were place-recognition leakage); on the leak-free spatial split **§6.3 GO = +1.14 nats raw / +2.08 trained (phase-3; phase-4 joint +2.00, saturated)**, phase-4 **MDN density gain +1.73 nats (77.4% positive)**, mode-localization median **20.2 km**, cluster-acc 0.83, honest val i2c@1 ≈0.03 (~70× chance); co-association (0.2) + WS2a spread + WS2b edge terms on | §2 gate + WS1 architecture + WS2 targets + probe (all met) | **open:** density calibration (cov@90 0.70); the WS1-parameterized adaptive-rank latent (phase-4 is fixed-width); the texture/arch channels — `v_texture` extraction stopped at a resumable checkpoint (20,096/108,314), `v_arch` built (untrained), phase-5 queued, chain units inactive; descriptor-fusion decision pending |
| 5 | WebApp / viz | **presentation-grade 7-view atlas built (2026-07-02) + layer-stack Atlas rework (2026-07-06)** (Finding · Atlas · Communities · Manifold · Evidence · Predict · Documents); inference server (`POST /predict`) **serves the phase-4 model of record**; data refresh + CH refilter clean 2026-07-06 | artifacts from WS 1–4 | add the deeper analytical panels (adaptive-dim map, field overlays, trace-through-stack, live learned-field query) as artifacts land |


## Indirect indicators (proxy concordance) — DEFERRED 2026-08-04 (user: "needs to be more
carefully considered")

**In scope now, and unaffected by this deferral:** the 31 Rodewald indicators ARE the registered
Leg-C vocabulary (`config/legc_vocabulary.yaml`) and are used in the LANGUAGE process — probes,
captions, cross-leg consensus. That part proceeds.

**Deferred:** everything that tries to reach the indicators INDIRECTLY, via external data.

| artefact | state | what it holds |
|---|---|---|
| `v2/design_indicator_proxies.md` | designed, unbuilt | the s27 test design: local embedding structure vs external proxies, ABOVE a geography-only baseline, with cell-mosaic spatial null + n_eff correction + spatially-blocked CV + BH-FDR. A null result is a registered finding |
| `v2/swiss_spatial_data_inventory.md` | COMPLETE, high value | 218 datasets + 37 portals; 88% resolve below commune; circularity register (5 RED — incl. the Kienast survey which is LABES 2011 renamed; 24 AMBER). **Worth keeping current even while deferred** |
| `v2/indicator_derivation_plan.md` | drafted | per-indicator routes: image/embedding vs proxy, with honest limits (ID_08 atmosphere has NO external proxy; ID_10 beauty lost every national survey to circularity) |
| `v2/feature_indicator_map.md` | DRAFT, NOT AGREED | the 44 retired terms mapped to indicators with explicit weights and signs. **User has not signed off — do not treat as registered.** Its four open questions (uncertain signs, the pastiche problem, missing features, weather-as-confound) are exactly what "more carefully considered" means |
| Group-A proxy acquisition | **COMPLETE, parked** | 33/33 tier-1 datasets, 4.66 GB at `/media/jubooz/DISK_2/proxy_data/` (ledger + sha256 + licence per dataset); lane `scripts/archive_ingestion/acquire_proxies.py` + `config/proxy_acquisition_manifest.yaml`; report `v2/proxy_acquisition_report.md`. **30 of 31 indicators have ≥1 proxy on disk**; ID_22 familiarity VERIFIED closed (STATPOP BB41–BB46 + BB51–BB56 present in the actual file); only ID_17 authenticity has none. Nothing consumes any of it while deferred |

**Two acquisition findings worth keeping even if the workstream never resumes:**
1. **Silent corruption at Swiss geoportals** — every `stadt-zuerich.ch/geodaten/download/<Layer>?format=…`
   URL (the one Zurich's own CKAN metadata publishes) returns the geoportal's JavaScript app shell
   as **HTTP 200**. A naive fetcher writes a 28 KB HTML page named `Sitzbankkataster_OGD.gpkg` and
   reports success; it hit all seven Zurich layers. **Validate CONTENT, never trust the status
   code**, for any Swiss geodata fetch. Working route = the WFS endpoint.
2. **13 inventory errors corrected** (report §5): KGS URL resolves to a Fribourg record not the
   national inventory; the inventory's STATPOP link is a counts-only layer WITHOUT the ID_22
   variables; IVS national and reg/loc are byte-identical duplicates; `oereb.cadastre.ch` does not
   resolve; Gemeindemonitoring is NOT openly downloadable (Group B, not A); WDQS cannot serve one
   wide Swiss geo-entity query (split into three); SITG bulk follows an undocumented URL pattern.
   `swiss_spatial_data_inventory.md` should be reconciled against report §5 before any resumption.

**Tier-2 sizing (measured, not downloaded):** swissSURFACE3D ~2.3 TB · swissIMAGE ~1.8 TB ·
swissALTI3D 0.5 m ~409 GB — but **swissALTI3D 2 m only ~26 GB**, VHM ~6.4 GB, Habitat Map 4.0 GB,
sonBASE 2.1 GB. The 2 m DTM is the defensible national take (the repo's held tile list is already
that level), making the affordable four ~39 GB total.

**Why deferring is right rather than merely convenient:** the indirect route asks whether visual
structure covaries with social/institutional measures. Done carelessly it produces confident
nonsense — in Switzerland altitude, income, language region and building type all covary, so a
naive test "confirms" every indicator. The guardrails are designed but unbuilt and uncertified.
Resuming requires: (1) user sign-off on the feature→indicator map, (2) per-indicator unit of
analysis (NOT one global unit — hectare where the proxy is hectare, building where GWR,
city-only where the cadastre only exists there), (3) `s27` built with the pure-spatial-confound
battery case as its real test.

---

*Keep this document current as each workstream advances — it is the index; per-workstream detail
lives in the linked docs. When a workstream materially changes, update its section here **and** its
detail doc.*
