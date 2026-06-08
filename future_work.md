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
  independent instruments, all reading continuum, none archipelago. Intrinsic dimension ≈ 7–13
  (Levina–Bickel, gated; TwoNN ≈ 12.4 native4096 / 13.9 native1280 as an upper indication);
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
      applied to the naive full-matrix `fit_transform`. **Still TODO (low priority, deliberate
      manual run):** execute `--precomputed-knn` UMAP on **both** 7B and vith → kNN→SNN→Leiden tail,
      to land a defensible raw-fed `umap` baseline. PaCMAP has no clean precomputed path (re-derives
      its own Annoy pairs), so it stays sample-fit / best-effort.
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
Because the two backbones share geometry (CKA 0.90), **every field, axis, and archetype below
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
`s07l`, candidate-correspondence c110↔c93 J=0.958, `s07f` scoreboard). **Remaining (running in
parallel, re-sequenced 2026-06-08 for shortest wall-clock):** a **DR-parity lane** (unit
`backbone-parity`, GPU) — vjepa2 PCA tiers + `native1664↔pca512` ceiling + recall, vith tier seed
top-up + pca1024 rebuild + recall, then a 3-variant `s07e`/`s07f`/`s20` refresh over the symmetric
label set → `BACKBONE_PARITY_DONE.marker`; and a decoupled **per-backbone gap-verdict refresh**
(all three backbones' modes in — continuum, representation-general; the `s07k` k=50/200 scale check computing). Downstream
Tier-1 workstreams (WS1/WS2) are **already running alongside**, not waiting.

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

**Status:** *running on all three backbones* (`ws12-tier1` unit), 7B first. `s17_admin_units` →
`s18_global_frame` → `s19_unit_geometry` (pre-reg `config/ws1_preregistration.yaml`); s19's
nesting/null linear algebra ported to a **validated batched-GPU path** (`s19_gpu.py`) on
2026-06-08 after the CPU path proved inoperable. Read-only, full-data, training-free. **First 7B
result: adaptive dimensionality (H1) supported** — per-unit local-ID dispersion far exceeds the
spatial-shuffle null at every level (IQR 3.2 canton → 18.3 across reference Leiden communities vs
≈1.9 null, p≈0.01); the cross-chain Grassmann nesting (H2) verdict is the part still computing
(GPU recompute after a contention OOM). vith16plus in progress, vjepa2 pending. Detail +
deviations: [`embedding_structure_experiment.md`](embedding_structure_experiment.md) §9.

---

## WS2 — Continuous fields (localizability + geographic gradient)
> Localizability detail: [`graph_pipeline/s15_localizability_spec.md`](graph_pipeline/s15_localizability_spec.md).
> Gradient field: spec to be written (`graph_pipeline/s16_gradient_field_spec.md`).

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

**Status:** *running via the `ws12-tier1` unit* (`s15_localizability.py` + `s16_gradient_field.py`).
7B localizability + gradient rasters written (`localizability_grid.parquet`,
`gradient_field_grid.parquet`, `localizability_per_image.parquet`); vith16plus grids written
2026-06-08; vjepa2 pending. Both reuse s04 kNN + s07j masks + s13 permutation harness; not in
`run_pipeline.STEPS`. The cross-backbone grid-cell Spearman of each raster (the continuous
model-invariance test) is read once the three backbones land.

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

## WS3 — Interpretation & semantics  *(the highest-value missing layer)*
> Detail docs to be written under `interpretation/`.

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
For each candidate name, use **LocateAnything** to localize the concept's region, then ablate it and
measure whether the native position moves along that axis (insertion: add it, check the move is in
the predicted direction). A name survives only if removing the concept actually shifts the
embedding. This keeps names honest to the native space rather than to a language model's global
view, and is the direct check against the coarse-CLIP failure mode. *(Specify the ablation
operator up front — inpainting-fill vs gray-fill shift embeddings differently — and always run a
matched-area **random-region ablation control**, or the gate will pass spurious names on editing
artifacts alone.)*

**Status:** *WS3a (native structure) substantially built; WS3c (generative naming) staged; WS3b/d
planned.* The cross-model **axis atlas** (`outputs/axis_atlas/` — 16 shared axes via MAXVAR
multi-set CCA over the three backbones' whitened top-128 subspaces, agreement 0.98→~0.87, already
named + externally grounded against LABES/geodata, with `axis_projectors.npz` for patch grounding)
and the cross-backbone **persistence atlas** (`outputs/persistence_atlas/` — 13 STRONG / 23
MODERATE of 116 communities surviving across both other backbones) are **in**; WS3b external-variable
probing is effectively previewed by those correlate tables. The generative-VLM caption step
(`caption_archetypes.py`, open-vocabulary image+patch, two independent-lab VLMs cached, runs in
`baukultur_vpr`; spec `graph_pipeline/vlm_characterization_spec.md`) is **staged** — archetype
images are extracting from the WebDataset tars now; the captioner is a single OK-gated GPU pass over
axes + communities + (any) gap modes. Read-only w.r.t. the pipeline; the only optional new training
component is a dense-feature SAE for naming. Not in `run_pipeline.STEPS`.

---

## WS4 — Bidirectional model  *(learned, queryable continuous field — gated)*
> Detail: [`overview.md` §6](overview.md), `project_bidirectional_model` memory.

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
  coverage-prior KDE, neighbor-vs-random geo distance, anchor/LABES/STL neighbor agreement); runs on
  the current checkpoint with no density head; the gate before training.
- **⚠️ Phase-1 checkpoint caveat (F8, 2026-06-05).** The phase-1 retrieval@1 ≈ 0.50 is
  **unreliable**: `burst_aware_split` keyed on the then-broken `pano_id`, so burst near-duplicates
  leaked across train/val. Before `eval_field.py` means anything: verify
  `META_ALIGNMENT_REPAIRED.marker`, rebuild splits + `data_artifacts/` encoder caches from the
  repaired manifest, and re-evaluate the checkpoint on the clean split.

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

---

## WS5 — WebApp & visualization  *(the observatory for the whole stack; continuous / last)*
> `webapp/serve.py` (static, :8765), `webapp/prepare_data.py`, `webapp/inference_server.py`
> (FastAPI, :8766).

WS5's remit is the **entire process, from the clustering pipeline through to the bidirectional
model**, not only the downstream fields. Every analytical stage should be inspectable, and the
relationships between stages should be visible (a field overlaid on the partition, an axis projected
onto the map, a single place traced through all of it). It stays the last / continuous workstream:
each panel comes online as its upstream artifact lands, cheapest first.

**Built today.** Static viewer over compact JSON/binary in `webapp/data/`, plus a FastAPI server
loading DINOv3 + the phase-1 checkpoint (`POST /predict`). `prepare_data.py` is the bridge from
`graph_pipeline/outputs/` to `webapp/data/`; it must be extended to export each new artifact below,
and `webapp/data/` regenerated from the canonical outputs before serving.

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

**Status:** core viewer + inference server built; all panels above are planned, each gated on the
artifact that feeds it. Build order: localizability + gradient rasters first (model-free, WS2), then
the clustering/anchors panel (the pipeline outputs largely exist), then geometry (WS1), then
interpretation (WS3), then the learned-field panels (WS4, last). `prepare_data.py` and
`inference_server.py` grow one exporter or endpoint per artifact as it lands.

---

## Status snapshot

| WS | Workstream | Artifact state | Gated on | Next concrete action |
|----|-----------|----------------|----------|----------------------|
| 0 | Canonical native runs | native4096 + native1280 done (incl. 2026-06-05 post-repair refresh); full `s07l` 7B↔ViT-H + candidate-correspondence + `s07f` scoreboard done 2026-06-06; **V-JEPA 2.1 complete (`VJEPA2_CHAIN_DONE` 2026-06-07) + cross-FAMILY `s07l` ladder in** (continuum representation-general). *Nonlinear DR baseline not raw-fed*: existing umap/pacmap = 7B-only, `pca1024`-fronted; the genuinely-raw `s03b --precomputed-knn` path is coded but the lane was **dropped 2026-06-08** (demoted diagnostic, off the critical path — §1) | — (met) | **running:** DR-parity lane (backbone-parity, 3-variant `s07e`/`s07f`/`s20`) + per-backbone gap refresh (all 3 = continuum, representation-general; s07k k-scale check computing) |
| 1 | Geometry & nested dim | **running** (`ws12-tier1`, 7B first): `s17_admin_units` (canton/municipality + H3 r4–6 + leiden_ref; Bezirk deferred, no swissBOUNDARIES3D) → `s18_global_frame` (MP-edge rank-r ruler, c_G) → `s19_unit_geometry` (per-unit covariances, MDL/TwoNN/rarefaction/curvature, G/R/L + dim(R) + shuffle-null + BH-FDR, Grassmann; **GPU path `s19_gpu.py`**, validated vs CPU). **7B first result: adaptive-dim (H1) supported** (per-unit local-ID dispersion ≫ shuffle null at every level); nesting (H2) verdict computing. **+ `s20_stl_concordance`** (STL×scale: partition-AMI sweep, frame-rank η² spectrum, kNN purity, s16-edges-vs-STL, s15-by-type; cell-mosaic null) — 7B done, vith/vjepa2 running | — (gate met) | finish vith/vjepa2 sweeps + the 7B nesting null; read intersection-vs-union + topological-triangulation verdicts |
| 2a | Localizability (`s15`) | **running** (`ws12-tier1`): masking (dup-tol/pano/geo), 3 spread stats, density corr 3a+3b, per-n_used permutation null, multiscale slope, grid + per-structure outputs. **7B + vith grids written**; vjepa2 pending | — (gate met) | finish vjepa2; read cross-backbone grid Spearman + the WS4 coverage-gate signal |
| 2b | Gradient/edges field (`s16`) | **running** (`ws12-tier1`): tile-blocked variogram with **nugget correction**, density-corrected, pool-permutation null, edges raster. **7B + vith grids written**; vjepa2 pending | — (gate met) | finish vjepa2; cross-backbone edge-raster agreement + s20 edges-vs-STL-boundaries |
| 3 | Interpretation & semantics | **WS3a archetypes substantially DONE (2026-06-07/08): axis atlas (16 shared cross-model axes + extremes), persistence atlas (cross-backbone communities + medoids), gap mode-roots. WS3b/c planned** | WS1 axes + WS2 fields | **next: generative VLM captioning (open-vocab, image+patch) over axes+modes+communities** (`vlm_characterization_spec.md`); **⭐ HIGH-PRI: request landscape-character term list from Raimund Rodewald** for the deferred contrastive/external scoring; then WS3b probing → causal-ablation validation |
| 4 | Bidirectional model | backbone trained (coords-only; **its 0.50 retrieval metric is unreliable — leaky pre-repair split, re-split + re-eval required**); MDN + ensemble + `eval_field` coded, **untrained** | §2 gate + WS1 architecture + WS2 targets + probe | rebuild splits/caches from repaired manifests + re-eval phase-1; retire fixed-256-D + cluster-head primacy; let WS1 set adaptive local rank; rebuild ensemble on native tags; wire WS2/WS3 supervision; run `eval_field.py` before training |
| 5 | WebApp / viz | viewer + inference server built; full-stack panels planned | artifacts from WS 1–4 | rasters first → clustering/anchors → geometry → interpretation → learned field; add trace-through-stack mode |

---

*Keep this document current as each workstream advances — it is the index; per-workstream detail
lives in the linked docs. When a workstream materially changes, update its section here **and** its
detail doc.*
