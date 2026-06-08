# CLAUDE.md

Guidance for working in this repository. Keep it current as the project evolves.

## What this project is

**Swiss Landscape Signatures** — a computational pipeline that derives a data-driven
visual typology of Switzerland from **7,215,142** Mapillary street-level images.
DINOv3 embeddings → dimensionality reduction → FAISS kNN → SNN-Jaccard graph →
Leiden community detection → robustness/spatial/typology validation. Communities
that survive the robustness checks are reported as **candidate landscape signatures**.

Three embedding variants are supported via `LANDSCAPE_VARIANT`:
- `7b` (default): DINOv3 ViT-7B16, **4096-D**, outputs in `graph_pipeline/outputs/`.
- `vith16plus`: DINOv3 ViT-H/16+, **1280-D**, outputs in `graph_pipeline/outputs_vith16plus/`.
- `vjepa2`: V-JEPA 2.1 ViT-G/16 @384px, **1664-D**, outputs in `graph_pipeline/outputs_vjepa2/`
  (tag `native1664`). A DIFFERENT representation FAMILY (JEPA latent-prediction vs DINO
  self-distillation) — added 2026-06-05 to test whether the continuum finding is
  representation-general or DINOv3-specific. Frozen `target_encoder` of
  `vjepa2_1_vitG_384.pt`, slimmed to `models/weights/vjepa2_1_vitG_384_encoder.pt` by
  `scripts/one_off/slim_vjepa21_checkpoint.py`; extracted via the **native image path**
  (`patch_embed_img`+`img_mod_embed`, NOT the 18-frame video protocol) by
  `scripts/archive_ingestion/extract_vjepa2_embeddings.py` (float32 weights + autocast-bf16,
  because RoPE upcasts q/k and a manually-bf16 model mismatches v in SDPA). Model code is the
  vjepa2_1 branch in `tools/vjepa2_repo` (needs `timm`+`einops`, installed `--no-deps` into
  baukultur_vpr). Location-derived sidecars (geodata, LABES, nuisance cols) are PROJECTED from
  vith16plus by exact (shard, sample_key, image_type) key join
  (`scripts/one_off/project_sidecars_vjepa2.py`) — never recomputed.

**Cross-variant alignment (F8, 2026-06-05 — fixed + repaired).** Positional `image_id` is NOT a
cross-variant key (extractors wrote different within-shard row orders), and pre-repair manifest
meta/sidecars did not describe their own rows. Pre-fix cross-backbone joins understated agreement
~13× — corrected cross-backbone Leiden AMI is **0.68** (forensic record + magnitudes:
`results_1_audit.md` F8). **Rules:** (1) any cross-variant analysis MUST translate through
`graph_pipeline/outputs/cross_variant_alignment.parquet` (built by
`scripts/one_off/build_cross_variant_rowmap.py`; exact-coords criterion; hub = vith16plus) and
use only `confident` rows — `s07e` honors env `CROSS_VARIANT_ALIGNMENT=<parquet>`; (2) manifest
meta + geodata/LABES sidecars are valid only with `outputs*/META_ALIGNMENT_REPAIRED.marker`
present (written by `scripts/one_off/repair_meta_alignment.py`, gates V1–V3); (3) results that
depend on those inputs are only valid if produced AFTER the markers (refresh:
`_run_post_alignment_refresh.sh` → `POST_ALIGNMENT_REFRESH_DONE.marker`); (4) the bidirectional
model's splits/caches must be rebuilt from post-marker manifests before any training/eval.

Coordinate system throughout: **EPSG:2056** (Swiss LV95 / CH1903+).

## Environment & how to run

- **Use conda, not venv/uv.** The env is `baukultur_vpr`
  (`/home/jubooz/anaconda3/envs/baukultur_vpr`). The repo's `.venv` has an older
  torch (2.6/cu126) that lacks Blackwell (sm_120) kernels — don't use it.
- Run the graph pipeline from `graph_pipeline/`:
  ```bash
  conda run -n baukultur_vpr python run_pipeline.py            # full pipeline (resumable)
  conda run -n baukultur_vpr python run_pipeline.py --start 6  # from step 6
  conda run -n baukultur_vpr python run_pipeline.py --only 6   # only step 6
  ```
- Every step is **checkpoint-driven and resumable** — it skips work whose output
  already exists. Failures stop the run and print a `--start N` resume hint.
- Data, geodata, memmaps, `.npy`/`.pkl`, and `graph_pipeline/outputs/` are
  **gitignored** (see `.gitignore`). Don't commit large artifacts.

## Repository layout

- `graph_pipeline/` — the 14-step clustering pipeline. `config.py` is the single
  source of truth for all paths and parameters; import it from every step.
- `bidirectional_model/` — dual-encoder model (image embedding ↔ spatial context)
  built on top of the pipeline outputs. The academic deliverable.
- `webapp/` — static viewer + FastAPI inference server for exploring clusters and
  running live predictions.
- `config/` — committed YAML: `candidate_signature_criteria.yaml` (pre-registered
  thresholds), `labes_indicators.yaml`, `labes_landmarks.yaml`.
- `scripts/` — ingestion (`archive_ingestion/`), one-off utilities (`one_off/`),
  and `legacy/` (older approaches; not part of the current pipeline).
- `master_ingestion.py` — orchestrates the upstream scrape → extract → enrich
  stages that produce the manifest + embeddings the pipeline consumes.
- `overview.md`, `methods_summary.md`, `pipeline_run_summary_1.md` — living
  status/methodology docs; update them when the pipeline materially changes.

## The 14-step pipeline (`graph_pipeline/`)

| Step | Module | Purpose |
|------|--------|---------|
| 01 | `s01_manifest` | Build master manifest: 7.2M image IDs → LV95 coords + shard location |
| 02 | `s02_normalize` | L2-normalize embeddings (cosine ≡ Euclidean); float16 memmap storage |
| 03 | `s03_pca` / `s03b_nonlinear_dr` / `s03c_pca_extra` | Incremental PCA (128/256/512); optional UMAP/PaCMAP |
| 04 | `s04_faiss_knn` | GPU FAISS IVFFlat kNN for k ∈ {50,100,200}, mini-batched to avoid OOM |
| 05 | `s05_graph` | Build graphs: `symmetric`, `mutual`, `snn_jaccard`, `mutual_snn_jaccard` (Numba SNN-Jaccard) |
| 06 | `s06_leiden` + `leiden_parallel` | Leiden community detection over a 13-run fractional grid |
| 07 | `s07_stability` / `s07b_cluster_confidence` / `s07c_dr_comparison` | ARI/NMI stability; per-cluster confidence; DR-method comparison |
| 08 | `s08_medoids` | Extract canonical medoid image per community |
| 09 | `s09_hdbscan_aux` (+`s09_gpu_mst`) / `s09b_aux_comparators` / `s09c_soft_mixture` | Co-equal clustering paradigms, all FULL-DATA on the raw tag: HDBSCAN (density; **GPU MST via cuGraph** on the s04 kNN, CPU condense/extract), FINCH (native first-neighbor hierarchy), soft-mixture (vMF+Gaussian). No microclusters, no subsample. |
| 10 | `s10_umap_viz` | UMAP layouts (visualization only — never treated as final clusters) |
| 11 | `s11_spatial` | Per-cluster spatial validation (sampled, no all-pairs) |
| 12 | `s12_external` | Chunked sjoin vs Swiss Landschaftstypologie (STL); purity + Shannon entropy |
| 13 | `s13_negative_controls` | Empirical p-values from 100 label permutations; calibrates TBD thresholds |
| 14 | `s14_final_assembly` | Master per-image parquet + cluster summary with `candidate_signature_flag` |

### Rigor / triangulation steps (standalone — NOT in `run_pipeline.STEPS`)
Added in the 2026-05/06 audit; invoke explicitly (a buggy step would otherwise halt an
auto-resumed run). Shared tested primitives live in `graph_pipeline/rigor.py`
(FDR, empirical/GPD p-values, enrichment, bidirectional + co-association stability,
TwoNN, soft responsibilities, vMF/Gaussian mixture E/M, H0-from-MST, gap statistic).
Run order after a clustering run (s07i BEFORE s07g so the H0 verdict feeds
clusterability; s10 UMAP-viz skipped in the canonical finish):
`s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14`.
GPU: the matmul-bound full-data steps (`s09c` mixture EM, `s07h` modal responsibilities)
run on the **GPU via torch in baukultur_vpr** (native1280 fits whole in VRAM);
`SOFTMIX_CPU=1` / `S07H_CPU=1` force CPU.
- `s09c_soft_mixture` — **soft / probabilistic paradigm** (CO-EQUAL to Leiden/HDBSCAN/
  k-means): full-data vMF + diagonal-Gaussian mixtures on the RAW tag, K = ref-Leiden-K +
  sweep, independent of Leiden; emits per-image membership probabilities + entropy (the only
  paradigm that *represents* transitions/gradients — a 0.5/0.5 point is a measured transition).
- `s07i_persistent_homology` — **full-data H0** (parameter-free, multi-scalar): single-linkage
  death times = MST edge weights of the **k=200** kNN graph over ALL 7.2M points (no subsample);
  continuum-vs-archipelago via the persistence gap. Topological complement to HDBSCAN.
- `s07e_cross_method_consensus` — co-association across backbones × DR tags **× paradigms**
  (Leiden, HDBSCAN, soft-mixture are co-equal discoverable labelings; `--no-paradigms` opts out).
- `s07f_config_benchmark` — config scoreboard (quality pillars; modularity excluded; centrality
  reported-not-used); writes `canonical_config.json` (canonical = a support result of the
  comparison, NOT a promoted "optimal" DR — no DR/representation is ever crowned).
- `s07g_clusterability` — continuum-vs-archipelago (full-data TwoNN + dip + the **V2
  density-mode-persistence gap** (mode count vs an inverse-density flattening null) + HDBSCAN
  noise + the s07i H0 verdict). All three backbones read continuum (0 persistent modes;
  representation-general — incl. the cross-family V-JEPA 2.1).
- `s07h_cross_paradigm` — **required candidate gate**: HDBSCAN density recovery + soft modal
  separation; k-means-vs-null tessellation diagnostic.
- `s07j_id_crosscheck` — second/third intrinsic-dimension estimators (Levina-Bickel MLE
  + participation-ratio bounds + TwoNN tol/discard grids), full-data streaming over the
  s04 kNN, in TWO duplicate conventions: *prefix-masked* (s07g continuity) and
  *dedup-collapsed* (scene-level union-find — the corrected one). **LB is the gated
  estimator; TwoNN runs ~+40-50% hot on curved supports at n~10^4 (twin-neighbor +
  finite-n bias, battery-verified) and is reported as an upper indication only.**
- `s07l_geometry_concordance` — **cross-REPRESENTATION geometry** (2026-06-05): do two
  backbones agree on manifold SHAPE even when their partitions don't? Pairwise-generic
  (`--variant-a/--tag-a/--variant-b/--tag-b`, self-pairs = within-model DR ceilings).
  Debiased+RBF CKA, SVCCA, orthogonal Procrustes, 20M-pair distance Spearman, and FULL-DATA
  kNN-overlap Jaccard@k/recall@k (Numba, neighbor ids translated through the alignment map;
  twins masked per s07j) — each vs a row-permutation null, against within-model ceilings.
  Plus the CORRECTED cross-backbone partition AMI (+ the legacy scrambled number for the
  delta). Four-quadrant verdict: geometry HIGH + partition LOW ⇒ shared continuum, partitions
  are arbitrary cuts ("model-specific clusters" NOT supported); geometry LOW ⇒ genuine
  representation divergence. CPU-only; needs the row map for cross-variant pairs.
- `s07k_sensitivity` — parameter-sensitivity report (run AFTER s07j): HDBSCAN noise
  split per regime (EOM 0-82% mcs-sensitive vs leaf ~94-98% stable — **never quote the
  blended mean**), Leiden K-vs-resolution elasticity, H0 gap_ratio across the cached
  mutual-reachability MSTs (ms 0/25/50/99 — answers the single-linkage-chaining
  objection for free), and a verdict-stability matrix over all setting combinations.
- `synthetic_validation.py` — **known-answer battery**: blobs/continuum/known-ID/
  overlap-sweep/bridged datasets run through the REAL steps via
  `LANDSCAPE_VARIANT=synthetic` (CPU-forced; each dataset isolated under
  `outputs_synthetic/<name>`). Run it after touching any estimator/verdict code.
  Battery-established instrument semantics: the **V1 gap measured concentration, not
  multimodality** (fired on a true continuum under BOTH the sphere and the fitted-vMF null) →
  **retired and rebuilt as V2 (density-mode persistence)**, which is **certified** (fires on
  genuine humps n_modes≈2 exact, quiet on a true continuum/ramp) — the mode count is now
  admissible multimodality evidence; **soft-mix calibrated ambiguity is one-directional** (high ⇒
  broad transitions; low ⇏ discrete); EOM collapse is continuum-specific (it cleanly recovers
  true separated blobs).
- `s11b_nuisance_control` — flags/excludes capture-artifact clusters (source/UGC/season).
- `s11c_location_weighted` — frame- vs location-weighted size/coherence/purity robustness.
- `s12b_stl_enrichment` — chance-aware STL enrichment (vs coverage marginal) + AMI.
- `s04_production_recall` — true recall of the production FAISS index vs exact kNN.
- **WS1/WS2/WS3 downstream structure + interpretation layer (2026-06-08, standalone, full-data,
  NOT in `run_pipeline.STEPS`; driven by the `ws12-tier1` unit / `_run_ws12_after_vjepa.sh`, per
  backbone):** `s15_localizability` (per-image geographic-distinctiveness field),
  `s16_gradient_field` (nugget-corrected variogram perceptual-edge field), `s17_admin_units` →
  `s18_global_frame` (rank-r "ruler" + common-mode) → `s19_unit_geometry` (adaptive/nested
  intrinsic-dim per spatial unit; **GPU path `s19_gpu.py`**, validated vs CPU), `s20_stl_concordance`
  (STL × representation-scale). Interpretation deliverables: the 16-axis cross-model **axis atlas**
  (`make_axis_atlas.py` → `outputs/axis_atlas/`, named + externally grounded) and the cross-backbone
  **persistence atlas** (`make_persistence_atlas.py` → `outputs/persistence_atlas/`), feeding the
  staged generative-VLM characterization (`caption_archetypes.py`, `vlm_characterization_spec.md`).
  Detail: `embedding_structure_experiment.md`, `future_work.md` (WS1–WS3).
- `s14` consumes these as gates (FDR `q`, nuisance, cross-paradigm) + merges their columns.
- **CANONICAL = DIRECT RAW GRAPH CLUSTERING (2026-06-02 decision).** The gold-standard
  canonical pipeline clusters the **raw embeddings directly, with zero DR** —
  `native4096` (7B) / `native1280` (vith16plus) → kNN → SNN-Jaccard → Leiden. No
  compression, no DR artifacts; the most defensible partition. **PCA tiers
  (128/256/512/1024) and UMAP/PaCMAP are SECONDARY DIAGNOSTIC BASELINES** — used only
  for robustness/comparison (s07f best-config, s07e persistence), never as the canonical.
  Candidate landscape signatures are derived from the **raw** clustering and confirmed by
  persistence across the baselines + both backbones. **No subset-fitting in any defensible
  path:** UMAP/PaCMAP, when computed, must be full-data on the raw embeddings (subset-fit is
  a diagnostic shortcut only, never canonical). `REF_PCA=256` is retained only as the legacy
  PCA *baseline* anchor; it is no longer "the" canonical. Gates compute on the **full 7.2M**.

### Key abstractions (all in `config.py`)
- **Reference config:** `REF_K=100, REF_GRAPH=snn_jaccard, REF_RES=1.0, REF_SEED=0`. The
  canonical *representation* is now the **raw native tag** (`native4096`/`native1280`), set via
  `REDUCTION_TAG`; `REF_PCA=256` remains only as the PCA-baseline anchor for the diagnostic
  comparison (criteria YAML + bidirectional model still reference it until the raw clustering
  is promoted end-to-end). The canonical clustering = `REDUCTION_TAG=native{dim}` at the
  reference k/graph/res/seed grid.
- **Reduction tags:** downstream code is parameterized by tags like `pca512`,
  `umap64`, `pacmap128`, `native1280` rather than hardcoded dims. Set via
  `REDUCTION_TAG`; unset defaults to `pca{selected_dim}` so legacy runs are byte-identical.
- **Reference-only sweep:** `REFERENCE_ONLY=1` restricts kNN/Leiden/validation to
  the single reference config for fast DR-method comparisons.
- **Variant-aware:** outputs are isolated per variant (`outputs` vs
  `outputs_vith16plus`) to avoid state pollution.

### Leiden runs on GPU (cuGraph)
Step 6 detects RAPIDS at import (`cugraph`/`cudf`/`cupy`); when present (`HAS_GPU=True`)
the fractional grid runs **on the GPU via `cugraph.leiden`**, falling back to the
CPU `igraph` + `leidenalg` path otherwise. Because GPU runs are VRAM-bound,
`LEIDEN_MAX_PARALLEL=1` (one worker) is intentional — it avoids VRAM fragmentation.
The CPU path keeps the memory-lean tricks (unweighted igraph + separate weight
array, weak-edge pruning below Jaccard 0.08) for huge k=200 graphs.

## bidirectional_model/

**Goal (per `overview.md` §6): a continuous, high-dimensional representation of the
Swiss landscape-signature field** — a learned manifold binding visual landscape
character to geographic + cultural position, continuous/differentiable across the
surface and queryable both directions (image → `p(location)`; location → expected
signature). It is **NOT** a geolocation product and **NOT** a discrete classifier;
the Leiden clusters are interpretable *anchors / a partition* of the field. Build
**continuous-first**: (1) the dual-encoder's shared 256-D joint sphere IS the
representation of record (the backbone), (2) continuous mixture-density heads on top
give exactly-evaluable `p(location|image)` / signature densities, (3) Euclidean ℝ²
conditional flow matching (PLONK-style) only as escalation for multimodal/sharp
densities the mixture head under-fits. A discrete **grid-softmax is NOT in the
primary path** (it breaks differentiability at cell boundaries) — diagnostic only.
"Differentiable" means smoothly *queryable*, not over-smoothed: keep high-frequency
Fourier capacity + multimodal density so sharp boundaries (Röstigraben, lakeshores,
urban/rural) survive. **Central validation:** the field must be *landscape-driven,
not coverage-driven* — `p(location|image)` must beat the image-free prior `p(location)`
(≈ Mapillary sampling density) and align with STL/LABES structure, else it just
represents where vehicles drove. **Leakage contract:** image→location conditions on
the frozen image embedding only (Leiden cluster FiLM OK); geodata/LABES are
location-derived and MUST NOT condition image→location (they'd make the model
represent the sidecars, not the visual field) — they belong to the location→signature
direction / aux targets. **Implemented (2026-05-30, untrained):** `MDNHead` +
`mdn_nll` (continuous Gaussian-mixture density, conditions on z_img only), wired into
`JointModel`/`JointLoss`/`train.py` (`--density-weight`, on by default) and
`inference.py` (`image_location_density`, `swiss_density_heatmap`); plus
`eval_field.py`, the §6.3 landscape-vs-coverage go/no-go probe that runs on the
existing coords-only checkpoint via non-parametric kNN density (no head needed).
Tier-C flow matching is the escalation path and is **not** implemented. **Do not start
training** until the §6.3 probe confirms the field is landscape-driven.
**Also implemented (2026-06-02, untrained, default-OFF) — partition-ensemble paradigm
(overview.md §6.7):** `ensemble.py` distils the many Leiden/HDBSCAN runs into a
robustness-weighted co-association `C[i,j]` (native runs weighted over demoted DR
baselines); `loss.coassociation_contrastive_loss` trains the joint sphere on `C` as a
SupCon soft target (partition-invariant structure, dissolving the arbitrary-K problem)
and `model.StabilityHead` + `loss.stability_target` predict per-image core-vs-boundary
typicality (continuum/transition detection). Both read `z_img` only (leakage-safe),
compute B×B within-batch (never N×N), and are gated by `--coassoc-weight` /
`--stability-head --stability-weight` (weight 0 ⇒ backbone byte-identical). **Wait for
the canonical `native4096`/`native1280` runs before training these** — the ensemble is
PCA-only today. Option 2 (multi-resolution → hyperbolic hierarchy) is recorded as a
possibility, not built.

**What is actually built today** is the backbone: a CLIP-style **dual-encoder**
aligning DINOv3 image embeddings with a spatial-context tower on a shared 256-D
sphere (symmetric InfoNCE + optional geo-Gaussian soft targets), plus a switchable
**Map-B** head over the Leiden clusters (`ClusterSoftmaxHead` shipped;
`VMFMixtureHead` optional, μ frozen from medoids). `feature_spec.py` is the single
source of truth for the context-tower input layout. The trained checkpoint in
`checkpoints/phase1/` is the **coords-only** dual encoder
(`coords_only_feature_spec()`); it reaches image→coord retrieval@1 ≈ 0.50 (within a
2048 batch, ~2.5 km soft kernel) — real, coarse-resolution landscape signal
consistent with a continuous field. `default_feature_spec()` (geodata + LABES as
context covariates) is **not** the forward path — it conflicts with the §6.4 leakage
contract for the image→location direction. NOTE: `checkpoints/phase1/` is unrelated
to "Phase A/B/C" in the `overview.md` §6 roadmap — don't conflate the numbering. Run
smoke tests with `conda run -n baukultur_vpr pytest bidirectional_model/tests/`.

### Data contracts (positionally aligned by `global_index`, all 7,215,142 rows)
- Coords / nuisances / pano_id → `graph_pipeline/outputs/manifest.parquet`
- Geo numerics + categoricals → `graph_pipeline/outputs/geodata_enriched.parquet`
- LABES indicators (36) → `graph_pipeline/outputs/labes/labes_enriched.parquet`
- Image embeddings → `embeddings_normed.mmap`, shape (7215142, 4096), float16, L2-normed.
  **The bidirectional model ALWAYS conditions on the RAW 4096-D (or 1280-D) embedding —
  never PCA or any DR, in any path, ever.** DR exists only as a diagnostic baseline upstream.
- Categorical index **0 is the hard-contract "missing" bucket**; `data.py` owns
  the +1 shift — model code does not validate it.

## webapp/

`serve.py` is a static file server (default port 8765); `prepare_data.py` turns
`graph_pipeline/outputs/` into compact JSON/binary in `webapp/data/`.
`inference_server.py` is a FastAPI service (port 8766) that loads DINOv3 + the
phase-1 checkpoint and serves `POST /predict` (image → cluster probability vector).

## Enrichment sidecars

- **BAFU LABES v2** (`labes_enrich.py`, `labes_joins.py`): 36 socio-environmental
  indicators joined per manifest row → `labes_enriched.parquet`. Verify each
  published indicator against its official BAFU methodology before shipping.
- **Geodata** (`geodata_enrich_v2.py`): exact geometric distance (STRtree, not
  centroids) from each point to roads/rail/water/buildings (TLM3D/GWR).

## Conventions & constraints (from `coding_agent_instructions.md`)

- **Do not rewrite the pipeline.** New steps must be checkpoint-driven, resumable,
  configurable, and skippable. Leiden remains the **reported/interpreted anchor**
  partition — but it is NOT privileged as a *test*: HDBSCAN (density), spherical
  k-means (centroid) and the soft-mixture (probabilistic) are **co-equal clustering
  paradigms** in the robustness hierarchy. Their **disagreements are findings**, not
  nuisance (e.g. a Leiden community that HDBSCAN calls noise is graph-connected but
  not density-coherent → a fragile gradient slice, not a signature).
- **The whole apparatus tests the robustness of structure in the RAW embeddings.**
  Backbones (native4096 / native1280) are a *comparison axis*, NOT separate pipelines;
  they are cross-compared across every paradigm/DR/parameter permutation. **No DR is
  ever promoted** — PCA/UMAP/PaCMAP are diagnostic only; there is no "optimal PCA" or
  best DR. Topology (H0) and clusterability probes are **full-data, never a subsample**.
- **No dense all-pairs / N×N matrices.** Sample ≤1000 points per cluster for any
  O(n²) spatial metric. Never compute all-pairs geographic distances.
- Comparator paradigms must skip gracefully if a dep is missing (FINCH, ripser/Mapper).
  Do not add EVōC. UMAP islands are visualization only.
- **Reporting language:** say *"Leiden identifies visual-embedding communities;
  communities stable across the robustness checks (and recovered by the other
  paradigms) are treated as candidate landscape signatures."* Do **not** write
  "Leiden discovered landscape signatures."
