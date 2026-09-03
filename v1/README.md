# v1 — the 7.2M-frame pipeline and finding (frozen record)

> **FROZEN v1 RECORD** (split out of `CLAUDE.md` on 2026-09-02). The v1 pipeline (7,215,142 frames), its
> rigor steps, bidirectional model, webapp and sidecars as they stood on 2026-07-28. Valid v1 finding until v2
> validates; NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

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
- `s07m_id_extra` — bias-robust ID cross-check from three non-neighbour-MLE
  families (DANCo, FisherS, PH-dim, + the Eckmann-Ruelle ceiling helper; tested
  primitives in `rigor.py`). DANCo's matched-n calibration inverts the high-d MLE
  downward bias — the corrected, quotable full-scale intrinsic dimension is
  **7B ≈ 25, vith16plus ≈ 20, vjepa2 ≈ 13** (battery-certified).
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
  true separated blobs). **Drowned-archipelago family (2026-07-08, on-demand
  `--report-suffix drowned`):** blobs in a 16-d signal subspace + a 7B-spectrum-matched
  nuisance tail (τ = tail/signal variance; real 7B τ≈2.1) — detection frontiers Leiden>8 /
  H0=4 / s07g=4 / HDBSCAN-EOM=2: **certified — the suite sees a true archipelago at the real
  tail mass; the continuum verdict is not a drowning artifact** (EOM alone is marginal there;
  V2 context-only on support-separated blobs). Spectrum: outputs/spectrum_7b_sample_eigs.npy.
  Companion T1 (same date): the battery re-run INSIDE the 32-axis signal subspace
  (`REDUCTION_TAG=axes32`, `_run_axes32_battery.sh`; representation = registered
  axis_scores.parquet verbatim + 1.3% aligned fill — the projectors npz does NOT reproduce
  the registered scores: 16/32 flips, corr 0.94-0.99) — **0/3 instruments read discreteness**
  (H0 ONE component@100%, V2 gap −8.76/0 modes, EOM collapse/91-94% noise) while signal-space
  Leiden K=65 matches native K=116 at AMI 0.59: ridges are in the signal, gaps still absent
  (`outputs/axes32_battery_report.*`). Drowning is closed from both directions.
- `s11b_nuisance_control` — flags/excludes capture-artifact clusters (source/UGC/season).
- `s11c_location_weighted` — frame- vs location-weighted size/coherence/purity robustness.
- `s12b_stl_enrichment` — chance-aware STL enrichment (vs coverage marginal) + AMI.
- `s04_production_recall` — true recall of the production FAISS index vs exact kNN.
- `s21_equivalence_mde` / `s22_bootstrap_ci` / `s23_neff_audit` / `s24_permanova` —
  statistical-bounds extension (pre-registered:
  `config/stats_extension_preregistration.yaml`; outputs `outputs*/stats_ext/`):
  equivalence/MDE floors, spatial-cluster bootstrap CIs (within-7B + all backbone
  pairs), autocorrelation-aware n_eff audit, PERMANOVA variance partition.
  7B verdict: landscape-driven. vjepa2's larger source share is model-intrinsic
  provider sensitivity (s24 source-effect follow-up 2026-06-10: extractor clean,
  within-rendered-trio falsifier, geo-within-google ≈ DINO pooled geo).
- **WS1/WS2/WS3 downstream structure + interpretation layer (2026-06-08, standalone, full-data,
  NOT in `run_pipeline.STEPS`; driven by the `ws12-tier1` unit / `_run_ws12_after_vjepa.sh`, per
  backbone):** `s15_localizability` (per-image geographic-distinctiveness field),
  `s16_gradient_field` (nugget-corrected variogram perceptual-edge field), `s17_admin_units` →
  `s18_global_frame` (rank-r "ruler" + common-mode) → `s19_unit_geometry` (adaptive/nested
  intrinsic-dim per spatial unit; **GPU path `s19_gpu.py`**, validated vs CPU; exploratory h3-r7 extension `s19x_h3r7.py` — webapp local-dimension plate, identity-gated, separate parquet, NOT a registered WS1 output; driver `_run_s19x_r7.sh`), `s20_stl_concordance`
  (STL × representation-scale). Interpretation deliverables: the **32-axis** cross-model **axis
  atlas** (`make_axis_atlas.py` → `outputs/axis_atlas/`; expanded 16→32 on 2026-07-02 — axes 1-16
  reproduce the registered v1 axes exactly, gated by `check_axis_identity.py`; per-axis agreement
  decays 0.98→0.76 and is always reported) and the cross-backbone **persistence atlas**
  (`make_persistence_atlas.py` → `outputs/persistence_atlas/`), feeding the staged generative-VLM
  characterization (`caption_archetypes.py`, `vlm_characterization_spec.md`). The **48-archetype
  AA layer** (`s_archetypes.py`, WS3a): **K=48 is a documented granularity convention, NOT a
  discovery** — the 2026-07-08 sweep (`s_archetypes_ksweep.py` → `outputs/archetypes/k_sweep/`,
  pre-stated kneedle rule on held-out varexp, registered-sample identity cos 1.0) found no natural
  K (knee 0.027≤0.15; varexp smooth 0.15@K8→0.25@K48→0.31@K128), random anchors converge to fitted
  corners at high K (corners aren't special on a continuum), mixtures never purify, vocabulary
  nested across K (cos≈0.99). Don't change K without evidence of that strength (downstream VLM
  names/captions would need a full refresh).
  Detail: `embedding_structure_experiment.md`, `future_work.md` (WS1–WS3).
- **VLM-refresh layer (2026-07-02, `_run_vlm_refresh.sh` driver + `_vlm_refresh_watchdog.sh`,
  marker `VLM_REFRESH_DONE.marker`):** the v1 VLM names were contaminated by capture artifacts
  (forensics: `results_1_audit.md` F10 — axis08 "Abstraction" = corrupt magenta tunnel glitches,
  axis15 "Natural Openness" + axis16− = mis-projected BING sky composites). **`qc_archetype_images.py`**
  is the QC instrument (probe-calibrated glitch/composite/black detectors on the 518 crop +
  an embedding LR artifact field over all 7.2M at precision ≥0.98; thresholds in
  `outputs/qc/qc_thresholds.json`). Contract: **exclusion happens ONLY at sampling and only for
  constructed-extreme kinds** (MCCA/ICA poles, AA archetypes); communities/modes are badged,
  never filtered; whiteouts + dark forests are guarded negatives. `build_archetype_samples.py`
  emits five kinds (32 MCCA poles ×2, 32 ICA poles ×2 from `axes_extra` with skewness
  orientation, 116 communities, 48 AA archetypes from `archetype_mixture_full.npy`, kNN-expanded
  modes translated to the **7b gid frame** via the alignment map) and its `--finalize` sets
  `caption_set`/`stage_b_set`/`qc_flag` — `caption_archetypes.py` and `stage_b_patch.py` filter
  on those columns (absent = legacy behavior). Stage Σ resume is guarded by a
  `samples_fingerprint`; region jsons/captions are regime-bound to the projector width (32).
  On top of the caches: **`pole_terms.py`** distils captions into pole-defining CONCEPTS
  (Fightin'-Words contrastive salience vs the opposite pole, cross-model consensus = min-z over
  both VLMs, MiniLM synonym collapse; lens vocabulary stoplisted + per-part `lens_suspect`) →
  `vlm_characterization/pole_terms.json`; and the QC instrument's **`distortion` /
  `distortion-report`** subcommands measure line-bow (connected-component sagitta/chord +
  edge-vs-center ratio, selftest-certified vs a synthetic barrel). 2026-07-03 verdict: **no
  provider shows a radial reprojection signature** (edge/center ≈0.9 everywhere incl.
  streetview; bing lowest) and no part crosses the lens-suspect bar — measured curvature is
  scene content; record in `outputs/qc/distortion_report.md`.
- **WS3d causal-ablation guard (DELIVERED 2026-07-08 — arm1 20/32 axes SALIENCY_CONFIRMED;
  arm2 69/296 powered concept tests CAUSAL_CONFIRMED, median 0.47σ, specificity 4.1×, 50/125
  poles with ≥1 confirmed concept; verdicts merged into `pole_terms.json` `causal` fields by
  `scripts/one_off/merge_ws3d_causal.py`):**
  `ws3d_causal_ablation.py` (standalone; CLI `plan/probe-concepts/localize/embed/stats/selftest`)
  masks SAM3-localized pole concepts (env `vlm_gemma4`; probe-picked prompt per concept) and
  Stage-B saliency regions, re-embeds through the canonical 7B path (518 crop → L2-normed CLS →
  `(e−mu)@projector`; ICA via `axes_extra` `e@W+b`), and tests the predicted-direction axis shift
  against matched-area random-TRANSLATED-mask controls (Wilcoxon + one BH family; 625
  part-concept + 2,404 region tests; pre-registered ImageNet-mean fill + blur sensitivity;
  outputs `outputs/ws3d/`). Driver `_run_ws3d.sh` (unit `ws3d-causal`, artifact-gated stages,
  one GPU job at a time) was auto-launched by `_ws3d_waiter.sh` (unit `ws3d-waiter`) after the
  bidir chain drained (fired 2026-07-08 02:38; 57,458 forwards; re-runnable — every stage
  artifact-verifies and skips). NOTE both scripts pin `/usr/bin/grep`: the interactive profile wraps
  `grep` with ugrep, whose empty-input `-q/-c` exit semantics differ (functions don't reach
  systemd units, but never rely on bare `grep` in new scripts). Rodewald expert-term request is
  drafted send-ready at `RODEWALD_TERM_REQUEST_DRAFT.md`.
- `s14` consumes these as gates (FDR `q`, nuisance, cross-paradigm) + merges their columns.
- **CANONICAL = DIRECT RAW GRAPH CLUSTERING (2026-06-02 decision).** The gold-standard
  canonical pipeline clusters the **raw embeddings directly, with zero DR** —
  `native4096` (7B) / `native1280` (vith16plus) → kNN → SNN-Jaccard → Leiden. No
  compression, no DR artifacts; the most defensible partition. **PCA tiers
  (128/256/512/1024) and UMAP/PaCMAP are SECONDARY DIAGNOSTIC BASELINES** — used only
  for robustness/comparison (s07f best-config, s07e persistence), never as the canonical.
  Candidate landscape signatures are derived from the **raw** clustering and confirmed by
  persistence across the baselines + all three backbones. **No subset-fitting in any defensible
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
the frozen image embedding only (a Leiden-cluster FiLM conditioning would be admissible
— image-derived — but is not built); geodata/LABES are
location-derived and MUST NOT condition image→location (they'd make the model
represent the sidecars, not the visual field) — they belong to the location→signature
direction / aux targets. **Implemented + TRAINED (through phase-4, 2026-07-06):**
`MDNHead` + `mdn_nll` (continuous Gaussian-mixture density, conditions on z_img only),
wired into `JointModel`/`JointLoss`/`train.py` and `inference.py`
(`image_location_density`, `swiss_density_heatmap`); plus `eval_field.py`, the §6.3
landscape-vs-coverage probe. The §6.3 probe has been **RUN and is GO** on the leak-free
spatial split (the location field beats the coverage prior by **+1.14 nats raw / +2.08
nats trained**), so training proceeded. The field then advanced phase-4 (field recipe,
2026-07-06) → phase-5 (`phase5_arch`, architecture aux, 2026-07-08) → **phase-6
`phase6_structured` (2026-07-09), the served + evaluated model of record**
(`checkpoints/phase6_structured/best_val_nll.pt`; the inference server default). Field
metrics are essentially flat across all three generations (MDN gain +1.66–1.78 nats,
median modal error ~20 km, density calibration cov@90 ~0.69 the standing open item), so
no clustering verdict moves; what phases 5–6 add is the deliberate texture/architecture
channels (below), not field performance. phase-6b/6c (2026-07-09) are in-progress
refinements (learned block weights, λ-ramped + source-residualized adversary), not yet
in the eval deliverables. Tier-C flow matching is the escalation path and is **not**
implemented. A **2026-07-06 audit**
(`bidirectional_model/AUDIT_2026-07-06.md`) fixed a spatially-leaky train/val split (the
default is now a buffered spatial-block split; `--split-mode`), a metric `geo_sigma_m`
kernel, and fp32 heads under bf16 autocast — the earlier within-batch retrieval@1
0.339/0.50 figures were place-recognition leakage (`results_1_audit.md` F11).
**Also implemented — partition-ensemble paradigm (overview.md §6.7; co-association now
TRAINED):** `ensemble.py` distils the many Leiden/HDBSCAN runs into a robustness-weighted
co-association `C[i,j]` (native runs weighted over demoted DR baselines);
`loss.coassociation_contrastive_loss` trains the joint sphere on `C` as a SupCon soft
target (partition-invariant structure, dissolving the arbitrary-K problem) and
`model.StabilityHead` + `loss.stability_target` predict per-image core-vs-boundary
typicality. Both read `z_img` only (leakage-safe), compute B×B within-batch (never N×N),
gated by `--coassoc-weight` / `--stability-head --stability-weight` (weight 0 ⇒ backbone
byte-identical). The canonical native runs are now on disk and the **co-association term
is trained in phase-4** (`coassoc_weight 0.2` over the `native4096` ensemble); the
stability head remains available but was left off. Option 2 (multi-resolution → hyperbolic
hierarchy) is recorded as a possibility, not built. **Texture/architecture (overview.md
§6.8; root specs `texture_architecture_signatures_spec.md`, `texture_channel_design.md`,
status `texture_grounding_summary.md`; the adopted approach is the semantic-subspaces
reframe [[project_semantic_subspaces]]):** vegetation + architecture are established as
*deliberate* signature channels — but as **structured subspaces of the LEARNED joint
sphere, not stapled-on descriptors** (the `z_repr=[z_img;λ·v_arch]` staple-on route and
the direct-appearance `v_texture` crop-and-re-embed descriptor were both REJECTED —
`v_texture` reached only ~1.4% coverage, and F-0 showed the building/veg content is
already inside `z_img`; locate it, don't re-extract). Realized in **phase-6
`structured_sphere` (2026-07-09)**: the 256-d joint sphere is carved into a vegetation
block (dims 0–31), an architecture block (32–79) and a rest block; block heads read ONLY
their slice and predict the veg/arch subspace coords (dense aux), forcing that content
into those dims. The arch block is masked to building-present frames and made
**source-invariant by a gradient-reversal adversary** (the raw arch axis was found to
split by capture source; the adversary strips that so the axis carries regional building
CHARACTER, steerable, not built-ness + camera). phase-5 first trained the ARCH_AXES aux
head (building year / log density@100/250 m / log footprint; 1,595,242 rows; building
year the strongest beyond-geography signal, skill 0.24–0.33); phase-6 subsumes it into
the blocks. Quotable regional result: the arch-style subspace ⊥ vegetation (48-d, 25k
building frames, co-located <1 km excluded) carries strong regional signal —
**canton-lift 3.66×** (`outputs/subspaces/style_geography.md`). Canonical clustering
untouched throughout.

**What is actually built today** is the backbone: a CLIP-style **dual-encoder**
aligning DINOv3 image embeddings with a spatial-context tower on a shared 256-D
sphere (symmetric InfoNCE + optional geo-Gaussian soft targets), plus a switchable
**Map-B** head over the Leiden clusters (`ClusterSoftmaxHead` shipped;
`VMFMixtureHead` optional, μ frozen from medoids). `feature_spec.py` is the single
source of truth for the context-tower input layout. The field is trained through a
checkpoint chain (`phase1/` → `phase2_postF8/` → `phase3_scaled/` → `phase4_field/` →
`phase5_arch/` → `phase6_structured/`); the **model of record is
`phase6_structured/best_val_nll.pt`** (the coords-only forward path,
`coords_only_feature_spec()`). Image→location is coarse *by finding* (honest val
retrieval@1 ~70× chance on the leak-free spatial split; median modal error ~20 km): real
landscape signal at coarse resolution, consistent with a continuous field, not a
geolocator. The webapp Predict view surfaces this directly as the MDN mixture's top
location modes (lon/lat, weight, per-mode σ), PLONK-style. `default_feature_spec()` (geodata + LABES as context covariates)
is **not** the forward path — it conflicts with the §6.4 leakage contract for the
image→location direction. NOTE: the checkpoint numbering `phase1–4` is unrelated to "Phase
A/B/C" in the `overview.md` §6 roadmap — don't conflate. Run smoke tests with
`conda run -n baukultur_vpr pytest bidirectional_model/tests/`.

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

A presentation-grade **atlas** of the continuum finding (see `webapp/README.md`):
6 hash-routed views (Finding narrative · Atlas map · Communities ·
Evidence · Predict · Documents), vanilla JS + deck.gl, hand-rolled SVG charts.
**Dark mode everywhere, all text solid black or solid white Helvetica** (user,
2026-07-09 — supersedes the earlier warm-paper light theme; no webfonts, `--code`
is Helvetica too, not monospace). **Restyled 2026-07-28 to the e-flux.com idiom
(deployed live to Cloudflare Pages, style-only — no content/finding change):**
keep Helvetica (e-flux itself runs Neue Haas Unica→Helvetica) + dark + pure-white
text, but adopt e-flux's language — **sentence case** (removed ALL uppercase), a
strict **two-weight rhythm** (bold 700 heads/labels, regular 400 body),
**un-condensed** type (dropped every `font-stretch`), tight/near-zero tracking, a
**modest** type scale (hero ~52px not ~100px), **flat surfaces + hairline rules**
(no shadows, gradients, paper-grain, rounded chrome, or entrance/marquee/count-up
motion), and **red reduced to one disciplined accent** (active-state markers,
focus, semantic gate/chart colors) — no decorative red (killed the red CTA fill,
kicker tick, highlight underlines, pull-quote/blockquote bars, selection). The
e-flux flatten pass is an appended override block at the end of `style.css`.
Hierarchy now comes from the bold/regular contrast + size, not letter-spacing.
Still no tinted grays, no colored body text (e-flux uses grays + an indigo
`#3c4fe0` accent — both declined to keep the project's pure-white + red contract);
non-text chrome (borders, community/archetype swatches, data-bar fills, chart
marks) keeps its identity-carrying color, since removing those would break the
color-coding the product depends on. The Atlas (2026-07-06 rework) is a **checkbox layer
stack** — any combination of: four field plates with "how it is computed"
cards (the **signature field** (Plate I, 2026-07-08): ALL 32 registered axes at
once — per-axis ~60 m fields, CAPTURE-RESIDUALIZED (build_axis_scores_resid: within-60m-cell FE on source/type/suffix/UGC/month; axis1 within-place R²=0.81 = viewing direction; raw scores stay canonical for single-axis layers), smoothed to ~480 m (σ=8; raw flickers below ~720 m — session noise; σ=5 speckles — thin cells; SIG_MIN_FRAMES=4 kriges single-capture cells (frames pair per capture; 4.1% of support); hue plane AXIS-ANCHORED: axis1(−)→55° orange, axis6(+) CCW, axis10(+) light — registered axes only, landmark anchor REJECTED as editorial input, bare sign rule brittle; plate legend/tooltip/trace cite axes by NUMBER + pole exemplar photos, never names — names would overstate axis definiteness (user 2026-07-08); landmark pins = farthest-point sample of the pre-registered LABES set, verification-only), spatial PCA **fit on ~300 m
observed blocks** (60 m cells over-weight urban road grids) → top-3 geographic
modes → Oklab (mode1→L, modes2+3→hue plane), quantile-stretched through the
block map (global rank-equalize posterizes over kriged/halo ties), kriged holes
drawn with **uncertainty-faded chroma+L by distance-to-data**; variance
spectrum nearly flat ~13/11/10% ⇒ compression measured: rendered-color ρ≈0.62
vs full 32-axis distance; hover = top axes σ, click = full 32-axis profile,
landmark-pinned key disc + loadings from `raster_meta.json::signature`, 32-map
gallery from `axis_maps_small/`. A 3-hand-picked-axes dominant-pole design was
REJECTED — argmax erased 29 axes; never hand-pick axes for Plate I.
**localizability per frame** — 5.93M CH-only points (points.bin v3), the s15
measurement itself, NO interpolation; **rate of change** — observed s16 raster,
NOT kriged; **local dimension** — kriged from 3,333 h3-r7 hexes (+6 r6 fallback) at the MATCHED-n estimator rank90@n=1000 — exploratory `s19x_h3r7.py` battery (GPU, identity-gated vs registered r6: |ΔPR|≤1e-6, rank90 corr 0.995; floor n≥1000 = a registered ladder rung; separate artifact `ws1_unit_geometry_r7.parquet`, registered parquet untouched)), mosaics,
the **116 communities / 48 archetypes as individually toggleable point layers**
(filter/all/none/solo; CPU-built typed-array subsets), and the 32 axes + 32
*named* ICA rasters. Kriging (ONLY gradient + dimension, per user scope):
`prepare_data._krige_fill` (local OK, exponential variogram, kNN) +
`_adaptive_defacet` (bandwidth ∝ distance-to-data — fixed-σ smoothing left
tessellation artifacts). `points.bin` is **v3** (trailing
u8s = dominant archetype, localizability quantile). **Swiss-border occlusion
is a contract on EVERY map payload** (user, 2026-07-06): rasters alpha-masked
+ points/manifold-sample/trace-grid filtered to inside-CH at build time
(`_ch_geom`); the scrape margin has cross-border frames that must never
render (refilter driver: `webapp/_run_ch_refilter.sh`). The framing
question everywhere is "What is the visual structure of the Swiss landscape?";
Documents carries 8 living docs. `serve.py` is a **threaded** static server
(port 8765 — must stay threaded or keep-alive connections stall page loads);
`prepare_data.py` turns `graph_pipeline/outputs/` into compact
JSON/binary/raster payloads in `webapp/data/` (refresh driver:
`webapp/_run_data_refresh.sh` via systemd-run, logs → `webapp/data_refresh.log`);
`prepare_extras.py` (cache-only, light) adds the photo galleries
(community/axis-pole/archetype thumbs from the 10,039-image archetype cache) and
the evidence bundle. `inference_server.py` is a FastAPI service (port 8766) that
loads DINOv3 + the current checkpoint of record (default `phase6_structured`; `BIDIR_CHECKPOINT`/`--checkpoint` override) and serves `POST /predict`. Predict is LOCATION-FIRST (user 2026-07-09): the PRIMARY output is `modes` — the MDN mixture's top modes as (lon, lat, weight, sigma_km), computed via the normalized→LV95 affine fitted from the field grid + pyproj→WGS84; the UI draws ranked mode markers + per-mode 1σ rings with auto-fit, and shows NO community bars. The dense p(location|image) raster was REMOVED from the UI (looked bad) until its rendering is properly tooled — the server keeps the grid weights behind `?field=1`. Conventions:
VLM axis names read "+pole vs −pole"; diverging maps render warm = + pole. deck
9.0.34 pitfall: accessor-object ScatterplotLayers can break an OrthographicView
deck — use binary attributes.

## Enrichment sidecars

- **BAFU LABES v2** (`labes_enrich.py`, `labes_joins.py`): 36 socio-environmental
  indicators joined per manifest row → `labes_enriched.parquet`. Verify each
  published indicator against its official BAFU methodology before shipping.
- **Geodata** (`geodata_enrich_v2.py`): exact geometric distance (STRtree, not
  centroids) from each point to roads/rail/water/buildings (TLM3D/GWR).
