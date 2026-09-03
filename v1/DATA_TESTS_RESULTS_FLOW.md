> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Swiss Landscape Signatures — Data → Tests → Results (flow map)

A computational typology of Switzerland from **7,215,142** Mapillary street-level frames. Three visual backbones (a *comparison axis*, not three studies) are embedded, L2-normalized, and fed **raw (zero-DR)** through kNN → SNN-Jaccard graph → Leiden. On that canonical substrate, eight families of tests ask one question — *is the visual landscape an archipelago of discrete types, or one connected gradient?* — cross-checked on all three backbones. **Headline the whole flow supports: a CONTINUUM (modes within a gradient), representation-general.** Leiden identifies visual-embedding communities; communities stable across the robustness checks and recovered by the other paradigms are treated as **candidate landscape signatures** — of which ≈0 survive as *robustly discrete* (a threshold-dependent count, not a measurement). The gates converge at **s14**, which stamps the `candidate_signature_flag`.

> **Node-ID convention (for the graphic):** every module is keyed by its bare basename — `s06_leiden`, `s02_normalize`, `extract_7b` — used identically in §0, §2 and §4. The human gloss ("Leiden — anchor") is a node subtitle, not the ID. **Each module lives in exactly ONE lane (its most-defining use); every re-use is a dashed edge, never a second box.**

---

## 0. The flow at a glance

*(Columns are three independent stacks — DATA has 7 stages, TESTS has 8 lanes, RESULTS has 8 findings — **rows do NOT correspond.** The real spine is the "Main hand-offs" line below; true test→result provenance is the `⟵ 2.X` arrows in §3.)*

| DATA PREPARATION | TESTS (8 lanes) | RESULTS |
|---|---|---|
| Scrape → 3 extractors (`native4096` / `native1280` / `native1664`) | **2.A** Clustering paradigms (co-equal) + comparators | **R1** CONTINUUM, not archipelago |
| `s01_manifest` → `s02_normalize` L2 memmap (**CANONICAL raw**) | **2.B** Clusterability / continuum-vs-archipelago | **R2** Intrinsic dim ~25 / ~20 / ~13 |
| geodata + LABES + nuisance sidecars (location-derived) | **2.C** Robustness & stability (+ REQUIRED gate) | **R3** Representation-general |
| F8 row-map + `META_ALIGNMENT_REPAIRED.marker` (validity gate) | **2.D** Cross-representation / cross-backbone | **R4** ≈0 robustly-discrete (curve) |
| `s03/s03b/s03c` PCA/UMAP/PaCMAP (**DIAGNOSTIC only**) | **2.E** Spatial coherence, external typology & gates | **R5** Real geographic structure |
| `s04_faiss_knn` → `s05_graph` SNN-Jaccard | **2.F** Statistical bounds (`s21`–`s24`) | **R6** Statistical certainty |
| → normed memmap · kNN arrays · graphs · sidecars · alignment map | **2.G** Known-answer instrument certification | **R7** Interpretation layer (WS3) |
| | **2.H** Structure & interpretation (WS1/WS2/WS3/WS4) — *post-verdict* | **R8** Bidirectional field (GO) |

**Main hand-offs:**
`s02 memmap (raw) → s04_faiss_knn → s05_graph (SNN-Jaccard) → s06_leiden` (canonical) · `s04/s05 → all paradigms + instruments` · **gates** `s07h + s13 + s11b → s14` (candidate flag) · `s14 + WS layers → RESULTS / webapp / bidirectional model`.

---

## 1. DATA PREPARATION (the substrate every test consumes)

**Non-negotiables:** CANONICAL = the raw native tag (**native4096** 7B / **native1280** ViT-H / **native1664** V-JEPA2) = the `s02` L2-normed memmap read directly, **zero DR** → `s04` kNN → `s05` SNN-Jaccard → Leiden. PCA/UMAP/PaCMAP are secondary diagnostic baselines, never promoted. Three backbones = one comparison axis, variant-isolated dirs (`outputs` / `outputs_vith16plus` / `outputs_vjepa2`), all driven by `config.py`. Full-data 7.2M on the canonical path; no subsampling.

### 1.1 Ingestion & embedding extraction (3 backbones)
| Module | Input → Output |
|---|---|
| `scripts/archive_ingestion` (scrape_missing / reconstruct_shards) | Mapillary API → `.tar` WebDataset shards (7,215,142 CH frames, LV95-normed coords) |
| `extract_7b` | shards → `training_data_7b/*.pt` (bf16 emb[N,**4096**], DINOv3 ViT-7B16 self-distill) |
| `extract_vith` | shards → `training_data_vith16plus/*.pt` (emb[N,**1280**] + sample_keys + image_type = exact-join hub) |
| `extract_vjepa` | shards + frozen `vjepa2_1_vitG_384_encoder.pt` → `training_data_vjepa2/*.pt` (emb[N,**1664**], native image path; a **different representation FAMILY**) |
| `mapillary_census` · `coverage_gap` *(asides — not pipeline inputs)* | z14 tiles + TLM3D cuts → offroad census (2026-07-10: 18.19M CH images, 17.44M not-yet-ingested); `coverage_gap` = Stage-0 strata-skew map (from s14 master) targeting the non-road harvest |

### 1.2 Manifest, coordinates & normalization
| Module | Input → Output |
|---|---|
| `s01_manifest` | `training_data_{variant}/*.pt` → `manifest.parquet` (image_id, global_index, LV95 E/N, shard loc, quality flags; **7,215,142 rows**) |
| `s02_normalize` | `*.pt` bf16 → `embeddings_normed.mmap` (N×dim, float16, L2-normed) — **THE canonical raw representation** (cosine ≡ Euclidean) |

### 1.3 Enrichment sidecars (location-derived — targets/covariates, NOT image-condition)
| Module | Input → Output |
|---|---|
| `geodata_enrich_v2` (+ `fix_terrain_srtm`) | manifest coords + TLM3D/GWR → `geodata_enriched.parquet` (~35 cols; STRtree exact-geometry distances to roads/rail/water/buildings/settlements/terrain; `fix_terrain_srtm` patches missing terrain via Copernicus DEM 30 m) |
| `labes_enrich` (+ `labes_validation`) | manifest coords + BAFU LABES v2 → `labes/labes_enriched.parquet` (global_index + **36** indicators); `labes_validation` = per-indicator vs-BAFU-methodology QC (national/biogeoregion means) — **sidecars are validated before any test consumes them** |

### 1.4 Cross-variant alignment (F8 validity contract — **gate on validity**)
Positional `image_id` is **not** a cross-variant key (extractors wrote different row orders). All cross-variant work translates through the row map; all sidecar/meta use is gated by the marker.
| Module | Input → Output |
|---|---|
| `build_cross_variant_rowmap` | 3× `*.pt` coords/keys → `cross_variant_alignment.parquet` (exact-coords within-shard permutation; hub = vith16plus; `confident` rows only) |
| `repair_meta_alignment` | alignment + manifest meta + sidecars → **`META_ALIGNMENT_REPAIRED.marker`** + repaired meta/nuisance cols. **Fixes 3 misalignment layers; corrected cross-backbone Leiden AMI 0.0507 → 0.6838; "backbone-specific clusters" WITHDRAWN** |
| `project_sidecars_vjepa2` | vith sidecars + (embedding_file, sample_key, image_type) → `outputs_vjepa2/*.parquet` (projected by exact key join, not recomputed) |

### 1.5 Representations: canonical raw + diagnostic DR baselines
| Module | Input → Output | Status |
|---|---|---|
| `s03_pca` | normed memmap → `pca_{128,256,512}.mmap` + preservation report | Diagnostic baseline only (REF_PCA=256 = legacy anchor) |
| `s03b_nonlinear_dr` | normed memmap (full-data, raw) → `umap{d}` / `pacmap{d}` | Diagnostic / viz; no subset-fitting; never canonical |
| `s03c_pca_extra` | normed memmap → `pca_1024.mmap` | Diagnostic (REDUCTION_TAG=pca1024) |
| `s10_umap_viz` | normed memmap → UMAP layouts | **Visualization only — never treated as clusters; EXCLUDED from the canonical rigor finish** |

### 1.6 Neighbor substrate
| Module | Input → Output | Note |
|---|---|---|
| `s04_faiss_knn` | active tag memmap (native canonical, or DR) → `neighbors_k{50,100,200}_{tag}.npy` + distances + recall CSV | GPU FAISS IVFFlat cosine; auto-shards native4096 (**~59 GB fp16**, exceeds 32 GB VRAM) |
| `s04_production_recall` *(audit → 2.G)* | saved neighbors + base memmap → `faiss_production_recall.csv` | **pca512: recall@100 0.988 / @50 0.979 / @10 0.898** → approx-kNN error does not corrupt the graph |
| `s05_graph` | neighbors + distances → `graph_{symmetric,mutual,snn_jaccard,mutual_snn_jaccard}_k{k}_{tag}.npz` | Numba SNN-Jaccard; `snn_jaccard` = REF_GRAPH; weak edges pruned < J 0.08. **This is the object Leiden clusters.** |
| `config.py` *(single source of truth)* | LANDSCAPE_VARIANT + REDUCTION_TAG env | variant dirs, tag resolution, reference grid **REF_K=100 / REF_GRAPH=snn_jaccard / REF_RES=1.0 / REF_SEED=0** |

**Artifacts handed to TESTS:** `embeddings_normed.mmap` (raw native) · `neighbors_k*_{tag}.npy` + distances · `graph_snn_jaccard_k100_{tag}.npz` · `manifest / geodata_enriched / labes_enriched.parquet` · `cross_variant_alignment.parquet` + `META_ALIGNMENT_REPAIRED.marker`.

---

## 2. TESTS

Reference config throughout: `REF_K=100, REF_GRAPH=snn_jaccard, REF_RES=1.0, REF_SEED=0`. Every node reports the triple **7B / ViT-H / V-JEPA2**. All statistical primitives (FDR, empirical/GPD p-values, TwoNN, vMF/Gaussian EM, H0-from-MST, gap statistic) come from the unit-tested `rigor.py` (certified in 2.G).

### 2.A Clustering paradigms (co-equal discovery) + comparators
*Asks:* recover structure with genuinely different inductive biases. **Disagreements are findings, not noise.** The three **co-equal discovery paradigms** are `s06_leiden` (graph), `s09_hdbscan` (density) and `s09c_soft_mixture` (probabilistic). Leiden is the reported/interpreted anchor but is **not privileged as a test**. FINCH is a tuning-free hierarchy *comparator*; spherical k-means exists only as a *null diagnostic inside `s07h`* (no standalone step).

| Module | Consumes | Produces | Verdict / yields |
|---|---|---|---|
| `s06_leiden` (+leiden_parallel, GPU cuGraph) — *anchor (graph)* | s05 snn_jaccard graph, s04 kNN, native tag | `leiden_<tag>_k<k>_<type>_res<res>_seed<seed>.npy` | **116 / 103 / 113 communities** at REF; modularity 0.937/0.929/0.952; seed-ARI 0.80/0.82/0.87; 0 singletons — a stable partition **OF** a continuum (anchors, not kinds) |
| `s09_hdbscan` (+s09_gpu_mst, cuGraph) — *density* | s04 kNN (k=200), GPU MR-MST | `hdbscan_pointwise_labels.parquet`, noise summary, vs-Leiden contingency | EOM collapses to ~2 mega-clusters at every mcs; leaf noise **94–98%**; leaf modes agree w/ fine Leiden (ARI 0.85, NMI 0.95). EOM collapse = continuum chaining |
| `s09b_aux_comparators` — *hierarchy (FINCH), comparator* | s04 first-neighbor kNN, ref Leiden | `finch_labels.parquet`, vs-Leiden | Moderate agreement at mid levels — tuning-free corroboration that mid-scale grouping is real |
| `s09c_soft_mixture` — *probabilistic* | raw native memmap (streamed), K_ref | `softmix_pointwise/summary/contingency_<tag>` | ARI 0.12–0.25, NMI 0.49–0.55; RAW ambiguity ~0% is a high-D concentration **artifact** (F4) → calibrated (T=0.1) **~89–98% ambiguous** — nearly every point in a transition zone (the only paradigm that *represents* transitions) |

*Support/derivation (not a paradigm):* `s08_medoids` extracts the canonical medoid image + member samples per Leiden community → feeds s14, webapp, VLM samples.

### 2.B Clusterability / continuum-vs-archipelago instruments
*Asks:* before defending discrete types, mathematically-independent full-data (never subsampled) tests of islands-vs-gradient, plus the honest intrinsic dimension. *(Every instrument here is certified on known answers in 2.G.)*

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s07i_persistent_homology` *(runs BEFORE s07g)* | s04 k=200 kNN, GPU single-linkage MST | `persistent_homology_<tag>.json` | H0: one giant component = **99.993%** of points; bridge-corrected gap-ratio **0.032 / 0.043 / 0.182** ≪ 1 → one connected continuum (was 21.76 pre-bridge, F1) |
| `s07g_clusterability` *(aggregator, does not cluster)* | s04 1st/2nd-NN dists, ref Leiden, s09 EOM, s07i verdict | `clusterability_report.json` | **CONTINUUM ×3.** Dip **0.0053 / 0.0039 / 0.0017** ≪ 0.01; **V2 density-mode gap = 0 persistent modes** (−12.49 / −14.31 / −15.61); EOM collapse + 94–98% leaf noise |
| `s07j_id_crosscheck` | s04 distances, PCA spectrum | `intrinsic_dim_crosscheck_<tag>.json` | LB (gated) + TwoNN in prefix-masked vs dedup-collapsed conventions; TwoNN dedup ~12.4/13.9 reported as **upper indication only** (+40–50% hot; pinned at E-R ceiling) |
| `s07m_id_extra` *(bias-robust)* | raw emb (≤~20k pools) | `id_extra_<tag>.json` | DANCo+FisherS+PH-dim consensus **~25 / ~20 / ~13** (24.6/20.1/12.3), battery-certified, n-sweep-converged — a ~2× upward correction of the saturated neighbour-MLE ⇒ **more** continuous DOF = a **stronger** continuum |

*(The robustness wrapper `s07k_sensitivity` (2.C) re-runs the s07g/s07i verdict over the full setting cross-product.)*

### 2.C Robustness & stability (+ the REQUIRED candidate gate)
*Asks:* does the reported Leiden partition survive every knob (seed/k/graph/res), every DR representation, and the full parameter cross-product — or is it a fragile gradient-slice? Includes the **REQUIRED** s14 gate `s07h`.

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s07_stability` | ref + perturbation-grid Leiden (seed 1–4, k 50/200, graph mutual/mutual_snn, res 0.25–4.0) | `stability_summary.parquet/.md` | Seed-stable (ARI 0.80/0.82/0.87) but **k-/graph-sensitive** (median k~0.59, graph~0.45) — stable partition of a continuum |
| `s07b_cluster_confidence` | ref + grid Leiden, bidirectional stability | `cluster_confidence.parquet` | Per-community seed/k/graph/res + bidir confidence → **s14 gate input** |
| `s07c_dr_comparison` | ref-config Leiden per reduction tag | `dr_method_comparison.csv` | DR agreement is diagnostic only; **no DR promoted** |
| `s07f_config_benchmark` | Leiden metadata, s03/s03b preservation, s12b enrichment, seed-ARI | `config_benchmark_scoreboard.csv`, **`canonical_config.json`** | Non-linear (UMAP/PaCMAP) topological gain **NEGATIVE**; raw native wins — canonical = a **support result**, not a crowned DR |
| `s07k_sensitivity` | s07j, hdbscan noise, Leiden meta, cached MR-MSTs (ms 0/25/50/99), s07i, s07g rules | `tooling_sensitivity_{tag}.json/.md` | **0 "archipelago" across all 168–210 combos/backbone** — DINOv3 **175/210** continuum (rest indeterminate only at most-aggressive small-k), V-JEPA2 unanimous **168/168**; H0 continuum across ALL single-linkage ms (answers chaining objection); **split EOM 0–82% from leaf 94–98% — never quote the blended mean** |
| `s07h_cross_paradigm` — **REQUIRED s14 gate** | ref Leiden, full-data HDBSCAN (all settings), vMF responsibilities (7.2M), matched-Gaussian k-means null | `cross_paradigm_support.parquet` (density_recovered, modally_separated, cross_paradigm_pass) | density-recovered **12/15/40**; modally-separated **6/10/1**; joint **gate-pass 3/5/1** at the operating point. This is the s07h gate (upstream of s14); after the full s14 AND (incl. s13 BH-FDR) the hard `candidate_signature_flag` = **0/0/0**. The internal k-means-vs-null control guards against Voronoi cuts of a continuum. **THRESHOLD-DEPENDENT** (passers slide 54→3 vs ρ, 8→0 vs T) — "report the curve, not the integer" ⇒ continuum |

### 2.D Cross-representation / cross-backbone concordance
*Asks:* is the structure a property of the Swiss landscape (representation-general) rather than one model's quirk? Compares manifold **shape**, community **persistence** and **candidate correspondence** across the comparison axis (incl. the cross-family V-JEPA2).

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s07e_cross_method_consensus` | ref Leiden across variants × DR tags, HDBSCAN (s09), soft-mix argmax (s09c), alignment (confident) | `cross_method_consensus.parquet` + per-axis AMI sidecar | Per-axis co-association + chance-corrected AMI over 15 labelings; structure persists across representations **and** paradigms; degenerate EOM/leaf labelings excluded from the headline (F5) |
| `s07l_geometry_concordance` | raw emb of 2 backbones, s04 kNN, alignment, within-model DR ceilings | `geometry_concordance_{A}_vs_{B}.json/.md` + knn_jaccard.npy | **7B↔ViT-H:** CKA **0.899**, SVCCA@32 **0.968**→@256 0.695, Procrustes m2 0.258, dist-Spearman **0.909**, kNN-J@100 0.309; partition **AMI 0.6838 / ARI 0.5121** vs seed ceiling ~0.889/0.903. **Cross-FAMILY 7B↔V-JEPA2:** CKA ~0.47, kNN-J@100 ~0.09, AMI ~0.53 **BUT SVCCA@32 ~0.90**. Verdict: **geometry HIGH + partition LOW ⇒ shared continuum, cuts arbitrary** |
| `candidate_correspondence` | 2× manifests, alignment (confident), ref Leiden, s14 candidate flags | `candidate_correspondence_7b_vith.json` | Corrects the withdrawn "c110 vs c97 J 0.000" (scrambled join). **7B candidate c110 ↔ ViT-H c93 at Jaccard 0.958** (legacy scrambled 0.124); mean best-match Jaccard **0.470 / 0.503** → the candidate region is real; only its discreteness flag is threshold-dependent |
| `make_persistence_atlas` | 3× ref Leiden, alignment, s07e, STL/s07b/s07h/s11b/LABES | `persistence_atlas/atlas.{md,parquet}` + maps | **13 STRONG (J≥0.5 both ways) + 23 MODERATE (J≥0.3)** of 116 survive across both other backbones — a minority are robustly-reproducible regions of the continuum (nuisance ones badged, not dropped). *(Also feeds VLM naming — see 2.H WS3.)* |

### 2.E Spatial coherence, external typology & candidate gates
*Asks:* is a community geographically coherent, aligned with the expert typology above chance, free of capture-nuisance, and robust to co-located near-duplicates? Contains two of the three hard s14 gates (`s11b`, `s13`).
*(The continuous per-location WS2 fields `s15`/`s16` and the WS1 concordance `s20` provide additional spatial evidence — their home lane is 2.H.)*

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s11_spatial` | ref Leiden, manifest coords, geodata | `cluster_spatial_validation.parquet` | Coherent above the spatial null (sampled ≤1000 pts; no all-pairs) → feeds s13 permutation p |
| `s11b_nuisance_control` — **s14 gate** | ref Leiden, nuisance fields, `META_ALIGNMENT_REPAIRED.marker` | `cluster_nuisance_control.parquet` | AMI(cluster, nuisance) **≈ 0.001; 0 flagged** → signatures are not capture artifacts (re-established post-F8) |
| `s11c_location_weighted` | ref Leiden, pano_id / 50 m cell, s12 STL join | `cluster_location_weighted.parquet` | Location/frame coherence ratio **≈1.02**; STL purity unchanged → not capture-density artifacts (collapses ~14% co-located dups) |
| `s12_external` | manifest coords, STL shapefiles (39 types), ref Leiden | `external_validation_summary.csv` + point-level STL join | kNN STL-purity **0.42 / 0.40 / 0.34** — needs the chance baseline from s12b |
| `s12b_stl_enrichment` | s12 STL join | `stl_enrichment_summary.parquet` (enrichment, binom_q BH-FDR, AMI) | cluster↔STL **AMI 0.148 / 0.151 / 0.082** vs null ~0.04 → tracks the expert typology far above chance; DINOv3 strongest |
| `s13_negative_controls` — **active FDR gate** | ref Leiden, s11 spatial + geodata scores | `negative_control_pvalues.parquet` (empirical p + BH q) | 100 spatially-matched permutations → **nc_q ≤ 0.05 for 40/116, 41/103, 36/113** → many communities spatially non-random (but non-randomness ≠ discrete) |

### 2.F Statistical bounds (pre-registered `s21`–`s24`, `stats_ext/`)
*Asks:* with 7.2M spatially-autocorrelated frames, quantify independent information, put spatially-honest CIs on every headline, decompose landscape-vs-nuisance variance, and bound hidden discrete structure. Pre-reg: `config/stats_extension_preregistration.yaml`.

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s21_equivalence_mde` | synthetic overlap-sweep (K=8, D=64), real continuum verdicts | equivalence-MDE bracket | Full-suite detection bracket **[7.9, 14.1] noise-sd** (H0 alone [4.7,7.9]) → any comparable discrete structure would be **≥~14×** less separated than detectable (scope: equal-mass isotropic) |
| `s22_bootstrap_ci` | Leiden↔STL, alignment (confident), geometry metrics | block-bootstrap 95% CIs (10/50 km cells) | STL-AMI 0.148 [0.145,0.166] (7B) / 0.151 [0.147,0.167] (ViT-H); cross-backbone AMI 0.684 **[0.681,0.692]**; ceiling-minus-cross gaps **all exclude 0** → conclusions stable under spatial resampling |
| `s23_neff_audit` | s18 top-c_G components, coords, s15 field | Moran's I + variogram + n_eff | Moran's I 0.22–0.72 (all p=0.01); AR(1) n_eff ~1.2–4.6M, but long-range (62–119 km) collapses to **~16–23 effective blocks** → dozens of regions for long-range claims |
| `s24_permanova` | raw emb (~8k strat sample ×5), geography + capture factors | PERMANOVA R² partition | **DINOv3 LANDSCAPE-DRIVEN 5/5** (7B geo 0.068 > source 0.049; ViT-H geo 0.082 > 0.055). **V-JEPA2 INVERTED source 0.231 ≈ 5× geo 0.043 (0/5)** — model-intrinsic provider sensitivity, geo still p=0.001; **continuum SHAPE unaffected** |

### 2.G Known-answer instrument certification
*Asks:* every verdict tool must first read a **known** answer correctly on synthetic ground truth, its primitives must be unit-tested, and the approximate kNN under the whole graph must be faithful. A tool that misreads a known answer is disqualified. **Certifies the instruments in 2.B / 2.C / 2.F.**

| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `synthetic_validation` | synthetic datasets (blobs/continuum/idim/overlap/bridged + drowned-archipelago + axes32) run through the REAL steps (`LANDSCAPE_VARIANT=synthetic`, CPU) | `outputs_synthetic/*` + `GAP_BATTERY_CERTIFIED.marker` | Suite **21/0** (+28/0 tooling); **V1 concentration-gap RETIRED → V2 mode-persistence CERTIFIED** (n_modes≈2 on humps, quiet on continuum); **drowning closed both ways** — T2 planted archipelago detected at real τ≈2.1 (Leiden to τ>8); T1 axes32: 0/3 fire, H0 MORE connected, Leiden AMI 0.59 |
| `rigor` + `tests/test_rigor` | — (unit tests) | pytest pass | Unit-tested statistical core — FDR, empirical/GPD p-values, enrichment, TwoNN, vMF/Gaussian EM, H0-from-MST, gap statistic — reused by s07g/h/i/j/m, s09c, s12b, s13, s21–s24 (WS4 has its own `bidirectional_model/tests/` smoke suite) |
| `s04_production_recall` | saved production neighbors, base emb | `faiss_production_recall.csv` | Target **~0.99 recall@100** → the approximate kNN under the entire graph is faithful to exact neighbours |

### 2.H Structure & interpretation layer (WS1 scale · WS2 fields · WS3 semantics · WS4 field model)
> **POST-VERDICT lane — characterization + downstream deliverable, NOT continuum-vs-archipelago tests.** Having settled **that** it is a continuum, this lane characterizes **what** varies along it and builds the learned queryable field. The genuinely test-like corroborations here are `s19` (nesting REJECTED — the mechanistic complement of continuum-not-archipelago), `s20` (STL×scale) and `ws3d_causal_ablation` (causal name gate); WS3c naming and WS4 field flow to R7/R8 as *characterization*, not tests. *(In the graphic, color 2.H differently from 2.A–2.G: violet for WS1–WS3, gray for WS4.)*
> All WS steps standalone (not in `run_pipeline.STEPS`), per-backbone, raw native tags, canonical clustering untouched. Cross-variant work goes through `cross_variant_alignment.parquet` (confident rows); **s19 is GPU-only.**

**WS2 — continuous per-location fields (home lane; pointered from 2.E)**
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s15_localizability` | s04 raw kNN, s07j masks, coords, marker | `localizability_per_image/grid.parquet` | Per-image inverse geographic dispersion of appearance-neighbours = *distinctiveness as a field* (vs coverage-matched null). Frac significant **0.88/0.87/0.79**; cross-backbone grid Spearman **0.973** (DINOv3), 0.78/0.77 cross-family. Doubles as the model-free coverage gate for WS4 (feeds phase-4 spread↔loc = **−0.43**) |
| `s16_gradient_field` | **raw emb (tile+halo, s02 memmap)**, coords, pano_id nugget | edge-field raster (~2,930–2,971 cells) | Above-nugget variogram slope = *local rate of manifold change* = perceptual edges. Nugget 0.81/0.80/0.57; edge-grid Spearman **0.914** (DINOv3); edges coincide with STL boundaries ≈2.4–2.7× chance |

**WS1 — scale geometry & nested intrinsic dimensionality**
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `s17_admin_units` | geodata (canton/muni), H3 r4–r7, ref Leiden | `ws1_units.parquet` (containment ladder) | — |
| `s18_global_frame` | raw emb (uniform sample) | `ws1_global_frame_{tag}.npz` (rank-r ruler + common mode) | Common-mode variance **25/32/53%** |
| `s19_unit_geometry` (+GPU `s19_gpu`, gated by `validate_s19_gpu`) | units, frame, emb, TwoNN | `ws1_unit_geometry.parquet`, `ws1_nesting.parquet` | **H1 (adaptive dim) SUPPORTED** — ID shrinks canton **~21 → muni ~11**, dispersion 2–4× shuffle null. **H2 (nesting) REJECTED** — frames **ROTATE not nest** (shared dims 0, angles ~20–38°, z −50/−55/−78) — the mechanistic complement of continuum-not-archipelago. `validate_s19_gpu` = PASS/FAIL GPU-vs-CPU equivalence gate (dim(R) exact, spectra/TwoNN/Grassmann within tol) |
| `s19x_h3r7` *(exploratory)* | frame, emb, h3-r7 (n≥1000) | `ws1_unit_geometry_r7.parquet` (separate) | Webapp local-dim plate; identity-gated vs r6 (|ΔPR|≤1e-6, corr 0.995); **not a registered WS1 output** |
| `s20_stl_concordance` *(test-like)* | Leiden all tags, s18, s16, s15, STL | AMI-vs-DR-scale curve, η²(r) spectrum, edge-vs-boundary | STL separability η²(r) peaks at low rank r2–r4 ≈ **0.21**; perceptual edges vs STL boundaries lift **2.44 / 2.38 / 2.66×** chance; STL vindicated **as a projection** of the dominant low-rank gradient; **no scale/DR promoted** |

**WS3a/b — native structure extraction (language-free)**
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `make_axis_atlas` | 3× whitened top-128 PCA, alignment, `check_axis_identity` | `axis_atlas/` (axes.json, `axis_scores.parquet` 7.1M×32, projectors, maps) | MAXVAR multi-set CCA → **32 shared embedding-intrinsic axes**; axes 1–16 reproduce v1 exactly (corr +1.0); per-axis agreement **0.98→0.76**; axes 11–16 ρ≤0.13 vs every covariate (no leakage) |
| `s_axes_extra` *(7B-only, model-specific)* | raw native4096 (whitened uniform sample) | `axes_extra/` (32 FastICA axes + projectors `W,b` + rasters) | **32 model-specific ICA axes** (`e@W+b`) — a finer, lower-confidence lens beyond the shared 32; supplies the **32 ICA poles** to VLM naming + the **32 named ICA rasters** to the webapp |
| `make_persistence_atlas` *(home lane 2.D)* | 3× Leiden, alignment, gates | `persistence_atlas/` | **13 STRONG + 23 MODERATE** reproducible regions (feeds naming) |
| `s_archetypes` | raw native4096 (fit sample) | `archetypes.npz`, `archetype_mixture_full.npy` (48-d convex mixture/image) | **48 archetypes** (convex-hull poles, every image a mixture) — the honest continuum analog of clustering; **not promoted as clusters** |
| `s_archetypes_ksweep` | archetypes fit_index, held-out n=5,734 | `archetypes/k_sweep/report.json` | **NO natural K** (knee 0.027 ≤ 0.15; varexp smooth 0.15→0.31 K8→K128; random anchors converge; vocabulary nested cos≈0.99) → K=48 is a **convention**, continuum-consistent |
| `s_local_neighbors` *(finest per-place view)* | s04 raw kNN (native4096), coords | per-place nearest-visual-neighbor artifact (webapp) | Describes a place by its actual nearest images + their geographic near/far — the finest fully-continuum view global axes wash out |

**WS3c — VLM language naming (label, not definition)**
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `build_archetype_samples` | axis_scores, s_axes_extra ICA poles, 48 archetypes, 116 medoids, 8 gap mode-roots, qc | `archetype_samples.parquet` (5 kinds → 300 parts; sets caption_set/stage_b_set/qc_flag) | — |
| `extract_archetype_images` *(prep artifact — 4 consumers)* | gid → (embedding_file→tar, sample_key, image_type) | `archetype_images/<gid>.jpg` (+ pair) | Corrected tar/.pt resolver (row-index scheme gave 100% WRONG images); lat/lon-verified crops feed `qc` / `caption_archetypes` / `stage_b_patch` / `ws3d` |
| `qc_archetype_images` | 518-crops, 7.2M artifact LR field | `qc_thresholds.json`, badges, `distortion_report.md` | Strips the **F10** capture-artifact contamination (glitch/composite frames that drove v1 axis08/15/16− names); **no radial-reprojection lens signature** (edge/center ≈0.9) |
| `caption_archetypes` | samples, cached crops, `vlm_gemma4` (Qwen3.5 + Gemma-4-E4B) | Stage A caption cache + Stage-B region captions | 300 parts; **109,441 good captions** (Gemma 98.0% / Qwen 93.7%); **136,215 region captions** (captioning stage_b_patch regions); cross-model agreement **0.430** |
| `stage_b_patch` *(Mechanism B)* | cached crops, per-backbone patch features (GPU, one card at a time) → CPU consensus | `archetype_patch_features/<variant>/*.npz` + **2,404 cross-backbone saliency regions** | Per-backbone patch tokens + attention saliency → common-grid consensus (representation-general); its regions are captioned by `caption_archetypes` and consumed by `ws3d` |
| `pole_terms` | caption caches | `vlm_characterization/pole_terms.json` (287/300) | Pole-defining CONCEPTS via Fightin'-Words contrastive salience + cross-model min-z + MiniLM collapse — the vocabulary WS3d then causally tests |

**WS3d — causal validation gate (the guard on every name)**
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `ws3d_causal_ablation` (→ `merge_ws3d_causal`) | pole_terms, QC-passed members, stage_b_patch saliency regions (2,404), SAM3, frozen canonical 7B path | `ws3d/ws3d_report.md` + causal fields merged into pole_terms.json | Mask concept → re-embed → test predicted axis shift vs matched-area random-translated control (Wilcoxon, one BH family). **Arm1: 20/32 axes SALIENCY_CONFIRMED. Arm2: 69/296 powered concepts CAUSAL_CONFIRMED** (median 0.47σ, specificity 4.1×); 50/125 poles ≥1 confirmed; 227 descriptive-not-causal (57,458 forwards) |

**WS4 — bidirectional model (learned, queryable continuous field)**
Continuous-first on frozen raw embeddings; **leakage contract:** image→location conditions on `z_img` only; geodata/LABES/floristic are targets, never conditioners.
| Module | Consumes | Produces | Verdict |
|---|---|---|---|
| `ensemble` | many native Leiden/HDBSCAN runs (weighted over DR) | co-association `C[i,j]` SupCon target | Trained in phase-4 (coassoc_weight 0.2 over native4096); weight 0 ⇒ backbone byte-identical |
| `model` + `train` | frozen 4096-D z_img, `coords_only_feature_spec` (Fourier LV95), coassoc, WS2/WS1 terms | `checkpoints/phase1…phase6_structured/best_val_nll.pt` | Model of record **phase6_structured**; image→location coarse **by finding** (honest val retrieval@1 ~70× chance on leak-free spatial split) — a field, not a geolocator |
| `eval_field` *(§6.3 probe — central validation)* | joint sphere + raw emb, leak-free spatial-block split, coverage KDE | GO/NO-GO verdict | **GO — landscape-driven: +1.14 nats raw (floored) / +2.08 nats trained**; 73.5% queries positive; top-1 look-alike ~54 km raw → ~21–26 km trained; Leiden lift 22.6× |
| `model.MDNHead` + `loss.mdn_nll` + `inference` | z_img only, normalized LV95 | p(location|image) top modes (lon,lat,weight,σ_km) — webapp Predict | phase-6: MDN gain **+1.66 nats** (median +1.68, 75.9% pos); median modal error **20.3 km**; spread↔s15 **−0.40**; **cov@90 0.687 (overconfident — standing open item)** |
| `precompute_block_targets` + `build_semantic_subspaces` *(phase-6)* | raw z_img, veg/arch projectors (crop−grayed δ), GWR mask, source_id (adversary) | arch_coords(48-d) + veg_coords(16-d) → structured sphere | Sphere carved into veg (0–31) + arch (32–79, building-masked, source-invariant via gradient-reversal) + rest; **arch-style ⊥ veg subspace canton-lift 3.66×** (25k frames). **Field metrics flat across phases 4–6 ⇒ no clustering verdict depends on the model** |
| `floristic_field` *(built, flora TARGET — not yet wired to veg subspace)* | GBIF occurrences → ~1 km cells → Hellinger → PCA ordination | `floristic/` per-cell field | Location-derived flora-assemblage **TARGET only** (leakage-safe; never image→location input); gated flora-recoverability target, not currently the veg-block source (veg block uses the crop−grayed δ projector) |

---

## 3. RESULTS

Every finding is a triple **7B (native4096) / ViT-H (native1280) / V-JEPA2 (native1664)**. Two caveats carried throughout: (a) the "~1 discrete signature" is a **threshold artifact — report the curve**; (b) V-JEPA2 is the honest cross-family exception on PERMANOVA and its lower ID (~13) is real, not a correction.

### R1 · Headline — CONTINUUM, not archipelago  ⟵ 2.B, 2.C, 2.G
| Instrument | Verdict |
|---|---|
| Dip (`s07g`) | **0.0053 / 0.0039 / 0.0017** ≪ 0.01 — unimodal |
| H0 (`s07i`) | one component = **99.993%**; gap-ratio 0.032/0.043/0.182 ≪ 1 |
| HDBSCAN density (`s09`→`s07g`) | EOM → ~2 mega-blobs; leaf noise 94–98% — no density valleys |
| V2 mode-persistence gap (`s07g`) | **0 persistent modes** (−12.49 / −14.31 / −15.61) — representation-general |
| Parameter sweep (`s07k`) | **0 archipelago across all combos** (DINOv3 175/210 · V-JEPA2 168/168) |
| Drowning closed (`synthetic_validation` + axes32) | planted archipelago detected at real τ≈2.1; 0/3 instruments fire in signal subspace |

### R2 · Intrinsic dimension — low-D curved surface  ⟵ 2.B (`s07m`)
**~25 (24–27) / ~20 (20–24) / ~12–13** (DANCo+Fisher+PH, matched-n certified) — a ~2× upward correction of the saturated Levina–Bickel ~11.7 (E-R ceiling ~13.7). **More DOF = a stronger continuum.** V-JEPA2's low ID is real (its MLE was not saturated).

### R3 · Representation-general (not a DINOv3 artifact)  ⟵ 2.D (`s07l`, `candidate_correspondence`), F8 repair
- **Within-DINOv3 (7B↔ViT-H):** partition AMI **0.684** (~77% of seed ceiling ~0.889), ARI 0.512, CKA 0.899, SVCCA@32 0.968, dist-Spearman 0.909 → same manifold.
- **Cross-FAMILY (DINOv3↔V-JEPA2):** graded not absent — CKA ~0.47, AMI ~0.53, kNN-J@100 ~0.09, **BUT leading ~32-D SVCCA ≈ 0.90** → dominant low-D gradient shared, fine cuts model-specific.
- **Candidate region reality (`candidate_correspondence`):** 7B candidate c110 ↔ ViT-H c93 at **Jaccard 0.958** (legacy scrambled 0.124); mean best-match 0.470/0.503 → the region is real; only its discreteness flag is threshold-dependent.

### R4 · ≈0 robustly-discrete signatures (threshold-dependent)  ⟵ 2.A anchor, 2.C gate, 2.H archetypes
- **Anchor partition (`s06_leiden`):** 116 / 103 / 113 communities (mod 0.937/0.929/0.952; 0 singletons; seed-ARI 0.80–0.87) — *modes within a gradient*, the reported anchor, **not a discreteness test**.
- **Cross-paradigm gate (`s07h`) → `s14`:** s07h gate-pass **3 / 5 / 1** at the operating point; after the full s14 AND (incl. s13 BH-FDR) the hard `candidate_signature_flag` = **0 / 0 / 0**. Passers-vs-ρ curve **54→24→15→6→3→3 (7B) / 58→25→16→10→3→2 (ViT-H) / flat 1 (V-JEPA2)** → honest reading **≈0 robustly-discrete = continuum**.
- **Archetype K-sweep (`s_archetypes_ksweep`):** no natural K (knee 0.027 ≪ 0.15; nested vocabulary cos≈0.99) — same conclusion by an independent convex-hull decomposition.

### R5 · The continuum carries real geographic structure  ⟵ 2.E + 2.H (WS1/WS2) + 2.F (`s24`)
- **Localizability (`s15`):** frac significant 0.88/0.87/0.79; cross-backbone grid Spearman 0.973 (DINOv3) — distinctiveness beats the coverage null.
- **Perceptual edges (`s16`):** ~2,930–2,971 model-agreed edge cells; edge-grid Spearman 0.914.
- **Scale = a dimensionality dial (`s18`/`s19`):** common-mode 25/32/53%; ID canton ~21 → muni ~11; **frames rotate, not nest** (z −50/−55/−78, p≈1) — a continuum's geometry.
- **STL concordance (`s20`/`s12b`):** cluster↔STL AMI 0.148/0.151/0.082 vs null ~0.04; kNN purity 0.42/0.40/0.34 vs chance 0.073; edges vs boundaries 2.44/2.38/2.66×; signal peaks at low rank (η²≈0.21).
- **PERMANOVA (`s24`):** **landscape-driven 5/5 on DINOv3** (geo 0.068/0.082 > every nuisance). **V-JEPA2 not confirmed 0/5** (source 0.231 ≈ 5× geo) — model-intrinsic provider sensitivity, geo still p=0.001; SHAPE verdict unaffected.

### R6 · Statistical certainty (pre-registered `s21`–`s24`)  ⟵ 2.F
- **n_eff (`s23`):** Moran's I 0.22–0.72; AR(1) n_eff ~1.2–4.6M, long-range → ~16–23 blocks → block-aware inference everywhere.
- **Block-bootstrap CIs (`s22`):** cross-backbone AMI 0.684 [0.681,0.692]; ceiling-minus-cross gap **excludes 0** in all 3 pairs → models cut a shared gradient in genuinely different places (not seed noise).
- **MDE floor (`s21`):** detection bracket [7.9, 14.1] noise-sd → any comparable discrete structure would be **≥~14×** less separated than detectable.

### R7 · Interpretation layer — what the continuum consists of  ⟵ 2.H (WS3)
- **32-axis atlas (`make_axis_atlas`) + 32 ICA axes (`s_axes_extra`):** cross-model shared dials + a finer 7B-specific lens; agreement 0.98→0.76; axes 11–16 ρ≤0.13 vs every covariate (structure language doesn't name).
- **Persistence atlas (`make_persistence_atlas`):** 13 STRONG + 23 MODERATE named reproducible regions.
- **VLM names (`caption_archetypes` + `stage_b_patch` + `pole_terms` + `qc`):** 300 parts, 109,441 captions, 136,215 region captions over 2,404 saliency regions, pole_terms 287/300; **no density-mode set (0 modes = a continuum datum)**; QC stripped F10 artifact names.
- **Causal gate (`ws3d_causal_ablation`):** 20/32 axes saliency-confirmed; 69/296 concepts causally confirmed; 227 descriptive-not-causal — the gate separates load-bearing content words from mere description.

### R8 · Downstream deliverable — the bidirectional landscape field (GO)  ⟵ 2.H (WS4), R5 corroboration
- **§6.3 probe (`eval_field`):** **GO** — p(location|image) beats the coverage prior by +1.14 nats raw / +2.08 nats trained (leak-free split; the earlier 1.741 was place-recognition leakage, F11).
- **`phase6_structured/best_val_nll.pt` (served model of record):** MDN gain +1.66 nats (flat vs phase4/5); median modal error 20.3 km; i2c@1 ~70× chance; arch-style subspace canton-lift 3.66×. **Open:** HPD cov@90 0.687 (overconfident). **No clustering verdict depends on it.**

### Convergence — `s14` final assembly
`s14_final_assembly` merges every gate column and ANDs the **active** gates → `landscape_embedding_analysis_master.parquet` (per-image) + `cluster_signatures_summary.parquet` (`candidate_signature_flag`).
- **Active AND-gates:** `s07b` stability + `s13` BH-FDR q≤0.05 + `s11b` not-nuisance + `s07h` REQUIRED cross_paradigm_pass.
- **Merged-but-informational columns:** `s11`/`s12`/`s12b`/`s11c`/`s07e`/`s08`; the `spatial_coherence` and `geodata_purity` gates are **INACTIVE / uncalibrated** (their signal enters only via `s13`'s q-value, not binding). Thresholds from `config/candidate_signature_criteria.yaml`.
→ the s07h gate passes **3 / 5 / 1** communities at the operating point; after the full AND (incl. s13 BH-FDR) the hard **`candidate_signature_flag` = 0 / 0 / 0** — **threshold-dependent, not a measurement**: "≈0 robustly-discrete signatures; report the curve (54→3 / 58→2 / flat-1), not the integer" = the continuum expressed at the community level. **Never "Leiden discovered signatures."**

---

## 4. Dependency / flow map (edge-list for the graphic)

**DATA-PREP internal**
- `Mapillary API → scrape → .tar shards → {extract_7b, extract_vith, extract_vjepa}`
- `extract_* → s01_manifest → {geodata_enrich_v2 (→fix_terrain_srtm), labes_enrich (→labes_validation)}`
- `extract_* → s02_normalize → embeddings_normed.mmap (CANONICAL raw)`
- `extract_* → build_cross_variant_rowmap → cross_variant_alignment.parquet → repair_meta_alignment → META_ALIGNMENT_REPAIRED.marker` *(GATES all sidecar/cross-variant use)*
- `vith sidecars → project_sidecars_vjepa2 → outputs_vjepa2/*`
- `s02 → {s03_pca, s03b_nonlinear_dr, s03c_pca_extra, s10_umap_viz} (DIAGNOSTIC/viz tags)`
- `s02 (native) + DR tags → s04_faiss_knn → neighbors_k*_{tag}.npy → s05_graph → graph_snn_jaccard_k100_{tag}.npz`
- `s04_faiss_knn → s04_production_recall (audit → 2.G)` · `config.py → every s0x step`

**DATA-PREP → TESTS**
- `s05 snn_jaccard graph → 2.A s06_leiden`
- `s04 kNN (k=200) + s09_gpu_mst → 2.A s09_hdbscan; 2.B s07i`
- `s04 kNN (first-neighbor) → 2.A s09b`
- `s02 memmap → 2.A s09c; 2.B s07m; 2.H s18, s16` *(s16 reads the raw memmap tile-by-tile, NOT the s04 kNN)*
- `s04 1st/2nd-NN dists → 2.B s07g`; `s04 distances + PCA spectrum → 2.B s07j`
- `s04 raw kNN → 2.H s15, s_local_neighbors; 2.G s04_production_recall`
- `manifest + geodata → 2.E s11/s12; 2.F s24; 2.H s17`
- `META_ALIGNMENT_REPAIRED.marker → 2.E s11b/s13/s14; 2.D s07e/s07l; 2.H s15`
- `cross_variant_alignment.parquet (confident) → 2.D s07e/s07l/candidate_correspondence, make_persistence_atlas; 2.F s22; 2.H make_axis_atlas`

**TESTS internal**
- `s06_leiden → s08_medoids, s07_stability, s07b, s07c, s09c (K_ref), s09b(vs Leiden), s07h`
- `s07i (H0) → s07g`; `s09 (EOM) → s07g`; `s07g/s07i/s07j → s07k`
- `s09 + s09c → s07h (REQUIRED gate) & s07e`; `s06 across tags/variants → s07e, s07c, s07l`
- `s03/s03b preservation + s12b → s07f → canonical_config.json`
- `s12 STL join → s12b, s11c, s20`; `s18 → s20, s23`; `s16 edges + s15 field → s20`
- `s07e + s07h + s07b + alignment → make_persistence_atlas`; `s14 candidate flags + alignment → candidate_correspondence`
- `s17 → s18 → s19 (→ s19x); validate_s19_gpu certifies s19_gpu; s18 → s20`
- `make_axis_atlas + s_axes_extra (ICA poles) + s_archetypes (48) + s08 medoids + 8 gap mode-roots → build_archetype_samples`
- `s_archetypes → s_archetypes_ksweep`
- `build_archetype_samples → extract_archetype_images → {qc_archetype_images, caption_archetypes, stage_b_patch, ws3d_causal_ablation}`
- `qc_archetype_images → caption_archetypes`; `stage_b_patch (2,404 regions) → caption_archetypes (region captions) + ws3d_causal_ablation`
- `caption_archetypes → pole_terms → ws3d_causal_ablation → merge_ws3d_causal → pole_terms.json (causal merged)`
- `ensemble → train (coassoc term)`; `s15 → train (MDN spread term)`; `s16 → train (edge-preservation term)`; `s19 → train (OrderedLatent rank)`; `build_semantic_subspaces → precompute_block_targets → train (phase6 structured sphere)`; `floristic_field → (flora TARGET, unwired)`

**GATES → s14 (convergence — draw as one converging band)**
- `s07b (stability) · s13 (BH-FDR q, active) · s11b (nuisance) · s07h (cross_paradigm_pass, REQUIRED) → s14`
- `s11/s12/s12b/s11c/s07e/s08 columns → s14 (informational)`; `spatial_coherence + geodata_purity = INACTIVE (via s13 q only)`; `candidate_signature_criteria.yaml → s14 thresholds`
- `s14 → landscape_embedding_analysis_master.parquet + cluster_signatures_summary.parquet → bidirectional_model + webapp + candidate_correspondence`

**TESTS → RESULTS**
- `s07g + s07i → R1`; `s07k → R1 (0 archipelago)`; `synthetic_validation → R1 (drowning closed) + certifies s07g/h/i/j/m`; `synthetic overlap-sweep → s21 (R6)`
- `s07m → R2`; `s07l (+F8 repair) → R3`; `candidate_correspondence → R3 (c110↔c93)`; `make_persistence_atlas → R3 + R7`
- `s06_leiden → R4 anchor`; `s07h + s13 + s11b → s14 → R4 curve`; `s_archetypes_ksweep → R4 (no natural K)`
- `s15 → R5`; `s16 → R5`; `s17→s18→s19 → R5`; `s20 + s12b → R5`; `s24 → R5 (DINOv3 5/5, V-JEPA2 0/5)`
- `s23 → R6`; `s22 → R6`; `s21 → R6`
- `make_axis_atlas + s_axes_extra → R7`; `caption_archetypes + stage_b_patch + pole_terms + qc → R7`; `ws3d_causal_ablation → R7`
- `s15 (model-free) → R8 §6.3 GO → eval_field → phase6 training`; `ensemble → R8 sphere`; `R1 continuum → R8 continuum-native design`
- `R1–R6 → FINAL_ANALYSIS.md §3 + LANDSCAPE_SIGNATURES_RESULTS.md §3.1–§3.5`; `R7 + R5 fields → webapp public atlas`

**Where the gates sit (red nodes):** `META_ALIGNMENT_REPAIRED.marker` (validity gate, upstream of every sidecar/cross-variant consumer) · `s07h` (REQUIRED cross-paradigm) + `s13` (FDR) + `s11b` (nuisance) → `s14` (candidate-signature gate) · `validate_s19_gpu` (s19 GPU-trust gate) · `s07f → canonical_config.json` (support result, never a promoted DR).