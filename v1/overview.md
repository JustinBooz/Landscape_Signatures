> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Swiss Landscape Signatures Project: Overview & Status

This document defines the technical architecture, design abstractions, and current execution status of the 14-step computational pipeline used to process, cluster, and validate street-level visual landscape signatures across Switzerland.

Last Updated: **2026-07-06**

> **Current state (2026-07-06).** **Headline finding: the embedding is a CONTINUUM, triangulated by
> four independent instruments** — the dip is unimodal, H0 persistent homology is one connected piece
> (post bridge-edge fix), HDBSCAN noise ~63%, and the density-mode-persistence gap (V2) finds
> **0 persistent modes on all three backbones** (7B gap −12.49 / vith −14.31 / vjepa2 −15.61, k=100;
> the continuum is **representation-general**, spanning both the DINOv3 and the V-JEPA 2.1 families).
> Bias-robust **intrinsic dimension ~25 / ~20 / ~13** (7B / ViT-H / V-JEPA2; s07m DANCo + persistent-
> homology dimension, matched-n battery-certified — a ~2× upward correction of the earlier
> Levina–Bickel/TwoNN ~7–13 neighbour-MLE under-read). Leiden communities are **modes within a
> gradient**, not discrete islands; per-community defensibility is decided by the cross-paradigm gate.
> A **third backbone, V-JEPA 2.1 (`native1664`, a different representation FAMILY)** confirms the
> continuum is representation-general: the leading ~32-D subspace agrees ≈0.90 cross-family
> (within-DINOv3 partition AMI 0.68 → DINO↔JEPA 0.53). **Interpretation layer complete:** a
> **32-axis** cross-model **axis atlas** (axes 1–16 reproduce the registered v1 exactly, corr +1.0;
> per-axis agreement decays 0.98→0.76, always reported) + a cross-backbone **persistence atlas** +
> the **VLM characterization refresh (2026-07-04)** — 300 QC-cleaned parts named by two independent-lab
> VLMs after the F10 capture-artifact contamination of the v1 16-axis names was found and repaired
> (`results_1_audit.md` F10; QC instrument + `pole_terms` concepts + a lens/distortion audit finding
> **no radial signature in any provider**). **Statistical bounds** are in (s21–s24: n_eff,
> block-bootstrap CIs, PERMANOVA, equivalence/MDE — geography out-explains every capture nuisance on
> the DINOv3 backbones; V-JEPA2 the quantified cross-family exception).
>
> **Bidirectional model (§6): the field is now TRAINED** through phase-4
> (`bidirectional_model/checkpoints/phase4_field/`, model of record `best_val_nll.pt`), after a
> **2026-07-06 audit** fixed a spatially-leaky train/val split that had inflated the earlier
> within-batch retrieval numbers. On the leak-free spatial split the §6.3 landscape-vs-coverage
> test is **GO — the location field beats the coverage prior by +1.14 nats (raw embedding) /
> +2.0–2.1 nats (trained joint sphere)**; the field is landscape-driven, not coverage-driven.
> **Open:** the texture/architecture *deliberate-signature* track (§6.8 — `v_texture` extraction
> stopped at a resumable checkpoint, 20,096/108,314 frames; `v_arch` built, untrained; chain
> units inactive), the **image-level known-answer control** (the next validation, spec'd
> 2026-07-03), and density calibration (cov@90 0.70).

---

## Core Scientific Goals & Benchmarking Paradigm

**Canonical pipeline — Direct Raw Graph Clustering (gold standard).** The primary clustering
operates on the **raw, full-dimensional DINOv3 embeddings with no dimensionality reduction**
(`native4096` for the 7B backbone, `native1280` for ViT-H/16+) → kNN → SNN-Jaccard → Leiden.
This is the most defensible partition: zero information loss, no DR-induced distortion.
**Dimensionality reduction (PCA tiers, UMAP, PaCMAP) is demoted to a set of secondary diagnostic
baselines** that test how robustly the raw clustering is recovered under compression — they are
never canonical candidates, and any non-linear DR is fit on the **full** raw embeddings (no
subset-fitting).

The computational pipeline is then a multi-method, cross-variant benchmarking grid to answer two fundamental research questions:

1. **Identifying Model-Invariant Visual Signatures**:
   Anchored on the raw canonical clustering, we test which communities persist across the three embedding backbones (DINOv3 7B, ViT-H/16+, and the cross-family V-JEPA 2.1), across the diagnostic representations (raw vs. PCA vs. UMAP/PaCMAP), and across parameters (neighborhood size $k$, resolution $\gamma$, random seeds). Communities that persistently survive are treated as candidate landscape signatures; transient groupings are rejected as algorithm-specific artifacts.
2. **Quantitative Manifold & Typological Benchmarking**:
   We systematically compare backbones, **co-equal clustering paradigms** (Leiden graph
   communities, HDBSCAN density, spherical k-means tessellation, and soft vMF/Gaussian
   mixtures), and the diagnostic representations to **characterize how robustly the
   raw-embedding structure is recovered** — explicitly *not* to crown an "optimal" DR or
   representation (none is ever promoted; the raw clustering is canonical, and DR only
   quantifies what compression costs). Paradigm *disagreements* are findings in themselves.
   Three quantitative pillars:
   - *Topological Fidelity*: Neighborhood preservation and FAISS-based recall scores, measuring how well the compressed spaces preserve local manifold structures of the raw $D$-dimensional embeddings.
   - *Geographical Purity*: Shannon entropy and dominant classification purity calculated via chunked spatial joins against the official **Swiss Landschaftstypologie (STL)**.
   - *Socio-Environmental Alignment*: Spatial consistency and regional purity evaluated against the 36 BAFU **LABES v2 socio-environmental indicators**.

---

## 1. Project Context & Scale

*   **Dataset**: **7,215,142** street-level landscape images covering the entirety of Switzerland.
*   **Visual Variants**: Three backbones (a comparison axis, not separate pipelines):
    *   **`7b` (Default)**: DINOv3 ViT-7B16 features (**4,096-D**, `native4096`).
    *   **`vith16plus`**: DINOv3 ViT-H/16+ features (**1,280-D**, `native1280`).
    *   **`vjepa2`** (added 2026-06-05): V-JEPA 2.1 ViT-G/16@384 features (**1,664-D**, `native1664`) — a *different representation family* (JEPA latent-prediction vs DINO self-distillation), to test whether the continuum is representation-general. Location-derived sidecars are projected from `vith16plus`, never recomputed.
*   **Coordinate System**: EPSG:2056 (Swiss LV95 / CH1903+).
*   **Hardware Profile**: Optimized for high-memory nodes (125GB+ RAM, 24+ vCPUs) and GPU-accelerated FAISS indexing.

---

## 2. Multi-Method & Multi-Dimensional Design Abstractions

Recent architectural updates have introduced robust abstractions to benchmark linear and non-linear dimensionality reduction algorithms on massive embedding spaces:

### 2.1 Variant-Aware Execution
All outputs, sidecars, and checkpoints are stored in variant-specific directories (e.g., `outputs` for `7b` vs. `outputs_vith16plus` for `vith16plus`) to enable parallel development and prevent state pollution.

### 2.2 Reduction-Tag Abstraction
Instead of hardcoding PCA dimensions, the entire pipeline is structured around **Reduction Tags** (e.g. `native4096`, `native1280`, `pca256`, `pca512`, `umap64`, `pacmap128`):
*   **Raw / no-DR (CANONICAL)**: The `native{D}` tags route the full-dimensional, L2-normalized embeddings straight into the graph pipeline — the gold-standard clustering. `native1280` fits the GPU FAISS index directly; `native4096` uses a sharded-GPU IVFFlat (sequential base passes, merged top-k) so the full 7.2M×4096 kNN runs exactly without sub-sampling.
*   **Linear Compression (diagnostic)**: Extensible incremental PCA (`s03c_pca_extra.py`) at 128/256/512/1024D — a baseline for measuring compression cost vs. the raw canonical.
*   **Non-Linear Compression (`s03b_nonlinear_dr.py`, diagnostic)**: UMAP and PaCMAP fit **directly on the full raw embeddings** (no PCA front-end, no subset-fitting) via RAPIDS GPU / out-of-core batched transform; scored by neighborhood preservation. Secondary baselines only.
*   **Reference-Only Sweep (`REFERENCE_ONLY=1`)**: Enables extremely fast downstream sweeps (kNN search, Leiden clustering, and external validation) restricted strictly to the reference parameter set.

---

## 3. Pipeline Specification & Execution Status

> **Status (2026-06-04): the canonical raw-graph clustering is COMPLETE for *both* backbones.**
> `native4096` (7B) finished 2026-06-03 with its full rigor tail; `native1280` (ViT-H/16+) finished
> 2026-06-04 (13/13 Leiden runs). At the reference config (k=100, snn_jaccard, res=1.0) both land on
> ~100–120 seed-stable communities with 0 singletons (native4096 ≈116, native1280 ≈103; the
> cross-family native1664 lands at ≈113, modularity 0.95), the same
> clean resolution sweep, and the same fragmentation of k=200 / mutual graphs — strong cross-backbone
> agreement on the raw embeddings. The corrected `s07e` and the refreshed `s14`s landed
> 2026-06-05, and the `s07f` scoreboard closed with the V-JEPA chain (the "[SWEEP COMPLETE]"
> flags below track the diagnostic PCA/UMAP/PaCMAP baselines, not the canonical native runs).
>
> **Cross-backbone status (2026-06-07):** with the verified row-map alignment, the two DINOv3 backbones
> **agree** — Leiden AMI **0.68** (~76% of the seed ceiling) and shared manifold geometry (CKA
> 0.90, pair-Spearman 0.91, via the full `s07l_geometry_concordance` pass, completed 2026-06-06:
> full-data kNN-overlap J@100 0.31 vs 0.66–0.70 within-model DR ceilings — global shape shared,
> fine local neighborhoods partly model-specific) — consistent with arbitrary cuts of a shared
> continuum, not model-specific structure. Cross-variant joins REQUIRE
> `outputs/cross_variant_alignment.parquet` (`CROSS_VARIANT_ALIGNMENT` env); manifest meta/sidecars
> are valid only with `META_ALIGNMENT_REPAIRED.marker` present (forensics: `results_1_audit.md`
> F8). Sidecar-dependent validations were refreshed on the repaired inputs 2026-06-05. A third
> backbone (**V-JEPA 2.1 ViT-G, `native1664`**, a different representation FAMILY) ran the
> identical pipeline + geometry test and **confirmed representation-generality** of the
> continuum (V2 gap −15.61 / 0 modes; s07l cross-family geometry ladder; s07m ID ≈13).

### Phase 1: Data Preparation & Compression
*   **Step 01: Manifest Construction (`s01_manifest.py`)** [COMPLETE]
    *   Builds the master database mapping 7.2M images to Swiss national coordinates.
*   **Step 02: Embedding Normalization (`s02_normalize.py`)** [COMPLETE]
    *   L2-normalization for cosine-similarity equivalence in Euclidean space.
*   **Step 03: PCA & Non-Linear DR (`s03_pca.py`, `s03b_nonlinear_dr.py`)** [SWEEP COMPLETE]
    *   Linear PCA computed at **128D, 256D, 512D, and 1024D** tiers. 
    *   Non-linear DR (UMAP at 64D/128D, PaCMAP at 128D) is refitted from the high-fidelity `pca1024` manifold for the **7B** backbone to prevent bottlenecking, and directly from the raw `native1280` space for the **vith16plus** backbone.
    *   Topological fidelity is evaluated via pool-based neighborhood preservation recall scores.

### Phase 2: Graph Construction
*   **Step 04: FAISS kNN Search (`s04_faiss_knn.py`)** [SWEEP COMPLETE]
    *   GPU-accelerated index construction with batch-size scaling to prevent VRAM exhaustion.
    *   Computes kNN neighbors for all $k \in \{50, 100, 200\}$ across all target reduction tags.
*   **Step 05: Graph Construction (`s05_graph.py`)** [SWEEP COMPLETE]
    *   Computes Shared-Nearest-Neighbor (SNN) Jaccard similarities in parallel using an ultra-fast Numba-compiled edgewise search routine.
    *   Optimized with low-memory degree computation and memory-safe connected components analysis to prevent scipy-level RAM exhaustion on massive graphs (2.3B edges for $k=200$).

### Phase 3: Community Detection & Stability
*   **Step 06: Leiden Community Detection (`leiden_parallel.py`)** [SWEEP COMPLETE]
    *   Runs a fractional grid of 13 Leiden runs (varying seeds, resolutions, $k$ values, and graph filters) on all target dimensionality reduction tags.
    *   Fully migrated to GPU-acceleration using **RAPIDS cuGraph** (`cugraph.leiden`) on the local NVIDIA GeForce RTX 5090.
    *   Unified Memory allocation (`rmm.reinitialize(managed_memory=True)`) is engaged inside the child processes to dynamically scale VRAM without fragmentation, keeping a sequential single-worker queue (`LEIDEN_MAX_PARALLEL=1`).
    *   The CPU `igraph` + `leidenalg` path remains active as an automatic fallback.
*   **Step 07: Cluster Stability & DR Method Comparison (`s07_stability.py`, `s07c_dr_comparison.py`)** [SWEEP COMPLETE]
    *   Stability quantified via Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).
    *   `s07c` auto-discovers reference-scale Leiden outputs across different reduction tags (PCA, UMAP, PaCMAP) and scores their mutual alignment to compile the comparative scoreboard.
*   **Step 08: Medoid Extraction (`s08_medoids.py`)** [READY]
    *   Extracts canonical visual representatives for each discovered community.

### Phase 4: Validation & Finalization
*   **Step 09-11**: HDBSCAN auxiliary groupings, UMAP projection layouts, and spatial null-model permutation tests (scoring geographical coherence with empirical p-values). The full-data HDBSCAN mutual-reachability MST and the H0 persistent-homology single-linkage MST (`s07i`) are now computed **on the GPU** via the standalone `s09_gpu_mst.py` (cuGraph Borůvka in `rapids_umap`), which writes a compact sorted MST for cheap CPU condense/extract — the fix for the scipy `csgraph` int32 ceiling (crash at the 2.34B-edge symmetric kNN graph). Full-data, no subsample, no PCA.
*   **Step 12: External Typology Validation (`s12_external.py`)** [COMPLETE]
    *   Spatially intersects all 7.2M street-level coordinates against the official **Swiss Landschaftstypologie (STL)** polygons and specialty overlays (touristic, near-natural, and lake overlays) using high-speed chunked spatial joins.
    *   Computes dominant typology classifications, Shannon entropy, and geographic purity scores per visual cluster.
*   **Step 13-14: Master Parquet Assembly (`s14_final_assembly.py`)** [COMPLETE]
    *   Consolidates coordinates, Leiden community assignments, spatial null metrics, geodata/LABES overlays, and point-level + cluster-level STL validation profiles into a unified master parquet dataset.

---

## 4. Advanced Enrichment Workflows (Sidecars)

*   **BAFU LABES Indicators v2 (`labes_enrich.py`)**:
    *   Performs spec-driven socio-environmental indicator joins for 36 BAFU indicators (social surveys, structural spatial fragmentation, 100m Arealstatistik raster samples, and vector proximity matrices).
    *   Validated end-to-end against Swiss reference data, writing outputs to `labes_enriched.parquet`.
*   **Vector Infrastructure Joins (`geodata_enrich_v2.py`)**:
    *   Uses high-speed `STRtree` spatial indexing to calculate the exact geometric distance of each image location to TLM3D/GWR infrastructure.

---

## 5. The P0–P6 Multi-Backbone Benchmarking Grid (completed)

A comprehensive multi-method, cross-backbone comparison sweep, now complete (phases P0–P6 all
landed; the vjepa2 third backbone was added after this grid was defined and ran the same
pipeline). The target matrix was:

| Backbone | Linear (PCA) | Non-linear (from non-bottlenecked input) |
|---|---|---|
| **7B** (4096-D) | `pca128`, `pca256`, `pca512`, `pca1024` | `umap64`/`128`, `pacmap128` (refit from `pca1024`) |
| **vith16plus** (1280-D) | `pca128`, `pca256`, `pca512` (+ `native1280` baseline) | `umap64`/`128`, `pacmap128` (from raw `native1280`) |

### Key Rigor Upgrades
1. **Refitting Non-linear DR**: Rather than bottlenecking UMAP/PaCMAP on `pca512`, we are fitting them on the higher-fidelity `pca1024` manifold for the 7B backbone and directly on the raw `native1280` space for `vith16plus`.
2. **HDBSCAN Density Gate Tuning**: Resolving the artifact where 92.5% of samples were classified as noise (by separating the `min_samples` scaling parameter from `min_cluster_size` and applying a finer grid).
3. **pca1024 Grid Inclusion**: Incorporating the high-fidelity 1024-D PCA tier directly in the Leiden clustering comparisons.

### Execution Phases
* **P0 — Recall Gate**: Verify FAISS index recall@100 ≈ 0.99 and calibrate the optimal `nprobe` parameter.
* **P1 — 7B Non-linear Refit**: Rebuild non-linear projections from `pca1024` and compile DR preservation scores.
* **P2 — 7B Grid Clustering**: Run the full kNN → Graph → Leiden grid on `pca128`, `pca1024`, refit `umap`, and `pacmap`.
* **P3 — vith16plus Manifold**: Compute normalized coordinate mappings, linear PCA, and non-linear DR for the new 1280-D backbone.
* **P4 — vith16plus Grid Clustering**: Run the full kNN → Graph → Leiden sweeps across all vith16plus tags.
* **P5 — Validation & HDBSCAN Refitting**: Process downstream validation (`s07` to `s14`) for `vith16plus` and run the tuned HDBSCAN grouping for `7b`.
* **P6 — Joint Cross-Backbone Synthesis**: Execute the `s07e` cross-method consensus mapping and `s07f` configurations benchmark across all three backbones, calibrate the spatial/geodata gates from `s13` null distributions, and compile the final `s14` candidate-signature master parquets.

---

## 5c. Methodological Rigor & Defensibility (2026-06-04 Audit Updates)

The DR / clustering / community / validation stages were audited, hardened, and corrected during the **2026-06-04 scientific audit** so that the pipeline's findings rest on rigorous, mathematically sound, and bug-free foundations. Shared primitives live in `graph_pipeline/rigor.py` (21 unit tests). All gates compute on the **full 7.2M** (chunked / reusing existing artifacts) — no gate is decided on a token subsample; subsampling survives only where the maths is O(N²).

### 2026-06-04 Audit Corrections:
1.  **H0 Persistence Bridge-Edge Stripping (`s07i_persistent_homology.py` — F1 fix)**: 
    Disconnected near-duplicate specks cause the kNN graph to fragment into a few components (typically 5 components). The GPU MST bridges these components with high-weight edges (> 2.0, cosine max). These artificial bridge edges were previously dominating the persistent homology barcode, creating a spuriously high "lumpiness gap ratio" (≈ 21.7) and an "archipelago" verdict. The code was corrected to **strip the `n_components_raw - 1` bridge edges** prior to computing the H0 verdict. The *real-barcode* gap ratio (≈ 0.03) and components are computed on the forest of remaining edges, proving the space is **topologically continuum-leaning**. Connected component sizes are also reported (1 giant component spanning >99.9% of points + 4 tiny near-duplicate specks) to prevent misinterpreting raw components as major landscape clusters.
2.  **Threshold-Sensitivity Sweeps (`s07h_cross_paradigm.py` — F2 fix)**: 
    The count of candidate signatures (previously reported as "1 candidate" for both backbones) is highly dependent on uncalibrated, arbitrary thresholds (`rho=0.5` responsibility, `tau=0.5` Jaccard, `nu=0.5` noise, `temperature=0.1`). The code was updated to sweep these thresholds and modal temperatures (0.03 to 0.3) in a grid, writing a **threshold-sensitivity curve** to `cross_paradigm_support_sensitivity.json` rather than promoting a single arbitrary integer.
3.  **Tag-Aware STL Validation Checkpoints (`s12_external.py` / `s14_final_assembly.py` — F3 fix)**: 
    The external Swiss Landschaftstypologie (STL) validation was vulnerable to stale checkpoints where a run's output file `external_validation_summary.csv` was written with a tag-agnostic name. This let a stale 157-cluster PCA baseline file get merged by `cluster_id` onto the 116 clusters of a fresh native4096 run, corrupting the descriptive STL columns. The step was corrected to use **tag-aware filenames** (`external_validation_summary_{tag}.csv`) and a **strict shape/cluster-count validation assertion** was added to `s14_final_assembly.py` to prevent silent misalignment merges.
4.  **vMF Concentration Artifact Correction (`s09c_soft_mixture` / `s07h` — F4 fix)**: 
    The vMF mixture's "0% ambiguous" entropy was flagged as an estimator concentration artifact in high dimensions (where concentration kappa scales with $d=4096$). In `s07h`, both `mean_top_responsibility` and `mean_self_responsibility` are now calculated and reported to provide a calibrated, honest account of transition/boundary-ness.
5.  **Chance-Corrected Consensus (`s07e_cross_method_consensus.py` — F5 fix)**: 
    The consensus co-association score (previously 0.306) was not chance-corrected and was dragged down by degenerate HDBSCAN configurations (2-cluster EOMs vs. 95%-noise leaves). The scoring is adjusted to account for chance agreement (using AMI) and to report consensus per-axis, down-weighting or isolating degenerate partitions.
6.  **Hartigan Dip Test Effect Size (`s07g_clusterability.py` — F6 fix)**: 
    At $n = 7.2$M, the dip test is over-powered and returns $p \approx 0$ for tiny, negligible deviations from unimodality. The clusterability verdict was corrected to judge unimodality by the **dip statistic magnitude (effect size) against a threshold of 0.01**, which shows the NN-distance distribution is essentially unimodal (dip ≈ 0.0039), supporting the continuum thesis.
7.  **Significance Score & Gate Hygiene (`s14_final_assembly.py` — F7 fix)**: 
    The final candidate-signature score computation was corrected to use the Benjamini–Hochberg FDR `q`-value instead of the raw `p`-value for statistical consistency, and the active/inactive gates are explicitly logged.

**Goal-1 — best configuration (`s07f_config_benchmark.py`).** Ranks every (backbone × DR tag) by a rank-averaged composite of pre-registered quality pillars: topological recall@50, **per-config** STL alignment (AMI vs STL), seed-ARI reproducibility, cluster balance, and **low nuisance coupling**. **Modularity is deliberately excluded** (not comparable across DR graphs). Reports a **verified non-linear gain** (`recall(umapD/pacmapD) − recall(pcaD)`): both were NEGATIVE here. The **canonical reference is a support result**, not hand-picked.

**Goal-2 — persistence across methods.** Evaluated via `s07e_cross_method_consensus.py` (cross-backbone
alignment via the **verified row map** — `CROSS_VARIANT_ALIGNMENT`; bare image_id is positional and was
proven invalid across variants, F8) and the **required cross-paradigm gate** `s07h_cross_paradigm.py` — a candidate must be recovered by both **density recovery** (HDBSCAN best-match Jaccard and low noise) AND **modal separation** (soft vMF self-responsibility). `s14` **requires `cross_paradigm_pass`**; Leiden-only communities are downgraded.

**Clusterability — is it lumpy or a continuum? (`s07g_clusterability.py`).** Intrinsic dimension (TwoNN with near-duplicate masking at `tol=0.05` to avoid sequence-frame contamination) + dip-test effect size + HDBSCAN noise + the bridge-corrected H0 verdict. All three backbones are confirmed **continuum-leaning**.

**Duplicate embeddings — investigated & handled.** `image_id` is 100% unique; ~14% of points have an exact-embedding twin at the same coordinate. `s11c_location_weighted.py` reports **frame- vs location-weighted** cluster size, spatial coherence, and STL purity (50 m cell). Result: robust — location/frame coherence ratio 1.02, STL purity unchanged — so signatures are not capture-density artifacts.

**Known-answer validation of the instruments (2026-06-05).** The audit above *hardens* the instruments; the synthetic battery *proves they read correctly*. `synthetic_validation.py` runs the **real steps** (`LANDSCAPE_VARIANT=synthetic`, CPU-forced) on datasets with **known** answers (discrete blobs, a true continuum, exact intrinsic dimensions ± a 30 %-twin variant, bridged blobs, an overlap dose-response) and scores each instrument against ground truth — one that mis-reads a known answer is disqualified. **Full-scale (n = 150 k): all checks pass.** It confirms the continuum/archipelago verdict stack (true continuum ⇒ continuum, with the *same EOM collapse* seen on the real data), Levina–Bickel intrinsic-dim accuracy (TwoNN ~1.5× high → upper bound only), and the characterized limits that constrain real-data wording (gap = concentration not multimodality → descriptor only; soft-mix ambiguity one-directional; H0 chains thin bridges). The companion real-data **s07j** ID cross-check and **s07k** sensitivity report ran on all three backbones (rc = 0). Details: `methods_summary.md` §6b.8.

**⭐ NEXT WORK (spec'd 2026-07-03) — image-level known-answer control (transduction fidelity).** The synthetic battery certifies the verdict statistics on *vectors*; the remaining exposure is the *transduction* — whether the embedding + graph pipeline itself maps a genuinely discrete IMAGE corpus to embeddings the battery reads as archipelago. Spec + binding repo-grounding addendum: `graph_pipeline/image_level_control_spec.md`. Three controls: **(A)** ~100k stratified Swiss images + 6 alien image classes through the byte-identical canonical path (battery injection harness at its n ≈ 150k convention) — all four instruments must flip; **(B)** an alien-fraction dose-response = the image-level MDE analogue (near-domain aliens provider-matched per s24); **(C)** a cheap in-corpus island check (tunnel/gallery interiors via the TLM3D `kunstbaute` attribute) against existing outputs. Priority C → A (7B) → B near-domain.

The new standalone steps (`s07e`, `s07f`, `s07g`, `s07h`, `s11b`, `s11c`, `s12b`, `s04_production_recall`) are intentionally **not** wired into `run_pipeline.STEPS`; invoke them explicitly. Run order after a clustering run: `s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14`.

---

## 6. Bidirectional Model: A Continuous Representation of the Swiss Landscape-Signature Field

### 6.0 Goal: a differentiable, high-dimensional landscape-signature field
The deliverable is **not** a geolocation product and **not** a discrete classifier.
It is a learned, **continuous, high-dimensional representation of the Swiss
landscape-signature field** — a manifold that binds visual landscape character to
geographic and cultural position, queryable in both directions and continuous across
the country's surface. The premise is that landscape signature varies
**differentiably across Switzerland's surface**, so the model should encode that
field such that regional and cultural variation (Romandie ↔ Ticino ↔ Graubünden,
Plateau ↔ Alps ↔ Jura, urban ↔ rural) emerges as smooth structure in the
representation.

The discrete Leiden signatures are **interpretable anchors / a partition** of this
continuous field — not the end product. The two query directions are projections of
the *same* shared manifold:
-   **Image → location**: a continuous density `p(location | image)` over CH.
-   **Location → signature**: a continuous map from coordinate to expected landscape
    character (joint-sphere embedding and/or distribution over signatures).

This supersedes both the earlier "Swiss-Scale PLONK" geolocation-product framing and
the interim "typology-classifier" framing: the object of interest is the *field*,
and the clusters and densities are views onto it.

> **Differentiable ≠ over-smoothed.** Real landscape boundaries are often sharp (the
> Röstigraben, lakeshores, settlement/forest edges, valley-floor ↔ ridge). The field
> must be continuously *queryable* while still expressing steep gradients and
> multimodality — which is why the representation keeps high-frequency Fourier
> capacity and, where needed, a multimodal density head rather than a coarse grid.

### 6.1 Current state — the dual-encoder is the trained backbone of the field
The implemented `bidirectional_model/` is a CLIP-style **dual-encoder** (symmetric
InfoNCE + a metric geo-Gaussian soft target + continuous mixture-density heads + a
Map-B Leiden-cluster head). Its shared **256-D joint sphere is exactly the continuous
high-dimensional representation** this section targets: continuous Fourier coordinate
conditioning aligned to visual landscape signatures. It is the *backbone* of the field,
and it has now been **trained end-to-end** (phases 2→3→4; the model of record is
`checkpoints/phase4_field/best_val_nll.pt` — §6.6), with the §6.3 landscape-vs-coverage
test **GO** on a leak-free spatial split (the field is landscape-driven, not
coverage-driven). Image→location is **coarse by construction and by finding**: on the
honest spatial split within-batch image→coord retrieval@1 is ~70× chance, and the phase-4
density head localizes the modal coordinate to a **median ~20 km**. (The earlier
within-batch retrieval figures of ≈0.34–0.50 were near-duplicate *place-recognition
leakage* from a spatially non-independent split, quantified and corrected by the
2026-07-06 audit — §6.6.) This is real, smoothly-varying landscape signal at coarse
spatial resolution, consistent with a continuous field rather than pinpoint localization.

### 6.2 Model plan: continuous representation first, density heads on top
Because the goal is a differentiable field, the model is built **continuous-first**;
discretization is avoided in the primary path:

1.  **Core — the continuous joint manifold (primary).** Consolidate and strengthen
    the dual-encoder's shared sphere as the representation of record: continuous
    Fourier-encoded coordinates ↔ DINOv3 visual signatures, with the Leiden-cluster
    head providing interpretable anchors. This is what "robust high-dimensional
    representation of Swiss landscapes" refers to.
2.  **Continuous density query heads.** On top of the manifold, fit *continuous*,
    differentiable densities — **mixture-density (Gaussian-mixture) heads** over
    normalized LV95 coords for both directions — giving exactly-evaluable, smoothly
    varying `p(location | image)` and signature distributions with no discretization.
3.  **Conditional flow matching in Euclidean ℝ² (escalation, when warranted).**
    Retained from the PLONK-inspired plan for cases the mixture-density head cannot
    capture (strongly multimodal or sharp densities). The Euclidean ℝ² adaptation is
    kept (Switzerland spans ~6°×2°; LV95 is conformal with <0.1% distortion, so the
    spherical/Riemannian machinery of the original PLONK is unnecessary — the
    denoiser predicts (ΔE, ΔN) velocities on normalized coords), adding CFG and
    ODE change-of-variables density.

A discrete **grid-softmax** is **not** in the primary path — it breaks
differentiability at cell boundaries. It is retained only as a cheap **diagnostic**
for the coverage-prior comparison in §6.3.

### 6.3 The central validation: landscape signal vs. coverage prior
A continuous field is smooth *by construction*, so smoothness alone proves nothing.
The decisive scientific question is whether the field is driven by **visual landscape
content** or merely reproduces **Mapillary sampling density** (where vehicles drive:
roads, cities, tourist routes). If the latter, the model is a robust representation
of *coverage*, not of *landscapes*. Required evidence:

-   **Conditional-vs-unconditional gap:** `p(location | image)` must carry
    information beyond the image-free marginal `p(location)` (the coverage prior) by
    a pre-registered margin on held-out bursts. Reported as the headline number that
    the field is landscape-driven, not coverage-driven.
-   **Field structure aligns with independent geography:** the continuous field's
    spatial structure should agree with the Swiss Landschaftstypologie (STL) and
    LABES regional structure beyond what coverage alone predicts; embedding-space
    neighbors should be geography-space neighbors above the coverage baseline.
-   **Coverage-bias disclosure:** heatmaps/densities are always reported relative to
    the coverage prior, never as raw landscape-character maps.
-   **Spatially-independent train/val splits** (buffered spatial blocks). The 2026-07-06
    audit showed burst-aware splitting alone still leaks — ~60% of held-out images had a
    training image within 50 m — so the split is now buffered spatial blocks (2 km blocks,
    1 km dropped buffer ring), not just pano/burst grouping.

**Implemented as `bidirectional_model/eval_field.py`** and **RUN**. It estimates the
densities non-parametrically from embedding-space kNN and computes, for both the raw
DINOv3 embedding and the trained joint sphere: (1) the conditional−prior log-likelihood
gain in nats/bits (a lower bound on I(image; location)) via similarity-weighted kNN
kernel-density estimates against a coverage-prior KDE at the same held-out location;
(2) median neighbor-vs-random geographic distance; (3) Leiden-cluster, LABES, and (if
available) STL agreement of embedding neighbors vs. random pairs. All on subsamples (no
dense all-pairs). It emits a JSON + a Markdown verdict.

**Result (VERDICT: GO — landscape-driven).** The first *leak-free* spatial-split run
initially returned NO-GO on the mean (−0.762 nats) — an artifact of the kNN-KDE's
unbounded log-loss, where ~26% of queries retrieve all their look-alikes in the wrong
region and each confident miss costs 10–40 nats (the earlier burst-split had masked
exactly these with co-located twins, so its +1.678-nats gain was leak-inflated on both
ends). The fix was an **estimator** change, not a threshold change: an ε-prior floor
(`--prior-floor-eps 0.05`, mixing 5% of the coverage prior into the conditional) bounds
each query's log-loss; the pre-registered thresholds (mean > 0.1 AND fraction-positive
> 0.6) are unchanged. With the floor, on the leak-free spatial split:
-   **Raw DINOv3 embedding: +1.14 nats (1.65 bits) mean, +1.47 median, 73.5% of queries
    positive.** Embedding-neighbours are geographic neighbours (54 km vs 116 km random,
    ratio 0.47); Leiden-cluster lift 22.6×; LABES |Δ| 0.65 vs random.
-   **Trained joint sphere: +2.08 nats mean, ~80–83% positive** — contrastive training
    roughly *doubles* the location information carried by the raw embedding, pulling the
    median top-1 look-alike from 54 km (raw) down to 21–26 km.

The field is therefore **landscape-driven, not coverage-driven** — the decisive §6.3
evidence, now settled. The corrected headline for any §6.3 citation is **+1.14 nats raw /
+2.08 nats trained** (floored, spatial split; +2.08 at phase-3, +2.00 saturated at the
phase-4 model of record); the older +1.68 / +1.74-nats figures were pre-audit burst-split
numbers and should not be quoted.

### 6.4 Conditioning inputs — leakage contract
If the claim is that the field represents *landscapes*, the image→location direction
must not be allowed to cheat via location-derived sidecars:
-   **Image → location conditions on the frozen image embedding only** (optionally
    the Leiden cluster ID via FiLM, since the cluster is a function of the image).
    **Geodata and LABES covariates MUST NOT condition this direction** — they are
    derived from location, unavailable at inference for a new image, and would make
    the model represent the sidecars rather than the visual field. They may serve as
    *auxiliary training targets* only.
-   **Location → signature** is where geodata / LABES / STL legitimately enter as
    context and validation targets, alongside cross-backbone cluster stability for
    backbone selection.

### 6.5 Phased implementation (status)
> *Roadmap phases A–D below are distinct from the training-run checkpoints phase1–4 in
> `checkpoints/` (§6.6) — do not conflate the numbering.*
1.  **Phase A — ✅ DONE.** The continuous joint manifold is consolidated on frozen DINOv3
    embeddings and the §6.3 landscape-vs-coverage characterization has been run and is
    **GO** (landscape-driven: +1.14 nats raw / +2.08 nats trained).
2.  **Phase B — ✅ largely DONE.** Continuous mixture-density query heads are trained
    (phase-4 MDN, K=128, with a hedge component); modal-coordinate localization (median
    ~20 km), spread↔localizability, and coverage-corrected surfaces are evaluated.
    **Open:** density calibration (HPD cov@90 0.70 — still overconfident).
3.  **Phase C** *(escalation only — NOT implemented)*: Euclidean ℝ² flow matching + CFG +
    ODE density, retained only for multimodal/sharp cases the mixture head under-fits.
4.  **Phase D — partial.** WebApp integration + a production inference API exist
    (`webapp/inference_server.py`, serving the phase-4 model of record
    `phase4_field/best_val_nll.pt`); cross-backbone benchmarks pending.

### 6.6 Implementation status (2026-07-06) — TRAINED through phase-4
The continuous-first plan is built and **trained**. Training progressed through four
checkpoints on disk, each superseding the last (a 2026-07-06 audit sits between phase-2
and phase-3):

-   **phase1** (`checkpoints/phase1/`) — coords-only dual encoder (InfoNCE + cluster-CE,
    no density head). Pre-F8-repair; **forensic**.
-   **phase2_postF8** (`checkpoints/phase2_postF8/`) — F8-repaired coords-only + MDN
    density head (K=64) + 116-class cluster head, 50k steps. Its recorded held-out
    i2c@1 0.339 / cluster-acc 0.815 were later shown to be **place-recognition leakage**
    (below); **forensic**, never re-evaluated on the honest split.
-   **phase3_scaled** (`checkpoints/phase3_scaled/`) — first *leak-free* run (22.2M
    params; metric geo kernel; buffered spatial-block split; MDN K=128 + a whole-scene
    TextureHead). Established the honest gap; **forensic** (its own best checkpoint is
    `step_0005000.pt` — the MDN over-sharpens after ~6k steps).
-   **phase4_field** (`checkpoints/phase4_field/`) — the **MODEL OF RECORD**
    (`best_val_nll.pt`, step 3000). The "field recipe": 22.1M params, 16-band/500 m
    coordinate encoding, MDN K=128 with a **hedge** component, batch 8192, the WS2a
    adaptive geo kernel + spread term, the WS2b edge term, and the §6.7 co-association
    soft target (`coassoc_weight 0.2`) all on. Texture head off here (§6.8).

**The 2026-07-06 audit** (`bidirectional_model/AUDIT_2026-07-06.md`; test suite grown
91→118 green over the same day) found no invalidating bug but one HIGH validity issue and fixed it: the train/val
split was **burst-aware but not spatially independent** (~61% of rows share a 50 m cell
with another burst, so co-located Google+Apple captures landed on both sides), which
inflated phase-2's i2c@1 0.339 / cluster-acc 0.815. The fix (now default) is a **buffered
spatial-block split** (2 km blocks, 1 km buffer ring dropped from train). Also fixed: the
anisotropic normed geo-Gaussian kernel → a metric `geo_sigma_m` (isotropic on the ground);
genuine fp32 density/logit heads under bf16 autocast (they were silently bf16-quantizing
MDN means up to ~1 km near the bbox edge); bit-exact `--resume`; and aux-target order guards.

**Honest, de-leaked generalization:** on the spatial split, within-batch image→coord
retrieval@1 is **~70× chance** (phase-4 val; phase-3 raw ≈0.026–0.031 vs a leaky train
0.79) and **flat regardless of 4× capacity** — image→location is genuinely coarse, exactly
as a continuous field predicts. Cluster-from-coords accuracy is 0.83. The phase-4 density
head localizes the modal coordinate to a **median ~20 km** (P<25 km 55.7%), with
spread↔localizability Spearman −0.43 (thin densities where the place is distinctive) and a
positive-but-weak edge-survival signal (+0.15). **Open item:** density calibration is
overconfident (HPD cov@90 0.70 vs 0.90 ideal); the hedge component bounds but does not close it.

Package wiring: `model.py` `MDNHead` (K-component Gaussian mixture over normalized ℝ²,
conditioned on z_img only); `loss.py` `mdn_nll` (+ `density_weight`); `train.py`
`--split-mode spatial_block` (default), `--geo-sigma-m`, `--density-weight`,
`--prior-floor-eps`; `inference.py` `image_location_density` / `swiss_density_heatmap`;
`eval_field.py` the §6.3 probe. Tier-C flow matching remains **not** implemented (escalation
only). Smoke tests cover the head, the loss, the audit fixes, and the phase-4 plumbing.

### 6.7 Partition-ensemble paradigm: co-association + stability (2026-06-02; co-association TRAINED in phase-4)
The pipeline produces *dozens* of partitions of the same 7.2M points across
`DR tier × k × graph × resolution × seed` (plus HDBSCAN). Any single one — e.g. the
116-cluster `native4096_k100_snn_jaccard_res100_seed0` reference — is an arbitrary slice
of a continuum (resolution sets the count). Instead of supervising the model on one such
partition, we distil the **whole ensemble** into training signal. Two terms are
implemented; both default **OFF** (weight 0) so the backbone is byte-identical until
enabled. **The co-association term is now TRAINED** — the phase-4 model of record (§6.6)
runs it at `coassoc_weight 0.2` over the canonical `native4096` Leiden ensemble; the
stability head remains available but was left off in phase-4.

1.  **Co-association contrastive (option 1, primary).** `ensemble.py` builds a
    robustness-weighted co-association `C[i,j]` = the weighted fraction of partitions
    in which `i,j` co-cluster (native runs weighted 1.0, diagnostic DR baselines
    down-weighted via `native_preferring_weight`, so demoted tiers do not dominate).
    `loss.coassociation_contrastive_loss` scores the image self-similarity matrix
    `z_img @ z_imgᵀ / τ` against the row-normalized `C` as a SupCon-style soft target,
    so the joint sphere learns the **partition-invariant** visual structure rather
    than any one arbitrary Leiden run. This directly dissolves the "157 is arbitrary"
    problem — no K is chosen. The B×B co-association is computed **within a batch**
    (never N×N over 7.2M); negative ids (HDBSCAN noise / ignore) are excluded from
    numerator and denominator. It is an image↔image objective (reads `z_img` only,
    target derived from the visual clustering) → **no location-leakage** concern.
2.  **Stability / boundary-ness head (option 3).** `model.StabilityHead` (reads
    `z_img` only) predicts a per-image typicality score; the target
    (`loss.stability_target`) is how consistently an image co-associates with its
    in-batch cluster-mates — high for "core" landscapes that survive every config,
    low for transition/ecotone images (Röstigraben, urban/rural fringe, lakeshore).
    This turns the continuum-vs-archipelago finding (s07g) into a queryable output:
    landscape-transition detection rather than a caveat. Masked BCE; rows without an
    in-batch cluster-mate (or with `ignore_index`) carry no signal.

Wiring: `JointModel` carries an optional `stability_head` and returns
`stability_logit`; `JointLoss` gains `coassoc_weight` / `coassoc_tau` /
`stability_weight`; `data.py` / `train.py` load the ensemble only when a term is
weighted (`--coassoc-weight`, `--stability-head --stability-weight`,
`--ensemble-baseline-weight`), passing per-row partition labels through the batch.
Smoke tests in `tests/test_ensemble_smoke.py` pin the co-association math (incl.
noise masking + weighting), the empty-row guard, core-vs-boundary ordering, and the
weighted-term wiring.

**Status — resolved.** The canonical `native4096` (and `native1280`) Leiden runs are now
on disk, so the co-association matrix is built from the **native** ensemble (glob
`leiden_native4096_k100_snn_jaccard_*`), not the demoted PCA tiers; the
`native_preferring_weight` guardrail is retained. The phase-4 model of record trains on it
(`coassoc_weight 0.2`); a build-time int16→int32 fix was needed after the mutual-graph
runs' ~56k communities overflowed the label guard (caught at launch by design).

**Possible future direction — option 2: multi-resolution hierarchy → hyperbolic field
(NOT implemented).** The resolution sweep (`res012 → res400`) is a coarse→fine
containment tree (alpine → alpine meadow → specific signature). Rather than a flat
joint sphere + fixed-K head, one could embed that hierarchy in a **hyperbolic
(Poincaré) space**, which represents trees with low distortion, supervised by the
multi-resolution Leiden levels. This would structurally encode the hierarchical
nature of landscape character and remove the single-resolution choice entirely. It is
a larger architectural change (non-Euclidean geometry throughout) and is recorded
here as a candidate, not a commitment. **Whether to take this direction should be
decided empirically by the embedding-structure experiment (§7)** — if the manifold is
genuinely nested-adaptive-dimensional, the hyperbolic/scale-aware representation is
warranted; if it is a flat continuum with a dominant common mode, the flat sphere +
multimodal density head is the right call.

### 6.8 Texture & architecture as deliberate signature dimensions (2026-06-19 reframe)

**The reframe.** Vegetation composition ("texture") and architectural character are treated as
**required, load-bearing components of a landscape signature — not residuals to partial out.**
That composition correlates with culture and geography is *the point* of a signature, not a
confound. The epistemic frame is **"establish + decompose," never "inject":** a Stage-1
recoverability gate proves the channel carries signal, Stage-2 decomposes per-community profiles,
and a Stage-3 *deliberate typology* is reported **alongside** the emergent canonical clustering —
never crowned over it.

**The λ-knob.** The deliberate typology is a new reduction tag through the *existing* pipeline:
**`z_repr = [z_img ; λ_f·v_texture ; λ_a·v_arch]`** (each block L2-normed), run as
`native1280_texturearch_wXpY` → s04 → s07. At λ=0 it is byte-identical to the canonical raw
clustering (which stays untouched); raising λ dials in a texture/architecture-weighted typology as
an explicit, labelled comparison axis. **Leakage contract:** the channels are
**visual/image-intrinsic only** — GBIF vegetation composition, GWR building metadata, STL and LABES
are *targets*, never channel inputs (§6.4).

**Recoverability gate — RUN** (`eval_texture_arch_gate.py` → `outputs/flora_arch_gate/`,
pre-registered in `config/texture_arch_gate_preregistration.yaml`):
-   **Architecture: building YEAR is recoverable beyond geography** — the 2026-07-06 re-gate
    (run on real geodata) finds building year the gate's strongest beyond-geography signal
    (**skill 0.24–0.33, p≈0**), while categorical class/category stays ≈ geography (not
    resolvable). This licenses the built `v_arch` channel below (year/density/footprint axes +
    a building-pixels visual descriptor); the earlier metadata-only reading (year R² ≈ 0.08) is
    superseded.
-   **Texture: recoverable as a *decomposition* target** (composition axes 1–3 R² 0.16–0.62;
    axis_1 = alpine↔lowland, R² 0.60) **but largely topography** — elevation alone predicts axis_1
    (R² 0.67) at least as well as the image, and under a stringent geo+NDVI+elevation control the
    whole-scene image *loses* on axes 1–4 (only a ~0.05 beyond-topography residual, no nonlinear
    headroom). So the gate licenses texture as a decomposition target; it does **not** establish
    that the *visible* texture adds signal beyond topography — that is exactly what the `v_texture`
    channel must show. The location-derived composition target is the effort-aware sidecar
    `graph_pipeline/floristic_field.py` → `outputs/floristic/` (3,374 patterns / 208,545 records /
    9,028 1 km cells → 6 PCA axes; axis_1 corr 0.75 with elevation, Moran's I 0.94). *(Legacy
    code/artifact names use `flora`/`floristic`; the docs use `texture`/`v_texture` — same effort.)*

**Why a texture-specific channel is necessary (not optional).** A whole-scene `TextureHead` that
predicts the 6-axis composition from `z_img` (masked-Huber aux, reads `z_img` only) was built,
validated, and trained in phase-3: out-of-block it explains **only ~12% of the predict-the-mean
null** (val Huber 0.0034 vs 0.0039; train 79% = memorized), and within elevation bands the
whole-scene signal is ≈0. Whole-scene `z_img` carries little *transferable* texture-composition
signal, so the aux head is kept as a geography-correlated decomposition target but is **off in
phase-4**. The load-bearing route is a **texture-pixels-only descriptor**:

-   **`v_texture` (Level-3 teacher route) — extraction CHECKPOINTED.** Mapillary-Vistas
    segmentation → crop to texture pixels (rest greyed) → re-embed with the DINOv3-7B teacher
    @518 → CLS 4096 = `v_texture`; a scene-with-texture-greyed control (`non_texture`) +
    `texture_fraction` are emitted too. The `bidir-vtexture` lane ran over the 108,314 candidate
    frames and was stopped 2026-07-06 19:07 at **20,096/108,314 with a clean resumable
    checkpoint** (restart the unit to resume). A **pre-registered acceptance test** (`config/texture_channel_prereg.yaml`,
    frozen 2026-06-24) gates it: PASS iff `v_texture` predicts composition **within elevation
    bands** at R² ≥ 0.10 on ≥2 axes AND beats whole-scene `z_img` by ≥ 0.07 (block-bootstrap
    p<0.05) AND the `non_texture` control stays < 0.05. On FAIL ⇒ **STOP, do not train the
    grounding head** (an accepted honest-negative outcome). Only on PASS does the
    `TextureGroundingHead` (frozen GBIF prototypes + prototype-soft target) get trained, in a
    single combined retrain. Teacher build: T1 download DONE (71,749 images); T2 embed paused/
    resumable; needed only for the head, not the acceptance test.
-   **`v_arch` (architecture channel) — BUILT (2026-07-06), untrained.** `extract_varch.py`
    building-pixels crop-and-re-embed (GWR ≤ 50 m mask; **50,956 candidates** over 7
    construction-era bands) + the **ARCH_AXES** aux target (building year / log density@100/250 m
    / log footprint area; **1,595,242 supervised rows**) + `eval_arch_within_band.py` acceptance
    (building YEAR within building-DENSITY bands + a `nonarch` scene-leakage control) +
    `--arch-head` in the trainer. Extraction and the phase-5 training run (phase-4 recipe +
    `--arch-head 0.5`, in-lane eval) are queued in the currently-stopped autonomous chain
    (`bidir-varch` → `bidir-phase5`). A zero-shot CLIP × controlled-vocabulary scoring remains a
    future variant — an interim vocabulary exists (`config/architecture_interim_vocabulary.yaml`,
    Gemma-4-E4B-rated), a placeholder pending the outstanding **Rodewald landscape-term list**
    (request now DRAFTED, send-ready: `RODEWALD_TERM_REQUEST_DRAFT.md` at the repo root — sending is
    the remaining external step).

**Status (2026-07-06 evening).** Reframe + λ-knob design fixed; recoverability gate + arch
re-gate run; whole-scene `TextureHead` trained (the ~12% negative that motivates the channel);
`v_texture` extraction checkpointed at 20,096/108,314 and `v_arch` built (untrained) — the
autonomous chain `bidir-vtexture` → `bidir-varch` → `bidir-phase5` is **stopped** (units
inactive; restart to resume). Pending: both acceptance verdicts, `TextureGroundingHead`,
phase-5 arch training, the Stage-2/3 decomposition + λ-sweep typology, and the descriptor-fusion
decision (`bidirectional_model/fusion_spec.md` — a deliberate human call). Sub-task detail: `dataset_expansion_spec.md`,
`texture_architecture_signatures_spec.md`, `texture_channel_design.md`,
`texture_grounding_summary.md`, `texture_grounding_changelog.md`.

---

## 7. Embedding-Space Structure Experiment: Adaptive & Nested Intrinsic Dimensionality

**Status (2026-07-06): COMPLETE** as the WS1/WS2 Tier-1 probes
(`s15_localizability`, `s16_gradient_field`, `s17_admin_units → s18_global_frame →
s19_unit_geometry`, `s20_stl_concordance`; pre-registration in `config/ws1_preregistration.yaml`;
s19 runs on the **validated batched-GPU path** `s19_gpu.py`). Run on **all three backbones**:
**(H1) adaptive dimensionality — supported** (per-unit local intrinsic-dimension dispersion far
exceeds the spatial-shuffle null at every level, largest across the reference Leiden communities);
**(H2) NOT cleanly nested** — zooming in *shrinks* effective dimensionality monotonically
(canton ~21 → municipality ~11 on 7B, matched-n TwoNN) but local frames **rotate** into their own
basis rather than nesting inside the parent's (noise-corrected shared dimensions 0, principal
angles ≈20–38°, fraction passing nesting 0.0) — companion write-up
`WS1_SCALE_DIMENSIONALITY_RESULTS.md`. The bias-robust intrinsic dimension anchoring these is
`s07m`'s DANCo + PH-dim consensus: **7B ~25 / ViT-H ~20 / V-JEPA2 ~13** (matched-n battery-certified,
a ~2× upward correction of the TwoNN/Levina–Bickel neighbour-MLE). The interpretation layer is
delivered — a **32-axis** cross-model **axis atlas** (axes 1–16 reproduce the registered v1 exactly;
named + externally grounded against LABES/geodata but **embedding-intrinsic**: built from the
cross-model whitened subspaces ONLY, covariates correlated post-hoc to name not define — no leakage)
+ a cross-backbone **persistence atlas** (13 STRONG / 23 MODERATE of 116 communities surviving across
both other backbones) — and the WS3 generative-VLM characterization is **complete** (2026-07-04
refresh, after the F10 capture-artifact repair; `results_1_audit.md` F10). The **WS3d
causal-ablation guard on those names is DELIVERED** (2026-07-08:
`graph_pipeline/ws3d_causal_ablation.py` — SAM3-localized concept masking vs matched-area random
controls, predicted-direction axis shift, BH-FDR — **20/32 axes saliency-confirmed; 69/296
powered concept tests CAUSAL_CONFIRMED, median 0.47σ, specificity 4.1×; 50/125 poles with ≥1
causally confirmed concept**; verdicts merged into `pole_terms.json`). Prioritized *above*
further bidirectional-model work (2026-06-03 decision). Full detail in
[`embedding_structure_experiment.md`](embedding_structure_experiment.md) and `future_work.md` (WS1–WS3).

### 7.0 The question
The clustering answers *"which discrete communities exist and are they robust?"* It does not
answer how the DINOv3 visual manifold is **organized by geographic scale**. Hypothesis: a
geographic area is described by an **adaptive** number of dimensions (simple, monotonous
places occupy a thin low-rank cloud; complex places span many more directions), and **larger
areas may be describable by a smaller subspace that all their sub-areas share** — landscape
character may decompose into **nested subspaces by spatial scale** (a regional common mode
every child inherits, plus child-specific residual directions).

### 7.1 Conceptual reframe (what is actually measured)
- **A place is a *cloud*, not a vector** — DINOv3 has no geographic axes, so an area is a
  *distribution* over the visual manifold, and we measure properties of that cloud.
- **"Dimensions needed" = effective rank / local intrinsic dimension (ID)** of the cloud
  (TwoNN + PCA participation ratio + 90%-variance MDL rank).
- **"Shared dimensions" = shared *subspace*, measured basis-free** via principal angles /
  Grassmann distance — never raw coordinate overlap (the basis is entangled/arbitrary).
- **Common-mode caveat** — the universal "dashcam grammar" (road/sky/horizon, the pre-norm
  mean + top PCs) is shared by *all* images; the geographic signature lives in the residual,
  so every shared-subspace result is reported relative to the global common mode.

### 7.2 Experiment 1 — administrative-hierarchy pilot (canton → district → municipality)
Per-unit local PCA of each unit's image cloud at all three nested admin levels, measuring:
(1) **adaptive dim** — does local ID track within-unit visual heterogeneity? (2) **nesting** —
is a child's subspace contained in its parent's (small leading principal angles)? (3)
**intersection vs union** — is a parent *lower*-dim (defined by what all children share) or
*higher*-dim (the union of distinct child characters)? Validates the method on a legible tree.

### 7.3 Subsequent full-scale experiments
H3 multi-resolution hierarchy (resolution-free ID-vs-scale curve); per-Leiden/HDBSCAN-cluster
local ID (tight low-ID = crisp signature, high-ID/noisy = gradient slice — ties to the `s07h`
cross-paradigm gate); full-data cross-scale subspace nesting → a Grassmann-distance dendrogram
of regional subspaces; MDL reconstruction-variance curves; and the topological complement via
the existing full-data H0 (`s07i`) / clusterability (`s07g`) probes.

### 7.4 Scope, tools, defensibility
Reuses `rigor.py` TwoNN, `s07g`/`s07i`, `s03` PCA, and the existing geodata/LABES joins; the
only new code is per-region/per-scale local PCA + principal-angle analysis. **Read-only,
full-data, training-free, leakage-free**, on the **raw native tag** (a global DR would pre-mix
the scale structure). Like the other standalone rigor steps it is **not** wired into
`run_pipeline.STEPS`. The clustering tells us *that* robust structure exists and whether it is
lumpy or graded; the **dimensional/nesting structure itself requires this dedicated probe** —
clustering alone will not reveal it.
