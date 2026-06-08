# Swiss Landscape Signatures Project: Overview & Status

This document defines the technical architecture, design abstractions, and current execution status of the 14-step computational pipeline used to process, cluster, and validate street-level visual landscape signatures across Switzerland.

Last Updated: **2026-06-08**

> **Current state (2026-06-08).** **Headline finding: the embedding is a CONTINUUM, now
> triangulated by four independent instruments** — the dip is unimodal, H0 persistent homology is
> one connected piece (post bridge-edge fix), HDBSCAN noise ~63%, and the rebuilt
> **density-mode-persistence gap (V2) finds 0 persistent modes on all three backbones** (7B gap
> −12.49 / vith −14.31 / vjepa2 −15.61, k=100, none fire — the continuum is **representation-general**,
> spanning both the DINOv3 and the V-JEPA 2.1 families). Intrinsic dimension **~7–13**
> (Levina–Bickel). Leiden communities are **modes within a gradient**, not discrete islands;
> per-community defensibility is decided by the cross-paradigm gate. A **third backbone, V-JEPA 2.1
> (`native1664`, a different representation FAMILY)** shows the continuum is **representation-general**:
> the leading ~32-D subspace agrees ≈0.90 cross-family (within-DINOv3 partition AMI 0.68 → DINO↔JEPA
> 0.53). Two interpretation deliverables are in — a 16-axis cross-model **axis atlas** and a
> cross-backbone **persistence atlas** — feeding a staged generative-VLM characterization (open
> vocabulary, two independent-lab VLMs). The per-backbone gap/mode refresh is **complete** (all
> three backbones continuum). **In progress:** the DR-parity lane, the WS1/WS2 Tier-1 probes
> (s15–s20 × 3 backbones — 7B done with first result in, vith running), the `s07k` k=50/200
> gap-scale check, and the staged VLM run — re-sequenced 2026-06-08 to run the GPU and CPU lanes in
> parallel (s19's null linear algebra ported to a validated GPU path; gap-refresh decoupled to run
> on the freed CPU).
> The bidirectional model (§6) remains coords-only-trained; its continuous heads are coded, untrained.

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
   Anchored on the raw canonical clustering, we test which communities persist across the two embedding backbones (DINOv3 7B vs. ViT-H/16+), across the diagnostic representations (raw vs. PCA vs. UMAP/PaCMAP), and across parameters (neighborhood size $k$, resolution $\gamma$, random seeds). Communities that persistently survive are treated as candidate landscape signatures; transient groupings are rejected as algorithm-specific artifacts.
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
> ~100–120 seed-stable communities with 0 singletons (native4096 ≈116, native1280 ≈103), the same
> clean resolution sweep, and the same fragmentation of k=200 / mutual graphs — strong cross-backbone
> agreement on the raw embeddings. **Remaining:** the `s07f` scoreboard at the end of the V-JEPA
> chain — the corrected `s07e` and the refreshed `s14`s landed 2026-06-05 (the "[ACTIVE SWEEP]"
> flags below track the diagnostic PCA/UMAP/PaCMAP baselines, not the canonical native runs).
>
> **Cross-backbone status (2026-06-07):** with the verified row-map alignment, the two backbones
> **agree** — Leiden AMI **0.68** (~76% of the seed ceiling) and shared manifold geometry (CKA
> 0.90, pair-Spearman 0.91, via the full `s07l_geometry_concordance` pass, completed 2026-06-06:
> full-data kNN-overlap J@100 0.31 vs 0.66–0.70 within-model DR ceilings — global shape shared,
> fine local neighborhoods partly model-specific) — consistent with arbitrary cuts of a shared
> continuum, not model-specific structure. Cross-variant joins REQUIRE
> `outputs/cross_variant_alignment.parquet` (`CROSS_VARIANT_ALIGNMENT` env); manifest meta/sidecars
> are valid only with `META_ALIGNMENT_REPAIRED.marker` present (forensics: `results_1_audit.md`
> F8). Sidecar-dependent validations were refreshed on the repaired inputs 2026-06-05. A third
> backbone (**V-JEPA 2.1 ViT-G, `native1664`**, a different representation FAMILY) is fully
> extracted (4989/4989, 2026-06-07) and running the identical pipeline + geometry test, to test
> representation-generality of the continuum.

### Phase 1: Data Preparation & Compression
*   **Step 01: Manifest Construction (`s01_manifest.py`)** [COMPLETE]
    *   Builds the master database mapping 7.2M images to Swiss national coordinates.
*   **Step 02: Embedding Normalization (`s02_normalize.py`)** [COMPLETE]
    *   L2-normalization for cosine-similarity equivalence in Euclidean space.
*   **Step 03: PCA & Non-Linear DR (`s03_pca.py`, `s03b_nonlinear_dr.py`)** [ACTIVE SWEEP]
    *   Linear PCA computed at **128D, 256D, 512D, and 1024D** tiers. 
    *   Non-linear DR (UMAP at 64D/128D, PaCMAP at 128D) is refitted from the high-fidelity `pca1024` manifold for the **7B** backbone to prevent bottlenecking, and directly from the raw `native1280` space for the **vith16plus** backbone.
    *   Topological fidelity is evaluated via pool-based neighborhood preservation recall scores.

### Phase 2: Graph Construction
*   **Step 04: FAISS kNN Search (`s04_faiss_knn.py`)** [ACTIVE SWEEP]
    *   GPU-accelerated index construction with batch-size scaling to prevent VRAM exhaustion.
    *   Computes kNN neighbors for all $k \in \{50, 100, 200\}$ across all target reduction tags.
*   **Step 05: Graph Construction (`s05_graph.py`)** [ACTIVE SWEEP]
    *   Computes Shared-Nearest-Neighbor (SNN) Jaccard similarities in parallel using an ultra-fast Numba-compiled edgewise search routine.
    *   Optimized with low-memory degree computation and memory-safe connected components analysis to prevent scipy-level RAM exhaustion on massive graphs (2.3B edges for $k=200$).

### Phase 3: Community Detection & Stability
*   **Step 06: Leiden Community Detection (`leiden_parallel.py`)** [ACTIVE SWEEP]
    *   Runs a fractional grid of 13 Leiden runs (varying seeds, resolutions, $k$ values, and graph filters) on all target dimensionality reduction tags.
    *   Fully migrated to GPU-acceleration using **RAPIDS cuGraph** (`cugraph.leiden`) on the local NVIDIA GeForce RTX 5090.
    *   Unified Memory allocation (`rmm.reinitialize(managed_memory=True)`) is engaged inside the child processes to dynamically scale VRAM without fragmentation, keeping a sequential single-worker queue (`LEIDEN_MAX_PARALLEL=1`).
    *   The CPU `igraph` + `leidenalg` path remains active as an automatic fallback.
*   **Step 07: Cluster Stability & DR Method Comparison (`s07_stability.py`, `s07c_dr_comparison.py`)** [ACTIVE SWEEP]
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

## 5. Active & Immediate Next Steps: The P0–P6 Multi-Backbone Benchmarking Grid

We have initialized a comprehensive multi-method, cross-backbone comparison sweep. The target matrix we are filling is defined below:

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
* **P6 — Joint Cross-Backbone Synthesis**: Execute the `s07e` cross-method consensus mapping and `s07f` configurations benchmark across both backbones, calibrate the spatial/geodata gates from `s13` null distributions, and compile the final `s14` candidate-signature master parquets.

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

**Clusterability — is it lumpy or a continuum? (`s07g_clusterability.py`).** Intrinsic dimension (TwoNN with near-duplicate masking at `tol=0.05` to avoid sequence-frame contamination) + dip-test effect size + HDBSCAN noise + the bridge-corrected H0 verdict. Both backbones are confirmed **continuum-leaning**.

**Duplicate embeddings — investigated & handled.** `image_id` is 100% unique; ~14% of points have an exact-embedding twin at the same coordinate. `s11c_location_weighted.py` reports **frame- vs location-weighted** cluster size, spatial coherence, and STL purity (50 m cell). Result: robust — location/frame coherence ratio 1.02, STL purity unchanged — so signatures are not capture-density artifacts.

**Known-answer validation of the instruments (2026-06-05).** The audit above *hardens* the instruments; the synthetic battery *proves they read correctly*. `synthetic_validation.py` runs the **real steps** (`LANDSCAPE_VARIANT=synthetic`, CPU-forced) on datasets with **known** answers (discrete blobs, a true continuum, exact intrinsic dimensions ± a 30 %-twin variant, bridged blobs, an overlap dose-response) and scores each instrument against ground truth — one that mis-reads a known answer is disqualified. **Full-scale (n = 150 k): all checks pass.** It confirms the continuum/archipelago verdict stack (true continuum ⇒ continuum, with the *same EOM collapse* seen on the real data), Levina–Bickel intrinsic-dim accuracy (TwoNN ~1.5× high → upper bound only), and the characterized limits that constrain real-data wording (gap = concentration not multimodality → descriptor only; soft-mix ambiguity one-directional; H0 chains thin bridges). The companion real-data **s07j** ID cross-check and **s07k** sensitivity report ran on both backbones (rc = 0). Details: `methods_summary.md` §6b.8.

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

### 6.1 Current state — the dual-encoder is the backbone, not a throwaway
The implemented `bidirectional_model/` is a CLIP-style **dual-encoder** (symmetric
InfoNCE + optional geo-Gaussian soft targets + a Map-B Leiden-cluster head). Its
shared **256-D joint sphere is exactly the continuous high-dimensional
representation** this section targets: continuous Fourier coordinate conditioning
aligned to visual landscape signatures. It is the *backbone* of the field, not a
predecessor to be replaced. The trained coords-only checkpoint
(`checkpoints/phase1/`) reaches image→coord retrieval@1 ≈ 0.50 within a 2048-sample
batch (~2.5 km soft kernel) — real, smoothly-varying landscape signal at coarse
spatial resolution, consistent with a continuous field rather than pinpoint
localization.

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
-   Burst-aware train/val splits (already implemented) to prevent pano-level leak.

**Implemented as `bidirectional_model/eval_field.py`** (runs against the *existing*
coords-only checkpoint — no density head needed; it estimates the densities
non-parametrically from embedding-space kNN). It computes, for both the raw DINOv3
embedding and the trained joint sphere: (1) the conditional−prior log-likelihood
gain in nats/bits (a lower bound on I(image; location)) via similarity-weighted kNN
kernel-density estimates against a coverage-prior KDE at the same held-out location;
(2) median neighbor-vs-random geographic distance; (3) Leiden-cluster, LABES, and
(if available) STL agreement of embedding neighbors vs. random pairs. All on
subsamples (no dense all-pairs). It emits a JSON + a Markdown verdict. This is the
cheap go/no-go to run *before* training the density heads.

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

### 6.5 Phased implementation
1.  **Phase A**: Consolidate the continuous joint manifold (the representation of
    record) on frozen DINOv3 embeddings + run the §6.3 landscape-vs-coverage
    characterization. (Decision point: confirm the field is landscape-driven before
    investing further.)
2.  **Phase B**: Continuous mixture-density query heads for both directions +
    coverage-bias-corrected Swiss heatmaps + location→signature/medoid surfacing.
3.  **Phase C** *(escalation only)*: Euclidean ℝ² flow matching + CFG + ODE density
    for multimodal/sharp cases the mixture-density head under-fits.
4.  **Phase D**: WebApp integration + production API + cross-backbone benchmarks.

### 6.6 Implementation status (2026-05-30) — coded, not yet trained
The package is wired for the continuous-first plan; **no training has been run** for
the new heads.
-   `model.py`: `MDNHead` (full-covariance K-component Gaussian mixture over
    normalized ℝ², conditioned on z_img only) + `MDNParams`; `JointModel` now carries
    an optional `density_head` and returns `density_params`.
-   `loss.py`: `mdn_log_prob` / `mdn_nll` (closed-form GMM log-likelihood); `JointLoss`
    gains a `density_weight` term (default 0 so the contrastive backbone is unchanged
    when no head is attached; the trainer sets it to 1.0).
-   `train.py`: `--no-density-head` / `--density-components` / `--density-weight`;
    the density head is on by default. Forward path stays `coords_only` (leakage-safe).
-   `inference.py`: rebuilds the density head from the stored config (old checkpoints
    load cleanly with no phantom head); `image_location_density`,
    `density_logprob_grid`, `swiss_density_heatmap` evaluate the continuous density /
    CH-wide heatmaps.
-   `eval_field.py`: the §6.3 go/no-go probe (runs on the existing checkpoint).
-   Tier-C flow matching is **not** implemented (escalation only).
-   Smoke tests cover the head (valid Cholesky, plugs into `JointModel`), the loss
    (integrates to 1, differentiable/minimizes, gradient flow, weighted-term wiring).

### 6.7 Partition-ensemble paradigm: co-association + stability (2026-06-02) — coded, not yet trained
The pipeline produces *dozens* of partitions of the same 7.2M points across
`DR tier × k × graph × resolution × seed` (plus HDBSCAN). Any single one — e.g. the
157-cluster `pca256_k100_snn_jaccard_res100_seed0` reference — is an arbitrary slice
of a continuum (resolution sets the count; the `pca256` tier is now a *demoted*
diagnostic baseline). Instead of supervising the model on one such partition, we
distil the **whole ensemble** into training signal. Two terms are implemented; both
default **OFF** (weight 0) so the existing backbone is byte-identical until enabled,
and **no training has been run**.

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

**Caveat — wait for the canonical native runs.** The ensemble is currently incomplete
(PCA tiers only; `native4096`/`native1280` not yet on disk). A co-association matrix
built now would bias toward PCA-space structure; the `native_preferring_weight`
scheme is the guardrail, but the term should not be trained until the native runs
land (and ideally both backbones).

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

---

## 7. Embedding-Space Structure Experiment: Adaptive & Nested Intrinsic Dimensionality

**Status (2026-06-08): BUILT and RUNNING** as the WS1/WS2 Tier-1 probes
(`s15_localizability`, `s16_gradient_field`, `s17_admin_units → s18_global_frame →
s19_unit_geometry`, `s20_stl_concordance`; pre-registration in `config/ws1_preregistration.yaml`).
s19's nesting/null linear algebra was ported to a **validated batched-GPU path** (`s19_gpu.py`,
faithful vs CPU) on 2026-06-08 after the CPU path proved inoperably slow. **First 7B result:
adaptive dimensionality (H1) supported** — per-unit local intrinsic-dimension dispersion far
exceeds the spatial-shuffle null at every level (largest across the reference Leiden communities);
the cross-chain Grassmann nesting (H2) verdict is still computing, and vith16plus/vjepa2 are
following. The interpretation layer is delivered — a 16-axis cross-model **axis atlas** (named +
externally grounded against LABES/geodata) + a cross-backbone **persistence atlas** (13 STRONG / 23
MODERATE of 116 communities surviving across both other backbones) — feeding the WS3 generative-VLM
characterization. Prioritized *above* further bidirectional-model
work (2026-06-03 decision). Full detail in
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
