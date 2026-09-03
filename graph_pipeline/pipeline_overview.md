# Graph-Based Embedding Analysis Pipeline: Swiss Landscape Signatures

This document defines the technical architecture and current status of the 14-step computational pipeline used to process, cluster, and validate **7.2 million** landscape image embeddings (**DINOv3 7B** features).

> **⚠️ Status (2026-06-04) — this is an early 7B-only architecture sketch; several flags below are
> historical and out of date.** The **live run status** lives in `../overview.md` and
> `../pipeline_run_summary_1.md`. The **canonical raw-graph clustering is COMPLETE
> for all three backbones** — `native4096` (7B, zero DR), `native1280` (ViT-H/16+) and `native1664`
> (V-JEPA 2.1, a different model family) — each yielding ~100–120 seed-stable communities at the
> reference config (k=100, snn_jaccard, res=1.0; **116 / 103 / 113**); steps
> 04–14 and the LABES sidecar (now **36** indicators) have all run. The canonical pathway clusters
> the raw space directly, bypassing the PCA tiers.

## 1. Project Context & Scale
*   **Dataset**: 7,215,142 landscape images covering all of Switzerland.
*   **Embeddings**: **DINOv3 7B** vision transformer features (4,096 dimensions).
*   **Coordinate System**: EPSG:2056 (Swiss LV95 / CH1903+).
*   **Hardware Profile**: Optimized for 125GB RAM nodes with high-core counts (24+ vCPUs) and GPU-accelerated FAISS.

## 2. Global Configuration & Performance
*   **Data Flow**: Checkpoint-driven with contiguous `memmap` storage to handle the ~60GB primary feature array.
*   **Resiliency**: Mid-fit checkpointing in Step 03 and segfault-recovery logic in Step 06 ensure robustness against system-level interrupts.

---

## 3. Pipeline Specification & Current Status

### Phase 1: Data Preparation & Compression
*   **Step 01: Manifest Construction (`s01_manifest.py`)** [COMPLETE]
    *   Builds the master index mapping 7.2M images to LV95 coordinates.
*   **Step 02: Embedding Normalization (`s02_normalize.py`)** [COMPLETE]
    *   L2-normalization for cosine-similarity equivalence.
*   **Step 03: PCA Compression & Diagnostics (`s03_pca.py`)** [COMPLETE]
    *   **Result**: Computes linear compression baselines. Designates **256D** as the reference PCA baseline anchor for secondary comparison (achieved ~67% recall@50). The canonical clustering pathway bypasses this step and clusters the raw space directly.

### Phase 2: Graph Construction
*   **Step 04: FAISS kNN Search (`s04_faiss_knn.py`)** [COMPLETE]
    *   **Configuration**: GPU-accelerated `IVFFlat` index ($k=50, 100, 200$, $nlist=4096, nprobe=128$).
    *   **Status**: All $k$ values ($k=50, 100, 200$) successfully computed and saved as `.npy` files.
*   **Step 05: Graph Construction (`s05_graph.py`)** [COMPLETE]
    *   Generates shared-nearest-neighbor (SNN) sparse adjacency matrices.
    *   **Status**: Built for all three backbones at all $k$ (the earlier SNN-assembly memory crash was resolved by chunked directed-CSR construction, the connected-components bypass, and skipping setdiag/eliminate_zeros on huge graphs). native4096 k=200 = 2.3B edges; native1280 k=200 = 2.36B edges.

### Phase 3: Community Detection & Stability
*   **Step 06: Leiden Community Detection (`leiden_parallel.py`)** [COMPLETE]
    *   Fractional grid of 13 Leiden runs (res 0.25 to 4.0); GPU cuGraph with a spawn-not-fork + bounded-join worker model (CPU igraph/leidenalg fallback). 13/13 runs done for all three backbones (116 / 103 / 113 communities at the reference config).
*   **Step 07: Cluster Stability Diagnostics (`s07_stability.py`)**
*   **Step 08: Medoid Extraction (`s08_medoids.py`)**

### Phase 4: Validation & Finalization
*   **Step 09-11**: Auxiliary HDBSCAN (full-data, GPU-MST via `s09_gpu_mst.py`), UMAP 2D projections, and geographic continuity validation.
*   **Step 12: External Validation (`s12_external.py`)** [COMPLETE]
    *   Chunked spatial join against the Swiss Landschaftstypologie (STL); per-cluster purity, Shannon entropy, and chance-aware enrichment (`s12b`).
*   **Step 13-14**: Negative-control permutation p-values (BH-FDR `q`) and Final Master Parquet assembly. [COMPLETE for native4096; native1280 pending the rigor tail.]

---

## 4. Advanced Enrichment Workflows (Sidecars)

### LABES Indicator Integration v2 (`labes_enrich.py`)
**[MATURE / PRODUCTION READY]**
The pipeline now includes a fully spec-driven enrichment system for socio-environmental indicators.
*   **Single Source of Truth**: `config/labes_indicators.yaml` defines 36 indicators (post-2026-05-14 audit).
*   **Multi-Phase Execution**:
    *   **Phase A (Social)**: Municipal survey data (perceived beauty, identity).
    *   **Phase B (Spatial)**: Polygon-based joins (mesh size, agricultural diversity).
    *   **Phase C (Raster/Grid)**: 100m Arealstatistik point lattice (forest, alpine pasture), elevation and sprawl sampling.
    *   **Phase D (Distance)**: Precise vector distances to infrastructure.
*   **Validation Logic**: Includes a `validation_report.md` with "rigor-checks" and landmark sampling against known ground-truth points.
*   **Stable Schema**: Emits a sidecar parquet with a fixed schema, ensuring downstream compatibility even if individual indicators fail or are skipped.

### Infrastructure Enrichment (`geodata_enrich_v2.py`)
*   Exact geometry distances (not centroids) to TLM3D/GWR features using `STRtree` spatial indexing.

---

## 5. Remaining High-Priority Tasks
*(The original kNN / external-validation items here are DONE — see the status banner. Current
priorities, per `../pipeline_run_summary_1.md`:)*
1.  **native1280 rigor tail**: `s09 → s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14`.
2.  **Joint cross-backbone synthesis**: `s07e`/`s07f` benchmark + `s14` candidate-signature master parquets across all three backbones (the headline model-invariant-signature evidence), plus spatial/geodata gate calibration from the `s13` nulls. **All cross-variant joins MUST go through `outputs/cross_variant_alignment.parquet` (`CROSS_VARIANT_ALIGNMENT` env) — positional image_id is scrambled across variants (F8, 2026-06-05; corrected cross-backbone AMI 0.68 vs the scrambled 0.05; meta/sidecars repaired by `repair_meta_alignment.py`). Geometry-level concordance: `s07l_geometry_concordance.py`.**
3.  **Embedding-Space Structure Experiment**: adaptive/nested intrinsic-dimensionality probe (see `../embedding_structure_experiment.md`).
