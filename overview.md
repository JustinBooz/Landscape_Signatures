# Landscape Signatures Project Overview

## Current Status (2026-05-15)
The pipeline is currently in **Phase 2: Graph Construction (Step 05)**.

### Pipeline Progress
- **Phase 1 (Preparation)**: [COMPLETE] (Manifest, Normalization, 256D PCA)
- **Phase 2 (Graphing)**: [/] 
    - Step 04 (kNN): [COMPLETE] (k=50, 100, 200 all finished)
    - Step 05 (Graph): [ACTIVE]
        - Symmetric, Mutual, and SNN Jaccard graphs (k=100) are COMPLETE.
        - `mutual_snn_jaccard` is currently being computed with disk-based chunked checkpointing.
- **Phase 3 (Clustering)**: [READY]
    - Step 06 (Leiden): Optimized for parallelism (5 workers) and group-aware batching to minimize redundant graph loads.
- **Phase 4 (Validation)**: [READY] (Stability, Medoids, Spatial Validation, Negative Controls)

### Recent Updates & Optimizations
- **SNN Graph Resilience (Step 05)**: Implemented chunk-level disk checkpointing for SNN Jaccard assembly. If the pipeline crashes, it now resumes from the last 5,000-row chunk instead of restarting.
- **Leiden Optimization (Step 06)**: 
    - **Group-Aware Batching**: Workers now load the 6GB SNN Jaccard graph once and run multiple (res, seed) pairs sequentially, reducing total graph loads from 11 to 5.
    - **Parallelism**: Increased to 5 concurrent workers, tailored for 125GB RAM headroom.
    - **Robustness**: Implemented a two-tier retry cascade (n_iterations=10 then n_iterations=5) and 45-minute timeouts to handle memory-related segfaults (Exit Code 11).
- **Bug Fixes**: Fixed a `FileNotFoundError` in Step 6 that would have triggered for missing k=50/k=200 graphs.

### Active Issues
- **Monitoring Step 05**: Currently processing `mutual_snn_jaccard`. Chunks are being saved to `outputs/checkpoints_snn_k100_pca256/`.

### Configurations
- **Selected PCA**: 256D
- **kNN K**: 100 (Primary)
- **Graph Type**: `snn_jaccard` (Target)
- **Leiden Workers**: 5
