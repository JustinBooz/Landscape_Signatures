# Methodology Summary: Graph-Based Landscape Signature Identification

## 1. Overview
This study utilizes a high-throughput computational pipeline to identify and categorize "visual landscape signatures" across Switzerland. By processing 7,215,142 high-resolution street-level images, we derive a data-driven, visually-grounded typology that captures both visual aesthetics and socio-environmental contexts.

### 1.1 Scientific Purpose & Comparative Paradigm

**Canonical pipeline — Direct Raw Graph Clustering (gold standard).** The primary, canonical
clustering is performed on the **raw embeddings directly, with no dimensionality reduction**:
the full DINOv3 feature space (`native4096` for the 7B backbone, `native1280` for ViT-H/16+) is
fed straight into the kNN → SNN-Jaccard → Leiden graph pipeline. This is the most defensible
partition because it incurs **zero information loss and no DR-induced distortion** — the
community structure is read directly from the visual manifold. All dimensionality reductions
(linear PCA at 128/256/512/1024D; non-linear UMAP/PaCMAP) are treated as **secondary diagnostic
baselines** used only to test robustness and recoverability of the raw clustering — they are
**not** canonical candidates. (Where UMAP/PaCMAP are computed, they are fit on the **full** raw
embeddings; subset-fitting is treated as a diagnostic shortcut and is never used for a canonical
result.)

The cross-variant benchmarking paradigm then serves two goals:
1. **Model-Invariant Signature Identification**: We isolate communities that persistently cluster together across the two embedding backbones and across the diagnostic representations (raw vs. PCA vs. UMAP vs. PaCMAP) and parameter grids. Communities that persist — anchored on the **raw** canonical clustering — are treated as candidate landscape signatures; transient ones are filtered out as projection artifacts.
2. **Robustness & Cost Benchmarking** (NOT "optimal DR" selection — no representation is ever promoted): We benchmark the canonical raw clustering against every diagnostic baseline on topological fidelity (FAISS recall), geographic purity (Shannon entropy vs. Swiss Landschaftstypologie STL), and socio-environmental alignment (36 BAFU LABES v2 indicators) — quantifying how much (if anything) DR costs relative to clustering the raw space. **Clustering paradigm is itself a co-equal axis**: structure in the raw embeddings must be recovered by graph (Leiden), density (HDBSCAN), centroid (spherical k-means) and probabilistic (soft vMF/Gaussian mixture) methods alike, with cross-paradigm agreement (and a full-data H0 persistence / clusterability check) as first-class evidence. Where paradigms disagree marks a fragile, gradient-slice "cluster", which is informative rather than a nuisance.

---

## 2. Dataset Engineering & Acquisition

### 2.1 Primary Data Source
The primary imagery for this study is sourced from **Mapillary**, a crowdsourced street-level imagery platform. The dataset captures a comprehensive spatial cross-section of the Swiss landscape, representing diverse environments from dense urban centers to high-alpine regions.

### 2.2 Spatial Sampling & Engineering
The raw dataset consists of 7,215,142 images, curated through a multi-stage engineering process:
*   **Geographic Filtering**: Imagery is strictly bounded to the Swiss national territory (CH1903+ / LV95 coordinate system).
*   **Burst & Redundancy Management**: High-frequency spatial sampling (bursts) is addressed during manifest construction by flagging images with identical geographic coordinates (`is_duplicate_coord` flag), allowing for statistical control of over-sampled locations.
*   **Panorama & Resolution Handling**: To account for variable aspect ratios and panoramic imagery, the extraction pipeline employs an **adaptive transform** logic. Images are dynamically resized along their shortest edge to 518 pixels and subsequently **center-cropped** to a standard 518x518 square before feature extraction.
*   **Dual-Image Ingestion**: The engineering pipeline processes image pairs (e.g., sequential frames or dual-camera captures) as unified WebDataset samples, ensuring consistent coordinate assignment across multi-image bursts.
*   **Manifest Integration**: A unified spatial manifest links each unique image ID to its precise LV95 coordinates and embedding shard location, supporting atomic resumption and distributed graph construction.

---

## 3. Visual Representation & Multi-Variant Support

To validate model-agnostic visual patterns, the pipeline is fully engineered for multi-variant execution (`LANDSCAPE_VARIANT`). Backbones are a **comparison axis, not separate pipelines** — every backbone is cross-compared across every paradigm/DR/parameter permutation:
1.  **`7b` (Default operational baseline)**: **DINOv3 ViT-7B16** features extracting 4,096-dimensional embeddings ($D=4096$, tag `native4096`) capturing complex architectural styles, land-cover patterns, and topographical nuances.
2.  **`vith16plus` (within-family DINOv3 comparison)**: **DINOv3 ViT-H/16+**, 1,280-dimensional ($D=1280$, tag `native1280`).
3.  **`vjepa2` (cross-FAMILY generality test, added 2026-06-05)**: **V-JEPA 2.1 ViT-G/16 @384px**, 1,664-dimensional ($D=1664$, tag `native1664`). A *different representation family* — JEPA latent-prediction vs DINO self-distillation — extracted via the native image path (not the 18-frame video protocol). Its purpose is to test whether the continuum finding is representation-general or DINOv3-specific. Location-derived sidecars (geodata/LABES/nuisance) are **projected** from vith16plus by exact (shard, sample_key, image_type) key, never recomputed.

### 3.1 Normalization & Storage
Embeddings are L2-normalized to ensure that cosine similarity is mathematically equivalent to Euclidean distance, facilitating downstream clustering. To manage the ~60GB primary dataset within a 125GB RAM constraint, features are stored as a contiguous 16-bit floating-point (`float16`) memory-mapped array, with on-the-fly 32-bit upcasting for computational precision.

---

## 4. Representation Tiers & Tag Abstraction

The canonical clustering runs on the **raw, full-dimensional embeddings** (the `native4096` /
`native1280` tags — see §4.0). Dimensionality reduction is applied only to build **secondary
diagnostic baselines** against which the raw clustering's robustness is measured. All
representations flow through the same downstream code via a **Reduction Tag** abstraction:
*   **Raw / no-DR (CANONICAL, `native{D}`)**: The full DINOv3 feature space (4096D for 7B, 1280D for ViT-H/16+), L2-normalized, fed directly into kNN → SNN-Jaccard → Leiden. Zero information loss, no DR distortion. `native1280` kNN fits the GPU FAISS IVFFlat index directly (~18 GB fp16); `native4096` (~59 GB fp16, exceeds 32 GB VRAM) is searched with a **sharded GPU IVFFlat** (the base is split into sequential GPU passes and the top-k merged) — exact-IVF, full-data, no quantization or sub-sampling. This is the gold-standard partition.
*   **Linear PCA (`s03_pca.py`, `s03c_pca_extra.py`) — diagnostic baseline**: Out-of-core Incremental PCA at **128D, 256D, 512D, 1024D** tiers (cumulative explained variance 0.60 / 0.69 / 0.78 / 0.87). Used to quantify how much neighborhood structure (if any) is lost by linear compression relative to the raw canonical. `pca256` is retained as the legacy PCA anchor (it is *not* the canonical). The embedding's intrinsic dimension is **~7–13 (Levina–Bickel, the gated estimator; ~7 at the gap instrument's `density_k=100`, ~11–13 at the s07j dedup-collapsed convention; TwoNN runs higher and is reported as an upper indication only)** — far below even 256D across all three backbones, so PCA is expected to track the raw clustering closely; the baseline confirms this rather than assuming it.
*   **Non-Linear DR (`s03b_nonlinear_dr.py`) — diagnostic baseline**: UMAP and PaCMAP at 64D and 128D, fit **directly on the full raw embeddings** (no PCA front-end, no subset-fitting). cuML GPU UMAP and PaCMAP are run full-data (RAPIDS managed-memory / out-of-core batched transform); topological preservation vs. the raw space is scored by kNN neighbor recall. Treated strictly as comparison baselines, never canonical.
*   **Reference-Only Sweep (`REFERENCE_ONLY=1`)**: Restricts downstream clustering parameters to a single target config for rapid comparative benchmarking across reduction methods.

---

## 5. Manifold Learning & Graph Construction

### 5.1 Approximate Nearest Neighbor (ANN) Search
We utilize the **FAISS** (Facebook AI Similarity Search) library with a GPU-accelerated **IVFFlat** index. To scale without OOM, search is performed in mini-batches of 10,000 vectors, computing nearest neighbors for every point at three scales: $k \in \{50, 100, 200\}$.

### 5.2 Numba-Accelerated Shared-Nearest-Neighbor (SNN) Graph
The kNN results are transformed into a sparse adjacency matrix. We employ a **Shared-Nearest-Neighbor (SNN)** approach, where edge weights are defined by the Jaccard similarity of the neighbor sets between any two points. 
*   **Performance Optimization**: Computed in parallel via Numba-compiled direct and masked SNN-Jaccard algorithms (`s05_graph.py`).
*   **Memory Safeguards**: Low-RAM degree computation (`np.diff(graph.indptr)`) and connected-components bypass for graphs exceeding 500M edges prevent SciPy-level memory allocation crashes.

---

## 6. Community Detection & Stability

### 6.1 Leiden Clustering
Community detection is performed using the **Leiden algorithm** to optimize modularity:
*   **Resolution Tuning**: We execute a multi-resolution grid ($ \gamma \in \{0.25, 0.5, 1.0, 2.0, 4.0\} $) to identify signatures at varying scales, from broad regional patterns to hyper-local architectural nuances.
*   **GPU Acceleration (`cugraph.leiden`)**: When an NVIDIA GPU is available (specifically the local **GeForce RTX 5090 with 32GB VRAM**), the fractional grid runs on the GPU using **RAPIDS cuGraph**, yielding massive speedups (~10x faster) over CPU.
*   **VRAM Stability & Unified Memory**: Because GPU runs are memory-intensive, we configure the **RAPIDS Memory Manager (RMM)** in child processes to run with Unified Memory (`rmm.reinitialize(managed_memory=True)`). This allows cuGraph to dynamically manage memory allocations and safely oversubscribe/swap to the system's 125GB RAM if needed, preventing CUDA out-of-memory crashes. We enforce sequential worker execution (`LEIDEN_MAX_PARALLEL=1`) to completely prevent VRAM fragmentation.
*   **CPU Fallback & Weak-Edge Pruning**: If a GPU is not present, the pipeline falls back automatically to the CPU `igraph` + `leidenalg` path. For massive graphs (e.g. $k=200$ with > 800M edges), a weak-edge pruning step removes connections with Jaccard similarities below 0.08, protecting the igraph C-core from peak-RAM allocation exhaustion.
*   **Robustness Diagnostics**: Cluster stability is evaluated using a **13-run fractional grid** scored with the **Adjusted Rand Index (ARI)** / **Normalized Mutual Information (NMI)** (global) and, per cluster, best-match Jaccard plus a stricter **bidirectional (split- and merge-penalizing) Jaccard** across varying seeds, resolutions, $k$ values, and graph filters.
*   **Weak-edge pruning** is a single configurable threshold (`PRUNE_JACCARD_MIN`) applied identically on the GPU (cuGraph) and CPU (igraph) paths, so results are comparable across $k$ rather than only the largest graph being pruned.

---

## 6b. Falsification, Cross-Paradigm Triangulation & Robustness

Because every clustering algorithm returns a partition whether or not partitions exist, we do not treat Leiden communities as signatures on their own. A community is reported as a **candidate landscape signature** only if it survives a layered, pre-registered falsification battery — and the discrete-signature claim is itself gated by a global clusterability test. Following the **2026-06-04 scientific audit**, these steps were hardened and corrected.

### 6b.1 Clusterability (continuum vs. archipelago)
Before defending discrete partitions we test whether the embedding is genuinely lumpy or a smooth gradient:
*   **TwoNN Intrinsic Dimension**: Evaluated on the full 7.2M dataset using the nearest-neighbor distances from `s04`, with sequence-frame duplicates masked (`tol=0.05`) to prevent dimension collapse.
*   **Hartigan Dip Test of Unimodality (`s07g_clusterability.py`)**: To avoid the over-powering effect at $n = 7.2$M (which yields $p \approx 0$ for arbitrary small fluctuations), unimodality is judged by the **dip statistic magnitude (effect size) against a threshold of 0.01**. The result (dip ≈ 0.0039) indicates the neighbor distance distribution is unimodal (continuum-leaning).
*   **H0 Persistent Homology (`s07i_persistent_homology.py`)**: Reads single-linkage death times off the minimum spanning tree of the k=100 kNN graph over all 7.2M points. To correct for the bridge-edge artifact where artificial inter-component edges dominated the barcode and spuriously claimed archipelago, the step **strips the `n_components_raw - 1` bridge edges (> 2.0 cosine max)** before evaluating persistence. Verdict: **topologically continuum-leaning** (real-barcode gap ratio ≈ 0.03).
*   **HDBSCAN Global Noise**: The fraction of the space density methods refuse to partition.
*   **Density-mode persistence gap — V2 (`s07g`, 2026-06-07)**: a parameter-free count of how many genuine density *modes* persist on the kNN graph (ToMATo-style superlevel filtration) above an **inverse-density flattening null** (a featureless continuum of the same Levina–Bickel local dimension). This replaces the retired V1 "concentration gap" (§6b.8) and is the gap-family's admissible multimodality bit. **All three backbones read continuum (k=100): 7B (`native4096`) n_modes = 0, gap = −12.49; vith16plus (`native1280`) gap = −14.31; vjepa2 (`native1664`) gap = −15.61; no instrument fires** — the observed modal energy is *below* even the flattening null, across both representation families. The k=50/200 scale-sensitivity (`s07k`) is the remaining check.

> **Continuum triangulation (current).** Four independent instruments now agree the embedding is a connected gradient, not an archipelago of discrete clusters: the **dip** is unimodal (≈0.0039), **H0 persistent homology** is one connected piece after the bridge-edge correction (gap ratio ≈0.03), **HDBSCAN noise** is ≈63%, and the **density-mode persistence gap** finds **0 persistent modes on all three backbones** (incl. the cross-family V-JEPA 2.1 — representation-general). Intrinsic dimension is **~7–13** (Levina–Bickel). The Leiden communities are therefore read as **modes *within* a gradient** (cuts/regions of the continuum), and the per-community defensibility question is handed to the cross-paradigm gate (§6b.2) — *not* as natural density islands.

### 6b.2 Cross-paradigm gate (required)
Modularity-based graph clustering is one inductive bias. A candidate must also be recovered by genuinely different ones: a **density peak** (HDBSCAN best-match Jaccard with noise excluded, and low within-cluster noise) and a **mode under soft assignment** (a soft vMF responsibility separation). 
*   **Threshold-Sensitivity curves (`s07h_cross_paradigm.py`)**: Rather than reporting a single uncalibrated candidate count, the gate sweeps the thresholds (`rho` responsibility, `tau` Jaccard, `nu` noise) and temperatures (0.03 to 0.3) in a grid, writing the results to `cross_paradigm_support_sensitivity.json`.
*   **vMF Concentration Artifact Correction**: Due to high-dimensional density concentration at $d=4096$, soft-mixture responsibilities saturate. The gate reports both `mean_top_responsibility` and `mean_self_responsibility` to track actual modal separation.
Communities that no other paradigm recovers are downgraded to "Leiden-only". A **k-means-vs-null-tessellation** diagnostic distinguishes real lumps from arbitrary Voronoi tessellation.

### 6b.3 Statistical calibration
Per-cluster empirical $p$-values are computed against (a) a **label-permutation null** (spatial non-randomness) and (b) a **spatially-matched null** that draws random members from each cluster's exact 10 km footprint — so geodata coherence must exceed what geographic proximity alone produces. Across all clusters, **Benjamini–Hochberg FDR $q$-values** control the family-wise false-discovery rate; `s14` gating is on $q$, not raw $p$, and `overall_candidate_signature_score` uses the significance column (q or p) in its heuristic.

### 6b.4 Chance-aware external validation
STL/typology alignment is reported as **enrichment relative to the coverage marginal** (observed-over-expected, a one-sided binomial $p$/$q$, and entropy gap) plus the chance-corrected **AMI** between the clustering and STL labels.
*   **Tag-Aware Checkpoint isolation (`s12_external.py`)**: The external validation step writes tag-specific summaries `external_validation_summary_{tag}.csv` (e.g., `_native4096.csv`) to isolate checkpoints.
*   **Final Assembly Validation Assertions (`s14_final_assembly.py`)**: A strict validation guard asserts that the STL summary's `cluster_id` set matches the primary Leiden `cluster_id` set exactly, raising a loud error instead of silently misaligning rows.

### 6b.5 Nuisance and acquisition-artifact control
Per cluster we quantify coupling to capture-side nuisances (source, camera/image type, UGC flag, capture month) via enrichment and AMI; clusters explained by a nuisance value beyond the marginal are flagged and **excluded** from candidate signatures, so a "signature" cannot be an artifact of one camera or capture mode.

### 6b.6 Capture-density (frame vs. location) robustness
The corpus retains co-located near-identical frames (different `image_id`s, often identical embeddings; ~14% of points). All cluster-level metrics are additionally reported **location-weighted** (one representative per pano / 50 m cell) so that cluster size, spatial coherence, and STL purity can be shown not to hinge on capture density.

### 6b.7 Best-configuration benchmarking
Configurations (backbone × DR kind × scale) are ranked on a pre-registered composite of topological fidelity, per-config STL alignment, seed reproducibility, balance, and low nuisance coupling — explicitly **excluding modularity** (not comparable across DR methods). The canonical reference is the eligible benchmark winner (a *support result*), reproducible and with non-negative non-linear gain; cross-configuration agreement (excluding degenerate HDBSCAN settings) is reported but not used for selection, to avoid circularity.

### 6b.8 Known-answer validation of the instruments (synthetic battery)
The battery above is only as trustworthy as the instruments that run it, so each is validated against synthetic datasets whose answer is **known** before its real-data reading is admitted as evidence — *an instrument that mis-reads a known answer is disqualified.* `synthetic_validation.py` runs the **real step modules** (`LANDSCAPE_VARIANT=synthetic`, CPU-forced) on discrete blobs, a true 1-D continuum, exact intrinsic dimensions (5 / 13, plus a 30 %-twin variant), bridged blobs, and a mode-overlap dose-response (σ = 0.10 → 0.80), then scores every instrument against ground truth. At **full scale (n = 150 k/dataset) all checks pass**, certifying:
*   **The continuum-vs-archipelago verdict stack reads truth correctly** — true blobs ⇒ *archipelago* (H0 disconnects into the K components; EOM recovers K with no collapse); a true continuum ⇒ *continuum* (H0 one connected piece; dip unimodal; EOM collapses; Leiden tessellates with no K-plateau). The real-data EOM collapse is thus a **continuum signature reproduced on a known continuum**, not an HDBSCAN failure.
*   **Intrinsic dimension** — Levina–Bickel recovers known ID (4.99 vs 5; 12.04 vs 13) and is the **gated** estimator; TwoNN runs ~1.5× high on curved supports (finite-n / twin-neighbour bias) and is reported as an **upper indication only**, with the prefix-vs-dedup delta quantifying that bias in the published 12.4 / 13.9.
*   **Characterized instrument limitations (first-class, not surprises):** the original **V1 gap measured concentration, not multimodality** (it fired on a *true continuum* under both the uniform-sphere and the concentration-matched vMF null) and was therefore **retired and rebuilt as V2** — a ToMATo-style density-mode-persistence count against an inverse-density flattening null. **V2 is certified** on the battery: it fires on genuine density humps (n_modes ≈ 2 exact, z ≈ 3.8–4.6) and stays quiet on a true continuum and a monotone ramp (n_modes ≈ 0–1), so the **mode count is now admissible multimodality evidence**. (Battery lessons: retention-count ≠ density; support modes are invisible to resampling nulls — hence the inverse-density flattening null; quantile/equal-mass null bins were algebraically vacuous and were replaced.) **Soft-mixture calibrated ambiguity is one-directional** (high ⇒ broad/overlapping transitions; low ⇏ discrete modes — a fully-coalesced blob reads ~0 %, like a thin filament); and H0 single-linkage **chains through thin bridges**, so it is read together with HDBSCAN.
*   **Dose-response** is monotone where it must be (Leiden ARI 1.0 → 0.16 as overlap grows; H0 separates the extremes) and the archipelago→continuum verdict flip localizes to **σ ≈ 0.18**.
Two scoring expectations were corrected to match these established semantics (a scale-aware bridged-core ARI threshold; the soft-mixture check made one-directional). The battery is **re-run after any change to an estimator or verdict rule**.

**Scope — necessary, not sufficient.** This battery validates the *instruments*, not the findings: it establishes that the verdict tools read known answers correctly (so a real-data reading is admissible evidence rather than a tool artifact), but it does **not** by itself confirm any real-data result. The substantive conclusions (the continuum verdict, intrinsic dimension, candidate-signature counts, the cross-backbone AMI) still rest on the **full-data runs**, the **gates** (FDR `q`, nuisance, cross-paradigm), and the **F8 cross-variant alignment repair** — the synthetic validation is one necessary pillar among these, not a substitute for them.

> Reporting language: *Leiden identifies visual-embedding communities; communities stable across the robustness checks and recovered across multiple clustering paradigms are treated as candidate landscape signatures.* These criteria establish robustness conditional on the DINOv3 embedding; perceptual validity is addressed separately.

---

## 7. Geospatial & Socio-Environmental Enrichment

### 7.1 Infrastructure Context
We calculate the exact geometric distance (not centroids) of each manifest point to roads, rail networks, water bodies, and building footprints using high-speed **STRtree** spatial indexing.

### 7.2 BAFU LABES v2 Indicators
The dataset is enriched with 36 socio-environmental indicators from the Federal Office for the Environment (BAFU) **LABES** framework. Joins are spec-driven and span social surveys (municipal means with biogeoregion fallbacks), structural metrics (urban sprawl WUP), high-resolution grid samples (100m BFS Arealstatistik point-lattice), and proximity matrices.

### 7.3 External Typology Validation (Swiss Landschaftstypologie / STL)
To validate the biological meaning of the visual clusters, we execute a chunked GeoPandas `sjoin` spatial join over the 7.2M street-level coordinates against the official **Swiss Landschaftstypologie (STL)** boundaries and overlays (touristic, near-natural, and lake overlays).
*   **Metrics**: Dominant typology ID and name, cluster typology purity, and Shannon entropy (base 2) of the frequency distribution.
*   **Integration**: Results are exported as point-level and cluster-level datasets and merged into the final master assembly Parquet.

---

## 8. Synthesis & Representative Extraction
For each validated cluster, we identify the **Medoid**—the single image embedding that is most central to the community in the high-dimensional feature space. These medoids serve as the canonical visual representatives for the identified landscape signatures in final reporting and interactive visualization.

## 9. Downstream Representation: Partition-Ensemble Training (bidirectional model)
The many partitions produced by the robustness grid (DR tier × $k$ × graph × resolution × seed, plus HDBSCAN) are not only validation artifacts — they are distilled into training signal for the continuous landscape-signature field (see `overview.md` §6.7). A robustness-weighted **co-association** $C[i,j]$ (the weighted fraction of partitions in which two images co-cluster; canonical native runs weighted above demoted DR baselines) is used as a SupCon-style soft target on the image joint sphere, so the representation learns the **partition-invariant** structure rather than any single, resolution-dependent cluster count. A companion **stability / boundary-ness** target (per-image consistency of co-association with cluster-mates) turns the continuum-vs-archipelago diagnostic into a queryable landscape-transition signal. Both are computed within-batch (never $N{\times}N$), read the image projection only (leakage-safe), and are **coded but untrained** pending the canonical native-backbone runs.

A further **possibility, not yet implemented**: the resolution sweep (`res012 → res400`) forms a coarse→fine containment hierarchy, which could be embedded directly in a **hyperbolic (Poincaré) space** to encode the hierarchical nature of landscape character and remove the single-resolution choice entirely. Recorded as a candidate direction — whose adoption should be decided empirically by the structure experiment in §10.

---

## 10. Embedding-Space Structure: Adaptive & Nested Intrinsic Dimensionality (implemented; running)

> **Status (2026-06-08).** Built and running as the WS1/WS2 Tier-1 probes: `s15_localizability`,
> `s16_gradient_field`, `s17_admin_units → s18_global_frame → s19_unit_geometry`, and
> `s20_stl_concordance` (pre-registration in `config/ws1_preregistration.yaml`). s19's
> permutation-null linear algebra (per-parent nesting nulls + per-level TwoNN + Grassmann) was
> ported to a **batched-GPU path** (`s19_gpu.py`, `S19_DEVICE=cuda`) on 2026-06-08 after the CPU
> path proved inoperably slow; it is **validated numerically faithful vs the CPU reference**
> (`dim_R` exact, spectra/Grassmann ~1e-7, TwoNN ~1e-14) and the CPU path remains the default.
> The interpretation layer on top — a cross-model **axis atlas** (16 shared axes via MAXVAR
> multi-set CCA) and a cross-backbone **persistence atlas** (communities surviving across
> backbones) — feeds the WS3 generative-VLM characterization of axes/communities (open-vocabulary,
> two independent-lab VLMs; see `future_work.md` WS3).

Separate from the question *"which clusters are robust?"*, a dedicated downstream analysis
characterizes **how the raw DINOv3 manifold is organized by geographic scale**. Full
specification in [`embedding_structure_experiment.md`](embedding_structure_experiment.md);
**prioritized above further bidirectional-model work** (2026-06-03).

**Hypothesis.** A geographic area is described by an *adaptive* number of embedding
dimensions — simple/monotonous places occupy a thin, low-rank cloud; complex places span
more directions — and larger areas may be describable by a smaller subspace that all their
sub-areas share (**nested subspaces by spatial scale**).

**Method (basis-free, distribution-level).** A place is treated as a **cloud** (a
distribution over the visual manifold), not a single vector — DINOv3 has no geographic axes.
We measure: (i) **local intrinsic dimension** per area (TwoNN from `rigor.py` + PCA
participation ratio + 90%-variance MDL rank) = the "dimensions needed"; (ii) **subspace
containment** between a child area and its parent via **principal angles / Grassmann
distance** (never coordinate overlap); and (iii) whether parents are *lower*-dimensional
(defined by what all children share) or *higher*-dimensional (the union of distinct child
characters). All shared-subspace results are reported relative to a **global common-mode**
model so the universal vehicle-frame grammar (road/sky/horizon) is not mistaken for regional
signature.

**Design.** *Experiment 1* is an administrative-hierarchy pilot (canton → district →
municipality) validating the method on a legible containment tree; *subsequent full-scale
experiments* use H3 multi-resolution cells (resolution-free ID-vs-scale curves), per-cluster
local ID (tying the dimensional view to the `s07h` cross-paradigm gate — high-ID/noisy
clusters are quantified gradient slices), full-data cross-scale subspace nesting (a
Grassmann dendrogram of regional subspaces), MDL reconstruction curves, and the topological
complement (`s07i` H0 / `s07g` clusterability).

**Defensibility & scope.** Read-only, full-data, training-free, leakage-free, on the **raw
native tag** (`native4096` / `native1280`) — a *global* DR would pre-mix the scale structure
being resolved. The clustering establishes *that* robust structure exists and whether it is
lumpy or graded; the **dimensional/nesting structure itself requires this dedicated probe**.
The new code is per-region/per-scale local PCA + principal-angle analysis; like the other
standalone rigor steps it is **not** wired into `run_pipeline.STEPS`.

---

## Cross-variant alignment & the F8 repair (2026-06-05)

**The bug class.** Backbone variants embed the SAME images, but each extractor wrote its `.pt`
shards in a different within-shard row order (7B: blocked per 48/32-pair batch; ViT-H & V-JEPA:
pair-interleaved), and the legacy manifest enrichment assumed a third layout (whole-shard halves).
Since `image_id` is positional, it silently stopped meaning "the same image" across variants — and
even across a single variant's own meta columns. Three layers were affected: (L1) all
cross-backbone-by-image_id comparisons; (L2) the vith sidecars, which had been copied from 7B
through the L1 join; (L3) 7B's own meta columns (sample_key/image_type/lat/lon/capture_date/
source/is_ugc/pano_id/suffix) vs its own rows.

**The method that found and fixed it** (institutionalized for any future variant):
1. *Exact-coordinate forensics* — for each shard, candidate row-permutations are accepted only if
   EVERY row's float32 coordinates match exactly (`build_cross_variant_rowmap.py`); the surviving
   hypothesis is unique per shard (zero ambiguous shards). Output:
   `outputs/cross_variant_alignment.parquet` (98.7% of rows confidently mapped; the rest honestly
   excluded). All cross-variant consumers go through it (`CROSS_VARIANT_ALIGNMENT`).
2. *Order-free meta repair* — enrichment records are internally consistent, so they are re-placed
   by `(sample_key, image_type)` key onto rows whose keys are ground truth (the vith `.pt`), and
   7B rows inherit their coord-validated partner's record (`repair_meta_alignment.py`). Hard
   validation gates: rebuilt keys ≡ `.pt` keys; pano-quad coordinate consistency 0/238 → 238/238;
   re-projected sidecars ≡ source-at-corrected-partner 500/500.
3. *Geometry-level concordance* (`s07l_geometry_concordance.py`) — representation agreement
   measured WITHOUT any clustering: debiased linear CKA + RBF CKA, SVCCA, orthogonal Procrustes,
   sampled pair-distance Spearman, and full-data kNN-overlap (alignment-mapped, twin-masked), each
   against permutation nulls and within-model DR ceilings. Partition agreement (AMI/ARI) is then
   read against the within-backbone seed ceiling — the four-quadrant logic separating "shared
   continuum, arbitrary cuts" from genuine model-specificity.

**Current headline (full s07l pass, 2026-06-06).** Cross-backbone Leiden AMI **0.6838** (seed
ceilings 0.889/0.903), with shared geometry (CKA 0.899, SVCCA top-32 0.968, Procrustes m² 0.258
vs null 0.999, pair-Spearman 0.909) and partial local-neighborhood transfer (full-data
twin-masked kNN-overlap J@100 **0.309**, chance 1.4e-5; within-model DR ceilings 0.657/0.699):
the two DINOv3 backbones agree on the manifold and (largely) on its cuts, while fine-grained
neighborhood composition stays model-specific. (The magnitude of the pre-fix error is documented
in `results_1_audit.md` F8 — the designated forensic record.)

**Cross-FAMILY generality (V-JEPA2 added, `s07l` ladder).** The third backbone (V-JEPA 2.1,
`native1664`) — a different representation family — gives a graded concordance ladder: **within
DINOv3** CKA(debiased) ≈0.90, kNN-J@100 ≈0.31, partition AMI ≈0.68; **DINO↔JEPA** CKA ≈0.47,
kNN-J@100 ≈0.09, partition AMI ≈0.53. SVCCA on the leading ~32-D subspace stays high (≈0.90) even
cross-family. Reading (four-quadrant logic): the **leading low-dimensional structure is
representation-general** (shared continuum across families), while fine neighborhood composition
and the exact cuts are increasingly model-specific the further apart the representations are — i.e.
the continuum is not a DINOv3 artifact. (Any cross-variant analysis MUST translate through
`cross_variant_alignment.parquet` and use only `confident` rows.)
