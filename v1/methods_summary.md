> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Methodology Summary: Graph-Based Landscape Signature Identification

## 1. Overview
This study utilizes a high-throughput computational pipeline to identify and categorize "visual landscape signatures" across Switzerland. By processing 7,215,142 high-resolution street-level images, we derive a data-driven, visually-grounded typology that captures both visual aesthetics and socio-environmental contexts.

### 1.1 Scientific Purpose & Comparative Paradigm

**Canonical pipeline: Direct Raw Graph Clustering (gold standard).** The primary, canonical
clustering is performed on the **raw embeddings directly, with no dimensionality reduction**:
the full DINOv3 feature space (`native4096` for the 7B backbone, `native1280` for ViT-H/16+) is
fed straight into the kNN → SNN-Jaccard → Leiden graph pipeline. This is the most defensible
partition because it incurs **zero information loss and no DR-induced distortion**: the
community structure is read directly from the visual manifold. All dimensionality reductions
(linear PCA at 128/256/512/1024D; non-linear UMAP/PaCMAP) are treated as **secondary diagnostic
baselines** used only to test robustness and recoverability of the raw clustering; they are
**not** canonical candidates. (Where UMAP/PaCMAP are computed, they are fit on the **full** raw
embeddings; subset-fitting is treated as a diagnostic shortcut and is never used for a canonical
result.)

The cross-variant benchmarking paradigm then serves two goals:
1. **Model-Invariant Signature Identification**: We isolate communities that persistently cluster together across the three embedding backbones and across the diagnostic representations (raw vs. PCA vs. UMAP vs. PaCMAP) and parameter grids. Communities that persist (anchored on the **raw** canonical clustering) are treated as candidate landscape signatures; transient ones are filtered out as projection artifacts.
2. **Robustness & Cost Benchmarking** (NOT "optimal DR" selection, no representation is ever promoted): We benchmark the canonical raw clustering against every diagnostic baseline on topological fidelity (FAISS recall), geographic purity (Shannon entropy vs. Swiss Landschaftstypologie STL), and socio-environmental alignment (36 BAFU LABES v2 indicators), quantifying how much (if anything) DR costs relative to clustering the raw space. **Clustering paradigm is itself a co-equal axis**: structure in the raw embeddings must be recovered by graph (Leiden), density (HDBSCAN), centroid (spherical k-means) and probabilistic (soft vMF/Gaussian mixture) methods alike, with cross-paradigm agreement (and a full-data H0 persistence / clusterability check) as first-class evidence. Where paradigms disagree marks a fragile, gradient-slice "cluster", which is informative rather than a nuisance.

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

To validate model-agnostic visual patterns, the pipeline is fully engineered for multi-variant execution (`LANDSCAPE_VARIANT`). Backbones are a **comparison axis, not separate pipelines**. Every backbone is cross-compared across every paradigm/DR/parameter permutation:
1.  **`7b` (Default operational baseline)**: **DINOv3 ViT-7B16** features extracting 4,096-dimensional embeddings ($D=4096$, tag `native4096`) capturing complex architectural styles, land-cover patterns, and topographical nuances.
2.  **`vith16plus` (within-family DINOv3 comparison)**: **DINOv3 ViT-H/16+**, 1,280-dimensional ($D=1280$, tag `native1280`).
3.  **`vjepa2` (cross-FAMILY generality test, added 2026-06-05)**: **V-JEPA 2.1 ViT-G/16 @384px**, 1,664-dimensional ($D=1664$, tag `native1664`). A *different representation family* (JEPA latent-prediction vs DINO self-distillation) extracted via the native image path (not the 18-frame video protocol). Its purpose is to test whether the continuum finding is representation-general or DINOv3-specific. Location-derived sidecars (geodata/LABES/nuisance) are **projected** from vith16plus by exact (shard, sample_key, image_type) key, never recomputed.

### 3.1 Normalization & Storage
Embeddings are L2-normalized to ensure that cosine similarity is mathematically equivalent to Euclidean distance, facilitating downstream clustering. To manage the ~60GB primary dataset within a 125GB RAM constraint, features are stored as a contiguous 16-bit floating-point (`float16`) memory-mapped array, with on-the-fly 32-bit upcasting for computational precision.

---

## 4. Representation Tiers & Tag Abstraction

The canonical clustering runs on the **raw, full-dimensional embeddings** (the `native4096` /
`native1280` tags, see §4.0). Dimensionality reduction is applied only to build **secondary
diagnostic baselines** against which the raw clustering's robustness is measured. All
representations flow through the same downstream code via a **Reduction Tag** abstraction:
*   **Raw / no-DR (CANONICAL, `native{D}`)**: The full DINOv3 feature space (4096D for 7B, 1280D for ViT-H/16+), L2-normalized, fed directly into kNN → SNN-Jaccard → Leiden. Zero information loss, no DR distortion. `native1280` kNN fits the GPU FAISS IVFFlat index directly (~18 GB fp16); `native4096` (~59 GB fp16, exceeds 32 GB VRAM) is searched with a **sharded GPU IVFFlat** (the base is split into sequential GPU passes and the top-k merged): exact-IVF, full-data, no quantization or sub-sampling. This is the gold-standard partition.
*   **Linear PCA (`s03_pca.py`, `s03c_pca_extra.py`), diagnostic baseline**: Out-of-core Incremental PCA at **128D, 256D, 512D, 1024D** tiers (cumulative explained variance 0.60 / 0.69 / 0.78 / 0.87). Used to quantify how much neighborhood structure (if any) is lost by linear compression relative to the raw canonical. `pca256` is retained as the legacy PCA anchor (it is *not* the canonical). The embedding's bias-robust intrinsic dimension is **~25 / ~20 / ~13 (7B / ViT-H / V-JEPA2; `s07m` DANCo + persistent-homology dimension, matched-n battery-certified)**: a ~2× upward correction of the Levina–Bickel neighbour-MLE, which read ~7–13 pinned at the Eckmann–Ruelle sample-size ceiling (TwoNN, which reads ~40–50% *hot* on curved supports, stays an upper indication only; §6b). Even the corrected ID is far below even 256D across all three backbones, so PCA is expected to track the raw clustering closely; the baseline confirms this rather than assuming it.
*   **Non-Linear DR (`s03b_nonlinear_dr.py`), diagnostic baseline**: UMAP and PaCMAP at 64D and 128D, fit **directly on the full raw embeddings** (no PCA front-end, no subset-fitting). cuML GPU UMAP and PaCMAP are run full-data (RAPIDS managed-memory / out-of-core batched transform); topological preservation vs. the raw space is scored by kNN neighbor recall. Treated strictly as comparison baselines, never canonical.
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

Because every clustering algorithm returns a partition whether or not partitions exist, we do not treat Leiden communities as signatures on their own. A community is reported as a **candidate landscape signature** only if it survives a layered, pre-registered falsification battery, and the discrete-signature claim is itself gated by a global clusterability test. Following the **2026-06-04 scientific audit**, these steps were hardened and corrected.

### 6b.1 Clusterability (continuum vs. archipelago)
Before defending discrete partitions we test whether the embedding is genuinely lumpy or a smooth gradient:
*   **TwoNN Intrinsic Dimension**: Evaluated on the full 7.2M dataset using the nearest-neighbor distances from `s04`, with sequence-frame duplicates masked (`tol=0.05`) to prevent dimension collapse.
*   **Hartigan Dip Test of Unimodality (`s07g_clusterability.py`)**: To avoid the over-powering effect at $n = 7.2$M (which yields $p \approx 0$ for arbitrary small fluctuations), unimodality is judged by the **dip statistic magnitude (effect size) against a threshold of 0.01**. The result (dip ≈ 0.0053 / 0.0039 / 0.0017 for 7B / ViT-H / V-JEPA2, all ≪ 0.01) indicates the neighbor distance distribution is unimodal (continuum-leaning).
*   **H0 Persistent Homology (`s07i_persistent_homology.py`)**: Reads single-linkage death times off the minimum spanning tree of the k=100 kNN graph over all 7.2M points. To correct for the bridge-edge artifact where artificial inter-component edges dominated the barcode and spuriously claimed archipelago, the step **strips the `n_components_raw - 1` bridge edges (> 2.0 cosine max)** before evaluating persistence. Verdict: **topologically continuum-leaning** (real-barcode gap ratio ≈ 0.03).
*   **HDBSCAN Global Noise**: The fraction of the space density methods refuse to partition.
*   **Density-mode persistence gap, V2 (`s07g`, 2026-06-07)**: a parameter-free count of how many genuine density *modes* persist on the kNN graph (ToMATo-style superlevel filtration) above an **inverse-density flattening null** (a featureless continuum of the same Levina–Bickel local dimension). This replaces the retired V1 "concentration gap" (§6b.8) and is the gap-family's admissible multimodality bit. **All three backbones read continuum (k=100): 7B (`native4096`) n_modes = 0, gap = −12.49; vith16plus (`native1280`) gap = −14.31; vjepa2 (`native1664`) gap = −15.61; no instrument fires**: the observed modal energy is *below* even the flattening null, across both representation families. The k=50/200 scale-sensitivity (`s07k`) is the remaining check.

> **Continuum triangulation (current).** Four independent instruments now agree the embedding is a connected gradient, not an archipelago of discrete clusters: the **dip** is unimodal (≈0.0039), **H0 persistent homology** is one connected piece after the bridge-edge correction (gap ratio ≈0.03), **HDBSCAN noise** is ≈63%, and the **density-mode persistence gap** finds **0 persistent modes on all three backbones** (incl. the cross-family V-JEPA 2.1, representation-general). Bias-robust intrinsic dimension is **~25 / ~20 / ~13** (7B / ViT-H / V-JEPA2; `s07m` DANCo + PH-dim; the earlier ~7–13 was a Levina–Bickel neighbour-MLE under-read at high true-ID). The Leiden communities are therefore read as **modes *within* a gradient** (cuts/regions of the continuum), and the per-community defensibility question is handed to the cross-paradigm gate (§6b.2), *not* as natural density islands.

*   **The signal-subspace re-run (`REDUCTION_TAG=axes32`, 2026-07-09).** A standing alternative reading of the continuum verdict is that discrete types exist but are *drowned*: confined to a small signal subspace while thousands of low-signal dimensions add distance noise that fills the gaps before any instrument sees them. To test this directly, the full clusterability chain (`s04`→`s05`→`s06`→`s09`→`s07i`→`s07g`) was re-run **inside the 32-axis registered signal subspace itself**: representation = `axis_atlas/axis_scores.parquet` verbatim (the 7,121,998 scored rows) plus a sign/scale-aligned projection fill for the remaining 1.3%, identity-gated against the registered scores (max |Δ| < 1e-5) so the re-run provably uses the shipped coordinate system, not a re-derived one. **Result: 0/3 discreteness instruments fire in the signal-only space**. H0 reads *one* connected component holding 100% of the mass (the raw 4096-D space reads 5 components at 99.99%, i.e. removing the tail made the cloud *more* connected, not less); the V2 density-mode-persistence gap stays deeply negative with zero modes (−8.76 vs native −12.49); HDBSCAN reproduces the identical continuum noise/collapse signature. The control that makes this a meaningful negative: real structure *is* preserved in that space. Signal-space reference Leiden finds K=65 communities agreeing with the native K=116 partition at **AMI 0.59**. So the ridges the graph finds live in the signal subspace; the gaps a drowning hypothesis would predict there do not. Driver `graph_pipeline/_run_axes32_battery.sh`; report `graph_pipeline/outputs/axes32_battery_report.{json,md}`.

### 6b.2 Cross-paradigm gate (required)
Modularity-based graph clustering is one inductive bias. A candidate must also be recovered by genuinely different ones: a **density peak** (HDBSCAN best-match Jaccard with noise excluded, and low within-cluster noise) and a **mode under soft assignment** (a soft vMF responsibility separation). 
*   **Threshold-Sensitivity curves (`s07h_cross_paradigm.py`)**: Rather than reporting a single uncalibrated candidate count, the gate sweeps the thresholds (`rho` responsibility, `tau` Jaccard, `nu` noise) and temperatures (0.03 to 0.3) in a grid, writing the results to `cross_paradigm_support_sensitivity.json`.
*   **vMF Concentration Artifact Correction**: Due to high-dimensional density concentration at $d=4096$, soft-mixture responsibilities saturate. The gate reports both `mean_top_responsibility` and `mean_self_responsibility` to track actual modal separation.
Communities that no other paradigm recovers are downgraded to "Leiden-only". A **k-means-vs-null-tessellation** diagnostic distinguishes real lumps from arbitrary Voronoi tessellation.

### 6b.3 Statistical calibration
Per-cluster empirical $p$-values are computed against (a) a **label-permutation null** (spatial non-randomness) and (b) a **spatially-matched null** that draws random members from each cluster's exact 10 km footprint, so geodata coherence must exceed what geographic proximity alone produces. Across all clusters, **Benjamini–Hochberg FDR $q$-values** control the family-wise false-discovery rate; `s14` gating is on $q$, not raw $p$, and `overall_candidate_signature_score` uses the significance column (q or p) in its heuristic.

### 6b.4 Chance-aware external validation
STL/typology alignment is reported as **enrichment relative to the coverage marginal** (observed-over-expected, a one-sided binomial $p$/$q$, and entropy gap) plus the chance-corrected **AMI** between the clustering and STL labels.
*   **Tag-Aware Checkpoint isolation (`s12_external.py`)**: The external validation step writes tag-specific summaries `external_validation_summary_{tag}.csv` (e.g., `_native4096.csv`) to isolate checkpoints.
*   **Final Assembly Validation Assertions (`s14_final_assembly.py`)**: A strict validation guard asserts that the STL summary's `cluster_id` set matches the primary Leiden `cluster_id` set exactly, raising a loud error instead of silently misaligning rows.

### 6b.5 Nuisance and acquisition-artifact control
Per cluster we quantify coupling to capture-side nuisances (source, camera/image type, UGC flag, capture month) via enrichment and AMI; clusters explained by a nuisance value beyond the marginal are flagged and **excluded** from candidate signatures, so a "signature" cannot be an artifact of one camera or capture mode.

### 6b.6 Capture-density (frame vs. location) robustness
The corpus retains co-located near-identical frames (different `image_id`s, often identical embeddings; ~14% of points). All cluster-level metrics are additionally reported **location-weighted** (one representative per pano / 50 m cell) so that cluster size, spatial coherence, and STL purity can be shown not to hinge on capture density.

### 6b.7 Best-configuration benchmarking
Configurations (backbone × DR kind × scale) are ranked on a pre-registered composite of topological fidelity, per-config STL alignment, seed reproducibility, balance, and low nuisance coupling, explicitly **excluding modularity** (not comparable across DR methods). The canonical reference is the eligible benchmark winner (a *support result*), reproducible and with non-negative non-linear gain; cross-configuration agreement (excluding degenerate HDBSCAN settings) is reported but not used for selection, to avoid circularity.

### 6b.8 Known-answer validation of the instruments (synthetic battery)
The battery above is only as trustworthy as the instruments that run it, so each is validated against synthetic datasets whose answer is **known** before its real-data reading is admitted as evidence: *an instrument that mis-reads a known answer is disqualified.* `synthetic_validation.py` runs the **real step modules** (`LANDSCAPE_VARIANT=synthetic`, CPU-forced) on discrete blobs, a true 1-D continuum, exact intrinsic dimensions (5 / 13, plus a 30 %-twin variant), bridged blobs, and a mode-overlap dose-response (σ = 0.10 → 0.80), then scores every instrument against ground truth. At **full scale (n = 150 k/dataset) all checks pass**, certifying:
*   **The continuum-vs-archipelago verdict stack reads truth correctly**: true blobs ⇒ *archipelago* (H0 disconnects into the K components; EOM recovers K with no collapse); a true continuum ⇒ *continuum* (H0 one connected piece; dip unimodal; EOM collapses; Leiden tessellates with no K-plateau). The real-data EOM collapse is thus a **continuum signature reproduced on a known continuum**, not an HDBSCAN failure.
*   **Intrinsic dimension**: Levina–Bickel recovers known ID (4.99 vs 5; 12.04 vs 13) and is the **gated** estimator; TwoNN runs ~1.5× high on curved supports (finite-n / twin-neighbour bias) and is reported as an **upper indication only**, with the prefix-vs-dedup delta quantifying that bias in the published 12.4 / 13.9.
*   **Characterized instrument limitations (first-class, not surprises):** the original **V1 gap measured concentration, not multimodality** (it fired on a *true continuum* under both the uniform-sphere and the concentration-matched vMF null) and was therefore **retired and rebuilt as V2**: a ToMATo-style density-mode-persistence count against an inverse-density flattening null. **V2 is certified** on the battery: it fires on genuine density humps (n_modes ≈ 2 exact, z ≈ 3.8–4.6) and stays quiet on a true continuum and a monotone ramp (n_modes ≈ 0–1), so the **mode count is now admissible multimodality evidence**. (Battery lessons: retention-count ≠ density; support modes are invisible to resampling nulls, hence the inverse-density flattening null; quantile/equal-mass null bins were algebraically vacuous and were replaced.) **Soft-mixture calibrated ambiguity is one-directional** (high ⇒ broad/overlapping transitions; low ⇏ discrete modes: a fully-coalesced blob reads ~0 %, like a thin filament); and H0 single-linkage **chains through thin bridges**, so it is read together with HDBSCAN.
*   **Dose-response** is monotone where it must be (Leiden ARI 1.0 → 0.16 as overlap grows; H0 separates the extremes) and the archipelago→continuum verdict flip localizes to **σ ≈ 0.18**.
Two scoring expectations were corrected to match these established semantics (a scale-aware bridged-core ARI threshold; the soft-mixture check made one-directional). The battery is **re-run after any change to an estimator or verdict rule**.

*   **Drowned-archipelago family (2026-07-09): does the instrument suite go blind under a realistic nuisance tail?** The complementary question to the §6b.1 signal-subspace re-run: could a *true* archipelago exist but be missed because the weak-signal tail dominates full-space distances? `gen_drowned` (on-demand, `--report-suffix drowned`, the certified default suite untouched) plants K=8 well-separated blobs in a 16-dimensional signal subspace under a nuisance tail whose eigen-spectrum is **matched to the real 7B embeddings** (sample spectrum `outputs/spectrum_7b_sample_eigs.npy`; tail decay λᵢ ∝ i⁻¹·⁰², fit over components 17–512), scaled so the tail/signal variance ratio τ hits a chosen target: the **real 7B operating point is τ ≈ 2.1** at a 16-D signal subspace (1.64 at 25-D, 1.43 at 32-D). Sweeping τ ∈ {0.25 … 8} through the real verdict steps at full battery scale (n = 150k, D = 512) with a **pre-stated certification row** gives per-instrument detection frontiers: **Leiden > 8** (ARI 1.0 even at 4× the real tail, SNN shared-neighbor consensus is effectively drowning-immune), **H0 = 4**, **s07g verdict = 4**, **HDBSCAN-EOM = 2** (sits at the real operating point: EOM alone is marginal there, consistent with its established continuum-specific-collapse semantics; the verdict hierarchy never rests on EOM alone). At the real data's tail/signal ratio, H0, Leiden and the s07g verdict all still detect the planted archipelago; **certification PASS**: the drowning explanation is not available as a rebuttal of the continuum verdict, because the same instruments demonstrably keep working through that much nuisance variance. Report: `outputs_synthetic/synthetic_validation_report_drowned.{json,md}`.

**Scope: necessary, not sufficient.** This battery validates the *instruments*, not the findings: it establishes that the verdict tools read known answers correctly (so a real-data reading is admissible evidence rather than a tool artifact), but it does **not** by itself confirm any real-data result. The substantive conclusions (the continuum verdict, intrinsic dimension, candidate-signature counts, the cross-backbone AMI) still rest on the **full-data runs**, the **gates** (FDR `q`, nuisance, cross-paradigm), and the **F8 cross-variant alignment repair**; the synthetic validation is one necessary pillar among these, not a substitute for them.

**Statistical bounds (`s21`–`s24`, 2026-06-10).** Beyond the verdict instruments, a pre-registered statistical-bounds extension (`config/stats_extension_preregistration.yaml`) reports: effective sample size under spatial autocorrelation (`s23`, Moran/variogram); block-bootstrap confidence intervals on the headline agreements (`s22`); a PERMANOVA variance decomposition of embedding distances over geography vs. capture nuisances (`s24`); and an equivalence/MDE statement: the smallest discrete structure the instruments demonstrably detect (`s21`; separation ≥ 14.1 noise-sd, anything smaller is below the detection bound). Geography out-explains every capture nuisance on the DINOv3 backbones; **V-JEPA 2.1 is the quantified cross-family exception** (source $R^2$ 0.231 ≈ 5× geo 0.043, though geography remains p = 0.001 and survives a within-source restriction). Numbers: `LANDSCAPE_SIGNATURES_RESULTS.md` §3.5.

**Planned extension, ⭐ next work (spec'd 2026-07-03): image-level known-answer control.** The battery certifies the verdict statistics on *vectors*; `graph_pipeline/image_level_control_spec.md` extends the same known-answer discipline to the **transduction**: a discrete-by-construction image corpus (stratified Swiss base + alien image classes, embedded through the byte-identical canonical path via the battery's injection harness at its n ≈ 150k convention) must be read as archipelago by all four instruments (Control A), an alien-fraction dose-response gives the image-level MDE (Control B, near-domain aliens provider-matched per s24), and an in-corpus tunnel/gallery island check runs on existing outputs (Control C). Priority C → A (7B) → B near-domain; not yet run.

> Reporting language: *Leiden identifies visual-embedding communities; communities stable across the robustness checks and recovered across multiple clustering paradigms are treated as candidate landscape signatures.* These criteria establish robustness conditional on the DINOv3 embedding; perceptual validity is addressed separately.

### 6b.9 Archetypal-analysis granularity is a convention, not a measurement (K-sweep, 2026-07-09)

Beside the Leiden partition, the interpretation layer carries a second, independent decomposition: **archetypal analysis (WS3a, `s_archetypes.py`)** fits K extreme "pure types" at the convex hull of the raw native-4096 embedding (block-coordinate descent, rows of the mixture matrix on the probability simplex, furthest-sum initialization), so every image is a **convex mixture** of the K archetypes rather than a hard assignment. The registered run ships **K = 48**, but K was an undocumented CLI default, never swept: the same category of arbitrariness the community-count threshold curve (§6b.2) exists to rule out.

`s_archetypes_ksweep.py` closes this: it refits K ∈ {8, 12, 16, 24, 32, 48, 64, 96, 128} on the **exact registered fit sample** (13,739 rows; the K = 48 refit reproduces the registered corners at cosine 1.0, so the sweep provably characterizes the shipped model), evaluates **held-out variance explained** on a disjoint spatially-uniform sample (n = 5,734), and applies a **pre-stated** kneedle decision rule (knee strength on the held-out curve vs. a 0.15 threshold, fixed before results were seen). Result: **no natural K**. Knee strength 0.027, held-out variance explained rises smoothly from 0.149 (K = 8) through 0.246 (K = 48) to 0.310 (K = 128) with no elbow. Three further diagnostics, run at every K, sharpen the same reading:

*   **Random-anchor convergence.** K uniformly-random sample points, used in place of fitted archetypes, explain nothing at low K (−0.02 at K = 8, vs. 0.149 fitted) but close to within ~1% of the fitted archetypes by K = 128 (0.307 vs. 0.310). On a true continuum, optimized "extreme types" stop being special as the vocabulary grows, because there are no privileged extreme points to find. This is independent evidence for the continuum finding from a construction (extreme-point fitting) none of the other instruments touch.
*   **Mixtures never purify.** Held-out median top-1 archetype weight falls monotonically with K (0.58 → 0.44), i.e. finer vocabularies do not resolve images into cleaner single-archetype assignments.
*   **The vocabulary is nested, not reshuffled.** Median best-cosine match of each smaller-K archetype set within the next-larger set is ≈0.99 at every adjacent step; growing K refines the same set of directions rather than re-discovering a different one, so the named 48 archetypes are a stable object, not one arbitrary draw.

**Conclusion.** K = 48 remains the default, now documented as a **granularity convention** (like choosing a map's contour interval) rather than a discovery: the archetypal-analysis analogue of the Leiden threshold-sensitivity result in §6b.2 ("how many types?" has no natural answer under either decomposition). Changing K would need evidence of comparable strength, and would require a full refresh of the downstream VLM archetype naming/captioning caches. Artifacts: `outputs/archetypes/k_sweep/` (`report.json` with the decision rule and full numbers, per-K corner sets, `varexp_curve.png`).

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
For each validated cluster, we identify the **Medoid**: the single image embedding that is most central to the community in the high-dimensional feature space. These medoids serve as the canonical visual representatives for the identified landscape signatures in final reporting and interactive visualization.

## 9. Downstream Representation: Partition-Ensemble Training (bidirectional model)
The many partitions produced by the robustness grid (DR tier × $k$ × graph × resolution × seed, plus HDBSCAN) are not only validation artifacts; they are distilled into training signal for the continuous landscape-signature field (see `overview.md` §6.7). A robustness-weighted **co-association** $C[i,j]$ (the weighted fraction of partitions in which two images co-cluster; canonical native runs weighted above demoted DR baselines) is used as a SupCon-style soft target on the image joint sphere, so the representation learns the **partition-invariant** structure rather than any single, resolution-dependent cluster count. A companion **stability / boundary-ness** target (per-image consistency of co-association with cluster-mates) turns the continuum-vs-archipelago diagnostic into a queryable landscape-transition signal. Both are computed within-batch (never $N{\times}N$), read the image projection only (leakage-safe). The canonical native runs are now on disk, and the **co-association term is TRAINED** in the model of record (`checkpoints/phase6_structured/best_val_nll.pt`, phase-6, 2026-07-09; `coassoc_weight 0.2` over the `native4096` Leiden ensemble, carried unchanged since phase-4). The stability head is available but was left off.

A further **possibility, not yet implemented**: the resolution sweep (`res012 → res400`) forms a coarse→fine containment hierarchy, which could be embedded directly in a **hyperbolic (Poincaré) space** to encode the hierarchical nature of landscape character and remove the single-resolution choice entirely. Recorded as a candidate direction, whose adoption should be decided empirically by the structure experiment in §10.

---

## 9b. Texture & architecture as deliberate signature dimensions (bidirectional model)
A second downstream track treats **vegetation composition ("texture") and architectural character as required, load-bearing components of a landscape signature, not residuals to partial out** (the 2026-06-19 reframe). Their correlation with culture and geography is the signal, not a confound. The frame is **"establish + decompose," not "inject":** a pre-registered **recoverability gate** (`eval_texture_arch_gate.py`) first tests whether a channel carries signal; it is then decomposed per-community; and finally a **deliberate typology** — a new reduction tag **`z_repr = [z_img ; λ_f·v_texture ; λ_a·v_arch]`** (each block L2-normed; λ=0 ⇒ byte-identical to the canonical raw clustering) — is run through the *existing* s04→s07 pipeline as a labelled comparison axis, reported *alongside* the canonical clustering and never crowned over it. All channels are **visual/image-intrinsic**; GBIF composition, GWR building metadata, STL and LABES are targets only.

**Gate result (run).** Architecture: the 2026-07-06 re-gate on real geodata finds **building year recoverable beyond geography** — the gate's strongest beyond-geography signal (**skill 0.24–0.33, p≈0**; categorical class/category not resolvable) — superseding the earlier metadata-only reading (year $R^2 \approx 0.08$) and licensing the built `v_arch` channel. Texture is recoverable as a **decomposition** target (composition axes 1–3 $R^2$ 0.16–0.62; axis_1 = alpine↔lowland, 0.60) **but largely topography**: elevation alone predicts axis_1 ($R^2 \approx 0.67$) at least as well as the image, and under a stringent geo+NDVI+elevation control the whole-scene image **loses** on axes 1–4 (~0.05 residual, no nonlinear headroom). The composition target is the effort-aware sidecar `floristic_field.py` → `outputs/floristic/` (3,374 patterns / 208,545 records / 9,028 1 km cells → 6 PCA axes; axis_1 corr 0.75 with elevation, Moran's $I$ 0.94). *(Legacy code/artifact names use `flora`/`floristic`; the docs say `texture`/`v_texture`.)*

**Delivered as structured subspaces of the learned representation, not stapled-on descriptors (phase-6, 2026-07-09).** Two routes to a deliberate texture/architecture channel were explored, and the direct-descriptor route was closed in favour of a subspace route. (i) A whole-scene `TextureHead` (predicts the 6 composition axes from `z_img`, masked Huber, `z_img` only) was trained in phase-3 and explained only **~12% of the predict-the-mean null out-of-block** (train 79% = memorized; within-elevation-band signal ≈0), so it was dropped as load-bearing. (ii) A texture-pixels-only descriptor **`v_texture`** (Mapillary-Vistas segmentation → crop → re-embed with the DINOv3-7B teacher @518; plus a `non_texture` control) was extracted against a **pre-registered within-band acceptance test** (`config/texture_channel_prereg.yaml`, frozen 2026-06-24: PASS iff `v_texture` predicts composition within elevation bands at $R^2 \ge 0.10$ on ≥2 axes AND beats whole-scene `z_img` by ≥0.07, block-bootstrap p<0.05, control <0.05), but it reached only **~1.4% dataset coverage** and the F-0 diagnostics showed the vegetation and building content is *already inside* `z_img`. The adopted route therefore carves the **learned 256-d joint sphere into structured subspaces**: phase-6 (`structured_sphere`) supervises a vegetation block (dims 0–31) and an architecture block (dims 32–79) to hold that content (dense aux on the veg/arch subspace coordinates, block heads reading only their slice), with the architecture block **masked to building-present frames and made source-invariant by a gradient-reversal adversary** (the raw architecture axis was found to split by capture source; the adversary strips that so the axis carries regional building *character*, steerable, not built-ness plus camera). The ARCH_AXES aux target (building year / log density@100/250 m / log footprint; 1,595,242 supervised rows; building year the strongest beyond-geography signal, skill 0.24–0.33) was first trained standalone in phase-5, then subsumed into the block. Result: the architecture-style subspace orthogonal to vegetation (48-d, 25k building frames, co-located <1 km excluded) carries strong regional signal, **canton-lift 3.66×** (`outputs/subspaces/style_geography.md`). phase-6b/6c further refine the block weighting and source-residualization but are not yet evaluated. A zero-shot CLIP/SigLIP × controlled-vocabulary variant stays pending the outstanding Rodewald term list (interim `config/architecture_interim_vocabulary.yaml`). Full specification: `overview.md` §6.8, `dataset_expansion_spec.md`, `texture_architecture_signatures_spec.md`, `texture_channel_design.md`, `texture_grounding_summary.md`.

---

## 10. Embedding-Space Structure: Adaptive & Nested Intrinsic Dimensionality (COMPLETE)

> **Status (2026-07-06): COMPLETE (all three backbones).** Delivered as the WS1/WS2 Tier-1 probes:
> `s15_localizability`, `s16_gradient_field`, `s17_admin_units → s18_global_frame →
> s19_unit_geometry`, and `s20_stl_concordance` (pre-registration in
> `config/ws1_preregistration.yaml`; s19 on the **batched-GPU path** `s19_gpu.py`, `S19_DEVICE=cuda`,
> validated numerically faithful vs the CPU reference: `dim_R` exact, spectra/Grassmann ~1e-7,
> TwoNN ~1e-14). Headline: local intrinsic dimension **shrinks monotonically with area but does not
> nest** (local frames rotate rather than containing; `WS1_SCALE_DIMENSIONALITY_RESULTS.md`), and the
> bias-robust ID anchor is **7B ~25 / ViT-H ~20 / V-JEPA2 ~13** (`s07m` DANCo + PH-dim, a ~2× upward
> correction of the Levina–Bickel neighbour-MLE under-read; TwoNN is a hot upper indication). The interpretation layer on top: a
> cross-model **axis atlas** (**32** shared axes via MAXVAR multi-set CCA; expanded 16→32 on
> 2026-07-02, axes 1–16 identity-gated) and a cross-backbone **persistence atlas**, and the **WS3
> generative-VLM characterization is complete** (2026-07-04 refresh: 300 QC-cleaned parts named by two
> independent-lab VLMs, after a 2026-07 **image-QC layer** `qc_archetype_images.py` removed the F10
> capture-artifact contamination from every constructed-extreme sample set; communities are badged,
> never filtered; `results_1_audit.md` F10, `future_work.md` WS3). The **WS3d causal-ablation guard
> is DELIVERED** (2026-07-08, `graph_pipeline/ws3d_causal_ablation.py`): pole-defining
> concepts are SAM3-localized in member images and masked (pre-registered ImageNet-mean fill;
> blur-fill sensitivity r=0.71), and a name survives only if the axis score shifts in the
> predicted direction significantly more than a matched-area random-translated-mask control
> (Wilcoxon + one BH family). Verdicts: **20/32 axes SALIENCY_CONFIRMED** (the Stage-B attributed
> regions are causally load-bearing), **69/296 powered concept tests CAUSAL_CONFIRMED** (median
> effect 0.47σ, median specificity 4.1×), **50/125 poles with ≥1 confirmed defining concept**;
> 185 global-form terms NOT_LOCALIZABLE (outside the region gate by design), 227 localized
> concepts descriptive-but-not-causal. Merged into `pole_terms.json` (`causal` fields); tables:
> `graph_pipeline/outputs/ws3d/ws3d_report.md`.

Separate from the question *"which clusters are robust?"*, a dedicated downstream analysis
characterizes **how the raw DINOv3 manifold is organized by geographic scale**. Full
specification in [`embedding_structure_experiment.md`](embedding_structure_experiment.md);
it ran ahead of the bidirectional-model training (per the 2026-06-03 prioritization) and its
outputs now parameterize/supervise that model (WS2a/WS2b terms, localizability deliverable).

**Hypothesis.** A geographic area is described by an *adaptive* number of embedding
dimensions (simple/monotonous places occupy a thin, low-rank cloud; complex places span
more directions) and larger areas may be describable by a smaller subspace that all their
sub-areas share (**nested subspaces by spatial scale**).

**Method (basis-free, distribution-level).** A place is treated as a **cloud** (a
distribution over the visual manifold), not a single vector: DINOv3 has no geographic axes.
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
local ID (tying the dimensional view to the `s07h` cross-paradigm gate: high-ID/noisy
clusters are quantified gradient slices), full-data cross-scale subspace nesting (a
Grassmann dendrogram of regional subspaces), MDL reconstruction curves, and the topological
complement (`s07i` H0 / `s07g` clusterability).

**Defensibility & scope.** Read-only, full-data, training-free, leakage-free, on the **raw
native tag** (`native4096` / `native1280`): a *global* DR would pre-mix the scale structure
being resolved. The clustering establishes *that* robust structure exists and whether it is
lumpy or graded; the **dimensional/nesting structure itself requires this dedicated probe**.
The new code is per-region/per-scale local PCA + principal-angle analysis; like the other
standalone rigor steps it is **not** wired into `run_pipeline.STEPS`.

---

## Cross-variant alignment & the F8 repair (2026-06-05)

**The bug class.** Backbone variants embed the SAME images, but each extractor wrote its `.pt`
shards in a different within-shard row order (7B: blocked per 48/32-pair batch; ViT-H & V-JEPA:
pair-interleaved), and the legacy manifest enrichment assumed a third layout (whole-shard halves).
Since `image_id` is positional, it silently stopped meaning "the same image" across variants, and
even across a single variant's own meta columns. Three layers were affected: (L1) all
cross-backbone-by-image_id comparisons; (L2) the vith sidecars, which had been copied from 7B
through the L1 join; (L3) 7B's own meta columns (sample_key/image_type/lat/lon/capture_date/
source/is_ugc/pano_id/suffix) vs its own rows.

**The method that found and fixed it** (institutionalized for any future variant):
1. *Exact-coordinate forensics*: for each shard, candidate row-permutations are accepted only if
   EVERY row's float32 coordinates match exactly (`build_cross_variant_rowmap.py`); the surviving
   hypothesis is unique per shard (zero ambiguous shards). Output:
   `outputs/cross_variant_alignment.parquet` (98.7% of rows confidently mapped; the rest honestly
   excluded). All cross-variant consumers go through it (`CROSS_VARIANT_ALIGNMENT`).
2. *Order-free meta repair*: enrichment records are internally consistent, so they are re-placed
   by `(sample_key, image_type)` key onto rows whose keys are ground truth (the vith `.pt`), and
   7B rows inherit their coord-validated partner's record (`repair_meta_alignment.py`). Hard
   validation gates: rebuilt keys ≡ `.pt` keys; pano-quad coordinate consistency 0/238 → 238/238;
   re-projected sidecars ≡ source-at-corrected-partner 500/500.
3. *Geometry-level concordance* (`s07l_geometry_concordance.py`): representation agreement
   measured WITHOUT any clustering: debiased linear CKA + RBF CKA, SVCCA, orthogonal Procrustes,
   sampled pair-distance Spearman, and full-data kNN-overlap (alignment-mapped, twin-masked), each
   against permutation nulls and within-model DR ceilings. Partition agreement (AMI/ARI) is then
   read against the within-backbone seed ceiling: the four-quadrant logic separating "shared
   continuum, arbitrary cuts" from genuine model-specificity.

**Current headline (full s07l pass, 2026-06-06).** Cross-backbone Leiden AMI **0.6838** (seed
ceilings 0.889/0.903), with shared geometry (CKA 0.899, SVCCA top-32 0.968, Procrustes m² 0.258
vs null 0.999, pair-Spearman 0.909) and partial local-neighborhood transfer (full-data
twin-masked kNN-overlap J@100 **0.309**, chance 1.4e-5; within-model DR ceilings 0.657/0.699):
the two DINOv3 backbones agree on the manifold and (largely) on its cuts, while fine-grained
neighborhood composition stays model-specific. (The magnitude of the pre-fix error is documented
in `results_1_audit.md` F8, the designated forensic record.)

**Cross-FAMILY generality (V-JEPA2 added, `s07l` ladder).** The third backbone (V-JEPA 2.1,
`native1664`), a different representation family, gives a graded concordance ladder: **within
DINOv3** CKA(debiased) ≈0.90, kNN-J@100 ≈0.31, partition AMI ≈0.68; **DINO↔JEPA** CKA ≈0.47,
kNN-J@100 ≈0.09, partition AMI ≈0.53. SVCCA on the leading ~32-D subspace stays high (≈0.90) even
cross-family. Reading (four-quadrant logic): the **leading low-dimensional structure is
representation-general** (shared continuum across families), while fine neighborhood composition
and the exact cuts are increasingly model-specific the further apart the representations are, i.e.
the continuum is not a DINOv3 artifact. (Any cross-variant analysis MUST translate through
`cross_variant_alignment.parquet` and use only `confident` rows.)
