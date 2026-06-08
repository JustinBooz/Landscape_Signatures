# Pipeline Step Spec: Localizability Field (`s15_localizability.py`)

## Context
Add a new step to the existing checkpoint-driven pipeline that computes **localizability** as a continuous scalar field over all 7.2M images, directly from the embedding-to-geography relationship. Do not run or train a geolocation model. Localizability is the inverse of the geographic dispersion of an image's appearance-nearest neighbors: if the images that look most like image *i* all come from a tight geographic region, *i* is highly localizable; if they are scattered across the country, *i* is generic and poorly localizable.

This is the native operationalization of *differentiability* for the continuum reframe. The output is a field, not a clustering.

## Engineering Constraints (match existing pipeline)
- Checkpoint-driven, resumable, configurable, skippable.
- No dense all-pairs computation. Reuse the existing FAISS embedding-kNN from s04.
- Use the **raw embedding-kNN** (appearance-nearest neighbors), not the SNN-Jaccard community graph. We want actual nearest appearances here, not reweighted community edges.
- Reuse the existing near-duplicate / same-sequence masks from the intrinsic-dimension step.
- Work in LV95 planar coordinates; at Swiss scale, planar Euclidean distance in meters is accurate, no haversine needed.
- Configurable k values and grid resolution. Save diagnostics and runtime.

---

## 1. Inputs
- `manifest.parquet`: global_index, LV95 x/y, sequence_id (for dedup).
- Raw embedding-kNN indices and distances from s04, at k = 50, 100, 200.
- Near-duplicate / same-sequence mask from the intrinsic-dimension step.
- (For validation hooks) the second backbone's kNN, the Leiden/archetype assignments, STL typology join, LABES indicators.

---

## 2. Core Computation (per image i, at each k)
1. Retrieve i's k embedding-nearest neighbors.
2. **Mask duplicates:** drop neighbors that are (a) from the same `sequence_id`, (b) below a near-duplicate embedding-distance threshold, or (c) within a few meters geographically. Record `n_neighbors_used` after masking. If too few remain (configurable floor, e.g. < 10), flag and set localizability to NaN.
3. Take the LV95 coordinates of the surviving neighbors.
4. Compute geographic spread statistics over them:
   - `standard_distance` = sqrt(mean squared distance from the neighbor centroid). Primary measure (canonical spatial dispersion).
   - `median_pairwise_distance`. Robust cross-check.
   - `radius_p90` = 90th percentile of distance-to-centroid. Tail-sensitivity check.
5. `localizability_raw` = -log(standard_distance). Higher = more localizable.

This yields a per-image raw field at each k.

---

## 3. Density Correction (CRITICAL — the step that makes or breaks the measure)
Raw geographic spread conflates localizability with **how densely an area is photographed**. In a heavily imaged city, embedding-neighbors are geographically close simply because there are more images per km², inflating apparent localizability; sparse rural areas look artificially non-localizable. The measure is meaningless without correcting for this. Implement BOTH methods below; they should agree if the signal is real.

### 3a. Residualization (primary — keeps all data)
1. Compute `local_density(i)` = number of images within radius R of i (configurable R, e.g. 500 m), or equivalently 1 / distance-to-m-th geographic neighbor.
2. Regress `log(standard_distance)` on `log(local_density)` across all images. The fit is the expected spread given coverage.
3. `localizability_corrected(i)` = negative residual = how much tighter i's appearance-neighbors are than coverage alone predicts. Positive = genuinely localizable beyond sampling density.

This is the concrete form of the "beat the where-cars-drove baseline" requirement.

### 3b. Density-equalized resampling (robustness check — easiest to defend)
1. Grid Switzerland into cells (configurable, e.g. 500 m or 1 km).
2. Cap images per cell at C (random subsample within over-dense cells) so density is roughly uniform.
3. Recompute the core measure on the balanced set.
4. Confirm the corrected field from 3a correlates strongly with the balanced-set field. Report the correlation.

---

## 4. Negative Control (proves the signal is real)
Shuffle the embedding-to-coordinate assignment (permute coordinates across images) and recompute the full field. Under shuffling, localizability must collapse to the density baseline (residuals ~ 0). Report the null distribution and confirm the real field exceeds it. This mirrors the pipeline's existing negative-control philosophy and is what lets you state the field is appearance-location coupling, not an artifact.

---

## 5. Multi-Scale Output
Compute the measure at k = 50, 100, 200 and record `multiscale_slope` = how `standard_distance` grows as k increases. A place that is tight at small k but spreads rapidly at large k is locally distinctive but globally ambiguous (a type found in one neighborhood and also generically elsewhere). The growth curve connects to the multi-scalar framing and is itself a reportable signature property.

---

## 6. Outputs

### Per-image table `localizability_per_image.parquet`
- global_index
- localizability_raw_k50 / _k100 / _k200
- localizability_corrected_k50 / _k100 / _k200
- standard_distance_k* , median_pairwise_k* , radius_p90_k*
- local_density
- n_neighbors_used_k*
- multiscale_slope
- negative_control_pvalue

### Geographic raster `localizability_grid.parquet`
- Grid Switzerland at configurable resolution; cell-mean corrected localizability for mapping.

### Per-structure summary `localizability_by_structure.parquet`
- Mean / quantile localizability per Leiden community and per archetype (once archetypal analysis exists), so the continuous field can be read against any partition you overlay.

---

## 7. Validation Hooks
- **Cross-backbone:** compute the corrected field for both backbones; report Spearman correlation of the two localizability rasters at grid-cell level. This is the continuous cross-model agreement test, far more meaningful than AMI on partitions.
- **External:** rank-correlate localizability against STL typology distinctiveness and LABES indicators (sprawl, naturalness) at regional level; report per-region coefficients.
- **Sanity:** confirm canonical high-distinctiveness locations (recognizable urban cores, alpine landmarks) score high and generic peri-urban/infrastructural scenes score low. If they don't, something is wrong upstream.

---

## 8. Interpretation Guardrails (for the writeup, not the code)
- Localizability measures the geographic distinctiveness of appearance. It is a strong proxy for one component of differentiability, not the whole of perceptual place-identity. A generic chain store is non-localizable yet arguably placeless; a bland but regionally specific field localizes well without much identity. Report it as the computable core of differentiability, not its definition.
- The field is conditional on the backbone (DINOv3). Whether it tracks human perception is a separate question; the cross-backbone and gaze-alignment tests are where that gets adjudicated.

---

## 9. Execution Order
1. Build duplicate-masked neighbor sets from existing s04 kNN.
2. Compute raw spread statistics at all k.
3. Compute local density; residualize (3a).
4. Run density-equalized resampling cross-check (3b); confirm agreement.
5. Run negative control (4).
6. Emit per-image, grid, and per-structure tables.
7. Run validation hooks (7).
8. Checkpoint everything; the step must resume cleanly if interrupted.

---

## Implementation notes (reconciling with the current repo, 2026-06-05)
- **kNN source (s04):** reuse the FAISS embedding-kNN already written by `s04_faiss_knn.py` for k ∈ {50,100,200} on the **raw native tag** (`native4096` / `native1280`) — NOT a PCA/UMAP tag, NOT the SNN-Jaccard graph from `s05`. Honor `active_reduction_tag()` and the per-variant output dir (`outputs` vs `outputs_vith16plus` / `outputs_vjepa2`).
- **Dedup mask:** the "intrinsic-dimension step" masks are produced by `s07j_id_crosscheck` — reuse its **dedup-collapsed** (scene-level union-find) convention as the canonical mask, and optionally report the prefix-masked variant as a sensitivity check, mirroring s07j's two conventions.
- **Cross-backbone (hook 7):** any cross-backbone comparison MUST translate neighbor ids through `outputs/cross_variant_alignment.parquet` and use only `confident` rows (the 2026-06-05 alignment-bug contract); grid-cell Spearman sidesteps the per-image id problem but the raster must still be built per-variant in its own output dir.
- **Negative control (4):** reuse the `s13`-style coordinate-permutation harness; ≥100 permutations; report empirical p-values (FDR via `rigor.benjamini_hochberg` if reported per-cell).
- **Status:** IMPLEMENTED 2026-06-05 (synthetic-smoked; auto-runs via `_run_ws12_after_vjepa.sh`). Originally: spec only — `s15_localizability.py` was not yet implemented and (per the standalone-rigor-step policy) must NOT be added to `run_pipeline.STEPS`; it is invoked explicitly so a bug cannot halt an auto-resumed clustering run.
