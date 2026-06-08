# Pipeline Step Spec: Geographic Gradient / Perceptual-Edge Field (`s16_gradient_field.py`)

## Context (WS2b)
For each location, estimate the **local rate of change of manifold position per unit geographic
distance** — how fast visual landscape character changes across space. High gradient = sharp
transition = **perceptual edge** (Röstigraben, lakeshores, urban–rural boundaries); low gradient =
homogeneous region. Distinct from `s15` localizability (distinctiveness *of a point*): a region can
be highly localizable yet low-gradient (uniformly distinctive) or generic yet high-gradient (an
abrupt but unremarkable boundary). Model-free, read-only, full-data.

## The estimator (variogram framing — the nugget is make-or-break)
Embedding distance between *geographic* neighbors is floored by **within-site appearance
variance** (viewpoint, season, camera at the same spot). A naive `d_emb / h` ratio therefore
paints viewpoint-diverse places (junctions, viewpoints) as edges. Treat the estimate as a local
**variogram** and read the gradient **above the nugget**:

1. **Pairs.** For each image *i*, its geographic neighbors *j* with `h_min ≤ h_ij ≤ h_max`
   (defaults 30 m ≤ h ≤ 2000 m), up to `m_geo` nearest (default 24), from a cKDTree on LV95.
2. **Nugget.** Per spatial tile: `nugget = median(d_emb)` over near-zero pairs (`h < h_nug`,
   default 15 m — same-pano and same-burst pairs are exactly the right nugget pairs and are
   *included*); fall back to the global nugget when a tile has < `min_nugget_pairs`.
3. **Per-image gradient.** `g_i = median_j[ max(d_emb_ij − nugget, 0) / h_ij ]` over the pairs —
   a robust through-origin slope of the above-nugget variogram. Record `n_pairs_i` and the
   tile nugget used; `g_i = NaN` below a pair floor.
4. **Embedding distances on unit vectors:** `d_emb = sqrt(2 − 2·cosine)` from the raw native-tag
   memmap (never a reduced tag).

## Spatial blocking (the IO design)
Random row access into the ~20–60 GB embedding memmap is prohibitive. Process Switzerland in
square **tiles** (default 8 km) with a halo (default `h_max`): load the tile+halo rows' embeddings
into RAM once (float32), KDTree and all pair distances are then in-core. Each row is read ~once
(plus halo duplication); total IO ≈ 1.3× one sequential pass.

## Density correction
Apparent gradients are biased where sampling density changes (coverage boundaries). Compute local
density (m-th geographic neighbor radius, as in s15), then globally residualize `log g` on
`log density`; **`gradient_corrected` = the residual** (positive = steeper than coverage
predicts = candidate edge). Report the fit.

## Negative control (per-tile pool null)
Under a within-tile permutation of the embedding↔location assignment, a pair's `d_emb` is an iid
draw from the tile's pair-distance pool, independent of `h`. So the exact permutation null for
`g_i` is computed by re-drawing each image's pair `d_emb`s from the tile pool (`null_draws`
times, default 200) and recomputing the median-slope — no full re-passes needed. Report per-image
`p_high = P(g_null ≥ g_obs)` (small = a real edge, not pool noise) and the null medians.

## Outputs (per variant dir; checkpointed; NOT in run_pipeline.STEPS)
- `gradient_per_image.parquet`: global_index, gradient_raw, gradient_corrected, n_pairs,
  nugget_used, local_density, null_p_high.
- `gradient_field_grid.parquet`: cell mean + p90 of `gradient_corrected`, n; `is_edge` flag for
  the top `edge_pct` (default 10%) of cells.
- `gradient_report.json`: nugget stats (global + tile distribution), density fit, null summary,
  opportunistic cross-backbone grid Spearman (grids are geographic — no row map needed).

## Guardrails
- Requires `META_ALIGNMENT_REPAIRED.marker` on real variants (nugget pairs use repaired
  `pano_id`-era coordinates semantics; synthetic variant exempt).
- Raw native tag only; honors `active_reduction_tag()` and per-variant dirs.
- No N×N: pairs are KDTree-local; pair count ≈ N × m_geo.
- Cross-backbone per-image comparisons (if ever needed) go through the alignment map; the
  grid-level Spearman does not need it.
