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
The tile pool is by default the **prefix** of the tile's pair distances (first `null_pool_cap`,
20k) — in a shard-major manifest that prefix can be one source/capture, so the run logs the
warning and `--null-pool-mode reservoir` samples the whole tile at the same budget.

## Cell flags — a RANKING and a TEST, and they are not the same thing (A5/L6, 2026-08-10)
`gradient_quantile_flag` (**renamed from `is_edge`**, identical numbers) is the top `edge_pct`
(default 10%) of cells **by construction**: it flags that fraction whatever the data look like,
applies no minimum support, and is a ranking, never a test.

`gradient_excess_significant` is the tested criterion. Sampling unit = **scene** (exact-LV95
coordinate group; `--sig-unit frame` for the legacy frame-weighted view), so a cell is not decided
by whichever road was photographed most. Per cell: statistic = mean of its unit values; **null** =
that cell's n_c units redrawn i.i.d. from the pool of units in its own block (`--sig-block-m`,
default 8 km, rounded to a multiple of the grid pitch) — matched n, matched local composition,
zero geographic lag, the same family as the region lane's per-site balanced split null. One-sided
empirical p over `--sig-rounds` (999) draws, escalated to a **GPD tail fit** for cells that beat
every draw (without it, BH over ~40k cells cannot reject a floor p unless ~m/((R+1)·α) cells fire
together — the limit is reported as `bh_floor_detection_limit_cells`), then **BH-FDR** across
tested cells plus a registered **effect floor** in log units (`--sig-effect-floor`, default 0.10).
Run on **two staggered block lattices** (offset 0 and half a block) and combined conservatively
(p = max, excess = min) so block edges cannot manufacture a cell. Cells below `--sig-min-units`
(5) or `--sig-min-pool` (200) are **not tested** and carry `sig_skip_reason`. Zero surviving cells
is a legitimate result. A `q_by` (Benjamini-Yekutieli) column is written beside `q_bh` as the
dependence-valid bound, and the report carries `n_eff_blocks_25km`.

**Neither flag is a measured BOUNDARY** — both mark a locally elevated *rate of change*, not an
oriented contrast with a normal direction. The boundary criterion is owed by the region lane
(`s21_region_discovery` / B13); until it lands, do not quote these cells as measured perceptual
boundaries. The significance flag sits in that lane's **N1** family (balanced split of the same
local population) and therefore **cannot separate a break from a smooth ramp** — a ramp fires
wherever it peaks; the ramp discriminator is that lane's **N2** variogram-matched smooth-field
simulation. By
construction the significance flag is also **local**: a high-gradient region larger than
`--sig-block-m` is its own background and will not fire — which is why the ranking is kept beside
it. `python s16_gradient_field.py --selftest` is the known-answer check for all of this.

## Outputs (per variant dir; checkpointed; NOT in run_pipeline.STEPS)
- `gradient_per_image.parquet`: global_index, gradient_raw, gradient_corrected, n_pairs,
  nugget_used, local_density, null_p_high.
- `gradient_field_grid.parquet`: cell mean + p90 of `gradient_corrected`, n;
  `gradient_quantile_flag` (top `edge_pct`, default 10%, BY CONSTRUCTION); and the tested
  criterion `gradient_excess_significant` with `gradient_local_excess`, `gradient_excess_p`,
  `gradient_excess_q_bh`, `gradient_excess_q_by`, `sig_n_units`, `sig_pool_n`, `sig_unit_mean`,
  `sig_skip_reason`.
- `gradient_report.json`: nugget stats (global + tile distribution), density fit, null summary,
  opportunistic cross-backbone grid Spearman (grids are geographic — no row map needed).

## Guardrails
- Requires `META_ALIGNMENT_REPAIRED.marker` on real variants (nugget pairs use repaired
  `pano_id`-era coordinates semantics; synthetic variant exempt).
- Raw native tag only; honors `active_reduction_tag()` and per-variant dirs.
- No N×N: pairs are KDTree-local; pair count ≈ N × m_geo.
- Cross-backbone per-image comparisons (if ever needed) go through the alignment map; the
  grid-level Spearman does not need it.
