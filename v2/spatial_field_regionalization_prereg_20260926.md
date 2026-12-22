# Regionalization from the spatial fields (deliverable 4; user ruling 2026-09-26 08:14 "regionalization has to be read from the spatial fields"; registered 08:05)

**Question.** Which contiguous regions of Switzerland does the visual variation form, across a dense
range of spatial scales, with continuous support, stability and capture sensitivity, and what
distinguishes each region in the exact directions?

**Why fields, not communities.** The scale sweep (RESULTS 2026-09-26) shows that communities of the
exact image graph drift smoothly with resolution, are dominated by capture source (0.83–0.88) and
span 11–44 km without concentrating anywhere; they are visual, not geographic, units. Regions are
therefore read from the geography of the direction scores themselves.

**Field.** For each exact direction d (the 256 characterized now, extended to 1,024 when scored),
the support-normalized image scores s_i at LV95 positions x_i are binned to a 1-km lattice and
smoothed with a Gaussian kernel of bandwidth h for h ∈ {1, 2, 3, 5, 7, 10, 15, 20, 30, 50} km
(the scale ladder; a computational choice whose spacing sets the finest scale distinction
readable): F_h,d(x) = Σ_i K_h(x−x_i) s_i / Σ_i K_h(x−x_i), with effective support
n_h(x) = Σ_i K_h(x−x_i) reported beside it. Cells with n_h(x) < 1 are unsupported, shown, never
dropped from the maps. Field vectors are the D directions weighted by √λ_d so that each
direction enters in proportion to its corpus variance (stated choice; the unweighted variant is a
sensitivity check).

**Regions.** At each bandwidth, cells are grouped by Ward agglomeration under lattice contiguity
(8-neighbour adjacency), which yields one nested hierarchy per bandwidth; regions are reported at
every level K from 2 to 200 (the second scale axis), never at one K.

**Continuous measures, per bandwidth and level, per region and per cell.**
- support: images within the region, effective support n_h, retained-cell distribution;
- stability: spatial block bootstrap (resampling 5-km blocks of images, 20 replicates): per cell the
  share of replicates in which it stays with the same region core (Jaccard best match), per region
  the mean; boundary sharpness: the field gradient across each region boundary against the
  within-region variance, so gradients and uncertain boundaries appear as low values beside clear
  divisions;
- capture sensitivity: the field recomputed with each capture source held out and with sources
  equal-weighted; per cell the reassignment rate over these variants, per region the mean; source
  composition of each region against the corpus;
- profile: the region's mean score on every direction as a z-score against the corpus, the
  directions ranked by |z| (measured columns; no names), and the split-half agreement of the profile.

**Reporting.** Maps for every bandwidth (region labels, stability, capture sensitivity, boundary
sharpness, support), one index; per (h, K) a table; photographs sampled per region from its interior
and from its boundary band, sources in natural proportion. No scale, K or region is selected by the
instrument; the continuum reading remains available at every level.

Code: `scripts/one_off/spatial_field_regions.py` (battery | fields | regions | render).
