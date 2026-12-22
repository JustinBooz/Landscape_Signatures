# Visual Directions display refresh, 11 October 2026

The user reports that Visual Directions still shows coarse pixelated maps. The
active layer uses the preceding 500 m WebP images. This instrument prepares fresh
50 m means and adaptive rendering at photograph locations, with website
integration owned by Geometry->website. It does not refit the model, change
regionalization, or infer values in unobserved places.

## Fixed inputs and estimand

- Model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`;
  all 2,112 raw signed axes, without whitening or truncation.
- All 9,570,939 supported recorded capture coordinates, each contributing equally.
  This is not weighting by the number of image views.
- Separate observed means and means of exact released float16 intact-image
  geographic predictions. No low-rank approximation replaces those predictions.
- Original float64 EPSG:2056 coordinates determine global 50 m membership.
  Bounds `[2480000,1070000,2840000,1310000]`; width 7,200; height 4,800.
  Ascending keys: `(floor(n/50)-21400)*7200 + floor(e/50)-49600`.
- Unsupported cells remain absent. Spacing is a display choice, not evidence of
  50 m model accuracy or an analytical resolution threshold.

## Representation and checks

Float64 sums yield locally retained float32 means. Public float16 vectors use
the same occupied-cell order. Eight independently gzip-compressed vectors share
each range-addressable container; only the selected vector is decoded for the
map. The client requests that range, but Pages may return the whole approximately
20 MB container; the verified fallback slices and caches it for its eight axes. All axes
remain accessible. Per-axis encoding error, error relative to colour limits,
palette-bin changes, clipping and coverage are recorded. Existing signed
coolwarm scales remain fixed across modes and viewports. Their source is the
preceding 500 m display's 98th-percentile absolute observed means; clipping is
remeasured for the new population rather than silently rescaling it.

The renderer places cell means at existing photograph coordinates. Explicit
uint32 point-to-cell indices preserve native float64 membership where published
float32 positions round across boundaries. A point inherits its cell mean, not
its individual capture score. Retained 500 m variance ranking must be labelled
as a separate calculation.

Producer checks cover source identity, each capture exactly once, cell counts,
prediction alignment, finite values, checkpoint recovery, output readback and
compressed-frame round trips. Independent acceptance verifies final geometry,
all payload identities and encodings, plus deterministic source-level mean
reconstructions across all axes. Browser checks cover city pan/zoom and both
modes. `public/VERIFIED.json` binds the exact accepted `AXIS_FIELD.json` hash and
states independent scope; a producer completion flag is not publication clearance.

## Execution and ownership

CPU only, one mode at a time, approximately 21.2 GiB float64 accumulator, bounded
chunks and immutable snapshots every 64 shards, through the memory gate. Root:
`/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011`.
The approximately 23.4 GiB live-array estimate excludes reclaimable file cache.
Production raised the producer's cgroup cache headroom to a 64 GiB high threshold
and 72 GiB maximum after the measured pass; array dimensions remained unchanged.
A temporary 32 GiB `MemoryLow` trial showed no clear throughput benefit and was
reverted. Completed checkpoint files remain on disk; redundant cached copies
were released with `POSIX_FADV_DONTNEED` during the prediction pass.
Scripts in `scripts/one_off/`: `build_multilevel_axis_display_50m_20261011.py`,
`export_axis_display_point_indices_20261011.py`,
`package_multilevel_axis_display_20261011.py` and an independent verifier.
Preserve earlier 500 m sources, Claude's complete 393-region diagnostic release,
the v1 archive and unrelated jobs. New Maps produces verified data;
Geometry->website integrates and publishes. Execution state is in CAMPAIGN_STATUS.
