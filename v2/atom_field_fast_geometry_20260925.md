# Mask-aware region-mean geometry, immediate heuristic (25 September 2026)

Each 8×8 retained region remains keyed to its original sparse SAE code,
certified 127-dimensional region score and fixed grid cell. The frozen
exterior bitmap selects observed tokens; no global atom is deleted. For
every image with at least eight retained cells, average only those region
scores and L2-normalize that mean for a quick cosine **candidate index**.
Alongside it, keep the first 32 factor coordinates as within-image variance
and support-normalized means in each 2×2 spatial bin, with NaN when fewer
than four retained cells support a bin. An intact image follows the same
calculation with all 64 cells. Preserve original row, count, exact 64-bit
footprint and sparse-code shard/cell address. Missing bins are never zero
observations. Do not infer absent scenery or remove whole images solely
because some regions are masked.

The candidate index is not the final distance: rerank candidates using
direct sparse atom-token similarity and a smooth 8×8 spatial kernel,
as specified in [direct atom-token geometry](direct_atom_token_geometry_20260925.md).
The bins and variance arrays are diagnostics only and must not define the
accepted graph, clusters, regions or axes. Global means have common support
on every eligible image; their variance rises as retained count falls.

The build must keep original-row identity, source score and mask hashes,
checkpoint per input shard, verify full corpus counts, and write no public
website files. One small known-answer average/mask battery precedes launch.
