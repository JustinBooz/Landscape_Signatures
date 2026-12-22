# Retained-token qualification execution

User authorized execution on 2026-10-01 following the multilevel design review.

The first milestone compares three frozen region dictionaries on identical retained
8×8 cells. Select uniformly without replacement up to 64 photographs per source
from the existing stopping-validation gather, using seed 20261002; retain every
accepted cell and its exact position. The 64-frame budget controls runtime and is
not a claim of adequacy. Report source-specific results; the equal-source pooled
panel is not an estimate for the corpus. Existing masks are frozen.

Verify each selected gather frame against the production shard's global_index.
Compare fresh threshold-rule codes across seeds, stored production seed-0 codes,
and aligned input features. Measure reconstruction distributions, sampled-pair
geometry and query-to-reference neighbor recall excluding the query photograph.
No corpus all-pairs matrix is constructed. Checkpoints retain selection, tokens,
codes and comparison indices. The raw native 8×8 gather is absent; do not replace
it with the 4×4 gather or describe aligned features as native features.

This is a bounded CPU diagnostic, not an independent semantic or geographic
validation: the historical validation blocks informed dictionary stopping, and
nearby captures can remain in the reference pool. Production int8 inputs and
float16 gather inputs can differ. A code discrepancy therefore requires input
provenance analysis before attribution to dictionary failure.

Driver: `scripts/one_off/atom_retained_qualification_20261001.py`.
Output: `graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/retained_qualification/`.

The next content/configuration pilot remains governed by
`multilevel_axis_model_design_20261001.md`. This diagnostic does not fit its axes,
choose a scientific rank, or license an atom-only metric without comparison.
