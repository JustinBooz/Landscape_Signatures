# Direct atom-token execution amendment (25 September 2026)

This amends only the candidate acceleration in
[`direct_atom_token_geometry_20260925.md`](direct_atom_token_geometry_20260925.md).
The final image metric is unchanged: original sparse region-atom activations,
all retained 8×8 token positions, a smooth Gaussian positional kernel and exact
observed-token self normalization. Hard spatial bins do not enter the metric.

The partial 64-dimensional projected atom-field build crashed and its
corpus-wide rerank is dropped from the critical path. The existing observed
region-mean 127-dimensional search supplies 100 *candidate* images per eligible
image. All 100 are then scored by the original sparse-code token kernel; the
exact top 50 supply a **provisional** graph. Candidate recall is an explicit
limitation and must be measured across sources and mask coverage before the
graph or its clusters are accepted.
The small 300-image Google/Mapillary probe is not a full-corpus recall
certificate. Effective Gaussian footprint overlap and retained-cell support
are retained beside each exact edge for uncertainty reporting.

No image-mean or projected atom-field distance is allowed to define the graph,
communities, geographic regions or named axes. Numeric axes must be fitted
in the complete sparse atom-token space under
[`sparse_atom_axes_20260925.md`](sparse_atom_axes_20260925.md). The completed
atom-code-through-decoder and 127-dimensional region-score fits are
restricted-subspace diagnostics only.
