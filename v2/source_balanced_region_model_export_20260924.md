# Model export amendment for source-balanced region context

**VOID 2026-09-24 22:34:** the proposed independent exact refit was
actually run and failed its predeclared equality check: 12.6% of
source×cluster count entries differ by small amounts although the
18-photo challenge assignments matched. The saved model cannot be
recovered by assuming refit identity. The extracted training vectors
remain valid. The replacement instrument fits and persists its models
in the same process (`source_balanced_region_context_v2_20260924.md`).

Registered 2026-09-24 after the source-balanced fit launched, before
using any context cluster for a corpus score. The fit script records
selected training vectors, source support and challenge assignments but
omits fitted transform objects and per-training-region assignments.
Those are required for exact later scoring and exemplar retrieval.

Refit the **unchanged** PCA-64 and K-means-64/128 settings on the frozen
training-vector file, then demand exact equality of training-source
counts and 18-photo challenge assignments with the original fit.
Only after that equality check, persist the PCA and two K-means models,
the per-training-region cluster assignments, environment versions,
input hashes and product hashes. This amendment does not select a
cluster, change K, use human labels for fitting or authorize a mask.
