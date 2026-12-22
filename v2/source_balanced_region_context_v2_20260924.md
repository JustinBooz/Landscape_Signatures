# Source-balanced region context: persisted model correction

Registered 2026-09-24 after the attempted exact refit of the original
source-balanced context fit failed its training-count equality check.
The original **unlabeled 4,096-image / 262,144-region sample is frozen**
and remains valid. The original fit omitted its model objects, so it is
an exploratory numeric record, not an applicable national instrument.

Fit PCA-64 and K-means-64/128 on that unchanged float16 training-vector
file with the same seed 20260924 and ten K-means starts. Persist the
fitted PCA and cluster models **within the same process that creates
the assignments**. Score training cells with the public PCA `transform`
method after fit, since `fit_transform` has a distinct numeric path and
cannot be required to bitwise match a later reload. Require close PCA
scores and exact cluster labels on a reloaded training subset. Derive
training assignments with `predict` from the
final fitted centroids: an initial check found 67/262,144 K=64 and
55/262,144 K=128 near-boundary cells where sklearn's `labels_` from
`fit_predict` differ from `predict` on those same final centroids.
Then reload those exact objects and verify bitwise
equality of all training assignments and of the independent 18-photo
and 75-photo assignments. Save per-training-cell global row/region/
cluster, source support, model versions, inputs and output checksums.
Treat this v2 model generation as authoritative for any later exemplar
review or corpus scoring. It still does not confer semantic labels or
authorize an exterior mask; the fit sample is source-balanced but not
nationally exhaustive.
