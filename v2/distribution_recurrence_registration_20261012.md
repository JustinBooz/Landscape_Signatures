# Distribution-aware distant resemblance

User authorization: 12 October 2026, “please change the calculation.” This replaces
the public comparison of mean profiles after the audit recorded in RESULTS.
It does not change the frozen visual model, regions or axes.

## Estimand

Within each existing occupied 500 m support area, represent the empirical
distribution of **recorded-capture profiles**, with equal weight per capture.
Each profile retains all 2,112 unwhitened coordinates of the frozen model.
These inputs already average supported views within a capture: the new pass
preserves variation between captures, not the view variation lost upstream.
The 500 m support footprint is retained for comparability; it is not a natural
place boundary, nor the resolution of each photograph dot.

Compare two distributions using the empirical Gaussian-kernel maximum mean
discrepancy (MMD). Nonlinear features are computed for each capture **before**
averaging them within areas. Thus equal ordinary means do not force equal
distribution representations. The exact kernel is the target; paired random
Fourier sine/cosine features approximate it computationally.

The starting kernel bandwidth is the median raw-profile pair distance on a
deterministic spatially balanced panel. This calibrates numerical scale, not
human-perceived equivalence. Half/double bandwidths are sensitivity comparisons.
Start with 512 frequencies (1,024 real features), measure approximation against
nested widths, an independent seed and exact kernels on a bounded panel. This
feature count is an approximation budget, never a landscape dimension count.
Record the error and unresolved sensitivity; do not infer validity from speed.

## Distant destinations

Retain the existing exclusion ladder of 20, 50, 100 and 150 km from the query.
Order eligible destinations by distribution distance. Greedily retain the next
closest only when its centre is at least 10 km from earlier retained destinations.
Report distances to the first, fifth and twentieth retained destinations. The
first describes a close analogue; later ranks ask whether close resemblance
recurs across more destinations. This is a specified geographic thinning rule,
not a globally optimal set or a claim of statistical independence.

The 10 km starting separation reuses the existing dependence record's B=10,000 m
as a provisional scale, with 5/20 km separation sensitivity on a bounded panel.
It is not a discovered boundary for this metric. Exact flat search in the feature
representation uses bounded query batches; expand candidate retrieval until the
requested matches are found or the eligible population is exhausted. A retrieval
cap must never masquerade as absence. Never materialize an N×N matrix.

For display, reverse the national midrank of the selected distance to obtain
homogeneity on 0–100. Uniqueness is its complement. Neither is an absolute
probability, a percentage of identical places, design quality, or a temporal trend.
The national reference remains fixed when the view changes. Missing comparisons
remain missing; they do not become extreme scores.

## Evidence and limitations

Keep all captures in primary empirical distributions. Split replication uses
whole registered acquisition groups with independently supported identities;
unavailable halves remain missing. Show group support and split-distribution
distance separately, without treating them as calibrated confidence intervals.
Do not rank clipped bias-corrected MMD values, which could make sparse uncertain
areas appear identical. Provider sensitivity uses the registered FAMILY mapping
(all Mapillary ingestion streams are one family), not ingestion codes as if
they were independent providers. Source, geography, season and coverage remain
potentially entangled.

Verify identities/count conservation, known-answer same-mean/different-mixture
examples, exact-kernel approximation, candidate-search ordering, selected
destination separation and source-family restrictions. Inspect new matched
photographs selected from actual match outputs with both endpoint photos cached;
report that availability restriction. No desired suburb/village ordering is an
acceptance criterion. Archive the preceding metric, update all current public
consumers together, and preserve v1 and other analyses.

Method references: [Gretton et al., 2012](https://www.jmlr.org/beta/papers/v13/gretton12a.html)
for MMD and [Rahimi and Recht, 2007](https://proceedings.neurips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)
for random-feature kernel approximation. This release uses a descriptive distance,
not their hypothesis-test significance procedure.
