# Cached temporal repeat contrast: bounded development measurement

Status: outcome-blind rules fixed on 28 December 2026; numerical measurement
awaits explicit endpoint eligibility. This is a development analysis of selected
Apple captures near recent construction, not the primary independent-campaign E2
experiment or a national estimate. It uses existing observed scores, not geographic
predictions. No new imagery or inference is required.

Starting population: the 311 existing review pairs at 84 earlier anchors, with
392 distinct endpoints. Form place components from all endpoints using a 15 m
proximity graph plus the recorded before/after edges. This transitive grouping
prevents a reused or nearby endpoint from becoming another nominal place. Exclude a component containing any
inherited protected endpoint and retain only pairs with four supported views at
each endpoint, the same recorded CAR category, and the same mapped STL type.
Camera generation may nevertheless differ between years.

Choose one pair per component by minimum circular month mismatch, then minimum
Euclidean camera displacement in EPSG:2056 metres, then lexicographic pair ID.
This selection uses metadata only. Within each STL type × earlier month × later
month stratum, require at least two selected places in at least two 10 km grid
blocks. These are reporting support rules, not evidence that blocks or captures
are statistically independent. Freeze the post-exclusion roster before scores;
if support collapses, report that outcome without retuning the rules.

Each endpoint profile is the equal-weight FP64 mean of its four original view
scores. The crops have unharmonized headings, so the measurement concerns a
capture-average visual profile. Verify the original writer, input manifest,
per-endpoint receipt, crop-receipt binding and complete score-file hash. Its score
array is the producer's direct FP32 per-view cast. Do not apply a single-cast error
bound to an archived or newly rounded capture mean. Recover H2048 and Q64 through
the complete bound inverse before partitioning; average the resulting per-view
coefficients and their constituent storage bounds in FP64.

For each supported stratum, report the unnormalized mean cross-visit contrast
`C = 2 sum_i (A_i - mean(A)) · (B_i - mean(B)) / (n - 1)`.
Also report each visit's mean squared between-place contrast, and the secondary
alignment `C / ((D_A + D_B)/2)`. Pool C and its denominator with selected-place
counts as weights before taking their ratio. Retain negative values. A zero
denominator yields an unsupported ratio; do not clip or silently omit its C.
Report full 2112-dimensional scores and recovered H and Q separately.

As a descriptive identity control, apply 100 fixed-seed (20261228) permutations
of later endpoints within each stratum. Report the range and central quantiles of
these contrast values, with no p-value. Geographic and acquisition dependence
preclude an exchangeability claim. This control cannot establish place-specific
landscape causation. There is no campaign-valid confidence interval here.

Both years have strong seasonal imbalance; capture category does not identify
sensor support. Nearby construction and previous visual review selected this
cohort. Exact-capture absence from a training catalog does not establish unseen
places, unexposed upstream encoders, or independent visits. Report each verified
exposure scope separately. Configuration repeatability alone is not E4:
configuration conditional on content and acquisition, encoder replication, and
the qualified independent-campaign comparison remain separate requirements.

Execution ceiling: one finite CPU operation over the admitted cached score files
(the complete 392-endpoint bank is 13.1 MB) and the 35.8 MB frozen axes archive;
at most 512 MiB logical input reads including hashes, 2 GiB process RSS, 120 seconds
child time, eight numerical threads and 16 MiB new output. Use the shared memory
gate with 28 GiB entry reserve, 24 GiB available RAM while running and 40 GiB output
disk headroom. Retain complete child timing, source hashes and a failure receipt.
No automatic retry, bulk bank creation, deletion, or protected outcome access.
