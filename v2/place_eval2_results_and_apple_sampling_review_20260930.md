# Independent reading of experiment 2 and Apple sampling — 2026-09-30

Scope: the completed main Biel run and available partial Apple holdout, reviewed at approximately 22:00–22:15 local time; the Apple metadata inventory contains 135,670 distinct panorama/build IDs. No model, harvest worklist, production receipt or running job was changed. The thinning exercise below is a metadata diagnostic, not an applied sampling policy.

Evidence: [result snapshot and targeted correction checks](place_eval2_latest_result_review_evidence_20260930.json), [Apple coverage measurements](biel_apple_coverage_diagnostic_20260930.json), [coverage figure](figures/biel_apple_coverage_review_20260930.png). The diagnostic script is [assess_biel_apple_coverage_20260930.py](../scripts/one_off/assess_biel_apple_coverage_20260930.py).

## Reading the results

The corrected results are promising engineering evidence for a representation that combines visual content and geometry. They do not yet demonstrate recurring place structure, useful precedent retrieval, independently verified capture persistence, or human relevance.

### The positive finding is more informative than a small difference in R² suggests

The main test contains 7,425 photographs in 134 spatial blocks. Under the corrected matched-exposure refit:

| model | withheld log-depth deviation R² | mean absolute log-depth error on metric-tier cells |
|---|---:|---:|
| Full | 0.973 | 0.0801 |
| Geometry only | 0.934 | 0.1045 |
| Content + nuisance | 0.915 | 0.1591 |

Full-minus-geometry R² is +0.038 [0.036, 0.041]; full-minus-prior is +0.057 [0.052, 0.064]. Calculated from the receipts, these correspond to **23.4% lower mean absolute log-depth error than geometry-only and 49.6% lower than the content prior**. Calling the margin simply small understates its relative error reduction. This is nevertheless prediction of the measured geometry teacher, not independent physical-depth calibration or validation of place meaning.

The scene code also adds depth information over the prior (0.740 versus 0.698), although a geometry-only code retains more depth (0.804). That is a multi-objective compression tradeoff to examine, not by itself a failure of a representation intended to retain content as well.

### The claim that relations do not matter is too broad

Reassigning relational supervision hardly changes depth reconstruction, but it reduces relation-probe balanced accuracy:

| full minus relation-reassigned training | difference | reported paired 95% interval |
|---|---:|---:|
| Depth order | +0.0201 | [0.0176, 0.0224] |
| Occlusion | +0.0332 | [0.0257, 0.0415] |
| Touch | +0.0300 | [0.0282, 0.0316] |

These values are in `main/paired_differences.json`. The justified reading is that relational supervision helps preserve the teacher's relations on this test. Its contribution to withheld depth is much smaller. It is not yet independent validation of physical relations or recurring patterns. The reader still searches old per-image-correctness keys for part of Q3, so it omits the new balanced-accuracy contrasts from its verdict table; update those keys and the assessment.

Attention reassignment has no demonstrated useful increment on the current depth/relation outcomes. This is an outcome-specific finding about the frozen teacher-attention supervision. It does not test whether the student's own transformer attention is unnecessary.

### Other interpretation corrections and limits

- `scrambled_train` permutes position/geometry/part labels among each image's own cells. The assessment's description as content scrambled across images is incorrect.
- Arrangement reassignment moves the full code by about 0.41 of the inter-scene distance, versus 0.02 for an untrained encoder. This is evidence of learned sensitivity. Content replacement changes more input information than within-image reassignment; 0.82 versus 0.41 does not establish a two-to-one intrinsic importance of content.
- Frozen visual features already carrying spatial information is relevant to the intended representation. It is not automatically a defect to remove from the production model. Keep a clearly named pooled-composition baseline and a visual-feature baseline with its spatial priors; isolate what the student adds without assuming the latter is position-free.
- The masked-depth and centroid corrections pass the independent known-answer checks: 19 withheld cells scored, unchanged withheld error under visible-only changes, and zero centroid change under record reordering.
- Main conditions reuse some saved checkpoints from before the partition correction. The current audit has zero duplicate hashes, but it does not retrospectively certify the checkpoints' fitting/selection rows. The main result is one training seed; its block intervals do not estimate training-seed uncertainty. The partitions still share sequences, with local buffering rather than complete capture holdout.
- The Apple provider holdout has partial condition receipts: full versus prior image-code depth R² 0.743 versus 0.685; trained heads 0.966 versus 0.829. Its summary, paired comparisons and refits were not complete at review. Google and Mapillary holdouts had no completed summaries. Treat these as preliminary provider-transfer evidence, not the completed transfer result.
- Unknown-depth AUC still scores all exterior cells. Do not interpret it as withheld-only. The current battery receipt was overwritten by a one-test invocation; preserve per-invocation evidence and run the complete battery under a frozen revision before certification.

Recommended next evaluation: correct the interpretation and report keys, then obtain a clean, dependency-pinned main run with several training seeds and the completed provider/capture sensitivities. Preserve the old results. Use independent compositional judgments or verified structural correspondence to assess place recurrence and retrieval; depth reconstruction cannot answer those questions alone.

## Reducing Apple imagery without opening geographic gaps

### Do not remove the older years globally

The Apple inventory is not two interchangeable complete surveys of the same footprint. Parsing its ISO timestamps consistently yields 67,180 panoramas in 2021, 332 in 2022, 58,518 in 2025 and 9,640 in 2026. The ledger's mixed-format date parsing undercounts some dates; its year summaries need reconciliation.

- Keeping only 2025 retains **37.95%** of occupied 50 m cells; the worst distance from an original camera to a retained camera is **5.48 km**.
- Keeping 2025–2026 retains **47.27%** of occupied 50 m cells; the worst distance is **4.39 km**.

These are measured losses in coverage of observed camera locations, not estimates of land-area coverage. Retain older imagery wherever it supplies unique geographic or visual evidence.

### Measured spatial-selection alternatives

I evaluated a deterministic newest-first greedy cover in EPSG:2056: retain an uncovered panorama and cover nearby camera points using exact radius queries. Add a representative for any empty, previously occupied 50 m cell. The original inventory occupies 8,690 such cells on the stated grid. A conservative variant performs the cover separately for each capture year and each of four heading quadrants, then applies the same coverage repair.

| policy | maximum camera displacement | panoramas retained | reduction from 135,670 | projected four-view crops | aligned int8 token storage only |
|---|---:|---:|---:|---:|---:|
| Camera coverage | 5 m | 57,724 | 57.5% | 230,896 | 258 GB |
| Camera coverage | 10 m | 31,123 | 77.1% | 124,492 | 139 GB |
| Year + heading coverage | 10 m | 45,183 | 66.7% | 180,732 | 202 GB |
| Year + heading coverage | 20 m | 26,078 | 80.8% | 104,312 | 117 GB |

All rows retain **every currently occupied 50 m cell on the audit grid**. For the year/heading policies the displacement bound additionally holds within each year/heading stratum. The 10 m conservative policy has an overall nearest-camera p95 of 5.74 m and maximum of 10.00 m. It preserves 94.0% of occupied 25 m cells; retaining 50 m coverage does not imply unchanged finer coverage.

The computation uses sparse [SciPy radius searches](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html), not an all-pairs distance matrix, and took about two seconds on the metadata. Counts include the entire enumerated Apple inventory, not just pending downloads. Storage is a projection for one native aligned-token set, excluding images, raw tokens, geometry, atoms, checkpoints and indexes. The selections are diagnostic, not a proven minimum-size cover.

### Recommended policy to prepare, not yet apply

Use the **approximately 45,000-panorama, 10 m year/heading-preserving option as the initial budget candidate**, then retain extra views where there is evidence that they add distinct arrangement:

1. Select panorama groups and preserve their different rectilinear directions/FOV provenance. Do not independently discard view crops just to meet an image quota.
2. Protect unique roads/paths, junction approaches, corners, bridges and different elevations, occlusion transitions, and visual novelty. Use denser coverage in such cases. Camera points 10 m apart can see different near-field arrangements; camera proximity alone cannot prove redundancy.
3. Protect a geographically distributed set of repeat captures for subsequent independent correspondence verification. Capture year is only a coarse safeguard. Apple sequence/collection IDs are entirely missing from this ledger; infer or obtain route/capture grouping with validation before claiming route-aware thinning or independence.
4. Keep all metadata, identities, exclusion reasons and links from omitted candidates to retained representatives. Preserve already acquired data according to the standing storage rules. Separate the harvest archive, production extraction manifest, and training sampler.
5. During training, sample spatial units, then supported capture/provider/view groups, then images. Report the weighting estimand and compare against an image-weighted diagnostic. A global Apple percentage cap alone can remove the only observations in some places; different providers at nearby cameras are not automatically interchangeable views.
6. Before fixing the production manifest, compare 5/10/20 m choices on a small, deliberately varied visual audit and on content/geometry/relationship retention. Freeze evaluation identities and capture groups first. Re-run coverage after actual download failures, crop QC and eligibility filtering, with local backfill where necessary.

The 2 m and 30 m perceptual-space hypotheses concern camera-to-content range. They do not directly determine permissible spacing between cameras. The final thinning tolerance should reflect retained arrangements and near-field visibility as well as storage.

No sampler was applied and no acquisition work was stopped. The result establishes feasible savings with explicit geographic bounds; visual coverage and the final launch size remain to be verified.
