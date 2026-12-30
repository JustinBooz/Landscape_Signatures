# Step 9T2: fixed Apple panorama replication

30 December 2026. Selected by the user's continuation after 9T1. This is one finite provider replication, followed by a manual handoff. It starts neither national production nor the separate spatial/network task.

The question is whether the recurring arrangement of panoramic visual content observed in the completed Google experiment is also present in the existing Apple candidate cohort. The primary encoder is the frozen native DINOv3-7B interface qualified in [9T1](step9_native7b_results_20261230.md). Other representation families retain their previous evidence; this package does not imply that they have all been replicated across providers.

## Fixed population and eligibility

The metadata selection predates new image measurements: 15 capture IDs, 26 overlapping quartets, one locality (`FRESH-STL03-A1`, STL 3), with observations on 31 August 2021 and 1 October 2025. These are 11 repeat-pair hypotheses in four connected components of nearby positions, not 26 independent replications. Repeat offsets are 5.438–9.869 m; between-place midpoint distances are 100.572–175.374 m. The exact metadata table, source hashes, exposure flags and component assignments are frozen in `population/analysis_input.json`. The common build ID does not establish an independent acquisition campaign. Coordinate agreement is not a measured camera-position error bound.

All six original Apple camera faces are acquired for each ID and retained without re-encoding. Low resolution alone is not exclusion. Actual tunnels/interiors or unusable images are excluded before feature outcomes. Every input pixel in the eight 90° views, including context outside the retained elevation band, must have genuine source support. Unsupported rays cannot be filled by invented imagery, stretching or silently narrowing the field. Any excluded capture removes its incident quartets; all attrition is recorded. If no qualified comparison survives, the result is a specific source/geometry no-go, with no automatic replacement cohort.

## Measurement contract

Camera-face pixels are reprojected using each capture's six lens/pose records, with a declared deterministic overlap order. Source hashes, support and contributor maps accompany the output. The calibrated composite is antialiased to a 1024 × 512 equirectangular grid before the unchanged perspective renderer makes eight 518 × 518, 90° views: four sectors at each of the 0° and 45° crop phases. This matches the Google instrument's angular sampling; it does not certify equal optical modulation transfer or identical camera processing. Absolute heading is not used as a trustworthy correspondence. The actual projection, seams, ray support and sampling require independent checks before inference.

The qualified native 7B model, preprocessing, native bfloat16 patch tensors and unquantized float32 fractional 33-to-8 pooling remain unchanged. The independent check retains the previously accepted pooling tolerance (combined absolute 1e-6 / relative 1e-5); downstream moments and kernels use the same float64/complex128 calculation and tolerances as 9T1. No SAE dictionary, attention index or relationship teacher is transferred onto the 7B backbone.

The positional readout uses the same complete elevation band (approximately ±35.264°), solid-angle weights, azimuthal orders 1 and 2, and vertical orders 0, 1 and 2. The primary arrangement descriptor is the average of the two within-ring descriptors, centered against all 24 sector permutations. Both phases of a sector move together; values, within-face positions and vertical structure are preserved. The field and cross terms, permutation mean, original descriptor and mixed decomposition remain reported sensitivities. This is a synthetic arrangement control, not a permutation null distribution or a test of independence from all content.

## Frozen comparisons

For quartet `(iA, jA, iB, jB)`, report the same cross-visit contrast:

`C = <R(iA) - R(jA), R(iB) - R(jB)>`.

Positive C means the between-place descriptor difference recurs across the two observations. The normalized score divides aggregate C by the identically weighted mean between-place squared distance across both visits. It is not a percentage, p-value or causal effect. Average content is the companion baseline.

Report all 26 quartet rows and the equal-quartet aggregate. Before any effects, fix these sensitivities: equalize partner contributions within each of the 11 repeat-pair hypotheses; report the two deterministic capture-disjoint quartets already flagged in the metadata; omit each of 15 captures in turn; and omit each of four spatial site components in turn. Empty subsets remain unavailable. The leave-out range describes dependence on this finite sample, not sampling uncertainty. No hypothesis search, tuning, outcome-driven exclusions or rematching follows the results.

## Acceptance and stopping point

One eligibility/attrition table, one fixed effect/control table or specific geometry no-go, measured resource costs, independent verification of changed projection and numerical paths, and one bounded Claude Fable review complete 9T2. Positive findings are confined to this Apple locality and date pair. Nonpositive findings do not identify camera, season, reconstruction or landscape change as the cause. Neither result establishes Apple–Google correspondence at the same places, national representativeness, arbitrary physical crop-grid invariance or independence from surrounding image context.

The successor is **9T3**, the final five-family claim/reuse contract. It remains a manual handoff. Step 10 integrated extraction/storage costing and paid compute are outside this task.
