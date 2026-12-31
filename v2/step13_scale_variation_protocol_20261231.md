# Existing-bank content and configuration variation across scales

Selected by the user’s continuation on 31 December 2026 after Step 11. This is one finite Task 13 result. The separate pedestrian-mapping lane remains separate. No imagery acquisition, model fitting, data retirement, paid compute or unattended successor is included.

## Question and population

How much variation in the frozen photographic content (H) and positional configuration (Q) coefficients lies within versus between geographic cells of 500 m, 1 km, 2 km and 5 km? The target is supported, purpose-permitted recorded captures with finite EPSG:2056 coordinates in the existing national lattice. The final population receipt must resolve protected identities before feature access. A safe development-only subset is permissible if explicitly identified and reported as such; unknown or sealed roles remain excluded. The historical 9,570,939 cached captures are an available-bank count, not an admitted denominator.

This is a descriptive analysis of photographed locations. It neither estimates land-area prevalence nor independently validates the frozen model. Captures are not assumed independent visits. It is not a test of discrete versus continuous landscapes, heading invariance, or configuration information conditional on content. H and Q traces have their own units and denominators: their ratios describe spatial allocation of each block's variation, not relative psychological importance.

## Frozen measurements and estimands

The existing model is `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`. The 2,112 cached columns are rotated scores. Recover coefficients using the complete frozen FP64 affine inverse `theta = z @ scene_V.T + scene_mean`, then take H columns 0–2047 and Q columns 2048–2111. Do not split rotated columns, whiten, truncate, refit or subtract an inferred precision floor. The cache averages FP16 view scores and stores FP32 capture means; unrounded views and their variability are not recoverable from it.

All four scales use the same admitted captures, each with weight one. Anchor the 500 m grid at `(2483000,1072000)`; derive every coarser grid directly using integer factors 2, 4 and 10. The 2 km and 5 km grids are not nested in one another. Preserve the original eight source codes and globally anchored 5 km dependence blocks.

Accumulate count, full-coordinate FP64 mean and centered diagonal M2 per base cell × source × global block, using stable batch-centered and Chan merges. For each H/Q block report within-cell energy W, between-cell energy B and total T, with W+B=T over identical observations, plus W/T and B/T. Retain singleton-cell counts and capture mass. Do not infer within-cell variance from old cell means.

## Fixed sensitivities

1. Separate source-specific curves on each source's own support; differences alone are not provider effects.
2. Freeze common support at 500 m cells with at least two Google and two Apple captures. Retain those two sources only. Split each selected cell's original combined mass equally between providers. Use exactly those captures and fixed weights at all four scales; report common-support counts and overlap loss.
3. Give every occupied 500 m cell mass one, with a fixed per-capture weight 1/N in its base cell. Reuse those weights across scales. This addresses acquisition density, not unsampled land.

For the primary curves only, resample the existing global 5 km blocks with replacement 199 times, seed 20261231, using the same resample weights across scales. Preserve cell × block moments where grids cross. Recompute weighted within and total energies; 2.5th and 97.5th percentiles describe conditional block-resampling sensitivity, with coarse tail resolution explicitly stated. They do not establish independence beyond 5 km or independent model confirmation. Report block count and mass concentration. Only distances between block components of the same cell are needed; never form national all-pairs distances.

## Fable review incorporated before numerical access

Actual resumed Claude Fable reviewed this design. Add an independently accumulated global total that does not know cell labels, and a fixed cross-shard oracle. Report coordinate-wise between-share quartiles alongside trace ratios, plus view-count and cell-size distributions. Within-cell variation includes direction, season and acquisition differences; differing numbers of averaged views also change capture variability. The result concerns coefficient variation associated with grid location, not an isolated estimate of landscape heterogeneity.

Report a random-label reference for the primary equal-capture partition, `(K-1)/(N-1)`. For weighted sensitivities report the ratio of expected between and total energies under exchangeable reassignment of coordinate values to fixed weights: `[sum_cells(sum_i(w_i²)/W_cell) - sum_i(w_i²)/W] / [W - sum_i(w_i²)/W]`. This weighted reference is a ratio of expectations, not an exact expected ratio. It is a descriptive comparator, not a geography significance test or a correction subtracted from the result. Keep empirical population moments; the review's suggested `n/(n-1)` replacement would change the registered finite-population estimand and is not adopted. Explicit singleton accounting addresses the corresponding interpretation limit.

## Admission, verification and stopping

Before numerical access, bind source identities, eligible capture IDs, positions, source codes, frozen transform and protected-role exclusions in an executable population receipt. Historical copied ID-shard paths are absent; use the exact original release shards only after verifying their row order and mean-cache linkage. The first real shard must measure the complete read/hash/inverse/grouping/checkpoint operation, compare with an independent centered FP64 oracle and price the full pass against actual RAM, disk and live services. Preserve its work for the admitted continuation.

Use existing disks and full retained precision; the initial planning envelope is 64 GiB of work/results, subject to the measured population and first-shard forecast. This is a coordinator forecast, not a user-imposed compute cap. Stop on an unresolved identity/protection mismatch or failed numerical check. One diagnosed correction is allowed; never relabel a failed or over-budget attempt as fully compliant.

Deliver one four-scale H/Q table and figure, the fixed sensitivities, explicit population/support counts, measured costs, independent arithmetic review and claim limits. Then stop at the manual handoff. No new national five-family completion claim follows from this two-block result. Source bindings, worker receipts and progress are stored under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231`; the shared orchestrator ledger remains authoritative and the heartbeat stays paused.
