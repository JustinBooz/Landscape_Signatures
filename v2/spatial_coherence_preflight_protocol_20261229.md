# Spatial-coherence geometry feasibility preflight

Frozen after one Claude Fable 5.2 methods consultation, 29 December 2026.
This user-selected package ends with measured geometry feasibility. No visual
scores, automatic independent replay, successor or heartbeat.

## Question and scope

Can a finite boundary-swap method produce meaningfully perturbed boundary maps
while retaining observed category prevalence and spatial coherence? The 39 STL
types are expert-defined external reference categories. This is a narrow boundary-jitter feasibility test, not a broad alternative-map
control or a test for natural types. Even success leaves the broad spatial-coherence
qualification unresolved; overlap must be assessed before any later scoring.
All statements concern the existing observed 1-km footprint, not complete Swiss
land-surface polygons. No visual features or outcome arrays enter admission.

## Bound source and algorithm

Only the retained archive from the accepted local-assignment comparison is used:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_matched_assignment_20261229/retained.npz`
(SHA256 `8571ccdca8159a90d9a981367e5421569e100e5815ba48e4398f709440e99d41`,
1,361,034 bytes). Whitelist `cell_ids`, `xy`, `official_labels`, `stratum_ids`,
`stratum_keys`, `block_keys`, `cell_block_ids`, `train_masks`, `test_masks` only.
There are 23,991 cells and 39 types. Coordinates are LV95 kilometres; pair offsets
use integer lattice coordinates. Strata bind 20-km geography, image-count bands
and training-fold roles. Do not open existing assignment scores or feature banks.

Three chains start independently at official labels, seeds 20261230, 20261231,
20261232, each with at most 50,000 proposals. Propose an unordered cell pair from
fixed original-boundary pools within one original stratum. Select the first cell
uniformly over that pooled population, the second uniformly within its stratum.
Reject equal labels and pairs with Chebyshev separation under three lattice cells.
The proposal is symmetric because the pools and strata do not change.

A swap is allowed only if BOTH colors at BOTH sites pass the sufficient local
simple-point condition: nonempty same-color cardinal neighbors belong to exactly
one connected component of that color within the 3x3 ring under four-connectivity.
Absent footprint cells are absent vertices. Check removal and addition. The paths exclude the center and use only the eight ring cells. The two
3x3 neighborhoods cannot overlap. Apply site 1, check site 2 on the updated state,
and roll back site 1 on failure. This preserves each type's component count;
independently recount components and retain sizes at checkpoints and endpoints.
Singleton deletion, component creation, merging and splitting are forbidden.

Keep all category-by-stratum counts and all train/test category counts exact.
At every accepted swap keep total cross-category four-neighbor edges within 5%
of official, each type's incident cross-edges within max(2 edges, 10%), and
same-label pair proportions within 0.01 absolute of official at EACH direction
x/y and lag 1, 2, 5, 10 km. Construct pairs by offset lookup, never all-pairs
geographic distances. When a lag edge joins the two swapped cells, evaluate its
prospective labels correctly; do not double-count an unchanged edge.

At every checkpoint and endpoint, require for every type the L1 difference of
sorted component-size vectors to be at most max(2 cells, 0.10 * official type area).
If this check fails, terminate that chain and report failed feasibility; no rollback
to search for a passing endpoint and no retry.
Record the largest change and every failed type. This matches a size distribution,
not geographic identity of individual components.

## Fixed admission and stopping criteria

All three completed endpoints must pass every geometry/margin check, each change
at least 10% of cells, differ pairwise at at least 5% of cells. Acceptance rate is a diagnostic only. Keep diagnostics every 10,000 proposals: proposals, accepted
swaps, movement, cross-edges, directional lag agreement, and component checks.
Also retain fixed boundary-pool fraction (the change ceiling), frozen singleton
counts, changed cells by type, fractions of types and strata changed, per-type
Jaccard overlap, each original component's fraction retaining its original label,
and the 39x39 type-adjacency count drift. Count initially topology-feasible swaps
in a fixed first 1000 seeded proposal sample, clearly a sample not an enumeration.
This diagnostic does not mutate the map or select proposals.

Interleave chains in 10,000-proposal chunks. Allow at most18CPU seconds per chain
(including its diagnostics) and60CPU seconds total including shared setup. Normal
completion is50,000proposals; a time cap is incomplete, not failed geometry.
Keep endpoints even when rejected; never choose by visual scores. No loosening,
extra chains, expanded proposal budget or retry after actual execution begins.

These thresholds qualify only this finite comparator construction. Acceptance and
movement traces do not establish stationary or uniform sampling, independent null
draws or randomization p-values. Local topology constraints and the fixed initial
boundary pool can restrict reachable maps severely. Failure is method-specific
infeasibility within the allowance, not evidence that expert labels are uniquely
correct or that other controlled maps cannot exist.

## Resources and validation

One Sol Medium implementation worker after Fable finishes; no recursive workers.
Exclusive source `scripts/landscape_qualification/national/spatial_coherence_preflight.py`.
Exclusive output `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_coherence_preflight_20261229/`.
Read whitelist: this protocol, `_gated_run.sh`, and the single bound NPZ's named
geometry arrays. Source text under 64 KiB; logical data reads under 32 MiB
cumulative including coordinator metadata reads and hashing. Output at most16MiB.
One actual attempt: at most60CPU seconds,120seconds numeric wall,1GiB measuredRSS,
one CPU thread,noGPU. Enforce CPU/wall/address-space limits, check available RAM
>=24GiB and disk>=40GiB, enter via existing 28GiB gate with SETTLE_S=0. Gate wait
outside numerical time, whole process tree timeout240s. Abort cleanly on resource
limits and preserve partial receipts where possible; no automatic retry.

Before actual execution, small synthetic checks must exercise topology safeguards
(including missing footprint vertices, articulation removal and component merges),
exact margins and incremental edge/lag updates against full recomputation. Bind
protocol/source/input hashes before the actual run. Store configuration, seeds,
checks, labels, diagnostic trace, numerical status, runtime/CPU/RSS/read/write
accounting, and the source-controlled report. Coordinator source review and basic
retained identities are not a separate independent numerical certification.
The final result remains unreviewed until a separately selected independent review.
