# Biel relationships across pedestrian scales: finite descriptive diagnostic

Frozen before new pair outcomes, 2026-12-30. Follows the user's `Continue` after
the five-family map checkpoint. This is one manually managed successor and stops
at a checked table, figure, spatial examples and report. No automatic successor.

## Question and interpretation

From one observed panorama, do two other places at nearly identical straight-line
distance differ in descriptor similarity when one is within a walking radius and
the other requires more than twice that walking distance? The original local
representations and added network blocks are retained regardless of the answer.
This diagnostic describes relationships; it is neither neighbour-only prediction
nor a test of incremental predictive benefit, causal connectivity or human
perception. No scale is selected as the optimal bodily resolution.

The existing 2,600 Google four-face Biel bank and its 1,212 core targets are reused.
The old data have already been inspected. These are exploratory development
results, not untouched confirmation or independent geographic replication.
Protected test data, other providers, new collection and national production are
outside scope. Visibility is deferred. All old parent-level quality labels are
unknown: there is no defensible tunnel-free sensitivity subset in these inputs.

## Metadata-only selection

Use saved relations and matched PUBLIC pedestrian attachments. Radii are 50,
100, 200, 400 and 800 m. Each candidate's original-coordinate Euclidean distance
from the target must be in [R/2,R]. Require a finite saved network distance;
censored/unresolved distances are counted and excluded, never called disconnected.
Near: network distance plus both attachment offsets <= R. Far: network distance
minus both offsets > 2R. This conservatively separates the measured distances;
offsets are not independently observed walking access routes.

Match near and far contributors with identical recorded provider-month,
Euclidean-distance difference <= min(5 m,0.1R), and admitted angular-band coverage
difference <= 0.05. Provider and four-face resolution are fixed. Other-month
(contributors' month differs from target's) is primary; same-month is separate
and may include same-drive continuity. A month is not a verified independent
visit or campaign. Unknown month is ineligible.

Within target, radius and month stratum, sort candidate matches by absolute
Euclidean mismatch, then contributor identifiers, and greedily take at most four
without reusing a contributor within that cell. Shared contributors across targets,
radii and diagnostic categories are permitted and explicitly counted. The selection
uses no descriptor outcomes. Freeze triplets and their digest before outcome reads.

Only for target/radius/stratum cells with a retained main near-far comparison,
take up to two near-near and two far-far
reference pairs under identical matching rules. Order these reference members by
parent identifier, so their signed differences do not encode a preferred outcome.
They are descriptive within-arm variation yardsticks, not a randomization null or
a calibrated significance test. They may reuse members of the main contrast.

Record original distances, network distances, offsets, month, angular support,
and street-tangent orientation. Compare target-to-member street orientations modulo
90 degrees, giving a 0–45 degree difference. Report main contrasts where both
differences are <=22.5 degrees separately from the remainder. This is only a
street-alignment proxy: absolute image headings are unbound, so it does not control
actual crop-grid phase. Local edge tangents come from the already bound graph;
there is no graph reconstruction. Also report all-three angular coverage >=0.90
as a fixed support sensitivity; report unsupported cells without relaxing rules.

## Separate outcomes and summaries

For each selected triplet (i,j,k), delta = D(i,k) - D(i,j). Positive means the far
member differs more from the target. All computations use retained complex128
coefficients, float64 reductions and bounded pair batches; no dense all-pairs.

Primary displayed channels: dense content and sparse content squared distances;
dense K2 and sparse K2 unit-kernel distances; layer-12 attention mass squared
distance and unit K2; absolute differences of the observed within-face touch,
ordered-depth and directed-occlusion fractions. These are separate measurements,
not an omnibus five-family score. Attention preserves measured raw CLS part mass
and equal face weights; it is NOT unit mass per face. Part IDs are not channels.

Retain raw and unit distances for content and K2, both self terms and twice-cross
terms. Raw delta decomposes as delta contributor-self minus delta twice-cross;
target-self cancels. Dense/sparse vertical moments and K3, plus attention layers
6/18/24, are finite secondary diagnostics with no best-layer selection. K2/K3
remain crop-phase-sensitive positional descriptors, not configuration independent
of content. Layer index 0/1/2/3 means physical layer 6/12/18/24.

Relation fractions exclude unknown (-1) and absent pairs from their denominators,
retain indeterminate/undetermined observed categories, and require finite rates
for all three members. Record each denominator and missing triplet count. Zero
norms give missing unit distances, never artificial zero differences.

Average triplet deltas within target first, then weight targets equally. Report
mean, median, fraction of target means positive, target counts, contributor reuse,
and 500 m and 1,000 m LV95 grid block means. No p-values or independent-N claim;
shared endpoints and spatial dependence prevent interpreting triplets as replicates.
Reference bands show the 10th–90th percentile of within-arm target means, purely
descriptively. Report scale/stratum cells with fewer than two occupied 500 m blocks
as unsupported rather than evidence of no effect. Inspect recorded-month strata
and high-support/street-alignment sensitivities without fishing for a winning scale.

## Execution and verification

One selected-pair pass over existing banks, with resumable output and binding
checks; original sources stay read-only. Maximum four main plus two reference
matches per arm per target/radius/stratum. Deduplicate target-contributor pairs
before computation. Forecast <30 min, <24 GiB RAM, <1 GiB new output, and <=2 TB
logical selected-row accesses in the worst combinatorial bound (RAM cache may make
physical I/O much smaller). Measure actual counts and pilot timing before full
execution. This is a coordinator estimate, not a user-set monetary cap. Use the
registered memory gate and current workstation headroom, no paid compute.

Sol Medium implements/checks the changed pair kernel; Luna High extracts named
metadata. Fable's completed bounded method opinion is saved under
`relationship_scale/fable/`. One independent actual-pair and summary spotcheck
follows execution; do not repeat the unchanged bank and graph validation.
Record retries, failures and resource deviations. End with the published bounded
checkpoint and the remaining scientific question; heartbeat remains paused.

## Fable review disposition

Adopted: >2R far arm, other-month primary, K2 unit/raw decomposition, within-arm
yardsticks and street-alignment proxy. The original >R arm was a weaker contrast,
not a logically invalid comparison. Claims that raw K2 must be dominated by self
terms or crop phase must follow street bearing are hypotheses, not established
facts. Rejected: the assertion that attention mass is normalized per face; the
source adapter retains raw measured mass. Missing finite network paths are not
assumed to be barriers. The opinion does not substitute for numerical validation.
