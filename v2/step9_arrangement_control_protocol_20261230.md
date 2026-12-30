# Step 9: recurring between-sector arrangement

30 December 2026. **Finite saved-data experiment.** This protocol addresses the
user's request to continue Step 9 after completing the retained-panorama
relationship experiment. It does not reopen completed predictor comparisons or
start national production, collection, spatial mapping or an automation.

## Question and scope

Does the angular ordering of measured panorama sectors retain place differences
across visits, after removing the invariant feature expected from those same
sectors under every reassignment? The primary endpoint is the mean of regional dense K2 features computed
separately in each non-overlapping four-view ring; national sparse-atom K2
receives the identical calculation as a secondary endpoint. The original
positioned-field eight-view K2 is a fixed sensitivity, with its cross-ring
component reported separately. This is a narrower question than configuration independent of all
content. October's configuration-reconstruction finding remains accepted.

Use the existing 414 Google panoramas, source width 1024, eight 90-degree views,
original 17 date/area strata, 7,917 overlapping all-quartets and 2,187 original
greedy quartets. Reuse every identity, geographic offset, date, eligibility and
matching decision from the frozen repeat plan. Greedy selection reduces reuse;
it does not make the entire analysis independent. Same-month and other-month
arms remain separate and overlap in places. No post-outcome rematching,
population filtering, model fitting or parameter search is permitted.

The 48 previously exposed development panoramas supply all 12 original
quartets, both source widths 512 and 1024, and both eight-view layouts:
A=(0,45 degrees), B=(22.5,67.5 degrees). These are controls, not fresh validation.
The original 536.83 m development comparison is retained and disclosed.

## Exact manipulation

Pair the two overlapping views indexed by each of the four original sectors.
Move both views together to a new sector azimuth, preserving their 45-degree
relative offset. Enumerate all 24 permutations of these four packets, including
identity. Each packet retains every original feature value, within-view
coordinate, vertical weight and view context. Use the original unmasked common
band and all channels; sparse zeros remain implicit. No mask is altered and no
missing value is imputed. The unmasked content and vertical moments must remain
unchanged under every permutation. No compass heading is used.

For each capture and each ring let Phi_r be the existing K2 feature: the
direct sum of full same-frequency outer products for azimuth orders 1 and 2
and elevation orders 0 through 2. Primary Phi_within = (Phi_0 + Phi_45)/2.
This removes within-capture cross-ring products while retaining the full
feature-mean kernel, including cross-ring comparisons between descriptors.
The positioned-field sensitivity is Phi_field = Phi((v_0+v_45)/2). Its
cross-ring component is Phi_cross = Phi_field - Phi_within/2, not the simple
difference between the two variants. Retain their separate ring moments and
all cross terms. Apply the following centering to each variant. Define mu as its exact average over the 24 sector permutations and
R = Phi(original) - mu. The centered kernel is

`K_R(x,y) = K(x,y) - mean_p K(p*x,y) - mean_q K(x,q*y) + mean_pq K(p*x,q*y)`.

Use implicit kernels or an algebraically equivalent four-sector contraction;
never materialize full quadratic channel features or an observation N-by-N
matrix. Common cyclic rotations leave Phi unchanged; all 24 permutations are
retained with their multiplicities. Verify that averaging R over the operator
is zero. This is an exact artificial-reference expectation, not a sampling
distribution. No Monte Carlo, p-value or confidence interval is planned.

The paired views overlap. Noncyclic reassignment deliberately breaks their
spatial coherence with neighboring packets. It is a manipulation of saved
measurements, not a realizable panorama or an exchangeable physical null.
Within-view arrangement and contextual encoder information survive unchanged.

## Fixed outputs and interpretation

Calculate `C_R = <R_iA - R_jA, R_iB - R_jB>` on every original quartet. Retain
the companion same-place cross-visit, between-place within-visit and
between-place cross-visit squared distances. Save original Phi, mu and R
contrasts and their mixed terms for both instrument variants and the cross-ring
component; R is not assumed orthogonal to mu and no
variance-explained fraction is inferred.

For all-quartets use the original within-stratum means. For the greedy
sensitivity average over partners per place and then places. Average date pairs
equally within area, then areas equally; report every stratum, each area,
both arms and both selections. Reuse one descriptor per unique capture wherever
that capture occurs. Report all signs and magnitudes without selecting a
favorable endpoint, area or threshold. Positive recurrence supports only
between-sector arrangement in this instrument and sampled population.

For every development quartet, width, endpoint and instrument variant, report
C in each layout, the two cross-layout contrasts separately, and
the same-capture layout displacement. Its denominator is the mean same-visit
between-place distance computed separately within A and B: four distances per
quartet. Report all individual ratios and the ratio of equal-quartet mean
distances; no mixed-layout denominator or fitted acceptance threshold. A
crop-sensitive result must retain that qualification in its interpretation.

This experiment cannot establish national transfer, cross-provider or
cross-encoder replication, arrangement absent from contextual content vectors,
complete heading invariance, physical-world causal effects, or independence
from acquisition geometry. A negative result does not erase within-view
configuration or October's reconstruction contribution.

## Verification, resources and stopping

Bind the protocol and source identities before numerical outcomes. Verify
compressed visual files against their existing receipts, reading each into
memory once for hashing and decoding where practical. Preserve originals and
finished checkpoints. Retain source versions, complete outputs, seeds if any,
wall time, source-byte accounting, peak RAM and procedural deviations.

Before the empirical calculation, independently interpretable small fixtures
must check exact content/vertical preservation, cyclic invariance, noncyclic
response, the 24-permutation centered feature/kernel identity and zero operator
mean. Verify the identity arrangement against the previously saved moments.
An independent implementation must check changed numerical paths and all
reported aggregations; worker opinions alone are not numerical evidence.
Report per-capture residual-energy distribution and concentration. The
support-only field has fixed unmasked weights across captures and its
centered residual must be zero; check this analytically and numerically.
Full-source sparse codes stay in their original per-cell dictionary domain.

Coordinator forecasts: approximately 4 GB source reads, minutes to tens of
minutes CPU work, 24 GiB RAM and 1 GB new outputs; eight BLAS threads initially.
These are operational estimates, not user monetary limits or permanent CPU
caps. Preflight found 97 GiB available RAM and 728 GiB free on EXTERNAL_2. Size
the finite job to actual headroom, preserve live services and use the existing
resource gate when needed. No GPU, paid compute, precision reduction, source
deletion or duplicate standing backup is required.

Stop after the fixed repeat/development tables, one independent numerical
check, interpretation and durable publication. At most one diagnosed retry per
worker before escalation; preserve failed attempts. No predictor retuning,
automatic successor or heartbeat restart follows.
