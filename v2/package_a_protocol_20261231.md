# Package A — distant analogues and counterexamples

Selected by the user on 31 December 2026. Spatial mapping lane only. This is a
finite descriptive atlas, ending with a user handoff before Package B. The
heartbeat remains paused. This protocol must be frozen before new score reads;
metadata-only feasibility and source-interface inspection precede that freeze.

**Frozen before new score reads, 31 December 2026.** The external
`protocol_freeze.json` binds this text, the Fable opinion and dispositions.
Exact selected IDs are separately frozen in the preparation receipt before
score extraction. Implementation errors may be corrected with a recorded reason;
scientific outcome-driven changes require a new declared analysis.

## Question and contribution

Where do distant Swiss places resemble each other in their original local visual
description, their pedestrian-accessible surroundings, both, or neither? The
deliverable makes those four possibilities inspectable with exact photographs,
maps, support and walking-scale profiles. Network context is added information;
predicting a panorama from its neighbours is not the acceptance criterion.
An analogue is a recurring visual-spatial pattern, not a contiguous region or
demonstrated shared human experience. Ordering and branches belong to B, and
connected regions to C.

Reuse October's frozen model
`9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`,
all 2,112 native axes, the accepted national direct-analogue bank and the
[completed national conditioner](national_model_conditioning_20261230.md).
Do not retrain, replace the geometry, or reopen accepted qualification work.
The October four-view capture means have fixed crop/support rules; they are
not the later five-family panorama instrument or certified continuous yaw
invariants. Photographs and model-support masks are distinct evidence.

## Population and locked selection

Primary candidates are panorama captures with all four canonical views supported,
track 0 (fit), an eligible identity, and an unambiguous public pedestrian-network
attachment within the existing 10 m limit. Preserve all existing exclusions,
identity gates and protected test partitions. No test scores are accessed.

Select 768 base anchors, 192 per source code (Google, Mapillary panorama,
Mapillary panorama CH, Apple). Within source, cycle deterministically over
20 km LV95 cells, then the thirds of the distribution of eligible observation
counts in 1 km cells, using seed 20261231. The exact implementation and frozen
selected-ID hash are recorded in the selection receipt before feature access.
These cells balance a finite sample; they are neither landscape regions nor the
map's resolution. Observation density is not a land-use or urbanity label.
No feature-dependent replacements are permitted. Insufficient strata are
reported with the actual population and selection counts.

Add at most 128 eligible pairs (at most 256 extra endpoints) from the existing
279-query October photographic/numerical panel and its saved 64-neighbour lists.
Seed-order the queries; retain the first eligible stored match at least 100 km
away, with a different recorded group. Reference endpoints must satisfy current primary eligibility. Legacy query
anchors may also be score-accessible track 1 selection captures, with the same
complete-four, public attachment and protected-identity/group gates. Their
donor contexts remain strictly fit-only. This metadata-driven amendment was
made before new feature access: of 279 old panel queries, 41 are panoramas in
the current catalog, 33 meet this anchor gate, and 30 have an eligible stored
distant fit reference. The initial fit-only legacy rule would admit none; that
metadata feasibility receipt is superseded, not a scientific result. Resolve reference-row indices through the bound reference
table; they are not capture IDs. This is an explicitly outcome-selected legacy
arm, never part of population-frequency estimates. Maximum total: 1,024 anchors.
No new nationwide nearest-neighbour search is implied.

## Surroundings, support and distributions

Use outbound public-network distances of 100, 250, 500 and 1,000 m; 500 m is the
primary comparison. Distances start at the projected network position; snap
offsets remain visible and are not invented walkable connectors. Retain routing
status, original donor IDs, exact distances and attachment offsets. A censored
route is not evidence of global disconnection.

Donors must be identity-eligible, fit, complete-four panoramas. Exclude exact
self/identity and the anchor's recorded group before sampling. The group is an
existing dependence identifier, not a verified acquisition campaign. A scale
with fewer than eight remaining distinct donors or two recorded groups is unsupported, not replaced
or silently enlarged. Record original and excluded counts, groups, source,
year/season composition and unknown metadata.

Primary distribution: equal total mass to each recorded donor group and equal
mass to captures within that group. At up to 128 donors use all vectors with
exact weights. Above 128, draw 128 IDs with replacement from that weighted
finite distribution, independently for each anchor and scale, using reproducible
seeds and equal draw weights. Retain duplicate draws, distinct sampled IDs and
effective sample size (ESS) of the original weights. Full 2,112-dimensional
vectors are used. This describes observed surroundings, not the complete
landscape or actual exposure. No reduced-dimensional proxy replaces the metric.

Prespecified sensitivities use the same candidate pairs: a second independent
128-draw approximation where sampling was needed, a 64-entry prefix (randomly
ordered exact distributions, normalized retained weights), equal-capture
weights with the same 128-donor cap, and strict explicit-foot-access contexts
at 500 m where both endpoints remain supported. At 500 m split original donor
groups into two seeded disjoint halves and compare their weighted distributions.
Display this within-context split contrast beside each pair distance: it reflects
heterogeneity as well as limited support, is not an independent-visit noise
estimate, and is never subtracted to manufacture an adjusted score. Record
cell membership by endpoint ESS thirds, and all lost support.

These are sampling, acquisition-density and access sensitivities, not repeat
visits. Mean and total dispersion are accompanying summaries. Preserve original
source-code pair strata and distinguish the three provider families (Mapillary
codes 1 and 2 are one provider family). Context source composition, year/season
and unknown acquisition metadata remain explicit; source-specific thresholds
do not by themselves remove donor-composition or capture effects.

## Pair construction, distance and four cases

Only different-group anchor pairs at least 100 km apart qualify in every arm.
Split base anchors into deterministic reference and evaluation halves using seed
20261231, before feature access. Within each half, every supported anchor selects
up to 32 metadata-random supported partners. Deduplicate unordered pairs. No
anchor appears in both reference and evaluation sets. Record the number of
eligible distant partners per anchor: this design favours some geographic
positions and is not area-weighted national inference.

Reference pairs set the 25th and 75th percentiles for local and 500 m context
distance separately for each unordered original source-code pair, where at
least 100 reference pairs support that stratum. A sparse reference stratum is
unclassified; do not borrow a threshold silently. Pooled thresholds are a
secondary sensitivity. The reference distribution is not a null model of human
experience. Other radii provide distance profiles, not newly thresholded claims.

Local distance is Euclidean distance between retained original 2,112-axis
capture vectors. Context distance is empirical energy distance:

`2 sum(w_i v_j ||X_i-Y_j||) - sum(w_i w_k ||X_i-X_k||) - sum(v_j v_l ||Y_j-Y_l||)`.

The norms are Euclidean, not squared; the within terms include diagonals. Weights sum to one; padded entries have zero weight. This
is the nonnegative distance between empirical weighted distributions, not an
unbiased population hypothesis test. All reductions use float64 from retained
float32 vectors, no whitening or PCA. Treat a material negative value as an
error, not something to clip away. Tiny roundoff may be clamped with a recorded
tolerance. Self-distance, direct CPU reference and joint-distribution tests
must pass before analysis.

An additional discovery arm unions existing eligible legacy pairs, the 16
closest local vectors and 16 closest context means per anchor within evaluation anchors plus eligible legacy endpoints. No
reference anchor may occur in this discovery arm. Streaming rows avoid a dense national N-by-N matrix. The mean
screen is explicitly approximate and may miss distributional analogues; the
metadata-random arm supplies comparisons independent of either visual screen.
Refine every selected pair with full-vector energy distance. Keep reference
anchors out of evaluation summaries. Counts from discovery and random evaluation
are separate and are not national area-prevalence estimates.

For each distance, lower-quartile means at or below its reference lower quartile;
upper-quartile means at or above its upper quartile. Middle values remain
intermediate. Tables use these relative labels; they do not establish absolute
perceptual sameness. Report all four extreme combinations and denominators,
including absent cells, intermediate and unsupported observations. Alongside
pair counts, report the number/share of anchors participating in each cell and
the largest contribution from any single anchor. No pair-independent confidence
intervals are reported.

Calibrate the local distance scale descriptively against weighted anchor-to-own
100 m donor distances and the existing/local-nearest discovery pairs. A lower
quartile of random distant pairs can still be quite dissimilar; it is not alone
sufficient to call a convincing analogue. The images and these calibration
distributions make that limitation inspectable. This package describes
surroundings reached through a pedestrian network; it does not isolate a causal
network advantage over straight-line surroundings. That comparison is not
required to map the selected network-indexed qualities.

## Atlas, review and stop

Select up to four pairs per extreme case before photograph inspection: two by
seeded pair order and two by their prespecified distance-to-threshold extremity.
Absent cases stay absent. Show exact central panoramas when locally recoverable,
both locations in LV95, provider/acquisition support, original/local and context
distances, the four walking-scale profiles and weighting/access sensitivity.
Include deterministic representative donor photographs for context where
recoverable. Missing images are recorded; no neighbouring or invented picture
substitutes. Photographs may reveal residual exclusions or capture artefacts;
flag those examples and retain them in the failure accounting rather than
selecting attractive replacements. Original score populations are not rewritten.

Acceptance: a frozen roster/configuration; reproducible pair table and all
thresholds/support; independently checked changed numerical paths; actual
Claude Fable methodological opinion with coordinator dispositions; an inspectable
atlas and concise scientific report distinguishing established, inconclusive
and outstanding evidence. Independent checks verify calculations and gates,
not certify human interpretation. Close A once those artifacts and a reviewed
source checkpoint exist. No B, national production or automated continuation.

## Resources and provenance

One authoritative source copy; new finite derived outputs on EXTERNAL_2, forecast
under 12 GiB, with hashes and manifests. Source vectors retain float32 precision;
computations use float64. Read each selected unique score once, grouped by
existing shard. Use the existing memory gate (40 GiB available), forecast peak
RAM below 32 GiB, and idle GPU 1 for bounded float64 distance batches if useful.
These are operational forecasts, not user-imposed monetary limits; diagnose
real pressure and adjust batching instead of repeatedly restarting the experiment.
No paid compute, new imagery harvest, storage expansion or destructive cleanup.
Record actual time, source rows/bytes, output bytes, device, worker model/effort
and at most one targeted retry for a diagnosed failure. Source lookups stay
within named files, with size checks. At most three workers including Claude;
no recursive delegation. Shared ledger is `orchestrator.json` under
`spatial_panorama_graph_20261230.package_a_20261231`.
