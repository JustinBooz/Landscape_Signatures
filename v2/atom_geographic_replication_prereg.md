# Continuous atom geography across captures

Registered 2026-09-23 before reading the new pooled means or fitting geographic fields.
Implements the positive-geography arm of `landscape_content_separation_amendment_20260923.md`.
This measures replicated visual response structure. It does not certify landscape semantics,
name atoms, assign calibrated semantic probabilities or authorize automatic masking.

## Population and response

Materialize all 32,768 converged ViT-L region atoms over all 16,576,564 native corpus rows.
The response is the sum of stored coefficients over finite, positive-norm regions divided
by the number of those regions, including valid regions with zero coefficients. Decode
failures and images with no valid regions are missing, not zero-response observations.
No top-k truncation is applied after regional pooling. Keep the occupied-region count.
Original coefficients are not divided by their norms again. Float64 accumulation precedes
float32 storage; numerical error is checked against an independent dense oracle.

The first replication population is native Mapillary, whose actual sequences, creators,
physical IDs and capture epochs are available. Expansion and legacy sequence are collection
routes within that family, not independent sources. Deduplicate physical IDs before weighting.
Other sources remain in the pooled corpus and eligible for landscape interpretation; absent
capture identifiers do not establish absence of landscape signal.

Use exact native row plus UID joins. Missing or ambiguous sequence/creator, unknown capture
time, invalid coordinates or missing regional responses cannot enter this capture-replication
arm. Preserve their exclusion reasons. UTC capture month defines DJF/MAM/JJA/SON without
imputation. A creator is assigned globally to one half using SHA-256, with seed 20260923.
Seeds 20260924 and 20260925 are registered split sensitivities, not independent experiments.
Creator accounts are a recorded proxy: distinct accounts do not prove distinct rigs or weather.

## Capture-balanced fields

For each season, actual acquisition and adaptive cell, average image responses. Then average
acquisitions equally within each cell×season×creator-half. This can be computed with image
weight `1 / (images_in_sequence_cell_season * sequences_in_cell_season_half)`.
All weights are calculated after exclusions and physical deduplication. Publish image,
sequence and creator support and maximum creator share. This is an acquisition-balanced
description of observed pictures, not a land-area-weighted description of Switzerland.

Use the existing adaptive partition without re-fitting on atom responses. Fields use all
eligible images, including valid zero activations. Every observed field group must have
weights summing to one. Keep all atoms and represent unsupported standardized effects as
missing. Equal acquisition weights do not imply equal creator weights; report that concentration.

## Frozen multiscale comparisons

The primary split is compared within each season on adaptive cells supported in both halves.
The raw estimand permits one creator in each half; report support sensitivity for at least
two and at least three creators per half. No support threshold becomes a landscape eligibility
rule. Seasons are compared separately; seasonal reversal is retained.

Physical center-distance bands are [1,5), [5,20), [20,80) km. Both cells must have bounding-box
diagonal no greater than the band's lower bound. This conservatively limits spatial resolution;
center separation still approximates the separation of the represented areas.

To avoid all-pairs distances, construct a bounded, band-specific candidate design. For each
eligible center, place 16 query anchors: four logarithmically spaced radii at fractional band
positions 1/8,3/8,5/8,7/8, and four angles per radius with a fixed creator-independent,
center-ID-hashed rotation and radius-dependent angular offset. Query eight nearest eligible
cell centers per anchor, yielding at most 128 candidates. Exclude self, duplicates and actual
distances outside the band. Hash-order the remaining cell IDs for that center and retain at
most 16. All choices use metadata alone and are pinned before response inspection.

This estimates contrasts on the **frozen designed pairs**, not a uniform mean over every
possible pair in the annulus. Publish retained centers, candidates, missing candidate support,
realized distances and selection saturation. A center with no candidate is not asserted to
have no possible neighbor. Average neighbors within each center, then give represented centers
equal weight. These directed weights do not give every undirected edge or endpoint equal weight.

For atom j and season s, with fields A and B from the two creator groups:

    G = mean_center mean_neighbor [(A_pj-A_qj)*(B_pj-B_qj)] / 2
    EA = mean_center mean_neighbor [(A_pj-A_qj)^2] / 2
    EB = mean_center mean_neighbor [(B_pj-B_qj)^2] / 2
    agreement = G / sqrt(EA*EB)

Report signed G, EA, EB, agreement and support. Constant or unsupported responses have
undefined agreement. Positive agreement means repeated geographic contrast under the observed
capture split. It does not establish what those image regions depict. Geography-selective
equipment is a required positive-G counterexample, not a failure to suppress with a threshold.
Within-STL comparisons may follow using the same frozen design and explicitly reported support;
STL specificity is never required.

## Numerical and scientific checks

Known-answer checks must cover region pooling against a dense oracle; valid zero versus
missing image; partial valid-region denominator; physical deduplication; exact identity refusal;
creator-disjoint halves; seasonal reversal; image/acquisition weighting; positive, reversed,
constant and weak fields; center/neighbor weighting; bounded far-band candidate construction;
batch invariance; corrupt/stale checkpoints; and geography-selective equipment yielding positive
replication. These certify computation and its limits, not semantic accuracy.

The first production output is descriptive. No p-values, confidence intervals, multiple-test
admissions or semantic probability are produced by this registration. Capture-sampling
uncertainty requires a creator-cluster procedure, keeping each creator's contributions coupled
across cells and seasons, and coverage calibration on the actual support graph. Geographic
generalization requires a separate withheld-area test. Split and creator-removal sensitivities
are not confidence intervals.

## From geographic evidence to content

Use replicated fields to prioritize a reproducibly sampled photographic panel with typical
and strong activations, mixed cases and acquisition controls. Inspect local activation and
full-scene context, and connect existing prompt-free captions and measured terms. Do not
reinstate the withdrawn square-crop caption campaign. Atom identity alone cannot label every
occurrence; local perturbation checks must establish that claimed image parts drive responses
before regional weighting is treated as a content mask. Geographic replication, content
characterization and mechanism checks retain separate statuses.

## Execution and storage

Pool per shard with atomic completion receipts, input identities and resumability. Pilot
distributed shards before launching the full scan. Enter heavy jobs through the shared RAM
gate, preserve caption jobs and the existing review renderer, and use a measured concurrency
limit. No dense frame×frame or atom×atom matrix is formed. Geographic fields may use a bounded
cell-group×atom memmap; their size and memory needs must be measured before launch. Do not
modify the public website, raw embeddings or stored regional coefficients.
