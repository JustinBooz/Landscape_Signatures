# STL-guided visual features: first evidence table

Registered 2026-09-23, before new measurements. User: “ok, proceed at full speed.
I think this is much more important than finishing the gemma captions or the 7B
regionalization.” This work takes resource priority over those two resumable jobs.

## Deliverable and scope

An illustrated STL-to-visual evidence table using existing F3/FD/DINO axes, the cooled
ViT-L region dictionary as the primary element arm, and the cooled 7B scene dictionary
as a comparison. User follow-up explicitly prioritizes ViT-L region atoms given strong
agreement of ViT-L/7B scene atoms; that scene agreement is not a verified region link.
STL nominates features; photographs and measured caption
terms supply meanings. No STL labels enter captioning. Capture, weather and visibility
remain explicit interpretations. No association, transfer statistic or synthetic
certificate alone admits a landscape axis. Preserve features and within-type variation
that STL does not distinguish. Native DINO remains the geometry/coverage reference.

Stage 1 is a retrospective screen on the frozen 35,825 caption-selected UIDs from
`axis_frame_comparison_20260923/common_pool.parquet`, not a national probability sample.
Existing bases and dictionaries may have seen these places. Spatial replication here
tests a new STL association; it does not independently validate their original fitting.
Do not turn this sample's reconstruction or association into full-corpus coverage.

## Inputs and identity

Join the current 7B manifest and STL point labels by verified native row AND image UID;
check adaptive cell ids against the pinned partition. Audit the actual type/name codebook,
excluding absent/unclassified labels rather than assuming that every numeric code is an
official landscape type. Keep boundary mixtures as separate cell×type observations;
report their support, not a majority relabeling of an entire adaptive cell.

F3 uses its signed first 35 7B score maps, FD first 76, DINO the frozen semantic K64 basis.
Keep original means, axis order and polarity; historical term rankings retain their scope.
Score the frozen native normalized embeddings. The converged scene dictionary uses exact
production inference from its cooled seed-0 checkpoint: ReLU preactivation above the saved
threshold, capped at 256 active atoms per row. This preserves the corpus-code convention;
exact top-64 is the separate evaluation convention and must not be silently substituted.
Pin checkpoint, decoder, epoch and code convention. Fresh evaluation of frozen weights
is allowed; no model fitting. Never join old atom IDs to a different dictionary generation.

Prefer existing UID-indexed caption-code caches with pinned dictionary provenance. ViT-L
region features use the untruncated maximum of each atom's activation over the image's
64 regions from `lattice8_vitl_m32768_k64_s0_conv`; do not substitute the separate top-64
pooled motif codes. Annotate current region seed stability/consensus and nuisance flags,
without transferring the 7B scene metadata. An empty regional code row is excluded from
the common feature-analysis population conservatively and reported; it cannot silently
be treated as evidence that every element is absent. Retain all original UIDs in the pool.
Pre-execution provenance audit found the stored `seed_stable` flag intersects seed-1 atom
IDs with seed-0 IDs. Exclude that flag and its 1,949 count from this instrument. Report
`consensus_mutual_best`, `consensus_transitive` and their partner correlations separately
as descriptive correspondence, together with measured nuisance/layout flags. The current
region table has no populated scene-atom links; do not claim scene-level agreement transfers.

## Association and capture diagnostics

Use the existing 5-km folds: 0/1 for candidate selection, 2 for descriptive validation,
3 for descriptive replication. Within each analysis split, aggregate scene-weighted
feature scores to adaptive cell×STL type means; each represented cell×type has equal
weight. Cell membership is not assumed pure. Report image, place and spatial-block support.

For the strict transfer arm, exclude discovery observations sharing an adaptive cell or
known capture group with either later split; exclude fold-2 observations sharing either
with fold 3. Unknown capture groups do not count as independent drives: report the full
spatial arm separately, and exclude unknown identities from the strict capture arm.
Capture group is the current source×parsed day×camera make/model proxy, with explicit
unknowns; it is a proxy rather than a verified drive identifier. Correct mixed ISO and
epoch-millisecond date parsing is required. Source, camera and field of view remain
separate descriptive capture strata. Do not claim a missing day is a unique capture.

For each type, compare its place means with other labelled place means. Standardize the
mean difference by the discovery place-level SD for the feature, reused unchanged on
later splits. Zero-variance features remain unscorable. Require at least 10 discovery
places in each side, and at least 5 per side when reporting later contrasts. Select the
top two absolute contrasts per axis frame and six positive atom contrasts per dictionary/type
using discovery only. Atoms additionally need positive activation in at least 10
discovery type-places. These counts bound the first review, not a significance threshold.

For selected candidates, report within-source and within-source×camera×FOV contrasts on
later splits wherever both sides have at least 5 places. Report comparable strata,
direction agreement and effect sizes; unsupported strata remain missing, never zero.
Do not collapse these checks into one confidence score. No p-values, FDR claims or
causal removal of capture are made by this descriptive screen. Reserve unknown-capture,
single-source and sign-reversing candidates for explicit review, rather than deleting them.

## Photographic reading, atoms and coverage

Show both axis poles and atom firing examples, with STL membership, source, place and
selection reason. Deterministic typical and extreme examples across places/sources are
illustrations, not prevalence estimates. Use the frozen caption vocabulary to obtain
common-pool pole contrasts; keep verbatim terms and flag rhetoric/location/capture terms.
Do not turn dictionary text rankings into validated names. Start with a bounded first
review set and retain a machine-readable table for all nominated features.

Measure native reconstruction by direct error or orthonormal spans, with a common training
mean, on the same images/weights. Never add correlated axis or atom explained-variance
percentages. The first association table may precede this separate coverage stage; identify
coverage as pending. Dictionary residual extension and newly learned STL-guided directions
follow the first evidence table, under additional registered definitions and applicable tests.

## Certification and execution

Before production, test UID permutation/mismatch refusal; mixed dates and unknown capture
handling; train/test adaptive-place and capture disjointness; place-weighted contrasts
against hand-computed examples and duplicate-view invariance; planted transferable signal;
source-only signal losing its within-source contrast; source-confounded unsupported overlap;
zero-variance/missing-stratum handling; training-only selection; sparse/dense agreement;
and exact sparse decoder/threshold-and-cap score identities. Test axis orientation, shape,
UID-reordered code caches and region-max aggregation rather than top-64 motif truncation.

Pin code and input identities, refuse stale stage receipts, write products atomically,
and resume by stage. Heavy jobs enter `_gated_run.sh` using the conda environment. CPU
metadata/association and a bounded GPU dictionary evaluation may run after safe pauses.
Keep existing artifacts and the public website unchanged. Record actual run completion
and limitations; resource priority is not a claim that the evidence table is already built.
