# Newly collected panorama repeats

29 December 2026. **Three frozen encoders measured; independent numerical replay passed.** This report concerns newly downloaded
observations. It is separate from the earlier 670-panorama experiment and its
101-check review. The [frozen protocol](new_panorama_repeat_protocol_20261229.md)
defines the question, inputs and stopping point.

## What the sample can establish

The collection contains 206 distinct captures: 123 Google, 75 Apple and eight
Mapillary. Collection size is not the effective sample size. The frozen design
supports **19 selected contrast records using 59 distinct captures in eight STL
categories**, all comparing places 100–500 m apart. Captures recur across some
date strata, and acquisition campaigns are shared. These are not 19 independent
replications of a national effect.

The most tightly controlled Google same-calendar-month comparison has only one
contrast. Apple has one same-road comparison, at the separately matched 38°
field of view. The two Mapillary contrasts share one pair of acquisition
sequences. There is no support at 500–2,000 m or 2–20 km in this collection.
Missing support remains missing; no geographic threshold was relaxed to obtain
a result.

This sample can give a defensible, explicitly descriptive test of persistent
within-category differences at the sampled places. It cannot support national
prevalence estimates, category-wide consistency, or a well-controlled population
test of provider and seasonal effects. There is no universal capture-count
threshold that changes this: additional independent locations and acquisition
campaigns matter more than additional correlated photographs along one route.
This can contribute a transparently limited validation component alongside the
existing larger-corpus results. It does not invalidate or require repeating
those earlier analyses.

## Eligibility and resolution

All 206 captures were visually audited in four directions before feature effects
were inspected. **Eighteen are tunnel interiors** and are excluded from the
primary graph. Eight of those also have source-image magenta corruption. The
raw images and measurements are preserved. The coordinator independently
inspected every flagged tunnel capture. Open-sided underpasses remain exterior;
darkness alone does not exclude forest, shade or overcast observations.

None of the 18 tunnel captures appears in the selected 19 contrasts. The audit
initially labelled four tunnel captures as selected because it used eligible
pair membership rather than selected-contrast membership. The saved correction
distinguishes those sets: the eligible pair roster shrank from 178 to 176, while
the selected contrasts were unchanged. No effect-based reselection occurred.

An independent geographic replay checks the actual coordinates of all 206
captures against the frozen training territories, 2.5 km protected-territory
buffers, 1 km human-site buffers and requested official STL membership. All pass,
with zero discrepancies from saved eligibility flags. Twenty-one Apple pair
memberships join a bridge deck to the road below despite being close in XY;
these are retained separately as known viewpoint controls, not same-road repeats.

**Resolution is a comparison condition, not a capture exclusion.** All current
comparisons already use the same 3,328 × 1,664 angular rendering canvas and
518 × 518 output views, with matched field of view. Future lower-resolution
inputs can be retained by downsampling every member of their comparison to the
common supported angular resolution. Equal final pixel dimensions alone do not
establish equal effective resolution. Preserve source bytes and record each
resolution stratum. There is no need to rerender this already matched cohort.

## Measurement and results

For two places in the same category, compute their difference on each visit,
then the dot product of those differences. A positive value means the difference
between places has some recurring direction in the encoder space. Divide the
sum of these products by total contrast energy, giving a signed alignment in
[-1, 1]. It is **not a proportion of explained variance**. Aggregation weights
contrasts by their energy, rather than averaging their individual ratios.

Capture descriptors are FP64 means of four native view descriptors, without
renormalizing the mean. Frozen production inference and preprocessing are
retained; BF16 inference is not full-FP32 inference. View outputs are stored
without further precision loss. Encoders differ in native preprocessing, so
cross-encoder differences cannot be attributed to architecture alone.

| Comparison | Contrasts | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| Google, same calendar month | 1 | 0.346 | 0.529 | 0.477 |
| Google, different calendar months | 10 | 0.510 | 0.518 | 0.511 |
| Apple, same road, 38° | 1 | 0.451 | 0.504 | 0.580 |
| Mapillary, different calendar months | 2 | 0.266 | 0.242 | 0.202 |
| Apple / Google, exploratory | 5 | 0.586 | 0.451 | 0.446 |

[Figure (PNG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229/figures_r3/repeat_alignment.png) ·
[Vector figure (SVG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229/figures_r3/repeat_alignment.svg).

All 19 individual contrast products are positive in each of the three encoders.
These observations are dependent; the count is not a binomial significance test.
No population p-values or confidence intervals are reported.

The Google different-month arm uses 28 distinct captures and 12 local
capture/place dependency components. Removing one such component at a time
leaves DINO alignment between 0.464 and 0.534, AIM between 0.407 and 0.561, and V-JEPA2 between
0.443 and 0.566. These are descriptive deletion checks, not independent campaign tests.
The single-contrast arms cannot survive such deletion with any data remaining.

Rotating the four sampled Google directions by 45° changes different-month
alignment to 0.583 for DINO and 0.609 for V-JEPA2; using all eight directions gives
0.632 and 0.581. AIM gives 0.563 at 45° and 0.571 with eight views. The
comparison uses the same ten contrasts. This supports some
directional robustness here, while showing that the numerical magnitude depends
on view sampling. It does not certify common world bearings or eliminate camera
heading confounding.

## A limitation visible in the measurements

Persistent differences do not imply that each place remains visually unchanged
or that the encoder recognizes it across visits. In the Google different-month
arm, DINO's mean same-place cross-visit cosine distance is 0.202, versus 0.294
between places within visits. V-JEPA2 instead gives 0.072 versus 0.031:
**visit changes exceed within-visit place differences**, despite positive repeat
contrast. V-JEPA2 shows this ordering in every supported arm; DINO also shows it
in Mapillary. AIM also has larger same-place visit distances in every arm;
its Google different-month distances are 0.000617 versus 0.000460. Absolute
distance scales differ greatly between encoders and should not be equated with
perceptual strength. Common visit shifts can cancel when differences between places are
taken. These companion distances therefore answer a different question from the
repeat contrast and must be reported alongside it.

The unnormalized mean also retains view heterogeneity. Recurrence can reflect
both stable directional content and stable heterogeneity among sampled views;
it does not isolate arrangement independent of content. This package produces
three native-encoder measurements, not new H/Q or five-family validation. No
qualified new-image-to-frozen-H/Q adapter was available, and the earlier failed
positional-ablation tolerance remains unchanged.

Newly collected observations are not certified absent from a foundation model's
pretraining data. Distinct provider identities and visits establish the recorded
repeat design; they do not establish an unseen national validation population.

## Review, resources and next decision

The three disjoint image batches completed with **4,028 HTTP requests and
225,835,370 charged response bytes** (about 226 MB). The original 196-capture
batch took 33.5 minutes; the two targeted Google captures took 35 seconds, and
the eight Mapillary captures took 124 seconds including the recorded correction.
Metadata discovery and model-weight transfer are separate costs. The pinned
25.78 GB AIM checkpoint took 40.1 minutes from its first start, including one
TLS-failure recovery of missing ranges; the complete checksum passed. The first
AIM adapter attempt stopped before features due to an input-dtype mismatch.
One correction to call the existing production normalization function yielded
a successful 82.93-second model child. It did not alter the checkpoint, layers
or registered image recipe. Both attempts and the transfer failure are retained. The five-source
metadata search stopped partial at its time limit, exceeding the 45-minute cap
by 14.4 seconds; it is not an exhaustive search of all historical imagery.

Each encoder processes the same 1,356 rendered views, including unused eligible
and excluded captures whose measurements remain preserved. DINO's model child
took 237.8 seconds wall time; V-JEPA2's took 60.2 seconds. These exclude queue
admission and cleanup. The V-JEPA2 child completed successfully with all outputs
validated, while its wrapper exited 143 during cleanup for an undetermined
reason. No extraction was repeated to conceal that distinction. Rendering-only
Mapillary cost and a safely additive total for overlapping metadata receipts
are unavailable and remain null in the cost ledger.

Claude Fable's saved pre-effect review independently reproduced the r2 graph
selection and checked the calculation algebra. Its feature identity and missing
phase-zero safeguards were implemented before the r3 calculation. That resumed
review reached its CLI budget limit after writing its review; saved evidence is
retained and the CLI stop is disclosed.

Fable subsequently wrote and ran an independent numerical implementation on
the completed DINO and V-JEPA2 features. It reproduced all 116 contrast rows
across the four view summaries, all 96 aggregate rows, the deletion summaries
and auxiliary norm measurements. Maximum absolute discrepancy was 8.89e-16;
no check remained failed. One reviewer-only retry corrected an omission of
auxiliary features outside the selected contrasts. No production calculation
or selection changed. Its numerical timing excludes Python imports and the
Claude session; the saved review separates those scopes. The coordinator then
ran the unchanged Fable-authored implementation on AIM: all 58 view-summary
contrast rows and 48 aggregate rows reproduce, with maximum absolute error
2.23e-16. This was an independent implementation replay, not a second Claude
interpretive consultation. The whole AIM replay command took 0.78 seconds and
read 55.18 MB of feature-container bytes.

The next decision is whether to collect a larger, balanced **contrast population**
across independent places and campaigns. Prefer the closest repeat positions
within 10 m; require multiple places sharing comparable visit dates within each
provider/category stratum. Do not expand merely to reach a raw panorama total.
An explicit target precision and campaign-level allocation are needed before
quoting a sufficient sample size. The present package does not launch that
successor automatically. The heartbeat remains paused.

Local evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229/`.
The [execution checkpoint](qualification_new_panorama_repeat_checkpoint_20261229.json)
binds the graph, feature manifests, results, exclusion audits, review, figure
and measured costs. Source and documentation are published;
photographs, model weights and arrays remain on the mounted data disk.
