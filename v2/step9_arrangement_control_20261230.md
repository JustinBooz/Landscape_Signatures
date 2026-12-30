# Step 9: recurring angular ordering of panorama views

30 December 2026. **Complete and independently checked at descriptive scope.**
The ordering of saved panorama views retains differences between nearby places
across visits, after subtracting each panorama's exact sector-reassignment mean.
The result is positive for dense features and sparse atoms in all three sampled
areas, including the original reduced-reuse comparison. This is evidence about
the ordering of measured view content, not information independent of all
content or national qualification.

## What this adds

The previous experiment showed that panorama configuration descriptors recur.
The earlier content predictor was too limited to determine why. This experiment
uses a different, explicit control: keep every measured view unchanged and
enumerate all 24 assignments of four paired view sectors to angular positions.
The feature values, within-view positions, elevation weights and crop contexts
are preserved. Only their sector assignments change.

For each panorama we subtract its mean K2 feature under those assignments, then
measure whether differences between places recur across visits. No predictor
is fitted. The mean being removed depends on that panorama's own measurements;
it is not a national mean or an estimated content regression. The resulting
feature is not guaranteed orthogonal to that mean, so the complete tables also
retain their mixed contribution. No fraction of landscape variance is inferred.

Claude Fable identified overlapping views as a potential alternative
explanation before outcomes. The primary instrument therefore averages the
K2 features computed separately in each non-overlapping four-view ring. This
removes within-capture products between overlapping rings. The full feature
mean still correctly includes cross-ring comparisons between descriptors.
The previous eight-view positioned-field instrument and its cross-ring
component are reported separately as fixed sensitivities.

The [protocol](step9_arrangement_control_protocol_20261230.md) was frozen before
the numerical run. All 414 retained Google panoramas, 7,917 original overlapping
quartets and 2,187 original greedy quartets are included. The same-month arm
contains 753 quartets from one area and 61 captures; the other-month arm contains
7,164 quartets across 16 date-pair strata and three areas. These populations
overlap. Repeated-place offsets remain at most 10 m and between-place comparisons
100–500 m. No collection, feature extraction, dictionary fitting or rematching
was performed.

## Main result

Positive C means that the measured difference between two places tends to
persist across visits. Values below are arrangement-centered contrasts for the
within-ring primary instrument. Dense and sparse values have different units.

| Comparison arm | Representation | All original quartets | Reduced reuse / equal place |
|---|---|---:|---:|
| Same calendar month | Dense | 0.00437611 | 0.00538860 |
| Same calendar month | Sparse atoms | 0.0000258243 | 0.0000314856 |
| Other months | Dense | 0.00831237 | 0.00990720 |
| Other months | Sparse atoms | 0.0000469114 | 0.0000559120 |

Every other-month area is positive for both representations under both
selections. The positioned-field sensitivity and cross-ring component also
have positive area means. Thus the observed ordering result is present in the
primary instrument without within-capture cross-ring products. This is not a
causal decomposition of overlap or an independent replication across encoders:
the sparse dictionary and dense features share their source backbone.

The all-quartet summary weights quartets within strata. The greedy sensitivity
averages partners per place, then places. Both subsequently weight date pairs
within areas and areas equally. Their different magnitudes are not an isolated
effect of reducing reuse. Quartets, captures, dates and permutations are not
treated as independent sample counts; no p-values or confidence intervals are
reported.

All original, permutation-mean, centered and mixed contrasts, every stratum and
area, and every development comparison are in the [complete tables](step9_arrangement_control_tables_20261230.md).
The three companion squared distances are retained in the machine results.

## Does changing the crop grid change this result?

The original 48 development panoramas supply all 12 quartets at both matched
source widths, with layouts shifted by 22.5 degrees. This panel was previously
exposed and is not fresh confirmation. Its original 536.83 m comparison is
retained rather than silently narrowed to the repeat panel's distance band.

| Source width | Representation | Crop-change / between-place squared-distance ratio | Range across all 12 quartets |
|---|---|---:|---:|
| 1024 pixels | Dense | 0.198 | 0.151–0.309 |
| 1024 pixels | Sparse atoms | 0.249 | 0.171–0.401 |
| 512 pixels | Dense | 0.187 | 0.144–0.291 |
| 512 pixels | Sparse atoms | 0.231 | 0.170–0.378 |

The aggregate is a ratio of equal-quartet mean distances, not the mean of the
individual ratios. Every denominator compares places within the same visit
and layout; cross-layout denominators are not used. These ratios are not noise
fractions or percentages of true landscape information.

Average repeat contrasts remain positive for both same-layout and both
cross-layout assignments. Dense contrasts are positive in all 12 quartets in
these cells. Sparse contrasts are positive in 11 or 12, depending on width and
assignment; the complete table retains the exceptions. Crop changes still move
the descriptor. This supports recurrence under the tested grid shift, not
general physical heading invariance, arbitrary camera tilt or full-sphere
coverage. The measured band remains approximately ±35.3 degrees elevation.

## Interpretation and limits

This resolves a finite question: **the actual ordering of the retained view
packets carries recurring place structure beyond their sector-reassignment
mean.** It does not settle all possible comparisons with a rich content
representation. Moving already contextualized features preserves within-view
arrangement and encoder context. Noncyclic rearrangements break cross-sector
coherence deliberately; they are artificial controls, not physically sampled
panoramas or an exchangeable statistical null.

Provider, camera support, road geometry, campaign and viewing context may still
contribute. Same- and different-visit distances cannot by themselves rule out
campaign effects. National transfer and replication with a different encoder
remain untested. Per-capture residual energy is distributed across the cohort
(largest share 0.66% dense and 0.55% sparse; top 10% about 18.3% and 17.1%), but
this does not prove that the repeat contrasts are immune to influential places.

October's reconstruction contribution remains accepted. The completed
414-panorama relationship measurements also remain intact, with their own
crop-grid, context and unknown-relation qualifications. This test adds
configuration evidence; it does not requalify every relationship statistic.

## Verification, resources and handoff

The independent implementation rebuilt all 1,212 source packets into all 606
capture/layout blocks, checked eight available old-moment fixtures, and replayed
all 18,970 comparison edges using explicit 24-by-24 assignment kernels rather
than the producer's coefficient contractions. It checked all 242,496 derived
quartet/component rows, 816 stratum summaries, 96 arm summaries and 288
development rows, plus capture energies. These row counts include repeated
representations and controls, not additional observations. All passed.

The first checker attempt stopped after 419 units on an assumed legacy moment
file for an added 67.5-degree phase. Those views retain their raw features but
no such file. Its source and failure log are preserved. One targeted correction
retained full raw-source reconstruction, explicitly counted the two unavailable
old-moment fixtures, and passed on the second attempt. The numerical experiment
itself ran once. The successful checker took 92.91 seconds, read 1.98 GB of
accounted files and peaked at 3.17 GiB RAM. The failed attempt's main-data reads
are estimated at 1.23 GB; exact total I/O and its peak RAM were not captured.
The replayed prefix was necessary because the failed checker had no durable
progress receipt. No failed attempt is relabelled as a complete pass.

Sol Medium implemented the finite instrument. Claude Fable supplied the design
and interpretation opinions in the verified existing session. The coordinator
performed the independent numerical implementation. Fable's stronger claims
that these distances rule out campaign effects or that energy concentration
rules out influential contrasts were rejected. Two calls reported USD 2.46 at
list price; actual account charges and other agent credit use are unknown.
Three pre-outcome metadata passes accounted for 52.50 MB by file size, plus
unmetered hash rereads. A summary command initially used the wrong Python
runtime and failed before reading results; its corrected invocation did not
rerun the experiment.

Data preparation took 41.88 seconds and the numerical comparison 50.13 seconds.
Preparation read 722.11 MB of compressed sources; the analysis peaked at
approximately 2.67 GiB process RAM. New blocks and numerical outputs occupy
approximately 1.23 GB. Physical disk traffic was not measured. These are measured computation phases, not total elapsed
coordination time or cold national throughput. There was no GPU extraction,
paid compute, source deletion or precision reduction.

Evidence directory:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_arrangement_control_20261230/`.
The [checkpoint](qualification_step9_arrangement_control_checkpoint_20261230.json)
binds the protocol, outputs, independent replay and review. This finite subtask
is complete at this evidence boundary. National
production, new collection, mapping work and a heartbeat are not started.
