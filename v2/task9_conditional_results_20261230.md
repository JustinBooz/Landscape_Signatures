# Task 9: the five-family city comparison

30 December 2026. **The frozen conditional experiment is complete and its saved
result arithmetic independently checked by Claude Fable. Attention and spatial
relationships give no consistent incremental benefit in this experiment.**
Some settings improve; others worsen. This does not show that these families
lack landscape information. The stronger R3 primary remains unresolved.

This completes the selected city diagnostic in Tasks 4–5 of the overall
programme. National five-family production is still unfinished. Task 10 and
automation have not started.

## What was measured

For two places with observations in the same two acquisition sequences, a
readout distinguishes the two real repeat pairs from the two crossed-place
pairs. True repeat offsets are at most 10 m. Other-place separations are at
least 50, 100 or 250 m, with both places in the same 500 m tile. The evaluated
locations are geographically withheld, with at least 100 m exclusion from
training endpoints (250 m for the 250 m tier). IDs and coordinates are not
predictors.

Three baselines use pooled dense regional vectors, genuine pooled regional
sparse codes, or ordered regional sparse codes. Each includes training-fitted
rank-eight coordinates, full-coordinate cosine distance, position, exterior
grid occupancy and measurement availability. Attention, spatial relationships,
and their joint addition are compared at layers 12 and 18, each against three
identical-width within-view structure reassignments. These are partial structure
controls; they retain some marginals, including `depth_between_share`.

The [pre-outcome protocol](task9_conditional_protocol_20261230.md) contains the
selection, fitting, scoring and stopping rules. The [complete numerical
table](task9_conditional_results_table_20261230.md) retains all 108 addition
settings, not just the illustrated example. Four byte-identical cohort
sensitivities reuse their existing results instead of fitting them again.

## Support and exclusions

The existing packet supplied 288 captures / 1,152 views with all five saved
families. The main pool excluded development-only captures before matching:
244 candidate edges became 98 capture-disjoint repeat pairs, or 51 after
20 m midpoint thinning. Their recorded visit gaps range from 366.7 to 1,107.5
days. Only the pairs participating in each within-tile comparison enter it:

| Pool / midpoint thinning | Other-place separation | Paired-place comparisons | Repeat pairs used | Captures | Acquisition-connected components | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Main / none | 50 m | 198 | 51 | 102 | 6 | Computed |
| Main / none | 100 m | 115 | 37 | 74 | 4 | Computed |
| Main / none | 250 m | 4 | 5 | 10 | 1 | Unsupported |
| Main / 20 m | 50 m | 68 | 27 | 54 | 4 | Computed |
| Main / 20 m | 100 m | 42 | 22 | 44 | 3 | Computed |
| Main / 20 m | 250 m | 1 | 2 | 4 | 1 | Unsupported |
| All-fit sensitivity / none | 50 m | 195 | 52 | 104 | 7 | Computed |
| All-fit sensitivity / 20 m | 50 m | 69 | 29 | 58 | 5 | Computed |

All-fit matching is rerun from its own eligible pool, so it need not contain
the main pool's exact matches. Its 100/250 m comparison files are identical to
the corresponding main files. The 250 m tiers lack three geographic groups;
they were not replaced by random image splits.

All 448 views used anywhere in this grid were checked photographically before
effects. They show exterior streets and paths; no tunnel, interior or unusable
capture was excluded. Ordinary traffic, sunlight, seasonal variation and
partial occlusion were retained. This was Codex visual inspection, not a new
human annotation panel. All views are stored at 518×518 pixels.

An initial check used the wrong hash interpretation and then the current
project JPEG decoder. The stored city hash actually binds decoded CHW pixels.
The historical `attention_pass` conda runtime reproduced **448/448** stored city
pixel hashes; all source JPEG bytes were unchanged between checks. The current
and historical JPEG libraries produce slightly different decoded colors.
The original measurements were preserved. This verifies the graph-photo
identity; it is not a claim of bit-identical decoding across every historical
feature-bank runtime.

## Results and their meaning

In the main 50 m comparison, baseline ranking win rates are **76.2–88.0%**
(50% for equal predictions). However, balanced Brier scores are **0.261–0.298**,
worse than the constant 0.5 predictor's 0.25. The readouts rank many pairs
correctly but give unreliable probabilities. Grid/support alone reaches a
72.5% ranking win rate, and availability alone reaches about 68%. Consequently,
the baseline performance cannot be attributed solely to landscape content.

The table gives changes in repeat-probability margin for that same fixed 50 m
example. Positive means better separation of real and crossed repeat pairs;
these are descriptive changes, not confidence bounds.

| Content baseline | Layer | + Attention | + Relationships | + Both | Both versus mean reassignment |
|---|---:|---:|---:|---:|---:|
| Pooled dense | 12 | −0.0341 | −0.0235 | −0.0426 | −0.0039 |
| Pooled dense | 18 | +0.0295 | +0.0110 | +0.0239 | +0.0101 |
| Pooled sparse | 12 | −0.0004 | −0.0011 | −0.0045 | +0.0294 |
| Pooled sparse | 18 | +0.0049 | −0.0171 | −0.0184 | −0.0005 |
| Ordered sparse | 12 | −0.0124 | +0.0207 | −0.0070 | −0.0280 |
| Ordered sparse | 18 | +0.0050 | −0.1073 | −0.0922 | −0.0742 |

![Conditional additions and reassignment comparisons](figures/task9_conditional_gains_20261230.png)

Across all 36 computed cohort × baseline × layer settings, attention improves
margin over baseline in 14, relationships in 12, and their joint addition in
8. These share data and are not independent replications. In the main 50 m
example, six of 18 additions improve margin, and only one improves over both
baseline and all three reassignment seeds. The 100 m and thinning sensitivities
change which settings improve. A real structure descriptor can outperform its
reassigned version while still worsening the baseline: outperforming a damaged
addition does not establish added predictive value.

There are only 3–7 acquisition-connected components per computed cohort.
One creator supplies 189/198 main 50 m comparisons; the remaining creator's
baseline probability margin is approximately zero in the dense example.
Other main tiers have only the first creator. Some acquisition components
appear in both training and geographically withheld folds. All intervals are
therefore withheld under the frozen rule. Wide regularized readouts, small
training cohorts and saturated probabilities further limit the inference.

The defensible conclusion is **inconsistent incremental performance of these
specific saved summaries and readouts, conditional on these Zürich
acquisitions**. It neither rules out configuration information nor validates a
general added benefit. Four-view averaging is not arbitrary-heading
qualification. Model-fit exposure, missing independent acquisition transfer,
and incomplete content/orientation matching keep the stronger R3 claim open.

## Review, cost and stopping decision

Two Sol workers prepared the cohort/descriptors and reviewed target construction,
training-only transformations, fold separation and generated known-answer cases.
Two evaluator issues were corrected before freezing: unsupported fits must not
be called computed, and the 250 m tier needs the corresponding buffer. All
1,620 executed fits converged. There were 36 computed cases and 12 unsupported
250 m cases. No effect-driven changes or fitting retries followed.

Actual Claude Fable reviewed the design and independently recalculated all
540 saved arms and 432 paired contrasts. Macro, micro and creator-specific
arithmetic agrees to **4.44×10⁻¹⁶**. This was a saved-prediction replay, not
independent model refitting. Its blanket wording about additions failing and
pooled-content heading invariance was narrowed in the coordinator disposition;
the accepted interpretation above retains mixed effects and unqualified
heading sensitivity.

Descriptor extraction took **184.12 s**, peaked at **10.82 GiB RSS**, and wrote
**42.88 MB**. Evaluation took **139.71 s** internally (140.27 s command wall),
485.98 CPU seconds and **1.07 GiB RSS**. The complete evidence directory is about
64 MB, including both photo packets, predictions, reports and review receipts.
No new vision inference, source imagery or national extraction was needed.

The initial 448-view photo read bypassed the required memory gate; this process
deviation is retained. The final historical-decoder read used the 8 GiB gate
and completed successfully, but photo-read peak RAM was not measured. The
descriptor and evaluation jobs used their gates and recorded peak RSS. These
are complete costs for this saved-data diagnostic, not national extraction
throughput estimates.

**Stop this package here.** Preserve every family and the negative/mixed results;
do not tune this cohort until it yields a positive finding. The next numbered
task is Task 10, one measured end-to-end pilot for national resource planning,
if selected by the user. This result alone does not justify an expensive
national attention/relationship extraction on grounds of incremental repeat
recognition. No successor or automatic heartbeat was launched.

The [checkpoint](qualification_task9_conditional_checkpoint_20261230.json)
binds source, protocol, exact evidence paths, reviews and costs. Bulk evidence
remains in the existing mounted-disk directory
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_matched_experiment_20261230`.
