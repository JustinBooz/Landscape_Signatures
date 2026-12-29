# Step 4: does configuration retain repeatable place differences after content adjustment?

**Status: accepted at descriptive scope after Claude Fable’s independent numerical review.** This is the selected descriptive extension. It does not complete the independent national primary E4 experiment. No successor or heartbeat is started.

Content predicts a substantial part of the configuration differences between places, but positive cross-visit residual alignment remains at every frozen penalty. At the middle setting, r=1, held-out error is about **34% lower** than predicting no configuration difference, while residual alignment is **0.3920**, compared with **0.5151** for raw configuration. The remaining contrast is consistent with repeatable arrangement-related differentiation, but a finite linear adjustment and the unresolved precision/exposure limits below prevent a claim of information independent of content.

## What was measured

The exact Step 2 roster supplies **335 places, 670 recorded panorama visits and 2,680 retained views**. The same **135 disjoint place contrasts**, involving 270 places, enter every setting. Four mapped types and three creator/components contribute. There is no new candidate selection or image extraction.

The complete saved visual rotation is inverted in FP64 before splitting **2,048 content (H)** and **64 configuration (Q)** coefficients. Scores were already archived in float16; no new precision reduction is applied. Four views receive equal weight per panorama. Raw content alignment is **0.488870** and raw configuration alignment **0.515148**.

Here H and Q are jointly fitted model coordinates, not verified object labels and physical landscape geometry. The [visual model](../graph_pipeline/explanatory_axes/multilevel/model.py) reconstructs image-cell features with a shared component plus learned position-dependent deviations. H describes the shared component; Q weights those deviations. Both can carry appearance and acquisition effects. Averaging four view scores describes the sampled panorama; it does not create an oriented map of its objects. Accordingly, “beyond content” means **remaining after this particular linear adjustment for measured H**, not statistical independence from everything visible in the photographs.

For each held-out component, every one of its places and both visits is excluded from slope fitting, including its unpaired places. Training sets contain 278, 94 and 300 places. Exact training-sequence means are removed from H and Q; this projects out additive sequence effects. Held-out intercepts are not estimated: each place pair shares a sequence at each visit, so those additive effects cancel in differences. The remaining content-to-configuration slope uses ridge regression at all five fixed penalties; no setting is selected from these outcomes. Training ranks are 503, 177 and 548, respectively. [Frozen protocol](task4_configuration_repeat_protocol_20261229.json).

For visit v, delta denotes the difference between two places. C is delta_A dot delta_B; D is half their summed squared lengths. The reported alignment is sum(C)/sum(D), **not percent variance explained**. Residuals are delta_Q minus delta_H times the slope fitted outside that component. The separate residual-C/raw-D column retains the original scale, avoiding an apparent gain caused merely by shrinking the residual denominator.

| Fixed ridge r | Residual C / residual D | Residual C / raw Q D | Visit A error / raw squared difference | Visit B error / raw squared difference |
|---|---:|---:|---:|---:|
| 0.01 | 0.383198 | 0.311134 | 0.823932 | 0.800146 |
| 0.1 | 0.381382 | 0.254861 | 0.671740 | 0.664830 |
| 1 | 0.392015 | 0.257276 | 0.654535 | 0.658017 |
| 10 | 0.441099 | 0.344980 | 0.780014 | 0.784135 |
| 100 | 0.493203 | 0.458509 | 0.928350 | 0.930939 |

Error ratios below one mean the held-out content predictor improves on predicting zero difference. They do not establish adequate removal of every content effect. The middle setting is illustrated for readability, not selected as a final model. Larger penalties shrink the adjustment toward zero, so residual alignment approaches raw configuration alignment.

[Figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_configuration_repeat_20261229/step4_repeat_figure.png) · [Vector figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_configuration_repeat_20261229/step4_repeat_figure.svg) · [All 675 contrast/setting rows](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_configuration_repeat_20261229/contrast_metrics.csv) · [Full summaries and fit information](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_configuration_repeat_20261229/result.json).

## Support and sensitivity

Residual alignment is positive in each of the four types, all three components, every leave-one-component-out summary and the fixed exposure exclusions at every penalty. These are sensitivity summaries, not independent replications or confidence intervals. After excluding all panel/dev-sample contacts, **118 contrasts** remain; residual alignment ranges from **0.3678 to 0.4856** across the fixed grid. Type 35 contains only two contrasts. Type and creator support are strongly confounded, and 93 of the 135 contrasts belong to one component.

| Held-out component | Contrasts | Residual alignment range across fixed r |
|---|---:|---:|
| 1563292:9321078 | 27 | 0.1018–0.2704 |
| 1642652:7019022 | 93 | 0.4489–0.5388 |
| 2425039:6192475 | 15 | 0.2847–0.5480 |

The three-component comparison limits model transfer into a tested creator/component, but the underlying visual representation was fitted previously on capture-fit observations. Cross-fitting the new slope cannot undo that exposure. All images come from one provider; camera make/model is missing, crop headings are not independently certified, and seasonal/campaign controls remain those of the frozen roster. This is not national representativeness, independent acquisition campaigns or direct human-perception validation.

## Precision qualification

The full inverse propagates conservative bounds for the **final float16 storage cast** through the rotation and panorama means. The following residual-C bounds hold **only conditional on the fitted slope B**. They do not cover how quantization of the training scores would change B, or upstream model/inference quantization.

| Fixed r | Sum residual C | Conditional storage-error bound on sum C | Positive sign certified by this limited bound? |
|---|---:|---:|---|
| 0.01 | 0.409592 | 1.244753 | No |
| 0.1 | 0.335512 | 0.584545 | No |
| 1 | 0.338690 | 0.225385 | Yes, conditional on fixed B |
| 10 | 0.454148 | 0.101176 | Yes, conditional on fixed B |
| 100 | 0.603603 | 0.057931 | Yes, conditional on fixed B |

Thus the bound does not certify residual positivity at r=0.01 or 0.1. Its success at the other settings is still conditional, not a complete precision certificate. A loose worst-case bound is not evidence that the observed result is an artifact. Raw Q's pooled C exceeds its final-storage bound. No population confidence intervals, p-values, new permutations, nonlinear adequacy test, nuisance-distance-matched incremental test or positional reassignment comparison are supplied here.

## Validation, cost and stopping point

Before any score-value access, author-generated checks covered group partialling against explicit ridge least squares, exclusion of held-out responses, the contrast decomposition and zero-slope identity. The coordinator corrected pre-read implementation mismatches to the frozen protocol, then recorded a source/protocol-bound GO. The source remained unchanged during and after the one feature run. The coordinator reconciled all 675 saved rows, pooled sums and cross-term identities, and visually inspected the figure. **A separately requested Claude Fable review subsequently independently reconstructed the original selected scores and passed all 32 check groups.** All 670 means/error bounds, 15 fits and 675 per-contrast rows reproduce; all 3,570 summary leaves agree within 2.37e-16 relative rounding. The accepted descriptive result is now in [RESULTS](RESULTS.md). [Review checkpoint](qualification_task4_fable_review_checkpoint_20261229.json).

The numerical core took **2.521 s wall / 2.345 CPU s**, peaking at **270.6 MB RSS**. It read exactly **11,320,320 selected score bytes**; the conservative logical input upper bound, including repeated metadata/axes reads, is **150,408,319 bytes**, not measured device I/O. The core retained about **23.50 MB**. Metadata support preparation read 58.57 MB plus unmetered small ZIP/header/stat accesses. Earlier development/preflight invocations and agent credits are not exhaustively metered; these figures describe the recorded numerical operation, not total campaign cost. The operation receipt records a 90-second shared-gate wait and a 3-second start-to-end interval at one-second log resolution; exact whole-command wall time is unavailable. The worker omitted the instructed OS timeout/CPU-limit wrapper: the numerical code checked its limits after completion rather than enforcing hard process limits. Actual recorded usage stayed within every numerical cap. This operational deviation is retained; no replay was launched to conceal it.

The exact-row plan uses 264 stored score shards with bound producer/axes identities, selected-row hashes and pre/post stat checks. Historical whole-shard sampled hashes were not recomputed. No unselected numerical rows, protected data, new extraction, GPU or paid compute were used; no data were deleted.

[Execution checkpoint](qualification_task4_configuration_repeat_checkpoint_20261229.json) binds the source, protocol, result, retained FP64 means/error bounds, figure and receipts. The independent review took 2.54 seconds for its numerical command, with 72.33 MB metered logical reads and 395.6 MB peak RSS. The whole Fable invocation took 265 seconds; its CLI list-price estimate was $1.684, not a measured account-credit charge. Original UID-to-row lineage and accepted Step 2 selection were inherited; current selected bytes, inverse, fits and numerical outcomes were independently checked.

**Step 4 and its numerical review are complete at descriptive scope.** No numerical repair or repeat run is required. Added predictive utility, semantic interpretation and the primary national E4 test remain separate scientific questions. Task 5 and further qualification remain unrun; the heartbeat stays paused.
