# Evidence for visual gradients as landscape signatures

Comprehensive synthesis, 29 December 2026. **The visual gradients are the proposed
way to structure and interpret landscapes. The 39 STL types are expert-defined
reference categories for evaluating that representation, not natural types.** The objective is not to prove
hard category boundaries, recover one natural category count, or make the
existing typologies the preferred representation.

The current evidence supports gradients as a representation that retains
recognized landscape distinctions and relates to residents’ descriptions, while
capturing substantial variation within mapped types. It does not yet establish
that all within-type variation is meaningful or that gradients outperform category
summaries on independently measured human outcomes.

Claude Fable independently reproduced the new local-assignment result from the
original targets, then reviewed this framing after the user's clarification.
Older accepted results below are reused, not newly recomputed by Fable.

## 1. Do the gradients recover recognized landscape structure?

**Yes, at the scopes measured.** In the cross-backbone appearance-zone comparison,
STL correspondence at matched K=39 was:

| Visual backbone | Adjusted mutual information with STL |
|---|---:|
| DINOv3-7B | 0.470 |
| AIM-7B | 0.431 |
| V-JEPA2 | 0.455 |

These use 8,498 matched sites. AMI measures chance-adjusted correspondence, not a
percentage of categories recovered. The zones summarize continuous visual fields;
choosing K=39 for comparison does not imply 39 natural visual categories.
Cross-backbone zone ARI is 0.34–0.36: the representations agree on some structure,
but exact partitions are substantially less stable than a universal typology
would suggest. That is compatible with gradients being more informative than
insisting on identical discrete divisions; it does not itself prove superiority.

There is also evidence directly about continuous structure, rather than only
its partitioning. At 10,427 sites with matched image support, the existing
cross-backbone geometry analysis reports Pearson correlations of **0.51–0.70**
for visual variety, **0.58–0.82** for local intrinsic dimension (TwoNN), and
**0.75–0.93** for subspace rotation. Split-half reliability of visual variety is
**0.967 / 0.933 / 0.941** across DINOv3-7B / AIM-7B / V-JEPA2. These support
reproducible continuous aspects of visual structure, not certification of every
semantic direction or independent temporal stability of within-type differences.
Correlation and partition ARI measure different properties and are not directly
comparable scores.

The external-evidence registration reports that typology labels did not enter
fitting the visual directions, regions or communities. STL did nominate atoms
for review, so the complete interpretive workflow must not be described as wholly
untouched by typological information.

**Interpretation:** recovery of human-created categories is convergent evidence
that the representation contains expert-recognized landscape distinctions. It is
relevant human-derived validation, though it does not directly measure how
observers judge visual similarity.

Source: [RESULTS](RESULTS.md), **Cross-backbone geometry concordance (fields agree,
partitions are conventions)** and **2026-09-27: external evidence**.

## 2. Do mapped transitions correspond to change in gradient space?

For observed 1-km cell pairs 0.9–2.1 km apart, the visual distance across an STL
boundary is **1.12 times** the within-type distance, with a reported block-bootstrap
interval **1.10–1.15**, after matching separation. Other national references give
aggregate ratios 1.04–1.16; some intervals include one. Effects vary by category.

This is evidence that recognized map transitions coincide with change in the
visual representation. A sharp mathematical discontinuity is unnecessary for
that interpretation. A category can name a region of a continuous landscape
space, and a mapped boundary can summarize a transition through that space.

Distance matching alone does not isolate the typology from smooth geographic
change, acquisition differences or the orientation of sampled pairs. The result
therefore supports correspondence, rather than a specific causal or perceptual
account of each boundary. The separate 1.2–2.8 ratios for learned region boundaries
characterize those constructed regions and are not an interchangeable validation.

Source: [RESULTS](RESULTS.md), **2026-09-27: external evidence / Boundary effect**.
This existing experiment is retained; it need not be repeated merely because the
scientific framing has been corrected.

## 3. What did the new controlled comparison establish?

The [local-assignment experiment](typology_matched_assignment_20261229.md) asks
whether official type membership predicts gradient profiles better than locally
shuffled memberships preserving category sizes, broad geographic prevalence,
image-density bands and training/test support.

| Evaluation | Cells | Official predictive skill | Median alternative | Difference |
|---|---:|---:|---:|---:|
| All held-out cells | 23,991 | 36.27% | 25.02% | +11.25 pp |
| Fold 1 | 8,141 | 35.72% | 23.09% | +12.63 pp |
| Fold 2 | 7,997 | 37.13% | 25.47% | +11.65 pp |
| Fold 3 | 7,853 | 35.95% | 26.53% | +9.42 pp |
| Mixed-category strata only | 22,562 | 35.76% | 23.90% | +11.86 pp |

Skill is held-out squared-error reduction against a national mean fitted on each
training fold. The official assignment beats all 99 alternatives in every fold;
the best alternative has pooled skill 25.37%. This is descriptive ordering, not a
permutation p-value or a generalization confidence interval.

**For the gradient construct**, this strengthens evidence that the measured
visual coordinates align with recognized landscape structure beyond the retained
coarse counts and distributions, relative to these particular shuffles. It tests
type-to-gradient prediction, so it does not establish that gradients predict
categories better, or that gradients are superior for human interpretation.

The alternatives change a median 51.57% of labels but have **2.89 times** as many
cross-category neighbor edges and **4.88 times** as many connected components.
The measured advantage can therefore reflect spatial coherence; its contribution
is not separated from correspondence specific to the typology. Residual spatial
autocorrelation can affect the two arms differently. The globally fitted target
also prevents a claim of independent-target or independent-visit validation.

[Figure (PNG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_comprehensive_results_20261229/local_assignment_comparison.png) ·
[Editable figure (SVG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_comprehensive_results_20261229/local_assignment_comparison.svg).

## 4. What do gradients retain that category labels omit?

The independently reviewed Task 1 baseline finds **61.9228% within-type variation
and 38.0772% between-type variation** for STL, using equal weights over the 23,991
eligible 1-km cell means. This describes variation among those cell profiles, not
all individual-photograph variance. Within-category variation exceeds half across
all 112 tested geographic-subset / map / weighting combinations.

A category label therefore leaves much of the measured visual differentiation
undescribed. Continuous coordinates can retain this differentiation instead of
collapsing each mapped type to one profile. But the within-type share is not,
by itself, 61.9% additional landscape meaning: some can be acquisition effects,
noise or unstable appearance. Reproducibility across observations and association
with relevant external outcomes are what turn retained variation into validated
landscape information.

[Task 1 results and qualifications](task1_geographic_stability_20261229.md).

## 5. Do gradients align with human descriptions of landscapes?

There is already evidence from **LABES 2020 residents’ reports**, beyond agreement
with expert maps. The accepted analysis uses 2,090 respondents in 874 municipalities
(869 matched to the geographic layer). The principal examples below use the 220 analyzed
municipalities with at least three respondents (221 before matching/filtering), spatially held-out prediction,
respondent-count weighting and 5-km-block-bootstrap intervals.

| Resident-reported element | Held-out R² | Reported interval |
|---|---:|---:|
| Mountains and valleys (*Berge und Täler*) | 0.56 | 0.45–0.66 |
| Meadows, fields and cropland (*Wiesen, Äcker und Felder*) | 0.48 | 0.33–0.59 |
| Farms and stables (*Bauernhöfe und Ställe*) | 0.40 | 0.26–0.51 |
| Forest (*Wald*) | 0.34 | 0.16–0.46 |
| High-rise buildings (*Hochhäuser*) | 0.33 | 0.21–0.43 |

These are selected positive examples from the existing full item panel. Several
other elements had R² at or below 0.09 with intervals touching zero. The result is
not universal perceptual validation. For mountains/valleys, the neighboring-
municipality baseline also performs strongly (0.54); positive visual prediction
alone must not be described as an incremental advantage over all alternatives.

The direct human evidence is correspondence with **municipal reports of landscape
content**. It does not yet establish that distances along the gradients reproduce
fine-scale perceptual similarity, aesthetic preference or causal responses.
Expert-category correspondence and resident-report prediction support different,
complementary parts of the construct and should not be numerically pooled.

Source: [RESULTS](RESULTS.md), **2026-09-27: external evidence / LABES 2020
respondent-level landscape-character elements**. These existing survey results
were not rerun in this review.

## 6. What the earlier continuous-versus-discrete comparison actually tests

**A smooth geographic predictor is not the visual-gradient representation.**
M3 predicts visual profiles from coordinates; it asks how smoothly those profiles
vary over geographic space. Visual gradients describe variation in multivariate
appearance space. A geographically abrupt transition can still be represented
well along visual gradients.

The existing development table remains useful for geographic prediction. Errors
are ×10⁻⁶; lower is better. EDF is effective degrees of freedom including the
intercept, not a guarantee that all aspects of model complexity are equal.

| Geographic predictor | EDF 8 | EDF 16 | EDF 32 |
|---|---:|---:|---:|
| M1: official types | 3.925810 | **3.427560** | **2.902577** |
| M2: hard coordinate regions | 4.227694 | 3.970214 | 3.608915 |
| M3: continuous spatial field | **3.843028** | 3.481012 | 3.251828 |
| M4: field plus official types | 3.874129 | 3.446102 | 3.011609 |

The national-mean baseline is 4.494943 at EDF 1. All nested selections chose the
registered upper value, EDF 32. The result does not establish a uniform geographic
predictive winner; it also **does not decide whether visual gradients are a better
way to structure and interpret landscapes**. It uses one globally fitted target,
one scale, no independent acquisition control and no paired uncertainty. The
unregularized local-shuffle scores above cannot be substituted into this table.

Source: [RESULTS](RESULTS.md#2026-12-28--matched-capacity-geographic-development-comparison-measured).

## Review, claim and next decision

Fable 5.2 independently reconstructed eligibility, folds, strata, assignments,
morphology and all 100 sets of predictions from the original inputs. All 48
checks passed; maximum score difference was 3.3 × 10⁻¹⁶. This is agreement within
FP64 tolerance, not byte-identical numerical computation. The new result is
accepted at descriptive scope, with the exposure and morphology limits above.

The [review checkpoint](qualification_typology_matched_assignment_checkpoint_20261229.json)
also records a review-only execution deviation: Fable used an unnecessary chunked
all-pairs geographic-distance check, contrary to the repository rule. It does not
change the reproduced numbers; the review is not labelled operationally fully
compliant. The original producer used a spatial tree. No source data was changed,
and no numerical rerun was made to erase that audit fact. The reconstructed
original producer hash remains a historical provenance limitation.

A defensible current claim is: **the visual-gradient representation preserves
expert-recognized landscape distinctions and predicts some resident-reported
landscape content in held-out areas, while retaining substantial differentiation
within mapped types.** This supports its convergent validity as a landscape
representation. Meaningful added value beyond category summaries remains to be
quantified directly, rather than inferred from residual variance alone.

The two remaining qualifications are now separated in the
[gap-resolution checkpoint](gradient_qualification_resolution_20261229.md).
Step3 now supplies independently replayed three-encoder evidence of
within-category recurrence in the selected cohort (92 Fable checks passed). Existing
spatial-baseline comparisons supply narrower evidence than a morphology-matched
map test. The [Fable suitability review](labes_suitability_review_20261229.md) places LABES
in supplementary municipal context; its optional incremental test is deferred.
Coherent-map controls remain a proposed test in FUTURE_WORK. No new analysis,
extraction, automatic successor or heartbeat is started by this synthesis.
