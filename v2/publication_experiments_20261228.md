# Publication experiments: variation, place, continuity and configuration

Status: **design amendment, 28 December 2026. Bounded descriptive E1 accounting has run on the released 1-km summaries; primary cross-representation E1 and E2–E4 outcomes remain unrun.** See [RESULTS](RESULTS.md) and individual operation receipts; this document does not authorize general production.
This amends priorities and scientific endpoints in the
[scientific workplan](scientific_workplan_20261223.md), within the existing
[resource campaign](workstation_completion_campaign_20261223.md) and
[qualification contract](qualification_execution_20261223.md). It creates no
additional compute/storage allowance. Actual completion belongs in CAMPAIGN_STATUS;
accepted measurements remain in RESULTS. The user supplied these four experiments
from another chat; its pasted text is the source, not an independently retrieved
full conversation.

## Interpretation clarification, 29 December 2026

The primary construct is a continuous visual-gradient representation. The 39 STL
types are expert-defined external reference categories, not natural kinds to be
established. Their recovery supports convergence with expert-recognized structure.
E3 below remains the frozen comparison of geographic predictors: M3 is a smooth
coordinate-based field predicting visual features, not the visual-gradient
representation itself. Its outcome cannot decide the latter's interpretive value.
This explicit clarification preserves completed protocols, model results and
exposure limitations; it does not retrospectively change their endpoints or launch
an altered experiment. Current synthesis: [evidence for gradients](typology_evidence_20261229.md).

## What the publication would establish

The central question is whether reproducible visual differences within mapped
landscape types describe places, how they vary geographically, and whether spatial
arrangement adds information beyond visible content. Large within-type variance
alone cannot answer those questions: photographic conditions can also vary.

| Experiment | Existing foundation | Missing decisive evidence |
|---|---|---|
| E1: complete variance decomposition | Accepted September external-reference analysis and local explanatory axes | Complete common-population accounting across admitted representations/scales; geographic replication against pooled and spatially matched arbitrary partitions |
| E2: independent repeat-place contrasts | R2 repeat-ledger design; historical Biel candidate and extraction audits | Qualified independent visit pairs, comparable views, acquisition overlap, protection/exposure clearance and effective block support |
| E3: continuous versus discrete prediction | Accepted category/spatial-baseline comparisons and preserved regionalizations | A single matched M0–M4 comparison, with nested geographic validation, controlled capacity and fit-exposure accounting |
| E4: configuration beyond content | R2 genuine H/Q recovery and conditional repeat-margin design | Fold-safe residual configuration and evidence that its incremental place differentiation persists across visits |

E2 qualification comes first. E1 can advance on existing data in parallel. E4
uses the same qualified repeats; E3 first receives a finite cost and leakage
assessment. R1 reconstruction accounting remains useful for coverage and failure
diagnosis, but a full national reconstruction pass does not take precedence over
obtaining defensible place-level evidence. R3's finite city instrument remains a
conditional mechanism comparison, not a replacement for national coverage.

## Shared population and inference contract

Before outcomes, freeze exact image/capture/visit/place/dependence identities,
model-fit exposure, admissible roles, representation generation and support masks.
Coordinates alone do not establish repeat identity. Apply inherited protection
closures, including registered spatial radii. Unknown membership remains closed.
Do not resume the stopped predictive-acquisition workflow or inspect its sealed
outcomes. Any reuse is a separately admitted read-only operation.

Use identical observations for each direct representation comparison, with a
coverage table showing what the intersection excludes. Also report each family's
own supported population separately; do not equate city attention/relations with
national availability. Encoder replication is a separate axis from representation
family and does not create independent observations from the same photographs.

Choose weighting before outcomes: capture aggregation prevents panorama crops
from becoming independent samples; place/cell weighting prevents dense roads from
dominating. Report observation-weighted sensitivity separately. An observed-cell
estimate is not an estimate for unphotographed Swiss land area. Record all eligible
mapped categories, exclusions and unsupported categories. Overlapping map layers
require separate membership analyses; they are not a disjoint partition.

Report unadjusted and acquisition-conditional estimands. Season, illumination and
real landscape change can be scientifically meaningful as well as confounding;
conditioning defines a narrower question rather than deleting their relevance.
Prefer within-provider repeat analyses and geographically matched provider
contrasts. Cross-provider transfer is conditional on common support, not mandatory
extrapolation into geography a provider never observed.

## E1: how much variation lies inside mapped types?

The 28 December aggregate audit found that the historical fine-type Q4 sums
exclude categories lacking sufficient cells for a split-half subspace test.
[RESULTS](RESULTS.md) now gives the supported populations and partial sums;
[the forensic record](../results_1_audit.md) preserves the withdrawn claim.
Separate scalar variance accounting from directional-test support: every eligible
category contributes to the former, even when the latter is unsupported.

For each disjoint type layer and fixed population/weighting, accumulate centered
full-precision moments. With weights normalized to sum to one, compute total,
between-type and weighted within-type covariance traces and verify the exact
decomposition numerically. Use the same normalization in all three quantities;
mixing unbiased sample-covariance denominators breaks this finite-population
identity. Report absolute variation and proportions, not proportions alone.

Repeat at admitted geographic aggregation scales and on matched acquisition
strata. Scaling or normalization learned from data belongs inside training folds
for predictive comparisons. Report per-encoder results in its defined metric;
raw trace magnitudes from different encoders are not directly commensurate.
Keep raw shares as descriptive quantities and report excess over the qualified
matched null separately. Type counts, group sizes and spatial autocorrelation
affect those shares; an exchangeable independent-unit formula is not a correction
for spatial data. At each aggregation scale, distinguish between-type,
between-place/cell-within-type and within-cell variation where required moments
exist. Use type-by-cell units when cells cross type boundaries. Within-cell
variation includes genuine view/content differences and is not automatically
acquisition noise. Do not subtract sampling noise without a justified model.
Report capture density and aggregation sensitivity explicitly.

The substantive test fits within-type directions on one geographic training
subset and measures their captured variation on separated held-out blocks.
Fit centering on the training subset; do not subtract a mean estimated jointly
from training and evaluation halves. Separately centered held-out covariance may
be reported as a different estimand, without letting it inform the fitted axes.
Compare against (a) the same number of pooled national directions fitted on that
training subset and (b) a finite preregistered set of arbitrary partitions matched
for group size, spatial contiguity, acquisition mix and coverage. Stability alone
can merely recover a common national direction. Evaluate held-out improvement
over those alternatives, with block uncertainty and support counts by type.
Both direction sets must be evaluated on the same training-centered within-type
target. A candidate null generator is seeded contiguous growth on the spatial
block graph, targeting the observed size distribution. Report achieved balance
and infeasible constraints; do not promise exact simultaneous matching. Freeze
the finite draw count and tolerance after benchmarking, before outcomes.

Trace decomposition is streamable from sums, masses and squared norms. Existing
mean banks without within-unit moments cannot recover discarded capture variation.
Directional/subspace replication needs additional cross-products or bounded
matrix-free passes; diagonal second moments do not support arbitrary rotated
configuration covariance. Retention must preserve those named consumers before
any artifact retirement. No new deletion is authorized by this amendment.

Deliverable: a coverage/decomposition table and geographic replication contrasts
that distinguish broad categories with reproducible internal structure from
photographic heterogeneity or unsupported comparisons.

## E2: do differences between places persist across visits?

For two matched places i and j within the same mapped type, form a fixed contrast
from independent visits A and B:

`C_ij = (X_i^A - X_j^A)^T (X_i^B - X_j^B)`.

With a stable place component and independent zero-mean visit errors, its
expectation is the squared persistent place contrast. Correlated acquisition
errors or stable provider/view biases can also make it positive. Therefore a
positive average alone is insufficient evidence of landscape meaning.
For the primary additive-campaign-controlled contrast, both places must share
campaign A and share campaign B, with A and B independently qualified. Other
campaign patterns require a separately justified design. Evaluate at declared
geographic separation bands: distant places can differ persistently without
establishing finer local differentiation. Freeze a supported primary band rather
than producing underpowered type-by-scale panels.

Alongside the unnormalized contrast, report the ratio of the aggregated cross-visit
contrast to the aggregated mean single-visit squared contrast, with denominator
support and joint block uncertainty. This normalized repeat alignment is a scale
comparison, not an identified fraction caused by landscape. Negative estimates
and near-zero denominators must be retained or marked unsupported, not clipped
into a positive persistence claim.

First audit metadata and cached coverage: distinct capture and campaign identity,
date precision, displacement, direction, field of view, camera support, season,
provider, image density and exposure/protected role. Proximity and differing date
strings are candidate screens only. The current within-capture date-spelling
audit resolves metadata ambiguity; it is not a between-visit repeat experiment.
Historical cache counts are dated feasibility evidence, not a current ceiling.

Freeze a bounded, outcome-blind matched-pair graph rather than constructing all
pairs. Match the *pairwise differences* in content and acquisition conditions as
appropriate to each estimand. Avoid outcome-based pairing, view selection or
filtering. Count independent places, routes/campaigns and spatial blocks, not
just pair edges or crops. Reuse of an anchor creates dependence.

Estimate the cross-visit contrast and the existing within-place versus
between-place margin on the same ledger. Any reassignment/null must preserve
qualified acquisition strata and dependencies and declare its exchangeability
assumptions. Use uncertainty over the coarsest supported dependence units; do not
bootstrap individual pairs as if independent. Calibrate useful-effect bands and
resolvability on authorized development evidence before final outcomes.

Deliverable: a repeat-eligibility funnel, effective block support, controlled
effect estimates and uncertainty. Insufficient overlap or precision yields
**inconclusive**, not proof that places lack signatures. If only Biel qualifies,
the claim is explicitly local; no national repeat-validity claim follows.

## E3: can a continuous account predict better than discrete alternatives?

Predict the same held-out visual place profiles from geographic information,
not the reverse task of locating photographs. Use the same outer folds, targets,
weights and available predictors in all comparisons, with documented differences
in official-map versus coordinate inputs:

| Model | Prediction rule |
|---|---|
| M0 | Training-population mean |
| M1 | Official-type effects estimated only from training observations |
| M2 | Discrete geographic regions learned within the training fold, followed by training-only region profiles |
| M3 | Regularized continuous spatial field with a finite, costed basis |
| M4 | The same continuous field plus official-type effects |

Known external map labels may be queried at held-out coordinates. Regions or
feature axes learned using the evaluation photographs are not independently
held out merely because their regression coefficients are refitted. Relearn
outcome-informed regions inside folds, use genuinely unexposed observations, or
label that comparison descriptive. Define how M2 assigns unseen coordinates.
Include a finite piecewise-constant coordinate-only comparator using the same
spatial support points as M3, inside the M2 family. This separates smoothness from
the additional advantage or cost of adaptive region discovery. Report capacity
curves for these comparisons rather than selecting one convenient weak partition.

Use nested spatial validation, buffered folds appropriate to the smoothing scale,
training-only centering/tuning, and campaign/visit separation where supported.
Fix finite candidate grids and comparable capacity ranges; report effective
complexity and learning curves rather than pretending equal parameter counts
make all models equivalent. Report a small preregistered buffer-distance sensitivity: interpolation across
nearby observations and transfer across a large gap answer different questions.
A crossover in their relative skill is itself a finding. Use unsmoothed place/cell
targets whose contributing observations cannot cross fold boundaries. Exclude
coordinate-supervised location-model outputs from confirmatory targets; retain
fit-exposure distinctions for all other learned representations. M4 must improve
on the better of M1 and M3 by a useful, prespecified amount with paired uncertainty;
nesting does not guarantee an improvement out of sample.
If the fully independent population cannot support
nested folds, the result is a development comparison only.

Score native-space prediction error and held-out improvement over M0 with paired
block uncertainty at each admitted scale. A bounded explanatory target can be a
declared secondary analysis, never a substitute for native geometry. No dense
all-pairs matrices or unbounded geographic solver is proposed. Benchmark the
complete folds, controls and retained outputs before selecting an executable
scope within existing R2/R4 resources.

M3 beating M1 and M2 supports a continuous predictive advantage at the tested
scales; it does not prove an ontological absence of categories. M4 winning supports
a combination of gradients and categorical structure. Competitive M1/M2 results
weaken a blanket continuum-advantage claim. No advantage with wide intervals is
inconclusive. Existing native geometry and co-equal clustering evidence remain
separate parts of the argument.

## E4: does arrangement contribute beyond content?

Recover the original 2,048 content coefficients H and 64 configuration
coefficients Q using the complete saved transformation; slicing the rotated
2,112-dimensional output is invalid. Validate inverse reconstruction, centering,
scaling, numerical error and exact model generation before accessing observations.

Fit `Q ~ H + acquisition` within training folds, with a finite regularization
grid and a costed nonlinear sensitivity only if admitted. Apply the frozen fit
to held-out visits and evaluate persistent residual-Q contrasts using E2's
independent place/visit ledger. Compare incremental held-out predictive value
and the registered conditional repeat margin, matched for pairwise content and
nuisance differences. A residual from an inadequate content predictor is not
automatically content-independent configuration.
Where resources and eligible development data permit, test remaining held-out
predictability of residual Q from H with a more flexible finite predictor. Failure
to detect predictability is not proof of absence; report its uncertainty and
limit the claim to the tested content controls. Show H, Q and residual-Q repeat
alignment side by side so residualization-induced loss of signal is visible.
A regression frozen on eligible outside-city data can be an additional transfer
check, with its distribution shift and complete cost stated; it is not assumed
available or automatically superior to grouped cross-fitting.

Use the finite position/reassignment controls already registered for the relevant
representation, preserving content and support. A shuffled array is not a new
real photograph. Check view direction and retained image support explicitly;
within-visit duplicate exports do not establish place persistence. Audit whether
H/Q fitting itself encouraged geographic or place similarity; such exposure
limits independent confirmation even if the residual regression is cross-fitted. Cross-encoder
agreement and native-versus-config comparisons qualify interpretation, not proof
that the native descriptor contains no arrangement information.

Deliverable: evidence for a conditional, repeatable arrangement contribution,
a precisely bounded null, or an explicit support/model limitation. Human-response
validation remains a separate later study, not a prerequisite to run this test.

## Execution order and decision schedule

The token pause consumed calendar time. These are dependency-based work packages,
not a claim that missed days were completed or a new four-week authorization.

| Window | Work and tangible output | Decision |
|---|---|---|
| 28–29 December, qualification | Reconcile existing results; independent review of pending metadata instruments; metadata-only repeat feasibility design; Claude challenges this amendment. Assemble exposure, support, missing-cost and resource evidence. | Gate B distinguishes measured admission from narrower scope and unrun work; do not invent a complete repeat population by the target date. |
| First 2 admitted working days | Execute bounded repeat support/protection audit; freeze common populations, weights, folds, acquisition contrasts and useful-effect criteria. Benchmark E1 sufficient statistics and full E3 validation cost. | Is E2 independently supported, at what geography, and can each complete operation fit? |
| Next 3–5 admitted days | Run E1 accounting and finite geographic replication; validate H/Q on authorized observations; execute E2 development controls and resolvability. | Admit final repeat/configuration endpoints or narrow their claims. |
| Following 5–7 admitted days | Execute frozen E2/E4 comparisons and encoder/provider replications; run E3 only if its complete cost and leakage gates passed. R3 proceeds only where it contributes a qualified comparison. | Freeze the complete result set, including negative and unsupported comparisons. |
| Final 5–7 admitted days | Independent numerical/provenance checks, held-out comparisons, uncertainty and sensitivity verification; produce methods, tables, figures and explicit claim limits. | A publication-ready evidence package or a precisely scoped incomplete release. |

All durations require measured admission; no expensive national extraction or
prediction campaign launches from this table. Preserve existing validation days
and move the completion date when dependencies slip. Existing resource ceilings,
single-copy preservation rules and task-aware heartbeat intervals remain in
force. No requirement to obtain a positive result is part of success.
