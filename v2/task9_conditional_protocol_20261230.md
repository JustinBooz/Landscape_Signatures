# Task 9: conditional five-family repeat diagnostic

30 December 2026. Fixed before outcomes. This bounded experiment follows the
[family-support checkpoint](task9_family_qualification_20261230.md) within Steps
4–5 of the user-managed campaign. The accompanying JSON freezes exact inputs,
source, QC and output paths before the first fit.

## Question and interpretation

Can saved attention and spatial relationship descriptions improve recognition
of repeat observations of the same place, beyond the selected content,
position and measurement-availability descriptions?

For two places photographed in the same ordered pair of acquisition sequences,
compare the two true repeat pairs `(Ai, Bi), (Aj, Bj)` with the crossed pairs
`(Ai, Bj), (Aj, Bi)`. Repeat positions are at most 10 m apart. Crossed pairs
are farther apart at each fixed separation tier. All four pairs therefore
have the same sequence pairing; creator, source and sequence-level acquisition
differences cannot simply identify the target label. The classifier sees
descriptor differences, never coordinates, IDs or sequence labels.

This is a **reduced conditional Zürich diagnostic**, not the registered R3
primary experiment. Four-view averaging removes the order of view slots;
it does not establish invariance to arbitrary panorama heading or crop phase.
The dictionary/model-fit exposure is known and this is not an untouched
representation-training test. Controls are metadata-matched; they are not
additionally matched on content distance. Geographic withholding tests new
locations conditional on these acquisitions, not new providers or acquisition
campaigns. No national, causal independence, equivalence, or bounded-null claim
will be made from these results. No result here changes native geometry.

## Observations and fixed sensitivities

Start with the already frozen 372 candidate edges, 288 captures and 1,152 views.
Main analyses exclude all development-only captures before matching. Within each
sequence pair, choose maximum-cardinality minimum-distance capture-disjoint
repeat matches; resolve cross-sequence capture reuse closest first. Report both
the unspaced match set and a 20 m midpoint-thinned set. Capture disjointness
does not imply spatial or acquisition independence.

Run the same matching separately on the all-fit pool as a clearly exposed
sensitivity. It need not be a superset of the main matched set. Never use the
reserved tracks. For each set report 50, 100 and 250 m other-place separation
tiers separately, without choosing a tier based on effects. Both places must
lie in the same fixed 500 m tile. Both within-sequence, both crossed-pair, and
midpoint separations must exceed the tier. Do not substitute the cross-tile
cohort files when a within-tile tier lacks support.

Inspect the exact source photographs before outcomes. Exclude tunnels,
interiors, black/corrupt images or captures lacking a usable exterior scene;
retain ordinary appearance variation and partial traffic occlusion. Match
resolution, rather than excluding low resolution. Bind QC to producer-decoded
pixel identities. All selected source views are stored at 518×518 pixels;
the historical producer decoder is required because JPEG libraries differ.

## Representations and prediction

Use all five saved families: dense visual vectors; genuine sparse atoms;
ordered regional atom layout; attention; and spatial relationships. Compare
three parallel content baselines: pooled dense regional vectors, pooled genuine
regional sparse codes, and the ordered 64-cell regional sparse codes. They are
different baselines, not three independent replications. Scene-level dense and
sparse descriptors and reconstructed H/Q coefficients are retained in the
descriptor packet but are not additional selected models in this experiment.

All capture descriptors equally average the four views. Regional pooling uses
only admitted exterior cells and its actual denominator. No original coefficient
is rounded further; derived arithmetic uses float64. Missing graph statistics
are averaged only over defined views, with defined-view fractions and missing
indicators retained. Availability counts enter the baseline.

Each content baseline is row-normalized then reduced to a **fixed rank eight
for this predictive diagnostic only**, fitted on training captures. Each
content-bearing arm also receives full-coordinate cosine distance for its
listed image pairs, so the baseline retains a content-distance predictor
outside those eight directions. This does not condition on every possible
nonlinear content function. The baseline
also includes position, exterior grid occupancy, retained-patch/depth support
and layer-specific graph availability. Test attention, relationships and their
joint addition at both layers 12 and 18. Include grid/support-only and
availability-only diagnostic predictors.

For each true addition run identical-width within-view structure reassignments
at three fixed seeds (20261230, 20261231, 20261232). Attention reassignment
preserves sender weight/dispersion multisets; relationship reassignment
preserves eligibility and measured marginals. `depth_between_share` remains
unchanged. These are partial structure controls, not total destruction of all
spatial information. Each true-versus-control comparison has identical capacity;
addition-versus-baseline does not.

Use absolute differences of standardized descriptor coordinates and logistic
regression, C=1, lbfgs, tolerance 1e-6, maximum 1,000 iterations. Fit all
standardization, imputation, rank reduction and pair scaling on training data.
No hyperparameter search or effect-driven retry. Minimum training support is
16 captures and four paired-place comparisons, an execution floor rather than
evidence of scientific sufficiency. Report actual support and convergence.

## Withholding, scores and uncertainty

Union geographic tiles linked by shared captures, then assign whole groups to
three folds using metadata-only count balancing. Purge training comparisons
with a shared test capture or any endpoint closer than max(100 m, tier) to
any test capture. Lack of three geographic groups makes a case unsupported;
do not replace it with random image splitting. A failed fold leaves the
affected arm unsupported. Report partial support explicitly.

The main score is mean predicted repeat probability for the two true pairs
minus that for the two crossed pairs. Also report pairwise ranking win rate
(chance 0.5) and balanced Brier score (constant 0.5 prediction gives 0.25).
For additions report paired score differences against baseline and each
reassignment seed. Report the mean of the three reassignment comparisons as a
descriptive summary alongside every individual seed, not as a new significance
test. Lower Brier is better; higher margin and win rate are better.

Weight acquisition-connected components equally, then comparisons equally
within each component. Also report raw edge averages and creator-specific
values. Connected components account for shared acquisition groups, not merely
identical sequence-pair labels. Some components occur in multiple geographic
folds: the readout can see their other locations in training. Conditional
component resampling does not remove that exposure.

If fewer than eight acquisition-connected components remain, withhold intervals
and all significance claims. Eight is a conservative reporting rule, not a
validated power threshold. If supported, 1,999 fixed-seed component bootstrap
draws produce exploratory pointwise intervals conditional on fitted readouts,
not a bootstrap of the entire fitting procedure or multiplicity correction.
The anticipated main cohorts have only one to six components, so the expected
deliverable is descriptive estimates and explicit unsupported cases.

## Review, limits and stopping point

Claude Fable reviewed the design in the existing resumable qualification session
before outcomes. Its recommendation to proceed only at reduced diagnostic scope
is adopted. Its proposed numerical sample floors and preference for a 100 m
primary tier were opinions, not power calculations: all three predeclared tiers
are reported. Its suggested sequence-pair independence is replaced by the
actual acquisition-connected dependence structure. Sol independently reviewed
labels, training-only fits, folds and support handling; identified code issues
are corrected before freezing the executable protocol.

Use the existing memory gate with a 16 GiB admission, at most eight CPU threads,
30 minutes of execution and less than 2 GiB of new output. Descriptor extraction
is already complete and is reused. No GPU model, new image harvest, national
expansion, paid compute or automatic successor is admitted. One targeted
technical retry is permitted with the failure retained. Write per-case outputs;
do not silently rerun completed cases. Stop after the frozen grid, one
independent numerical check and the scientific report. Strong R3 remains
unresolved even if a reduced-scope score improves.
