# Repeatable visual relationships and spatial arrangement

Frozen before new feature outcomes, 29 December 2026. This is the user's selected
larger experiment, extending Steps 3–4 without replacing their findings. The
question is whether continuous visual descriptions capture reproducible differences
within expert landscape categories, and what part depends on regional positions.
Official STL categories are reference strata, not assumed natural classes.

## Three complementary tests

1. **Broader repeat support.** Preserve the original 335 places / 135 disjoint
   within-type contrasts at recorded repeat displacement ≤10 m. Add a separate
   10–20 m sensitivity panel with identical remaining acquisition, time-gap,
   season, view, native-bank and protection rules. Exclude captures and locations
   overlapping the original panel. The metadata-only selection produced 132 new
   places / 48 contrasts. It adds no new contrasted dependence component. Never
   pool these as an independent national validation sample.
2. **Relationships that recur between visits and encoders.** For contrast e,
   deltaA_e and deltaB_e are the two within-type place differences. Beyond their
   existing cross-visit dot product, ask whether the *relationship between two
   different contrasts* recurs: sA_ef = cosine(deltaA_e, deltaA_f), and likewise B.
   Edge pairs must share no place, capture or recorded sequence. Select at most
   1,000 eligible pairs by fixed SHA256 ordering before outcomes. Compare sA with
   sB by uncentered normalized inner product, with all nine A-to-B native encoder
   combinations. This avoids fitting thousands of coefficients to a small cohort.
   Use pairwise vector products, never a dense N×N matrix. Report component-pair
   support and exclusion of the largest component; unsupported cells remain empty.
3. **A direct regional-position control.** With frozen regional unit-code vectors,
   occupied cells, model and penalties, compute the expected frozen H/Q score over
   all assignments of those vectors to those cells. Linearity at a fixed mask
   permits the exact expectation, avoiding Monte Carlo error and repeated decoding.
   Define order = original minus permutation expectation. Measure repeat contrast
   for original, expectation and order, including both cross terms in the exact
   decomposition of the original contrast. Do this for H as well as Q. The
   unpermuted forward calculation must first reproduce every original selected
   view score within the frozen stored-score/producer tolerance. If it fails,
   this arm stops without an ablation result or retrospective tolerance change.

## Controls and scales

The original 135 contrasts are the relational-geometry primary panel; the new 48
are a displacement sensitivity. Separate metadata-only graphs use geographic
separations 100–250, 250–500, 500–1,000 and 1,000–2,000 m, preserving exact type,
ordered sequence pair, creator and camera/view-format strata. Greedy ascending
distance and then IDs selects disjoint places within each graph. These scales
probe local-to-broader differentiation; they are not empirical landscape boundaries.
Places can recur across scales, so scale rows are correlated.

For each graph, report signed repeat contrast C, energy D and C/D in all three
native encoders. A sign-based two-alternative comparison is an algebraic summary
of C, not another independent experiment. Relational geometry is reported only
where there are at least 20 contrasts and 20 eligible edge pairs, an operational
reporting floor, not a scientific significance threshold. All missing cells and
denominators are retained.

For the original 135-contrast primary comparison, freeze 199 permutations
(seed 20261229) of B-place identities within the original exact acquisition/type
strata, common to all encoders. Report the conditional null median, 2.5–97.5%
range and empirical rank. This is a restricted descriptive control, not a
population p-value: spatial dependence, selection and only three contrasted
acquisition components remain. No grid or outcome is selected for positivity.

## Meaning and limits

Positive relational correspondence would show that similarities among selected
within-type contrasts recur across visits, and possibly across encoders. It does
not alone establish semantic meaning, resident relevance, national coverage or a
continuous advantage over every discrete model. It complements the existing
category, geographic and resident evidence without silently changing Task 5.

Position permutation is a feature intervention, often off the natural-image
distribution. Regional codes already contain contextual/spatial information. Its
expectation is not pure content; its difference is not all physical arrangement.
Positive repeat contrast of the order-dependent part supports sensitivity to
code-position binding that recurs in this cohort. Neither positive nor null
findings establish causal configuration effects or universal content independence.
Absolute heading and camera hardware remain unverified. Four view slots are not
proof of compass alignment. Frozen-model exposure remains explicit.

Crossvalidated representational comparisons motivate separating stable geometry
from observation noise ([Diedrichsen et al.](https://arxiv.org/abs/2007.02789));
their unbiasedness assumptions are not presumed to hold for these landscape visits.

## Fixed execution and stopping conditions

Two actual Claude Fable 5.2 consultations challenged the design before outcomes;
their saved responses and dispositions are under
`codex/comprehensive_design_20261229/`. Sol Medium implements disjoint packages.
The coordinator-selected allowance for this explicitly larger task is 45 minutes
of elapsed active coordination from 12:23 UTC, with bounded machine jobs handled
separately. This replaces the ordinary 20-minute planning default for this item
only; it is not a measured credit price. At most three campaign workers, no
recursive delegation, no automatic successor or heartbeat restart.

Geometry: one attempt, 180 CPU seconds / 300 wall seconds / 2 GiB RSS /
512 MiB numerical input / 96 MiB preparation metadata / 64 MiB output, one CPU
thread. Arrangement: one attempt, 600 CPU seconds / 900 wall seconds / 4 GiB
host RSS / 4 GiB logical input / 256 MiB output; GPU only after a separate
device/resource admission, otherwise no GPU access. The shared memory gate and
operation receipts bind exact source/input identities before launch. All retained
derived scientific arrays preserve calculation precision. No full state/geographic
head load, imagery extraction, model training, data deletion or protected-partition
change. Stop each arm on failed identity or resource gates; no automatic retry.

Deliver one result table/figure and scientific report with costs, gaps and review
status. Coordinator checks do not become an independent numerical replay. New
results remain unreviewed pending the separately selected review; earlier accepted
findings remain unchanged. This task ends at that handoff.
