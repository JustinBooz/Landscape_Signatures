# Official types versus matched local shuffles

**Computed 29 December 2026; independent numerical review remains unrun.**
One user-selected comparison is complete. Claude Sonnet supplied a methodological
second opinion, and the coordinator checked source logic, retained matching
counts and score aggregation. This is a development result in an existing globally
fitted representation. It is not an accepted independent-validation finding.

## Result

The official STL assignment outperformed all 99 locally shuffled alternatives.
Its predictive skill was **36.27%**, compared with **25.02%** for the median
alternative and **25.37%** for the best alternative: advantages of **11.25** and
**10.89 percentage points**, respectively.

Skill here means reduction in held-out squared prediction error relative to a
national mean fitted on each training fold. It is not classification accuracy or
the within/between variance decomposition from Task 1.

| Evaluation | Cells | Official skill | Alternative median | Official advantage |
|---|---:|---:|---:|---:|
| All held-out cells, pooled | 23,991 | 36.27% | 25.02% | +11.25 pp |
| Fold 1 | 8,141 | 35.72% | 23.09% | +12.63 pp |
| Fold 2 | 7,997 | 37.13% | 25.47% | +11.65 pp |
| Fold 3 | 7,853 | 35.95% | 26.53% | +9.42 pp |
| Mixed-category strata only, pooled | 22,562 | 35.76% | 23.90% | +11.86 pp |

The pooled alternatives span 24.65–25.37%; their empirical 2.5th–97.5th
percentiles are 24.73–25.32%. These describe the generated alternatives, not a
confidence interval. The official assignment also beats every alternative in
each fold. No permutation p-value or claim of statistical significance is made.

## What was matched

The [protocol](typology_matched_assignment_protocol_20261229.md) fixed all choices
before scoring. We reused 39 types, 23,991 eligible observed 1-km cells and 256
eigenvalue-weighted released directions. Three 20-km spatial folds and a 2-km
training exclusion were inherited from the existing instrument. Every cell is
evaluated once; training sizes are 14,289, 14,469 and 14,627.

Each alternative permutes the original labels within 1,484 strata defined by
20-km block, image-count band and training-fold inclusion pattern. All 99 retain
exact category counts within every stratum and in every training/test fold.
All models fit category means using training targets only, with the same
training-mean fallback for an unseen category. The secondary row restricts
evaluation to mixed-category strata and retains the primary fitted models.

This controls category size, coarse geographic prevalence, coarse image density
and fitted category support. It does **not** control polygon geometry, exact
image count, within-block gradients, provider, season, camera or acquisition route.

## The material limitation

Alternatives change 50.97–52.18% of cell labels (median 51.57%); 5.96% of cells
belong to single-category strata and cannot change. The comparison is therefore
substantially perturbed, but its spatial morphology is poorly matched:

| Observed eligible-cell graph diagnostic | Official | Alternative median |
|---|---:|---:|
| Cross-category edges, among 40,266 four-neighbor edges | 8,045 | 23,252 |
| Same-category connected components | 1,993 | 9,730 |

These are components of the observed cell graph, not counts of complete mapped
polygons. The alternatives have **2.89 times** as many boundary edges and
**4.88 times** as many components.

Claude's second opinion found the narrow comparison coherent and advised
execution, while emphasizing that **a win is compatible with spatial coherence
alone**. The measured fragmentation makes that warning consequential here.
Global fitting of the target also prevents an independent-target claim.

The defensible finding is that precise official assignments carry predictive
information beyond these preserved coarse counts and geographic distributions,
relative to these local shuffles. It does not establish that official types beat
plausible morphology-matched maps, emerge naturally, or describe the landscape
better than continuous gradients. The broader matched-partition claim remains
unresolved. This result complements the existing evidence; it does not replace it.

## Evidence, costs and stopping point

The [checkpoint](qualification_typology_matched_assignment_checkpoint_20261229.json)
binds the source, input hashes, all 99 assignments, exact cell IDs, per-fold/block
losses, matching diagnostics, coordinator checks and Claude's retained opinion.
No source features or other original measurements were modified or deleted.

One actual run took **7.63 s wall / 7.63 s CPU**, with **243 MB peak RSS** and
about **1.37 MB** of retained numerical outputs. The shared resource gate waited
approximately 90 s. The conservative logical read allowance used was 914.8 MB,
below the 1-GiB cap; physical device reads and Codex credit use were not measured.
Claude Sonnet's tool-free opinion took 23 s; its CLI reported a $0.0441 list-price
estimate, not measured subscription-credit consumption. Root checks reused the
small retained output and did not reread feature banks.

This selected task stops here. The heartbeat remains paused. An independent
numerical review can assess this result; a stronger alternative-map design would
need explicit morphology and acquisition controls. Neither starts automatically.
