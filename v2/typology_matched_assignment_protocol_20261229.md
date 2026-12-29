# Matched local assignment comparison

Frozen before new outcomes, 29 December 2026. User selected this single task
after the typology evidence synthesis. Deadline: a concrete handoff within 20
active coordinator minutes; no successor, automatic review or heartbeat restart.

## Question and scope

Does the official STL assignment predict the existing visual cell profiles better
than alternative assignments with exactly the same category sizes, broad
geographic prevalence, image-density bands and fold support?

This is a conditional local-assignment comparison, not a fully morphology-matched
polygon comparison. Shuffling destroys some spatial coherence. Quantify that
mismatch; do not infer superiority over all comparable geographic partitions.
The target was fitted globally: results are development/descriptive evidence,
not independent acquisition validation or proof of natural landscape categories.

## Frozen population, controls and score

- Reuse `e3_feasibility_benchmark.load_inputs`: exactly 23,991 eligible observed
  1-km cells, 39 official types, 256 released directions weighted by square roots
  of eigenvalues. No new features, downcast, sample or source modification.
- Reuse its three spatial folds (20-km blocks, registered LV95 origin) and exact
  2-km exclusion, which removes training cells strictly closer than 2 km to a
  held-out cell. Equal cell weights and FP64 calculations throughout.
- Before any scoring, stratify cells by their 20-km block coordinates, image-count
  band `[20,50)`, `[50,100)`, `[100,250)`, `[250,infinity)`, and the three-bit vector
  indicating inclusion in each fold's training population. These strata preserve
  every category's train/test count for every fold, local prevalence and coarse
  density composition. Density is not provider/season/camera control.
- Generate 99 alternatives, each independently from the original labels by
  uniform permutation within each stratum; seeds `20261229 + replicate`, where
  replicate runs 0 through 98. Do not select alternatives using target values or
  geometry diagnostics. Retain all assignments and exact eligible cell IDs.
- For the official map and each alternative, fit the same unregularized category
  means using only training targets. A category absent in training receives the
  global training mean. Score identical held-out cells with squared error; retain
  per-fold and per-20-km-block sums. Report pooled skill `1 - SSE/SSE_M0`, where M0
  is the fold-specific global training mean, and paired official-minus-alternative
  skill. This is a fixed-capacity prediction comparison, not direction transfer.
- Report official score, alternative median/min/max and 2.5/97.5 empirical
  percentiles, all three fold effects and number of alternatives outperforming
  official. These are descriptive ranges, not confidence intervals or p-values.
- Secondary, clearly labeled: the same scores restricted to cells in strata
  containing more than one original category. This support is fixed before
  randomization, rather than selected separately by changed labels in each draw.

## Required matching and informativeness checks

For every alternative verify exact category-by-stratum counts and exact category
counts in every training/test fold. Retain changed-cell fraction, total eligible
four-neighbor edge count, cross-category edge count, and same-category connected
component counts (total and per type). The latter diagnose, rather than repair or
hide, morphology mismatch. Report invariant/frozen-cell fraction. If fewer than
10% of cells change in every alternative, classify the comparison as weakly
perturbed and do not describe it as a broad alternative-map test. No adaptive
loosening of strata, additional seeds or outcome-driven parameter changes.

## Execution and acceptance

One Sol Medium worker, no delegation. Read whitelist: this protocol,
`e3_feasibility_benchmark.py`, `type_variance_complete.py`, `_gated_run.sh`, and the
four bound count/sums/lattice/STL-membership source files. Source/metadata reads
under 150 KiB excluding data; cumulative logical data-read budget 1 GiB (hash once,
load once, retain in memory; record conservative accounting). CPU 180 s, actual
analysis wall 300 s, process RSS 2 GiB, one CPU thread, no GPU; output 16 MiB.
Enter through the existing 28-GiB RAM gate, enforce 24-GiB available RAM and 40-GiB
disk reserve during execution. The manual queue's stricter one-attempt rule
applies to the actual numerical run: report an actual-run failure rather than
retry automatically. Synthetic checks may be repaired before actual execution.
Do not wait past the coordinator deadline for resources.

Exclusive implementation: `scripts/landscape_qualification/national/typology_matched_assignment.py`.
Exclusive bulk output:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/typology_matched_assignment_20261229/`.
Retain protocol/source/input hashes, assignments, fold/block losses, construction
diagnostics, assertion outcomes, measured wall/CPU/RSS/output and read accounting.
Run a small synthetic author check of stratified preservation and prediction
arithmetic before the actual run. Worker summaries are not numerical validation.
Coordinator checks source and retained numerical identities; separate independent
review remains unrun and requires a user-selected task. Do not add unreviewed
numbers to accepted RESULTS. Completion is a bounded report and durable receipt,
including remaining scientific limitations, or a specific documented obstacle.
