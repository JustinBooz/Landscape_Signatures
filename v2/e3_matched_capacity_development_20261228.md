# Matched-capacity geographic prediction supplement

Frozen on 28 December before this supplement's outcomes. This addresses the
known capacity imbalance in the completed finite E3 benchmark. It is a development
amendment informed by that benchmark's limitations, not an independent confirmatory
preregistration. The national five-family objective and primary E3 requirements
remain unchanged.

## Question and population

On the same released 256-direction, eigenvalue-weighted 1 km cell profiles, how do
official types, hard geographic regions, a continuous field and their combination
predict geographically withheld observations at equal linear effective degrees
of freedom? This tests the finite comparison machinery and describes the exposed
summary population. It cannot establish a general continuum advantage, independence
across visits, native-geometry replication or acquisition robustness.

Reuse the exact source bindings, eligible population, coordinate system and
3 outer / 2 inner spatial folds of `e3_feasibility_benchmark.py`: 20 km blocks,
2 km nearest-held-out-coordinate buffer, all 256 target coordinates. No target,
fold, buffer or eligibility change is authorized. All fitting, scaling, centers,
bandwidths and selection use training rows only. The target's earlier global
fitting exposure remains disclosed.

## Fixed models and capacity control

- M0: training mean, one effective parameter per target coordinate.
- M1: official-type indicators, with ridge shrinkage.
- M2: hard assignment to 64 deterministic, training-only farthest-point centers.
- M3: the same centers with the existing normalized Gaussian spatial basis and
  training-derived bandwidth rule.
- M4: M3 concatenated with official-type indicators.

Center and scale all nonconstant M1–M4 columns using training statistics. Fit one
unpenalized intercept and penalize all remaining columns isotropically. An unseen
official label has zero centered category effect: M1 returns the training mean;
M4 retains its spatial prediction. This differs from the earlier unpenalized
category-effect implementation and must be reported as a separate model fit.

For each training design, solve for positive ridge lambda so total effective
degrees of freedom, including the intercept, equals **8, 16 or 32**:

`df = 1 + sum(eigenvalue / (eigenvalue + lambda))`.

Use the centered/scaled Gram spectrum, with eigenvalue cutoff
`eps64 * max(n_train, n_columns) * largest_eigenvalue`. Refuse materially negative
eigenvalues below minus that cutoff; discard eigenvalues at or below the cutoff.
Require `target_df - 1 < retained_rank` and absolute achieved-df error at most
`1e-8`. Unsupported rank fails explicitly; do not narrow the grid after looking
at outcomes. Lambda calibration uses the training design, never target values.
Report rank, lambda and achieved df for each fit. Reuse a design's factorization
across its three capacities. No dense observation-by-observation matrix.

## Evaluation and acceptance

Report every fixed-capacity outer-fold loss for M1–M4 and the M0 baseline. Separately
select a capacity using squared errors pooled across both inner folds, with a
smaller-df tie break, and report its outer result. Nested-selected models may have
different realized capacities; do not label that separate comparison exactly
capacity-matched. Expected workload is 72 inner fits, 36 fixed-capacity outer fits
and three M0 fits. Keep all observations and all outcomes, including reversals.

Generated qualification must compare fitted df with a small explicit hat-matrix
trace, predictions with an independent augmented least-squares solve, and test
unseen categories, rank refusal, both-inner-fold aggregation and evaluation-target
isolation. A separate implementation must check the changed numerical path before
an actual run. Actual evaluation remains closed until source hashes, full-command
cost forecast and resource limits have been reviewed.

There is no significance test, confidence interval or theory ranking in this
supplement. Equal linear df reduces one flexibility imbalance; it does not prove
equal hypothesis-class complexity or eliminate globally fitted target exposure.
Independent visits, encoders, acquisition controls and scales remain primary E3
requirements, not optional substitutes.

## Budget and stopping rule

Implementation: Sol Medium, one owned module and test file, no recursive agents.
Generated tests/benchmark: at most 120 cumulative CPU seconds, 4 GiB RSS and
16 MiB output, one thread, at most one targeted retry within that same budget.
Proposed actual ceiling: 120 CPU seconds, 300 wall seconds, 4 GiB RSS, 2 GiB scoped
reads, 16 MiB output; enter shared gate 28 only after explicit root admission.
Measure startup, source verification, fits, validation and publication. Preserve
the first benchmark and all attempts. Stop after the bounded comparison and
independent verification; no national per-image production is authorized here.
