# Conditional configuration: finite development comparison

Status: **registered development supplement, 28 December 2026; numerical fits
unrun.** This supplements [E4](publication_experiments_20261228.md), using the
already admitted [cached repeat cohort](temporal_repeat_development_20261228.md).
Its raw H/Q contrasts have already been examined. This is an exploratory
conditional calculation, not the independent E4 endpoint or a national estimate.

## Question and fixed population

Does the measured Q contrast remain after subtracting an out-of-block linear
prediction from H, and does that predictor actually improve held-out Q
differences? Positive residual contrast alone cannot establish information absent
from H: shrinkage, repeated prediction error and nonlinear dependence can all
leave a positive result.

Use exactly the existing 54 supported places, 108 endpoints, 432 original views
and 13 type × earlier-month × later-month strata. Keep the original exclusions,
four-view FP64 endpoint means, full H2048/Q64 inverse, source bindings and
protection rules. No new image, inference, observation selection or protected
outcome access. Hashing a complete bound container is not permission to decode
unselected numerical rows. The shared metadata roster is fixed at SHA-256
`48403adf124c75e731ba2fb64519f037b09ad87c50f3171e0ebe8263ae9965a5`.

Enumerate every unordered pair within each existing stratum. For a pair of
places, exclude the union of their earlier-camera 10 km blocks from training,
including both visits of every place in those blocks. Fit one common predictor
for both compared places and both visits. Cache fits only when the complete
training set is identical. The metadata support check gives 122 comparisons and
53 distinct block unions, with 46–52 training places; five fixed regularization
values therefore require 265 fits. These counts are not independent sample sizes.
The frozen metadata has both visits in the same 10 km grid block for all 54
places; assert this again before fitting. Block membership does not impose a
distance buffer at boundaries or prove independent acquisition. All retained
comparisons and these limitations remain visible.

Ordinary four-fold restriction would retain 43 comparisons in nine strata and
change the population. It is not substituted for the complete pair account.

## Training calculation

For each training set use both endpoints of its places, with equal endpoint
weight. Z contains four year-month indicators: August/September 2021 and
June/July 2026. They span the intercept. There is no independent provider or
sensor-generation effect to estimate in this Apple CAR panel. Official-type
effects are not fitted. Report acquisition support and rank rather than inventing
missing categories or an identifiable phase effect.

Use a training-only SVD of Z to project H and Q off its column space, retaining
singular values above `eps64 * max(Z.shape) * largest_singular_value`. Let these
residual matrices be H0 and Q0. Do not normalize individual H coordinates or
change the inherited representation's geometry. Fit

`min_B ||Q0 - H0 B||_F² + alpha ||B||_F²`

with `alpha = r * trace(H0 H0ᵀ) / n_training_endpoints` and the fixed values
`r = [0.01, 0.1, 1, 10, 100]`. This is a **summed** squared-error loss. Solve through
the small training Gram matrix or an equivalent SVD, never a national pair
matrix or a dense 2048 × 2048 inverse. Retain FP64 calculation and report realized
rank, alpha and effective degrees of freedom for every fit. A zero scale or a
failed solve is unsupported, not a reason to alter the grid or omit a pair.

No hyperparameter is selected using these outcomes. Report all five curves;
do not expand the grid, pick a preferred sign, refit on evaluation endpoints or
present the favorable setting as confirmation. Phase-specific slopes and
nonlinear models remain separate, unrun sensitivities.

## Pair calculation and complete accounting

For visit v of a compared place pair, let dQ_v and dH_v be the differences of
their endpoint Q and H means. Since both places share the visit's year-month
category, its additive acquisition intercept cancels. Define

`P_v = dH_v B`, `R_v = dQ_v - P_v`,
`C_pair = R_A · R_B`, `D_pair = (||R_A||² + ||R_B||²) / 2`.

An unseen acquisition category would make absolute predictions unsupported but
does not itself invalidate these matched differences or justify dropping a pair.
The same trained B must serve the pair at both visits. A slope learned with no
relevant support still has the stated transfer limitation.

For a pair in stratum s of size n_s, use weight
`w = 2 / [54 * (n_s - 1)]`. Verify that the stratum sizes sum to 54, all 122 pairs
are present and weights sum to one. Pool C and D with these weights, then report
`sum(w C) / sum(w D)`, not the mean of pair ratios. A zero pooled denominator
has an unsupported ratio; preserve its C. Negative values are retained.

Report, for every r and each stratum as well as pooled:

- Raw Q contrast and denominator on the same pairs, reproducing the earlier
  calculation before any fitting; B=0 must reproduce it exactly within tolerance.
- Residual C, D, C/D and C divided by the raw-Q D. A rising ratio caused by a
  shrinking denominator must remain apparent.
- Prediction contrast and both raw/prediction cross terms, checking
  `C_residual = C_raw - dQ_A·P_B - P_A·dQ_B + P_A·P_B` and the corresponding
  squared-difference identities. Do not assume held-out residual orthogonality.
- For each visit, weighted residual squared differences divided by weighted raw
  Q squared differences. Ratios near or above one expose weak or harmful linear
  adjustment; they do not demonstrate nonlinear adequacy when below one.
- Fit counts, training/support/rank/EDF ranges and every unsupported comparison.

This evaluates a fitting procedure across 53 predictors, not a single global
residual embedding. Preserve pairwise outputs and weights. Do not silently
replace the full-population estimand by the successful subset when a fit fails.

## Validation, cost and interpretation

Before outcomes, independent generated checks must compare ridge predictions
against augmented least squares, verify acquisition partialling and category
cancellation, prove held-out outcomes cannot affect the fit, test shared-place
block exclusions and all contrast/weight identities, and exercise rank/zero-scale
failure behavior. Benchmark the complete 53-training-set/265-fit roster with
generated arrays at H2048/Q64 width. Include source verification, inverse
reconstruction, output and review passes in actual admission; generated compute
timing alone is not a whole-operation forecast.

Proposed actual ceiling: 120 CPU seconds, 300 wall seconds, 2 GiB peak RSS,
512 MiB logical reads and 16 MiB new output, one numerical thread. These are
ceilings, not measured forecasts or authorization. Enter through the shared
28 GiB resource gate only after numerical qualification and exact root admission.
No automatic outcome rerun; preserve any failure and obtain a concrete root
disposition. Protect the original data and live services.

The result can describe how an already inspected development contrast changes
under these finite linear controls and whether the controls predict held-out
differences. It cannot establish independent visits, arbitrary content-independent
configuration, unexposed-model generalization, heading/camera invariance, causality
or national significance. Report regularization dependence and prediction failure
as findings. No p-values, exchangeability claim or independent-campaign confidence
interval is authorized by this cohort. Primary E4 remains unrun.

The metadata support and independent root count checks are under
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/e4_conditional_development_20261228/support/`.
Claude Sonnet's bounded methods review and root disposition are in the adjacent
`claude_design/` directory; this was a prompt-only review, not code/data validation.
