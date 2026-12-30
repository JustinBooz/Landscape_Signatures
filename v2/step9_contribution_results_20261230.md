# Step 9: what the conditional configuration test can establish

30 December 2026. **The bounded diagnostic is complete and independently checked.** It identifies a concrete limitation of the earlier residual approach: even the best possible combination of the training configurations retains **94.9% of the mean-baseline error** on held-out development groups. This is a limitation of this training population, target and predictor class. It is not evidence that landscape configuration lacks information.

The result closes this adequacy diagnostic. It does not establish configuration information independent of content, and it does not complete the remaining five-family Step 9 assessment. The separate mapping chat is outside this result.

## What changed and why

The earlier predictor used only 24 reference configurations. This experiment removed that restriction, allowed an unpenalized mean, and compared the approximate input kernel with the full kernel. It reused the **48 exposed development panoramas**, their saved eight-view measurements, ten geographic/dependency folds, and three fixed penalties. Each fold trained on 40 or 44 captures. Nothing was fitted or evaluated on the 414-panorama repeat population, and no new imagery or backbone extraction occurred.

The control contains all 3,072 non-azimuthal content and vertical coefficients. Camera hardware, leveling and verified acquisition campaigns are unavailable. The target is the full dense K2 descriptor, not October’s 64 configuration coefficients. The [frozen protocol](step9_contribution_protocol_20261230.md) gives the methods and stopping rule.

Two targets are kept separate: observed K2 and a diagnostic quadratic feature calculated **entirely from the content controls**. A predictor can leave an error on that known-content target without discovering any information beyond content.

## The key diagnosis

An oracle is allowed to see the held-out target and chooses its closest combination of training target vectors. Its error is a mathematical lower bound for predictions restricted to that span, not a deployable prediction or a cross-validation score. The calculation does not subtract this error from any landscape contrast.

| Target | Mean predictor error | Best possible using 24 reference outputs | Best possible using all training outputs | Full-span floor / mean error |
|---|---:|---:|---:|---:|
| Observed configuration K2 | 0.02005908 | 0.01938347 | 0.01903503 | 94.89% |
| Known-content quadratic control | 2.18886457 | 1.24958688 | 1.11893233 | 51.12% |

For real K2, at most **5.11%** of this mean-baseline error can be removed by *any* combination of the available training target vectors in these folds. That bound applies even if the coefficient rule were supplied with the correct held-out target. More elaborate fitting inside the same output span cannot remove the remaining error. It does not show that every possible representation or predictive method faces this bound, or that adding data would necessarily solve it.

The known-content target has a **51.12%** full-span floor. The full-kernel predictor at penalty 0.0001 leaves **53.31%** of baseline error, closing **95.51%** of the gap between the mean and that oracle. Most remaining error in this particular setting is a span limitation. At the previously selected penalty 1, the same predictor leaves **90.04%**, so regularization also matters. The earlier account attributing the synthetic failure only to regularization was incomplete.

These fractions describe prediction errors within each target space. They are not explained landscape variance, a bound on content contamination, or comparable raw effect sizes between targets.

## Complete fixed comparison

Errors below are means within each held-out group, then equally across the ten groups. Every nominated setting is shown. The best cell is an observed development result, not independently selected confirmation.

| Predictor | Penalty | Observed K2 error | Known-content error |
|---|---:|---:|---:|
| Earlier 24-reference predictor | 0.0001 | 0.02557392 | 1.28021124 |
| Earlier 24-reference predictor | 0.01 | 0.02224516 | 1.29805436 |
| Earlier 24-reference predictor | 1.0 | 0.01975406 | 1.96669497 |
| Same input approximation; all training outputs | 0.0001 | 0.02672862 | 1.28552799 |
| Same input approximation; all training outputs | 0.01 | 0.02267723 | 1.27760379 |
| Same input approximation; all training outputs | 1.0 | 0.01962794 | 1.95523001 |
| Same input approximation; all outputs; free mean | 0.0001 | 0.03185760 | 1.42901183 |
| Same input approximation; all outputs; free mean | 0.01 | 0.02298382 | 1.29970711 |
| Same input approximation; all outputs; free mean | 1.0 | 0.01994492 | 1.97853908 |
| Full input kernel; all outputs; free mean | 0.0001 | 0.03180677 | 1.16693178 |
| Full input kernel; all outputs; free mean | 0.01 | 0.02352213 | 1.21679125 |
| Full input kernel; all outputs; free mean | 1.0 | 0.01994311 | 1.97075857 |

The earlier selected penalty 1 gives **1.52%** lower real-K2 error than the mean. Removing the output restriction without changing the input approximation or intercept gives **2.15%** lower error, with improvement in all ten development groups. The full-kernel version with a free mean gives **0.58%** lower error at that penalty; its lower penalties perform worse than the mean in every group. Increasing flexibility does not settle the contribution question.

The report’s percentages are **ratios of equal-group mean errors**. The machine result additionally stores mean-of-fold ratios and mean-of-fold headroom fractions, which are different summaries. Per-capture predictions, all fold errors, oracle coefficients and solver diagnostics are retained for independent replay.

## Scientific disposition

**Retain** the panorama configuration descriptor and its previously established own-repeatability evidence. Also retain October’s original-domain arrangement-reconstruction result; this diagnostic neither reruns nor overturns it.

**Do not use this residual-prediction route as a decisive test of configuration beyond content on the current development panel.** It now has a measured limitation rather than an unexplained weak score. A positive residual would still contain components that this finite training-output span cannot represent, including known-content components. This experiment does not demonstrate that such components actually account for any particular real repeat contrast.

**Close this finite model comparison.** No penalty extension, 414-panel residual run or additional extraction follows automatically. Configuration’s incremental place contribution remains unresolved. The remaining Step 9 work is the relationship/support assessment and an explicit claim-by-family handoff; a successful map does not satisfy those requirements. Any different conditional test must justify its estimand and support separately instead of recycling this residual as independent information.

## Verification and resources

The run read the 96 named moment containers and associated bindings for the 48 existing captures. Both full-span oracle calculations were numerically full rank in every fold under the registered tolerance. Matrix-free solves and small landmark systems avoid a dense observation-by-observation matrix. Small explicit-feature tests passed before execution. Independent replay passed all 20 fold-target outputs: 1,152 per-row error checks, 288 full-kernel prediction equations, 120 landmark normal equations, both sets of 96 oracle checks, and all 102 aggregate fields. Maximum per-row error disagreement was 1.89 × 10⁻¹¹. The checker used its own kernel/error calculations and checked the saved prediction coefficients against the fitting equations; it did not import producer numerical functions.

The numerical run took **75.24 seconds**, used four BLAS threads, and produced **2.14 MB** of results and replay coefficients. The source-container/metadata byte accounting was **131.99 MB**; this is not a measurement of physical disk traffic. A mid-run memory sample was 85.6 MiB, but final peak RSS was not captured. The independent replay computation took 0.83 seconds and accounted for 133.93 MB of unique source/output files, excluding small repeated hash/read overhead; physical I/O was not measured. There was no numerical retry. A receipt-phase literal was corrected in the checker during header preflight, before its one full replay. No GPU, paid compute, source deletion or precision reduction was used. The one Fable method opinion took 73.97 seconds and reported USD 11.49 at list price; actual account credits/charges and coordinator/Sol token costs are unknown.

Fable and Sol independently recommended the full-span diagnostic. The coordinator rejected an interpretation of error ratios as contamination bounds and kept the final claim restricted to this predictor class. Fable’s opinion is methodological review, not numerical validation.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_contribution_20261230/`. The [publication checkpoint](qualification_step9_contribution_checkpoint_20261230.json) binds the protocol, completed numerical outputs, independent replay and report. Heartbeat remains paused.
