# Step 4 extension: does configuration help predict another visit?

This extends the accepted [Step 4 repeat experiment](task4_configuration_repeat_20261229.md). Repeatable residual configuration is not itself evidence that configuration adds useful prediction beyond measured content. The extension asks a narrower, falsifiable question: when linear model complexity is held fixed, does allocating some capacity to configuration improve prediction of visual differences between places at another visit?

The user selected improving Step 4 or moving to Step 5 with Fable. Actual Claude Fable 5.2 recommended this extension because the primary Step 5 geographic comparison still lacks an admissible independent-observation target/exposure design. This extension does not complete that comparison, and geographic prediction is not a decisive test of continuous visual gradients.

## Result: limited incremental value, not consistent improvement

**All 60 fits completed in one run. The new numerical result has not had an independent replay.** Adding Q worsens pooled DINOv3-7B prediction at all ten settings. AIM and V-JEPA2 each improve at five of ten settings, with direction/capacity dependence. At the lowest predeclared capacity, AIM error falls by 1.84% A→B and 2.55% B→A; V-JEPA2 falls by 2.30% and 0.79%; DINOv3 worsens by 0.07% and 0.16%. These are relative reductions in prediction error, not percentages of variance explained.

The lowest-capacity AIM improvement is positive in all three components in both directions. V-JEPA2 has a negative component in the reverse direction. At 75% and 90% capacity, the H-only and H+Q models both fail to beat the zero-difference prediction for every encoder and direction. Positive improvement over a failing H baseline is not evidence of useful transfer. The full table includes these failures.

This supports a distinction needed for the landscape-signature argument: **configuration can recur across captures without consistently supplying additional cross-component linear predictive value beyond the measured content representation.** Modest gains in two cross-family encoders are worth retaining, but do not establish a general configuration advantage. Do not tune this fixed experiment after seeing the results.

| Encoder | Capacity fraction | Error reduction A→B (%) | Error reduction B→A (%) | H skill A→B (%) | H skill B→A (%) | H+Q skill A→B (%) | H+Q skill B→A (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv3-7B | 0.1 | -0.073 | -0.155 | 0.794 | 0.897 | 0.722 | 0.743 |
| DINOv3-7B | 0.25 | -0.614 | -0.944 | -1.207 | -1.010 | -1.828 | -1.964 |
| DINOv3-7B | 0.5 | -1.541 | -2.553 | -8.716 | -7.962 | -10.391 | -10.719 |
| DINOv3-7B | 0.75 | -3.336 | -4.904 | -21.240 | -19.496 | -25.285 | -25.356 |
| DINOv3-7B | 0.9 | -5.030 | -6.508 | -32.117 | -29.913 | -38.763 | -38.368 |
| AIM | 0.1 | 1.838 | 2.550 | 5.659 | 4.960 | 7.393 | 7.383 |
| AIM | 0.25 | 0.472 | 2.317 | 6.331 | 5.744 | 6.773 | 7.928 |
| AIM | 0.5 | -0.953 | 1.462 | 0.702 | 0.165 | -0.244 | 1.625 |
| AIM | 0.75 | -2.755 | -0.438 | -11.167 | -12.103 | -14.230 | -12.594 |
| AIM | 0.9 | -4.492 | -2.053 | -21.768 | -23.686 | -27.237 | -26.226 |
| V-JEPA2 | 0.1 | 2.295 | 0.787 | 3.977 | 4.853 | 6.181 | 5.601 |
| V-JEPA2 | 0.25 | 2.598 | -0.134 | 3.867 | 5.826 | 6.365 | 5.699 |
| V-JEPA2 | 0.5 | 2.633 | -1.624 | -2.628 | 1.262 | 0.074 | -0.342 |
| V-JEPA2 | 0.75 | 1.337 | -3.828 | -14.119 | -9.225 | -12.593 | -13.406 |
| V-JEPA2 | 0.9 | -0.249 | -5.663 | -23.744 | -19.087 | -24.052 | -25.830 |

The full saved summaries include each component, type, omitted-component, equal-component and exposure sensitivity. Removing panel/development observations preserves DINOv3's uniformly negative gains; some marginal AIM/V-JEPA2 signs change, reinforcing the mixed conclusion. Q receives 43.2–46.0% of effective capacity at the lowest setting and 29.0–36.6% at the highest. It does not dominate all settings. No aggregate excludes cells based on observed baseline skill.

[Full figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_incremental_prediction_20261229/incremental_prediction.png) · [All loss summaries](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_incremental_prediction_20261229/summary.json) · [4,050 per-edge records](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_incremental_prediction_20261229/per_edge.jsonl).

## Frozen comparison

Reuse the 135 disjoint place contrasts, 270 participating places and three conservative acquisition components. The full saved roster contains 335 places and 670 panoramas. Within each contrast, the places share an official reference type and recorded acquisition sequence at each visit. A precedes B. Predict the difference between the places in visit B from their difference in visit A, and separately reverse the direction. The two directions reuse observations; they are not independent replications.

Compare H-only (2,048 content coefficients) with H+Q (64 additional position-dependent coefficients). H/Q are recovered coordinates of one exposed frozen model, not pure inventories of objects or measurements of physical arrangement. Hold an entire component out at a time; fit on the other components' 42, 108 or 120 contrasts. The largest test component contains 93 contrasts, 69% of edge weight. No test observations set scaling or penalties.

Both models have no intercept and use training-only block RMS scaling. The H and Q blocks receive equal total training energy, a fixed design choice. Ridge models are matched at five fractions of the smaller training numerical rank: 10%, 25%, 50%, 75% and 90%. Alpha is solved from training singular values, without looking at outcomes. At each capacity, H+Q reallocates model capacity; it is not an unrestricted nested augmentation of a fixed H fit. Matched effective degrees of freedom do not guarantee matched target-relevant complexity. The saved fits report Q's share of the shrinkage-weighted coefficient subspace.

Targets are the saved native FP64 four-view means of DINOv3-7B, AIM and V-JEPA2, without local PCA or target normalization. H/Q originate in a DINOv3 ViT-L regional SAE model: DINOv3-7B is a different backbone in the same family, while AIM and V-JEPA2 are cross-family comparisons. Encoders have separate squared-error losses; no cross-encoder score is pooled. Within an encoder, coordinates with larger variance contribute more to squared error.

There are exactly 60 fits: two models, two directions, three held-out components and five capacities. Every setting is reported. Positive relative error reduction means H+Q beats H; positive skill means a model beats predicting zero difference. Ratios use sums of losses, not averages of edgewise ratios. A nonpositive H skill flags failed baseline transfer but does not remove that cell. Component-equal, per-type, omitted-component and panel/development-excluded summaries reuse the same losses, with no further fitting.

## Scope and checks

The protocol was frozen before reading feature arrays for this extension. Fable supplied a methods opinion; it has not independently replayed the new calculation. The coordinator rejected Fable's proposed supported-cell-only headline average to avoid selecting results by observed performance. Author-generated checks cover sign reversal, isolation of fitting from test data, effective-complexity matching and a known configuration-only predictive signal. The coordinator reviewed the source before the one authorized run and checks saved losses against summaries afterward.

This is descriptive evidence from a retrospectively selected, single-provider cohort with three creator/type-confounded components and incomplete camera/heading controls. The H/Q model has already seen capture-fit photographs; excluding a component from the new prediction fit does not undo that exposure. Stored quantization remains input error. No result certifies an ideal full-precision effect, conditional independence, causal arrangement, perception, national generalization or transfer to an independent acquisition campaign. A negative result is limited by the small training populations, linear predictor and fixed block weighting; it cannot establish absence of useful configuration information.

[Protocol](task4_incremental_prediction_protocol_20261229.json). The output checkpoint below records exact evidence, resource use and review status. No further capacities, weighting changes, retries or automatic successor are authorized in this unit.

## Cost, departures and stopping point

The numerical command took **1.26 seconds**, with 1.21 seconds measured in the calculation, about 1.25 CPU seconds including startup, **197.4 MB peak RSS** and **76.18 MB bound input reads**. The shared memory gate plus command took 92.06 seconds. The 60 fits and 4,050 per-edge records were produced once; there was no retry. Report/figure generation only consumed saved result summaries. Fable's methods consultation took 96.01 seconds and reported a $0.432354 CLI list-price estimate, not measured account credits. Sol and coordinator credit usage is unavailable.

**Resource-enforcement departure:** the RSS watchdog followed the launch process group, but GNU timeout placed the numerical child in another group. Thus its 5.77 MB sample is not job RSS and did not enforce the intended child memory cap. GNU time and the child both measured 197,419,008 bytes, below the 2 GiB cap. CPU/time limits and explicit single-thread environment were applied; actual measured resource use stayed within all caps. The evidence preserves this defect rather than silently calling the wrapper compliant. No rerun was made.

The coordinator reconciled all 30 pooled cells against retained losses (120 sum/skill checks), checked all 60 effective-complexity values, checked unchanged source/protocol hashes and visually inspected the figure. Those are output-consistency checks, not independent numerical validation. The accepted earlier Step 4 remains in RESULTS; this new extension remains a descriptive, unreviewed checkpoint. [Execution checkpoint](qualification_task4_incremental_prediction_checkpoint_20261229.json).

**Stop here.** No automatic independent replay, new model, Step 5 run or heartbeat restart. If selected next, one independent review can check this new numerical path; Step 5 still requires a finite admissible target/exposure design before an empirical comparison.
