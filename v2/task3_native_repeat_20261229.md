# Step 3: do visual differences between places persist across visits?

**Status: accepted at descriptive scope after Claude Fable’s independent numerical review.**

Local visual differences show positive average recurrence across recorded visits in all three frozen native encoders. This is evidence for persistent visual differentiation **within the selected mapped types**, beyond the particular photograph at one visit. It supports the place-linked part of the landscape-signature argument at this cohort’s scope. It does not establish national representativeness, landscape meaning independent of capture characteristics, or a choice between continuous gradients and discrete classes.

## Measured result

The fixed comparison uses **135 disjoint pairs of places**, involving 270 participating places and 540 visits. The full retained roster has 335 places / 670 visits / 2,680 common view images; unmatched places are retained and can supply within-stratum shuffle donors. Each visit is the FP64 mean of its four stored view descriptors.

| Encoder | Observed repeat alignment | Shuffled median | Shuffled central 95% empirical range |
|---|---:|---:|---:|
| DINOv3-7B | 0.4680 | -0.0031 | -0.0441 to 0.0442 |
| AIM-7B | 0.3714 | -0.0028 | -0.0608 to 0.0569 |
| V-JEPA2 | 0.4207 | -0.0041 | -0.0608 to 0.0494 |

**The shuffled ranges are descriptive, not confidence intervals or significance tests.** Each encoder has 199 supported shuffled ratios. The observed alignment is well above its shuffled range, but spatial exchangeability is not established.

For places i and j, C is the dot product of their A-visit difference and B-visit difference. D is half the sum of the squared lengths of those differences. The reported alignment is **sum(C) / sum(D)**. It is bounded by −1 and 1: positive values mean the differences tend to point in the same visual direction across visits; 1 would mean identical difference vectors throughout. It is neither percent variance explained nor a fraction of places proven repeatable. Equal contrast weights in the sums make this an energy-weighted alignment, not the mean of individual ratios.

![Observed repeat alignment and descriptive shuffled ranges](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229/pooled_alignment.png)

[Exportable figure (SVG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229/pooled_alignment.svg) · [Full effect/control table (CSV)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229/effect_control_table.csv)

## Within-type and acquisition sensitivity

| Official STL type ID | Contrasts | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| 14 | 10 | 0.5144 | 0.2247 | 0.3906 |
| 33 | 76 | 0.5303 | 0.3928 | 0.4593 |
| 34 | 47 | 0.3501 | 0.3561 | 0.3541 |
| 35 | 2 | 0.6537 | 0.5368 | 0.5564 |

All four represented types have positive summaries in all encoders. Type 35 has only two contrasts. Types 33 and 34 account for 123 of 135 contrasts; type 33 occurs only in the largest creator/component and type 14 only in the smallest. These are not independent estimates of a type effect.

| Fixed sensitivity | Contrasts | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| Remove development-panel contacts | 122 | 0.4603 | 0.3641 | 0.4022 |
| Remove dev-sample contacts | 130 | 0.4686 | 0.3675 | 0.4256 |
| Remove either exposure | 118 | 0.4606 | 0.3606 | 0.4079 |
| Strata with two participating places | 3 | 0.2592 | 0.2129 | 0.2213 |
| Strata with at least four participating places | 132 | 0.4723 | 0.3747 | 0.4246 |

These exclusions keep the original pairings; no replacements or rematching were performed. They are raw-only sensitivities: the primary shuffle pool includes development-exposed donors and is not relabelled exposure-free.

| Encoder | Three creator/component alignments, range | Leave-one-component-out range |
|---|---:|---:|
| DINOv3-7B | 0.2772–0.5228 | 0.3572–0.5219 |
| AIM-7B | 0.2518–0.4236 | 0.2666–0.4013 |
| V-JEPA2 | 0.2700–0.4788 | 0.3027–0.4628 |

Positive alignment remains in each component and after excluding any one component. There are only **three creator/components**, carrying 93, 27 and 15 contrasts; their effective count is about 1.90. These ranges describe sensitivity, not geographic uncertainty intervals.

## What was frozen and reviewed

The [Step 2 roster](task2_repeat_eligibility_20261229.md) requires distinct recorded acquisitions within 10 m, at least 365 days apart, the same creator and calendar month, matching type and relative view geometry, and permitted fit/train whole-dependence groups. Comparisons share the same ordered sequence pair and acquisition signatures. All protected evaluation partitions remain excluded. Most comparisons are about **100–130 m apart**: median 113.8 m; 75% are at or below 132.8 m. The permitted 100–1,000 m window is not uniform scale coverage.

Actual **Claude Fable 5.2** independently replayed Step 2’s metadata and selection with zero mismatches. Its [review checkpoint](qualification_task2_fable_review_checkpoint_20261229.json) records what was and was not checked. Before feature access, the [Step 3 protocol](task3_native_repeat_protocol_20261229.json) fixed the denominator threshold, all 199 shared PCG64 permutations, donor pool and Fable-requested exposure/small-stratum sensitivities. Source and protocol hashes were bound before the sole feature run.

The shuffle reassigns whole B panoramas within exact ordered sequence-pair/creator/type/camera/geometry strata, while the 135 comparison edges stay fixed. All 335 selected places are permuted; 311 belong to the 29 participating strata and can affect the statistic. The three one-contrast strata contain 3, 3 and 4 total places, with 6, 6 and 24 possible permutations. They therefore have broader donor pools than a two-place sign flip. Stratum cardinalities and actual mappings are retained.

The banks already store normalized **float16** descriptors. No further precision reduction, feature fitting, re-normalization, image extraction or GPU calculation occurred. Means and contrasts use FP64. Bank-specific indices were used; the same image UID has different row numbers in different encoder banks. Existing manifest/producer row-order evidence was bound with pre/post stats and small-file hashes. Raw mmap rows contain no embedded UID, so this is not a fresh full-bank lineage audit.

## Limits and stopping point

This is one provider’s selected panorama population, four participating types and three creators. Camera make/model is unknown throughout, so the known-hardware sensitivity is unavailable. Absolute geographic heading and pitch were not independently recovered; averaging retained panorama views does not prove arbitrary-yaw invariance. Recorded sequence intervals and temporal separation do not establish independent acquisition campaigns. Stable photographic geometry or other acquisition characteristics may contribute to the effect. Backbone pretraining exposure is not assumed absent.

The result strengthens a specific proposition: **some visual differences within official types recur at the same places across recorded visits, across three image encoders**. It does not by itself show which landscape elements produce those differences, that configuration adds information beyond content, that human observers perceive the same distinctions, or that all five representation families have national coverage.

Author checks covered input bindings, the disjoint comparison graph, arithmetic bounds, denominators, shared permutation mappings and output hashes. The coordinator reconciled retained C/D/E sums and inspected the figure. The separately requested **Claude Fable 5.2 review now independently reproduces selected-row means, all contrasts and all 199 shuffled controls: 92 checks passed, zero failed.** Means and C/D/E agree exactly; shuffled summaries differ by at most 2.8e-17. [Review checkpoint](qualification_task3_fable_review_checkpoint_20261229.json). The result is recorded in [RESULTS](RESULTS.md).

Fable notes that type 35 has only two contrasts and is only narrowly above its shuffled extremes; it must not be presented as independently separated from its control. The primary pooled claim is unchanged. The numerical replay took 2.33 s whole-command wall / 3.98 CPU s, read 112.34 MB including 52.83 MB selected feature rows, and peaked at 470 MB RSS. The entire review invocation took 190 s; the CLI estimated $1.821, not an account-credit measurement.

Step 3 and its requested numerical review are complete. The user has now selected the separate [Step 4 configuration calculation](task4_configuration_repeat_protocol_20261229.json). The heartbeat remains paused; no further successor is authorized.

## Resources and reproducibility

The numerical command took **2.57 s wall / 4.10 CPU s**, with 165 MB peak RSS. It read **52.83 MB of selected feature values** and produced **56.35 MB** of measured outputs including FP64 means, contrasts, permutation mappings, table and figure. These are logical feature/output bytes, not physical disk I/O. The OS reported approximately 312 MB of filesystem input, including mmap page traffic and startup. Script-body timing was 1.71 s and CPU usage 3.24 s; the complete command receipt provides startup-inclusive timing. Metadata preparation and final agent synthesis are separate.

The Fable review took 188 s including reasoning and tools; its CLI estimated $1.954, not a measured account-credit charge. Codex agent credit use is unavailable. No paid compute was launched. One earlier GO remained unexecuted while the figure/table writer was added; the prior preflight and superseding final GO are retained. Statistical definitions were unchanged and no feature values had been read.

[Execution checkpoint](qualification_task3_native_repeat_checkpoint_20261229.json) · [Completion receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229/completion.json) · [Complete launch receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229/launch_receipt.json) · [Source](../scripts/landscape_qualification/national/task3_native_repeat.py)
