# Task 6: do within-type area differences recur across image providers?

30 December 2026. **Complete at descriptive, area-level scope, with independently checked arithmetic.** This is the selected next roadmap task after the [Step 5 construct correction](task5_construct_relevance_20261230.md).

**Apple and Google observations reproduce a common component of the visual differences among the same areas within official landscape types.** The result is positive in DINOv3, AIM and V-JEPA2, and persists in the fixed comparison within 20 km blocks. This supplies evidence for recurring visual differentiation within types across two source pools. It does not identify what the differences mean, isolate configuration, or establish human perception of them.

## What was compared

The outcome-blind selection required the same 1 km cell × type, the same recorded season, and at least 20 Apple and 20 Google captures. All three encoders use exactly the same capture support. Saved FP64 vector sums recover each provider's native mean descriptor; no native bank was reread and no images were acquired or encoded. These are existing fit-track territories, not untouched validation geography.

There are 1,062 selected areas and 23 represented types. Each selected cell contributes exactly one type/season row. Five rows belong to singleton type/season groups, leaving **1,057 areas, 20 types, 30,636 Apple captures and 30,413 Google captures** in the primary calculation. Singleton groups cannot supply within-group variation and remain listed. These are captured-area summaries, not a Swiss landscape-area probability sample.

For each source separately, subtract its mean descriptor within each type and season. Compare the remaining Apple and Google differences across the matched areas. The coefficient is

`R = sum(dot(Apple deviation, Google deviation)) / sqrt(sum(Apple deviation²) × sum(Google deviation²))`.

It ranges from −1 to +1: zero denotes no net alignment, and positive values indicate a shared pattern of deviations. It is **not** a percentage of variance, proportion of places validated, noise ceiling or probability. It gives equal row weights in the sums, but larger vector deviations contribute more; it is not the average of per-area cosine similarities. Nor does agreement across encoder-specific tests imply identical latent axes or equal measurement scales.

The fixed local comparison subtracts source-specific means within type × season × 20 km block. It retains **1,014 areas in 141 groups**, with 29,456 Apple and 29,263 Google captures, excluding 48 singleton rows. It asks whether agreement also remains among areas within those broader local contexts. Its support differs from the primary calculation, so the change in coefficient is not a pure scale effect.

## Results

| Encoder | Within type/season, 1,057 areas | Also within 20 km blocks, 1,014 areas |
|---|---:|---:|
| DINOv3-7B | 0.6686 | 0.6449 |
| AIM-7B | 0.3550 | 0.3717 |
| V-JEPA2 | 0.2769 | 0.2961 |

[Figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task6_provider_recurrence_20261230/provider_recurrence.png).

Each scope also permutes whole Google descriptors among areas within its own matching groups, using 199 frozen permutations and identical indices across encoders. All observed coefficients exceed all corresponding shuffled values. The reference ranges are:

| Encoder | Primary shuffled minimum to maximum | Local shuffled minimum to maximum |
|---|---:|---:|
| DINOv3-7B | −0.0251 to 0.0264 | −0.0455 to 0.0479 |
| AIM-7B | −0.0336 to 0.0384 | −0.0400 to 0.0454 |
| V-JEPA2 | −0.0204 to 0.0191 | −0.0273 to 0.0314 |

These are descriptive shuffled references. They are not confidence intervals or a calibrated significance test: geographic and acquisition dependence remain. No capacity, threshold or permutation rule was changed after reading effects.

## Why this advances the question, and where it stops

Step 5 asked geographic predictors to reconstruct mean visual descriptors. Here, the measured within-type visual differences themselves are compared across two distinct acquisition sources in matching areas. Removing source-specific type/season averages means the result is not just a shared category mean or one constant provider offset. Agreement after the local centering also cannot be attributed solely to source-specific averages for those type/season/block groups.

This is a necessary measurement-consistency result for treating within-type visual structure seriously. It does not establish landscape meaning. Source resolution, headings, sampled street segments, image density, camera support, years and campaigns are not matched. A 1 km area is not a repeat observation at the same point, and the coefficients do not repair or supersede the panorama orientation findings. Geographic variation in acquisition or route selection may still contribute to the shared differences. Group centering removes mean offsets only. No claim of independent campaigns, causal landscape signal, individual-place reliability or perception follows.

The comparison covers Apple versus Google and three encoders **within the dense representation family**. Other provider pairs, sparse atoms, configuration coefficients, layers/attention and spatial graphs are not tested here. This is conceptual replication of within-type geographical differentiation; it does not replicate Task 1's projected variance percentage or complete the national five-family programme.

## Evidence, checks and cost

The [protocol](task6_provider_recurrence_protocol_20261230.json) and relevance correction were committed and pushed at `0acda6c` before scientific values were read. Sol Medium implemented one finite run, following coordinator source review and a generated-data arithmetic check. The workstation's registered memory queue admitted the job with service headroom. Actual compute took **21.72 seconds**, peak process RSS **560 MiB**, with **1.37 GB physical reads**. About **169 MB** of reusable selected means and results are retained. The queue's startup checks are additional waiting time, not analysis compute.

The coordinator independently reproduced all six observed coefficients using streaming multivariate covariance updates rather than the producer's centered-array reductions. Eighteen selected original saved-stratum means matched exactly; three of 199 shuffle coefficients were reproduced for each encoder/scope; all permutation group memberships were checked. Maximum coefficient discrepancy across the 24 arithmetic checks was **4.44×10⁻¹⁶**. The check took 0.79 seconds and peaked at 1.65 GiB RSS. This is bounded independent verification, not a second complete run or an image-geometry audit. Actual Claude Fable reviewed the preceding Step 5 construct mismatch and suggested source-crossed recurrence; it did not inspect or certify these new numerical results.

[Machine-readable results and all shuffles](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task6_provider_recurrence_20261230/summary.json) · [Independent checks](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task6_provider_recurrence_20261230/independent_check.json) · [Checkpoint](qualification_task6_provider_recurrence_checkpoint_20261230.json).

The selected Task 6 package is closed. No worker or unattended successor remains running; the heartbeat remains paused. The numbered roadmap and remaining five-family tasks retain their identities.
