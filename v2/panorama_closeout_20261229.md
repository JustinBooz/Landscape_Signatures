# Panorama closeout within Steps 4–5

**Status: bounded package complete, with explicitly incomplete/unrun arms, 29 December 2026.** This is a finite measurement-qualification package in the [overall landscape-signatures roadmap](qualification_execution_20261223.md#programme-position-working-within-steps-45-user-clarification-29-december). Its endpoint is evidence about the reliability of the panorama comparisons, implications for configuration beyond content (Step 4), and a specific admission decision for the continuous/discrete prediction comparison (Step 5). It does not finish the national five-family programme.

## Selected work and limits

1. Outcome-blind review of all 320 complete retained panoramas. Freeze exterior/tunnel/interior/corruption/coverage criteria before review, hide effects and quartet mappings from the reviewer, preserve every original and the original 80-quartet result. Apply a clearly labeled post-hoc sensitivity requiring all four frames in a quartet to be clear exterior. Ordinary nadir/vehicle/blur artifacts are flags, not automatic exclusions; resolution is not an exclusion. Maximum 90 minutes review.
2. One isolated frozen visual-loader attempt for the existing 48-capture heading panel. Maximum 45 minutes active engineering, 600 seconds cumulative GPU canary/panel, and 600 seconds CPU scoring. Existing RTX 4090 lock, 64 GiB available-memory gate, 40 GiB disk floor and live services preserved. No dependency installation, model substitution, training or new cohort. Missing parity is disclosed; depth/graph projection remains unqualified. A new failure stops the arm.
3. Consolidate the already reviewed dense measurements, QC sensitivity and available other-family measurements. One focused Fable scientific review with compact inputs and actual image examples. No duplicate full numerical replay. Report every measured/inconclusive/unrun arm and the next numbered scientific decision, then stop this package.

Evidence directory: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/`.

The protocol, blinded 320-frame display manifest, randomized contact sheets and protected mapping are retained there. Existing [whole-frame and heading results](panorama_heading_results_20261229.md) remain unchanged. The new measured results and scoped review are recorded below. Automation remains paused.

## Complete-image eligibility audit

An outcome-blind Sol reviewer inspected all **320 whole panoramas** on 40 randomized full-frame contact sheets, without descriptor scores, quartet assignments or scientific-result documents. The reviewer individually opened the three potentially ambiguous bridge/underpass cases; the coordinator also inspected two of them. **320 clear exterior, zero excluded, zero ambiguous.** All 80 frozen quartets survive the declared all-four-frames rule, so the clean-subset result equals the original result exactly. Twelve encoder/mode aggregate checks reconcile with the previously reviewed statistics. This adds visual eligibility evidence, not a new independent sample or a stronger significance claim.

The review is model visual inspection, not human ground truth or pixel-level certification. Provider nadir blur/stitching is common; conspicuous smudges, privacy blur and vehicle/glare artifacts were recorded nonexhaustively. No resolution, weather or scenery-quality exclusions were made. All source images and original outcomes are preserved. The post-hoc audit cannot remove acquisition/campaign confounding. The two independently inspected examples contain substantial provider-smeared nadir rows; one has the sun at the seam and a year-bearing provider overlay. Uniform raster treatment is not solid-angle weighting, so polar rows are overrepresented relative to spherical area. Effects of these features on the descriptors have not been isolated.

[Per-image labels](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/visual_qc/review_labels.json) · [Coverage and limitations](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/visual_qc/review_receipt.json) · [Bound QC sensitivity](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/qc_sensitivity.json)

[Summary figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/panorama_closeout.png) · [Vector figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/panorama_closeout.pdf)

## Dense whole-panorama evidence retained from the checked checkpoint

All 80 frozen quartets / 320 Google captures were scored with complete 2:1 inputs and matched resolution within each quartet. A quartet compares two places at two recorded visits. There are 39 local proximity components, with at most seven quartets in one component; these are not established independent acquisition campaigns. Seven quartets repeat in the same calendar month; 39 have both repeat-position offsets at most 3 m. All meet the 10 m maximum. Three Apple quartets remain unrun because the retained faces omit zenith/nadir, not because of resolution.

The cross-visit statistic asks whether the difference between two places points in a similar descriptor direction at both visits. C/D is an alignment ratio, not explained variance, classification accuracy or a population reliability coefficient. A common visit-wide appearance shift can leave such contrasts positive while moving each individual place far from its earlier observation.

| Encoder | Positive place contrasts | Sum C / sum D | Equal local-component weighting | Omit largest local component | Same-place / different-place squared distance |
|---|---:|---:|---:|---:|---:|
| dino | 79/80 | 0.5521 | 0.5645 | 0.5432 | 0.584 |
| aim | 65/80 | 0.2365 | 0.2031 | 0.2217 | 2.915 |
| vjepa2 | 74/80 | 0.4006 | 0.3821 | 0.3866 | 1.664 |

DINO has the clearest descriptive support in this whole-panorama measurement. Its 0.584 same-place/different-place distance ratio is a ratio of means, not evidence of per-place identification. AIM and V-JEPA2 also have positive contrast alignment, but their mean same-place cross-visit distances exceed their different-place within-visit distances. That limits an absolute place-fingerprint claim; it does not algebraically negate recurrence of relative differences. No cross-encoder distance magnitudes are treated as commensurate.

### Known heading changes

The first 12 lexical quartets supply a fixed 48-capture panel. After averaging eight seam positions, the mean same-image change caused by three additional offsets is the following percentage of observed between-place squared distance on that same panel. These are descriptive scale comparisons, not the percentage of actual repeat variation caused by heading.

| Encoder | 4.82° offset | 12.86° offset | 22.5° offset |
|---|---:|---:|---:|
| DINOv3-7B | 1.14% | 0.24% | 1.48% |
| AIM-7B | 47.92% | 69.57% | 17.99% |
| V-JEPA2 | 0.69% | 0.13% | 0.88% |

The pooled DINO and V-JEPA2 responses are small relative to between-place distances at these tested offsets; this does not prove invariance at arbitrary yaw, pitch/roll or projection changes. Responses are non-monotonic: the plotted lines connect measured points and do not justify interpolation to other angles. AIM remains materially seam-sensitive. These are three encoders within the dense family, not three of the five representation families. The image-registration pilot found only two coarse candidates in 24 pairs and no fully aligned quartet; it was not used to align repeat outcomes. The old directional harvest interpretations remain withdrawn.

## Additional-family heading measurements

The frozen visual-only loader completed **48 captures × 5 seam positions** at full 1056 × 528 input, retaining the genuine ViT-L/DINO.txt tower, Biel sparse dictionary and true layers 6/12/18/24. The canary checked the exact rectangular input, 33 × 66 native patch grid, frozen direct visual-forward decomposition, attention-hook equivalence and finite arrays. The old complete teacher loader could not supply an end-to-end numerical parity reference because its unused depth dependency fails before inference; that limitation is retained. The successful route omits depth loading rather than substituting a visual model.

| Seam shift | Degrees | Median global visual cosine | Median aggregated Biel atom cosine | Atom cosine range |
|---|---:|---:|---:|---|
| 38 pixels | 12.955° | 0.9925 | 0.9932 | 0.9433–0.9973 |
| 132 pixels | 45.000° | 0.9867 | 0.9868 | 0.9317–0.9967 |
| 264 pixels | 90.000° | 0.9785 | 0.9812 | 0.9005–0.9921 |
| 528 pixels | 180.000° | 0.9817 | 0.9874 | 0.9413–0.9951 |

These are within-image cosine similarities, not reliability percentages or between-place discrimination. A high cosine can coexist with a substantial change relative to small differences between different images. The aggregate atom statistic discards location; it does not certify localized atom stability. No pass threshold, scene semantics or arbitrary-rotation invariance follows.

At 180°, the native grid can be transported exactly by 33 columns. Comparing corresponding positions after this known permutation is distinct from comparing the same raster columns. In this 1056-pixel, patch-16 experiment, 38/132/264 pixels are 2.375/8.25/16.5 patches: yaw/seam position and patch phase vary together. Only the tested 528-pixel shift is patch-aligned. The other shifts do not receive an exact map-transport claim, and their non-monotonic responses are not an angular dose-response curve.

| True layer | Patch-token cosine: transported / same raster position | Patch-attention mass cosine: transported / same raster position | Transported attention range |
|---|---:|---:|---|
| 6 | 0.7381 / 0.7526 | 0.9888 / 0.9653 | 0.9859–0.9918 |
| 12 | 0.7980 / 0.8026 | 0.9870 / 0.8998 | 0.9804–0.9915 |
| 18 | 0.7623 / 0.7803 | 0.9613 / 0.8588 | 0.9422–0.9681 |
| 24 | 0.8055 / 0.7928 | 0.9282 / 0.7040 | 0.3886–0.9564 |

Transport raises the reported median patch-attention cosine at all four layers, but token-level results are mixed and late attention contains a weak tail. For the DINO.txt head’s 1,024-dimensional patch descriptors the transported/same-position median is 0.8312/0.7728. Here the source term “aligned” means the text-aligned feature representation, not image registration. These head outputs differ from the backbone’s layer-24 tokens, explaining the different layer-24 row. This supports measuring attention in corresponding image coordinates; it does not establish that every capture improves, that the model is equivariant, or that attention measures causal landscape importance. Absolute attention cosine levels have no between-image baseline here. Shared sky/ground banding and provider nadir smear could contribute; their contribution has not been measured. Class-query attention diagnostics and all individual rows are retained in the output. The legacy Biel horizontally paired grid has no exact transport claim at this shift.

### Explicit incomplete arms

The frozen national content/configuration scorer was stopped after **3/48 captures (15/240 roll rows)** because the observed pace would not fit the selected ten-minute CPU allowance. Its 5.61 MB partial output is preserved, but no H/Q heading result or full-population mask distribution is reported. A rough 25–40-minute full-score forecast appears in the stop receipt; it is an extrapolation, not a measured complete-operation cost. Finishing this same scoring task would reuse the saved vision outputs and require no further panorama harvesting or GPU inference, but would need a separately selected allowance.

| Representation family | Status in this panorama closeout |
|---|---|
| Dense encoders | Full repeat cohort and fixed heading panel measured; all three encoders reported. |
| Sparse atoms | Biel aggregate heading response measured on 48 captures; localized transport and full national masked-atom comparison unrun. |
| Ordered content/configuration | National scoring incomplete; full H/Q heading comparison unrun. |
| Attention / true intermediate layers | Within-image heading and exact 180° native-coordinate transport measured on 48 captures. No cross-visit replication of this family claimed. |
| Spatial relationships / graphs | Unrun: depth/graph geometry has not been qualified for the full equirectangular projection. |

[Full new visual measurements](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/visual_only_analysis.json) · [GPU attempt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/attempt_receipt.json) · [Stopped national scoring](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/national_score_stop.json)

## Implications for the overall Steps 4–5 programme

**Step 4: retain descriptive findings, limit the claim.** The earlier 135-contrast configuration calculation and the current 80-quartet whole-panorama measurement use different populations and instruments; do not pool them. Earlier residual configuration recurred after a particular linear adjustment for measured content. The equal-complexity prediction extension gave mixed gains and remains numerically unreviewed. The H/Q configuration instrument itself has no completed heading qualification: only 3/48 captures were scored and no H/Q comparison is reported. The measured token discrepancies after exact coordinate transport demonstrate non-equivariance in this test, consistent with position/seam-context dependence; they do not apportion its causes. Whole-panorama heading diagnostics can qualify an instrument, but cannot establish content-independent information, causal arrangement or human perception. A configuration coordinate can legitimately respond when an object moves to another panorama column. Known coordinate transport must be distinguished from a change in scene content; unaligned Q vectors are not world-aligned landscape maps.

**Step 5: primary independent M0–M4 comparison remains unrun; retain the existing development result.** The five-model question predicts held-out visual profiles from geographic information, comparing national mean, official-type effects, learned discrete regions, a continuous field, and field plus type effects. The existing 111-fit development calculation already shows a capacity-dependent crossover rather than a consistent continuous advantage. The current selected, single-provider panorama panel does not supply a frozen national target population, acquisition-controlled nested spatial folds or qualified target-fit exposure. We therefore do not admit another geographic model fit on this panel or relabel the development curves as independent validation.

The next numbered scientific task is a bounded **Step 5 target-and-fold decision**, using existing national observation/encoder manifests: name the common native target support, training/evaluation exposure, geographic buffers and acquisition covariates; then return one executable existing-data M0–M4 design with measured resource bounds, or close its primary arm as unrun with the exact missing inputs. No new panorama harvest, target-model fitting, grid expansion or general framework is part of that decision. It is not launched by this closeout. The broader roadmap then carries eligible evidence to encoder/provider replication, city five-family comparisons and costed national family/scale batches.

## Review, measured costs and stopping point

The coordinator independently reconstructed the new cosine calculations from all 48 saved feature files without importing the producer’s functions: **2,424 checks passed**, maximum absolute discrepancy **2.22 × 10⁻¹⁶**. All 78 native-transport summary checks also agree exactly. This checks the changed numerical path only; the earlier dense-encoder replays were reused. An initial checker stopped on a missing convenience field before reading features; only its path lookup was repaired. A plotting selector was corrected before publication. Neither changed scientific outputs.

Actual **Claude Fable 5.2**, session `4a9c9034-308a-4e6a-b026-a98b3d3008af`, reviewed the draft and two full-frame bridge/underpass examples in **53.04 seconds**, reporting **$0.58969 list-price usage** (not measured account credits). It found no methodological blocker to the finite descriptive claims and requested five wording clarifications, incorporated here: final status, patch-phase limits, explicit pooled-response scope, head-versus-layer descriptors, and the missing H/Q qualification/baseline limits. Fable did not replay arithmetic or inspect all 320 images. Its proposed explanations involving nadir/latitude banding are retained as possibilities, not measured causal contributions. [Review and coordinator disposition](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/closeout/fable_review/disposition.json).

| Operation | Measured cost / limit |
|---|---|
| GPU canary plus fixed visual panel | 61.83 s whole attempt, including gate/canary/panel; full panel process 50.27 s. 2.31 GB peak CUDA allocation, 6.00 GiB process peak RSS. One pinned RTX 4090; 600 s cap. |
| Frozen national score | Stopped after 3 captures / 15 rolls. A live observation recorded at least 143 s; exact whole-stage wall was not instrumented. No complete-run cost is claimed. |
| Complete visual-only summary | 9.91 s, approximately 152.5 MiB peak RSS. |
| Independent new numerical checks | 15.26 s, approximately 214.5 MiB peak RSS, 4.43 GB logical feature reads; no model inference. |
| New family evidence retained | Approximately 4.81 GB including canary, full-panel features and partial scores; original measurements preserved. |
| Visual review and model usage | All 320 frames inspected by the blinded Sol worker; exact Sol/coordinator credit usage and total review wall are unavailable. Fable usage is reported separately above. |

The package is closed at its stated finite endpoint. No additional harvest, model redesign, alignment repair, scoring retry, national job or heartbeat was launched. Step 4 still has a specific unmeasured H/Q heading arm; Step 5 still needs its independent target-and-fold decision. These statuses prevent the panorama subtask from absorbing the overall national five-family programme.
