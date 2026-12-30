# Step 9: minimum panorama augmentation results

30 December 2026. **The selected experiment is complete. Overlapping views reduce crop-grid sensitivity while retaining measured arrangement differences and positive average repeat-place contrasts.** This supports circumscribed augmentation of the existing measurements, rather than wholesale re-extraction or retraining. The relationship family remains unresolved because complete graph support is scarce. [Checkpoint](qualification_step9_augmentation_checkpoint_20261230.json).

![Crop sensitivity and retained contrast](figures/step9_augmentation_20261230.png)

[Vector figure](figures/step9_augmentation_20261230.svg). Descriptive results; no confidence intervals or independent validation claim.

## What changed and what was held fixed

All 48 previously exposed Google panoramas, in 12 two-place/two-date quartets and nine recorded local dependency components, were retained. We reused the existing 0°, 22.5° and 45° crop rings and extracted only the missing 67.5° ring: **384 additional views**, with four 90° crops per capture at each of the two matched panorama resolutions, 1024 × 512 and 512 × 256. No panoramas were collected, no backbone or dictionary was fitted, no original data were deleted, and the existing extraction precision and four-view processing context were preserved.

The two eight-view layouts combine rings 0°+45° and 22.5°+67.5°. Both have crop centers every 45° and differ by a 22.5° grid shift. Their four-view baseline averages the 0°→22.5° and 45°→67.5° comparisons equally. This is a fairer shift comparison than comparing the new result with the prior report's 45° contrast. The layouts are different renderings of the same source images, not independent observations.

Two registered candidates were measured:

1. **Positioned-field mean:** average the positioned moments of the two rings, then compute the invariant readout. In the complete common band, each direction has two view contexts and receives half weight from each. The native cells remain finite, crop-conditioned feature measurements; this is not a recovered continuous ground-truth field.
2. **Invariant-feature mean:** average the invariant feature representations using all cross-kernel terms. This is not an average of squared distances. It preserves a different set of cross terms from the first candidate.

Both retain elevation and relative angular arrangement while discarding arbitrary yaw origin. Matching nominal phase labels across separate captures does not align their physical world directions; neither method relies on that assumption. The scope remains the fixed horizontal band of approximately ±35.264°, not the entire sphere or arbitrary pitch/roll.

For each candidate and quartet, the reference is recomputed from both same-month between-place pairs and all four assignments of the two layouts: eight distances. Ratios divide equal-quartet mean crop-change squared distance by equal-quartet mean reference squared distance. They are **not noise fractions, explained variance, or a percentage of true place information**. The reference itself contains acquisition and crop effects.

## Main comparison and the information tradeoff

Primary unmasked band, 1024-pixel panorama width; every visual row uses all 12 quartets. K2 and K3 are the previously defined second- and third-order invariant configuration kernels, not old Q64 coefficients.

| Measurement | Four-view baseline | Eight-view positioned field | Eight-view invariant features | Between-place distance retained, positioned field | Repeat-place contrast retained, positioned field |
|---|---:|---:|---:|---:|---:|
| Dense content | 0.132 | 0.042 | 0.042 | 92% | 99% |
| Sparse content | 0.137 | 0.049 | 0.049 | 92% | 99% |
| Dense configuration K2 | 0.431 | 0.143 | 0.171 | 66% | 86% |
| Dense configuration K3 | 0.537 | 0.191 | 0.269 | 55% | 86% |
| Sparse configuration K2 | 0.464 | 0.182 | 0.217 | 62% | 84% |
| Sparse configuration K3 | 0.611 | 0.251 | 0.352 | 47% | 79% |

The first three numerical columns are crop-change/reference ratios. The final two compare raw eight-view and four-view quantities under their respective definitions. They are descriptive retention ratios, not estimates of retained true landscape information.

Averaging does reduce between-place configuration distances, so lower crop sensitivity alone would be insufficient. However, the descriptive repeat contrast falls less than the overall between-place distance, and the arrangement controls remain responsive. The positioned-field candidate has lower crop/reference ratios than the invariant-feature alternative in these listed configuration comparisons; the alternative retains somewhat more raw between-place variation. This is a development tradeoff, not a universally validated winner or a new post-result acceptance threshold.

At 512-pixel width, the positioned-field K2 ratios also fall: dense 0.439→0.132 and sparse 0.473→0.164. Both resolutions have complete visual support. The exterior and narrower-band sensitivities are computed and retained, but their raw rows were not independently replayed in this package; they are not the basis of the main conclusion.

## Does arrangement and repeat-place differentiation survive?

The positive arrangement control permutes the four face positions non-cyclically, using the fixed order [0, 2, 1, 3], while preserving the exact unmasked feature multiset. It covers the first quartet's four captures, both resolutions, both layouts and both candidates. All 192 field/candidate/control cases retain positive K2 and K3 differences; content differences remain at floating-point cancellation scale (maximum dense squared difference 8.9 × 10⁻¹⁶). Tiny attention kernel values must be judged on their own scale: the worker's initial count using an absolute 10⁻¹⁰ cutoff is not a valid attention-failure criterion. These are manipulated feature-field controls, not realistic landscape transformations or proof of semantic configuration meaning. Generated common-yaw and explicit feature-map kernel identities also pass.

The repeat contrast is

`C = (iA − jA) · (iB − jB)`.

The calculation uses the same representation on both visits. Its squared-distance form is one half of `d²(iA,jB) + d²(jA,iB) − d²(iA,iB) − d²(jA,jB)`. The grand contrast averages over layout assignments; it does not assume that two visits share a compass origin.

At 1024-pixel width with positioned-field averaging, dense and sparse content contrasts are positive in 12/12 quartets. Dense K2/K3 contrasts are positive in 12/12; sparse K2/K3 in 11/12. Their equal-quartet means remain positive. These counts describe the exposed, dependent panel. They neither establish an independent validation sample nor isolate configuration beyond content, provider, season or campaign. The K2/K3 feature maps differ in polynomial degree from content, so their ratios do not uniquely identify the source of sensitivity.

## Five-family decision table

| Family | Measured outcome | Decision at this handoff |
|---|---|---|
| Dense | Content crop/reference falls to 0.042; 99% of the descriptive repeat contrast and 92% of reference distance remain. | **Retain and augment.** Keep original values and positional fields; carry the eight-view candidate into a fixed repeat-place test. Global-only archives still cannot recover discarded within-face position. |
| Sparse atoms | Content ratio falls to 0.049 with the frozen dictionary; content retention is similar to dense. | **Retain dictionary and codes; augment selected views.** No evidence here requires retraining or wholesale replacement. |
| Configuration | Dense/sparse K2/K3 ratios improve; arrangement controls and positive average repeat contrasts remain, with a real reduction in between-place distances. | **Carry the positioned-field candidate forward provisionally; retain the invariant-feature alternative as a sensitivity.** This does not yet establish information beyond content or independent transfer. |
| Attention | At 1024 pixels, raw CLS K2 ratios fall from 0.163→0.036 at layer 12 and 0.247→0.043 at layer 18; raw K3 from 0.205→0.027 and 0.185→0.009. The conditional forms also improve. | **Retain as layer-specific measurements.** Positive average repeat contrasts coexist with mixed quartet signs; attention density is not semantic content or causal landscape importance. No cross-face attention is inferred. |
| Spatial relationships | Only 42/192 eight-view capture/layout conditions have complete graph support. Full matched comparisons cover no high-resolution quartet and one low-resolution quartet. | **Unresolved.** Preserve measured within-face relationships and missingness. Do not relax exclusions or infer absent edges. A support-aware graph protocol is needed before a broad place claim. |

The extra ring yielded 293 measured graph faces and 91 unavailable faces under the unchanged producer. The sole eligible low-resolution quartet's attention-weight relationship ratio is 0.153→0.117, but one exposed quartet cannot support a general family conclusion. Averaging within-face graph summaries does not recover configuration between different faces.

The regional dense arm is ViT-L with the frozen national sparse dictionary. This experiment does not newly extract regional DINOv3-7B, AIM or V-JEPA2 fields, certify all national caches, or replace the existing native-encoder analyses. Additional extraction is needed only where the retained granularity or view coverage cannot supply the intended measurement.

## Independent checks, execution and limitations

Actual Claude Fable, in the existing resumable session, authored an independent matrix-Gram checker without importing production calculation functions. It replayed all **4,320 primary unmasked rows**, including both resolutions, both candidates and all three comparisons: 146,880 core numerical checks passed, plus 34,560 norm checks. The first checker run had no numerical discrepancies but expected the earlier pair-distance schema; the coordinator made one targeted adapter change to read the richer `pair_terms` structure, retained the first receipt, and added a direct grand-contrast check. The two passes read a combined 1.515 GB under the original 2 GiB allowance. This is independent arithmetic verification, not independent population validation.

A separate coordinator implementation checked 20,520 graph aggregation/comparison/repeat values from the saved faces, reusing the unchanged prior face reader. Twelve new moment arrays at the 67.5° phase were checked with direct angular-basis and sparse accumulation calculations. All 7,200 compact aggregate values were checked against the saved row means. The earlier finite footprint quadrature approximation remains; no universal exact-integration claim is added.

Extraction took 173.21 seconds (174.21 seconds including process startup), with approximately 6.07 GiB peak RAM. It used the existing RTX 4090 through the existing GPU admission and shared memory gate; the gate/wrapper duration was 390.02 seconds. Preparation took 32.93 seconds. The corrected three-phase development screen took 376.72 seconds; the balanced visual analysis reported 128.46 seconds, excluding unmetered surrounding derivation/serialization where not covered by its timer. Graph aggregation took about 0.30 seconds. Two Fable numerical checker executions took 6.37 and 6.22 seconds. The evidence directory occupies approximately **1.20 GB**, including 765 MB for the added extraction. No GPU retry or source-data deletion occurred.

An initial CPU development attempt was stopped when pre-result source inspection found an incorrect reference/polarization expression. Its exact counters were lost; its roughly one-minute duration is an estimate and is not declared free. Corrected work and independent replay use the specified formula. The whole-file analysis source was not snapshotted before launch; later nonnumerical preflight/summary additions are disclosed in the execution receipt, which retains numerical-function hashes. Completed outputs are independently replayed. Fable's reported list-price estimate was USD 4.5692; actual account charges or credits are unknown. No user-set monetary cap was introduced.

## Programme implication and next manual decision

This completes the selected minimum-augmentation subtask of **Step 9**. Existing models, dictionaries and positioned measurements can support a more stable panorama description without national re-extraction. It does not complete the national five-family programme.

For an archive that currently has only four 90° views per panorama, using one eight-view description would require **four additional views per eligible panorama**, while reusing the original four. The extra shifted layout used here is a qualification control, not an automatic requirement to retain sixteen views everywhere. This pilot does not measure national throughput for all backbones or supply missing national attention/relationship banks.

The next scientific task should freeze the selected candidate and test whether within-type place differences and configuration beyond content reproduce across a broader, geographically separated repeat population, with provider/acquisition controls. The current exposed panel must not be reused as independent confirmation. Spatial-relationship support remains a separately explicit limitation. No collection, national run, new model training, automatic successor or heartbeat restart is launched by this report.

Durable evidence: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_augmentation_20261230/`. The checkpoint binds the protocol, code, raw outputs, reviews and cost receipts.
