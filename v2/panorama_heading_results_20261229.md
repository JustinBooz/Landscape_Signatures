# Whole-panorama heading and alignment checkpoint

29 December 2026. This is the separately versioned measurement requested after the [directional repeat interpretation was withdrawn](panorama_repeat_orientation_withdrawal_20261229.md). Original imagery and earlier numerical records remain intact. The question is whether changing the coordinate origin of a complete panorama changes its measured description, and whether image correspondences can recover relative yaw without trusting heading metadata.

## Fixed design and scope

The complete retained Google cohort contains 320 captures in 80 four-capture comparisons: two places, each photographed on two visits. Each comparison retains matched source resolution; 69 comparisons use 1024-pixel-wide source panoramas and 11 use 1664-pixel-wide sources. All repeat-position offsets are at most 10 m. The frozen exterior/protected-area/corruption exclusions precede this experiment. This is not a new visual audit of all captures or proof of perfect tunnel exclusion. Apple has only four lateral faces in the retained batch, so its three comparisons are unrun here; missing sphere content was not fabricated.

DINOv3-7B, AIM-7B and V-JEPA2 each receive the complete 2:1 panorama at 448 × 224, with no center crop, padding or geometric stretching. This is a new panoramic input domain, not presumed equivalent to the original perspective-image corpus. Every capture is scored at eight seam positions, 45° apart. These are comparisons within the dense family, not three separate representation families.

Before inspecting effects, the first 12 quartet IDs in lexical order were fixed as a 48-capture heading panel. Three further eight-position grids are offset by 6, 16 and 28 pixels, corresponding to 4.8214°, 12.8571° and 22.5°. The roll occurs after resizing: each changed input contains exactly the same RGB pixels, with only their circular horizontal position changed. Every offset is reported. This measures yaw/seam and patch-phase response, not pitch, roll or projection validity. The panel is not a probability sample of Switzerland.

The direct descriptor distance is squared Euclidean distance after unit normalization. The eight-seam descriptor averages the eight unit vectors and normalizes the result. Distances are also divided by the mean observed between-place distance on the identical panel, using unpooled denominators for unpooled descriptors and pooled denominators for pooled descriptors. Those denominators include acquisition variation. These ratios are not fractions of real repeat variation caused by heading and are not explained-variance estimates.

## Measured heading response

**Whole-frame input alone is not heading-invariant.** Across the three preselected between-grid shifts, eight-seam pooling reduces the observed same-image sensitivity substantially for DINOv3 and V-JEPA2. AIM remains sensitive enough that it is not treated as a heading-robust confirmation in this panoramic instrument. No encoder is omitted from reporting.

Mean heading-induced squared distance as a percentage of observed between-place squared distance on the same 48 captures:

| Encoder | Single seam, 22.5° shift | Eight-seam mean, 4.82° offset | Eight-seam mean, 12.86° offset | Eight-seam mean, 22.5° offset |
|---|---:|---:|---:|---:|
| DINOv3-7B | 6.86% | 1.14% | 0.24% | 1.48% |
| AIM-7B | 208.03% | 47.92% | 69.57% | 17.99% |
| V-JEPA2 | 6.12% | 0.69% | 0.13% | 0.88% |

These are ratios of mean squared distances, not percentages of photographs or causal variance. The normalizing between-place distance differs appropriately between the single-seam and pooled descriptions. The raw AIM mean is skewed by a small number of large responses; all per-capture values, medians, 95th percentiles and maxima are retained. Its absolute squared distances are small, as are its between-place distances; small absolute values therefore do not establish robustness.

The pooled panel’s observed distance denominators are also retained explicitly:

| Encoder | Different place, same visit (mean squared distance) | Same place, different visit (mean squared distance) |
|---|---:|---:|
| DINOv3-7B | 0.45425711 | 0.27651809 |
| AIM-7B | 0.00015929773 | 0.00038262812 |
| V-JEPA2 | 0.038455361 | 0.046419469 |

For AIM and V-JEPA2 on this panel, between-visit change at the same place exceeds the selected between-place difference. Consequently, low same-image heading sensitivity does not establish that repeated visits are closer than different places. Positive cross-visit difference alignment asks a different question and does not remove that limitation.

The fixed-panel repeat contrast C/D across all four pooled grid origins ranges from 0.5618 to 0.5670 for DINOv3, 0.5159 to 0.5177 for V-JEPA2, and 0.1370 to 0.3728 for AIM. This diagnoses grid-origin dependence; it is not a new independent replication. Original-grid comparisons between alternating four-seam means also changed the contrast sign in 0/80 DINO, 2/80 V-JEPA2 and 13/80 AIM quartets.

At 448 pixels, a 16-pixel shift is patch-aligned for DINO/V-JEPA2 but not AIM; a 28-pixel shift is patch-aligned for AIM but not DINO/V-JEPA2. The offset pattern therefore mixes seam/context response and patch-grid phase. Eight-seam averaging is exactly unchanged by a permutation of its own sampled angles, but these off-grid results do not prove arbitrary continuous-yaw invariance.

All 4,608 raw and 432 pooled per-capture distance rows, 105 summaries and 12 pooled repeat diagnostics passed a separately implemented replay: 10,641 checks, maximum absolute error 1.13 × 10⁻¹². Actual model input/weight bindings were also checked. The plotting source and every underlying offset remain available in `heading_panel/`.

## Whole-cohort descriptive repeat measurement

For each comparison, C is the cross-visit dot product of the two place-difference vectors; D is their mean squared length. The table reports sum(C)/sum(D), not a percentage of landscape variance. All values use the eight-seam mean.

| Encoder | Comparisons | Positive C | C/D | Equal dependency-group weighting | Largest group omitted |
|---|---:|---:|---:|---:|---:|
| DINOv3-7B | 80 | 79 | 0.5521 | 0.5645 | 0.5432 |
| AIM-7B | 80 | 65 | 0.2365 | 0.2031 | 0.2217 |
| V-JEPA2 | 80 | 74 | 0.4006 | 0.3821 | 0.3866 |

This is positive descriptive recurrence of differences among selected photographed places. Provider, campaign, season, camera support, source resolution, density, perspective-domain transfer and shared geographic dependence still limit interpretation. Matching resolution removes one mismatch; it does not equalize acquisition quality. The same-month subset contains only seven comparisons. Retain the frozen subset results as sensitivities, not an independent validation population. AIM’s heading sensitivity remains part of the finding. These values do not reinstate the earlier directional claims or certify landscape meaning.

## Image-based alignment

A fixed CPU SIFT/circular-translation pilot evaluated the 24 repeat pairs from that panel, independently of representation scores and metadata headings. Two pairs met its candidate support rules; 22 had insufficient support. No quartet had both of its repeat pairs supported. The two candidates suggest roughly a half-turn and a near-zero relative yaw, respectively. Root and Claude Fable inspected both correspondence/before-after figures. Near-field parallax remains; the numerical angles are not calibrated precision estimates.

Known shifted copies recovered the imposed shifts, which checks the implementation's sign and circular geometry. It does not establish accuracy on different visits. The pilot's different-place diagnostic is not a calibrated false-positive population. Duplicate feature locations and support concentrated in adjacent image bins can overstate coverage; these limitations are recorded with the review. **No estimated alignment was applied to the repeat statistics.** A stronger registration method might recover other pairs; these failures do not establish impossibility.

## Other representation families

A separate fixed panel uses the same 48 captures and five full-frame seam positions at 1056 × 528. The frozen rectangular ViT-L/DINO.txt route, genuine sparse dictionaries, national content/configuration transformation, attention, and true intermediate layers are reused. A 180° rotation corresponds exactly to 33 columns of the native 33 × 66 patch grid, allowing spatially corresponding maps to be compared. Fractional patch shifts and the legacy horizontally paired Biel grid do not have that exact permutation. Operational masks and unsupported outputs are preserved and reported.

**Execution status: built, no family measurements obtained.** The four-image canary stopped before inference because `ftfy` was absent in `baukultur_vpr`. One narrow repair exposed only bound local pure-Python `ftfy`/`wcwidth` packages, leaving the environment unchanged. The one permitted retry then stopped at missing `utils3d` in the shared loader’s unused MoGe branch. No further repair or full batch was launched. Sparse atoms, content/configuration, attention and true-layer heading responses are therefore **unmeasured**, not passed, null, or negative. Their code/input manifests and both failures are preserved in `family_heading_panel/` and `execution/`. CPU import/synthetic checks did not certify the complete GPU loader; this is an explicitly recorded preflight gap.

The next bounded task is to isolate the frozen visual-tower/dictionary loader from unused depth dependencies, check parity, and execute this already fixed panel. It does not require another panorama harvest or a new scientific design. No such successor is running.

The spatial depth/graph arm is explicitly **unrun**: its current perspective depth model and square-coordinate adapter are not qualified for equirectangular geometry. No graph substitute is called a completed fifth family.

## Evidence and review

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/`.

- `prepare/manifest.json` binds retained image sources and frozen quartet IDs.
- `input_inspection/` holds exact RGB input hashes and inspected contact sheets; actual tensor/patch shapes were checked in each encoder canary.
- `analysis/whole_panorama_results.json` contains all 960 whole-cohort metric rows and every fixed sensitivity.
- `analysis/root_numeric_review.json` records independent four-cross-dot/polarization replay: 3,816 checks, maximum absolute difference 2.85 × 10⁻¹⁴. The initial review harness required a subset-label mapping correction; it did not change scientific outputs.
- `alignment_pilot/` holds all candidate/failed registrations and visual-review disposition.
- `fable_methods/` and `fable_heading_review/` are actual Claude Fable methods/input reviews, including the two alignment figures. They are not numerical replays of newly computed heading effects. A final native-results opinion produced public text but ended with a CLI budget error after its long input was truncated. `fable_result_review/root_disposition.json` preserves that limited scope, adopted caveats and rejected overstatements; it is not a completed full-evidence approval. No further Fable run was dispatched.

The registered resource limits, selection and stop rules are in the [heading qualification](panorama_heading_qualification_20261229.md) and [whole-frame fallback protocol](panorama_whole_fallback_protocol_20261229.md). Automation remains paused. This checkpoint does not launch national production, another harvest, or a successor experiment.

## Resource closure

The complete native extraction, canaries and additional heading panel finished 1,367.94 seconds (22.80 minutes) after the first canary, within the registered 30-minute wall ceiling. Whole-cohort analysis used 0.32 CPU seconds; the two independent numerical replays passed. The additional-family attempts stopped after approximately 1.47 and 7.64 seconds in their model subprocesses, before inference; the deadline was not reset. The evidence directory occupies approximately 415 MiB at closure. Original data and model files were not deleted or changed. The pinned RTX 4090 workers have exited and released their lock; no new recurring work is active.
