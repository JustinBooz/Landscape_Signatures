# Panorama measurement qualification: completed diagnostic, conditional routes

30 December 2026 · Package B within Step 9 of the [national programme](qualification_execution_20261223.md). This follows the [broader collection design](broadening_collection_design_20261230.md); it does not restart the analysis programme or erase earlier results.

The previously incomplete national content/configuration heading experiment now has **240 complete scores: 48 panoramas × five seam positions**. The important result is that using a whole panorama does not remove coordinate sensitivity. Configuration and spatial attention cannot yet be interpreted as heading-independent descriptions of places. This limits the comparison method, not the potential landscape information in those families.

The known-coordinate correction helped attention at three layers but **did not restore configuration**. The larger corrected configuration response passed independent saved-array, permutation and support checks. It is retained as a measured response of this instrument, without claiming its mechanism. Existing measurements remain reusable at their documented scope.

![Measured response to a 180-degree panorama seam shift](figures/broadening_B_heading_20261230.png)

**Subsequent Step 9 design correction:** the 33 × 66 → 8 × 8 mapping below describes the inherited planar instrument, not a justified spherical position system. The user selected a [panorama-only, positionally encoded, yaw-agnostic instrument](step9_panorama_native_instrument_20261230.md) instead. These numbers remain diagnostics of the old computation and do not qualify it for the new location comparison.

## Population and comparison

The fixed development panel contains 48 Google panoramas in the first 12 lexical two-place/two-date quartets: eight mapped types and nine local dependency components. The two places in each quartet are 107.7–536.8 m apart. They share recorded capture-month strata; metadata does not certify the same acquisition visit or camera. The components are not independent campaigns, and neither 48 nor nine is a validated independent sample size. This is already exposed development material.

The retained 1056 × 528 inputs have synthetic seam offsets of 0, 38, 132, 264 and 528 pixels: approximately 0°, 13°, 45°, 90° and 180°. A roll changes the image coordinate origin, including positions of stitching/nadir artifacts; it is not a new physical camera observation. The non-180° offsets also change patch phase. Only 528 pixels maps exactly to 33 columns on the native 33 × 66 patch grid. No additional image harvest or protected outcome access occurred.

For each quartet and measurement, the numerator is the mean squared change of its four images after a seam shift. The denominator is the mean of the two between-place squared distances within the corresponding recorded month, at the original seam. The displayed aggregate is the ratio of summed numerators to summed denominators. All 12 quartets, both terms, all ten within-image roll pairs, all 25 cross-image roll combinations, same-place cross-date distances and separately normalized results are retained in the bound evidence. No alignment is selected by minimizing those distances.

A ratio of one means this synthetic change equals this particular between-place reference. It is **not** an error fraction, explained variance, significance threshold or ranking of family information. The reference contains unknown heading and acquisition differences, which can change its value in either direction. No universal invariance threshold or independent-sample interval is inferred.

## Content, configuration and sparse measurements

The following are stored-coordinate ratios. The dense vector is the local **ViT-L/DINO.txt teacher**, not the national DINOv3-7B, AIM or V-JEPA2 descriptor. H and Q are recovered through the full frozen FP64 transformation, without dimension truncation. These are the trained model's named blocks, not an exhaustive separation of everything people mean by landscape content and arrangement.

| Measurement | ≈13° | 45° | 90° | 180° | 180°, coordinates restored |
|---|---:|---:|---:|---:|---:|
| Teacher global vector | 0.063 | 0.105 | 0.167 | 0.134 | Not applicable |
| Pooled Biel sparse atoms | 0.131 | 0.176 | 0.272 | 0.174 | Not qualified for this pool |
| National content H, 2,048 coefficients | 0.131 | 0.185 | 0.284 | 0.188 | 0.239 |
| National configuration Q, 64 coefficients | 0.140 | 0.311 | 0.632 | 1.099 | 2.342 |
| Full rotated national profile, 2,112 coefficients | 0.132 | 0.203 | 0.333 | 0.318 | 0.538 |

The national pool directly maps 33 × 66 tokens into 8 × 8 cells. Fractional-overlap pooling commutes with a half-period roll: 33 token columns correspond to four cell columns. The separate correction moves the saved 180° sparse-code rows **and norms**, then runs the unchanged mask and joint H/Q fit. It does not merely permute the 64 Q coefficients. All 48 corrected masks equal the raw 180° masks after the exact permutation, with unchanged usable-cell counts. The original raw outputs are preserved.

Q's raw 180° ratio ranges from 0.733 to 2.513 across quartets; the corrected ratio ranges from 1.004 to 6.186. Unit normalization also retains the increase, from 1.129 to 1.445, although it changes the metric. The response may involve encoding context/position, the fitted spatial basis and their interaction; this experiment does not identify a unique cause. **Post-encoding coordinate restoration is not a demonstrated remedy for Q.** This does not show that arrangement lacks repeatable landscape information, nor establish that Q is information independent of content.

All 240 raw rows have defined scores. Usable support ranges from 6 to 64 cells; three rows have fewer than eight and remain explicitly flagged. The restored 180° rows have 8–62 cells. Sparse-pool support also changes: the mean 180° atom-support Jaccard is 0.634, ranging from 0.571 to 0.672. Shared-weight change and lost/gained support are retained separately. A defined score is not itself a scientific eligibility certificate.

Same-place cross-date squared distances exceed the corresponding between-place reference in this panel: ratios are 1.292 for the teacher global vector, 1.710 for pooled Biel atoms, 1.560 for H and 1.311 for Q. These combine season, camera, lighting, heading and real change. They are not pure acquisition noise or evidence against the earlier positive cross-visit **difference contrasts**, which ask a different question. Collection must preserve several places within corresponding date/acquisition strata.

## Attention needs corresponding locations and layer-specific reporting

| Attention layer | Raw 180° response | Native positions restored | Separate vertical-only profile |
|---|---:|---:|---:|
| 6 | 1.116 | 0.354 | 0.014 |
| 12 | 1.086 | 0.146 | 0.025 |
| 18 | 1.127 | 0.313 | 0.069 |
| 24 | 1.366 | 0.939 | 0.650 |

Restoring 33 native columns reduces the measured displacement at every layer, but the late layer retains a larger residual relative to its own reference. These are model-native token masses, not solid-angle masses or causal importance. Summing over azimuth discards horizontal arrangement; the vertical-only column is a distinct, lossy diagnostic with its own denominator. It cannot replace spatial attention or establish landscape meaning. No best layer is selected from these outcomes.

## Perspective rendering and the relationship route

Four retained 1024 × 512 Google panoramas from the first quartet were rendered at four yaws with 90° horizontal/vertical field of view, at 128 and 256 pixels square. **All 24 known-roll compensations reproduced identical RGB pixels**, including 90°, 180° and a 38-source-pixel shift. A deliberately wrong-sign 90° control produced mean channel differences of 28.74–54.25. An independent ray construction matched 40 corner/centre checks within 1.12 × 10⁻¹⁶ radians. Synthetic seam, pixel-centre and missing-support checks passed.

Direct 128-pixel rendering differs from 256-to-128 area-prefiltered rendering by 1.67–1.95 mean channel levels, with maxima of 48–77. Thus equal output dimensions alone do not establish equal angular information. The projection, coverage and complete filtering/resizing recipe must be matched. Lower resolution remains eligible when partners can be downsampled to common supported resolution.

These tests qualify rendering on four complete Google panoramas and synthetic fixtures. They do not establish real-repeat registration, partial-Apple support, gravity/pitch/roll robustness, feature robustness to resolution, monocular depth accuracy or a graph covering the whole sphere. Partial panoramas remain eligible for an explicitly matched angular-support arm.

The original full teacher now runs in its existing frozen `attention_pass` conda runtime, including MoGe, masks, cuts and spatial measurements. The four first-quartet yaw-0 views all failed the unchanged operational rule because 11–15 cells were uncertain, above its limit of eight. Their 47–53 retained exterior cells were insufficient to override that separate condition. This is a model-support exclusion, not proof of a tunnel, an invalid photograph or inadequate resolution; originals remain eligible for other declared comparisons.

A documented engineering extension completed the remaining 12 already-rendered directions, with unchanged inputs, masks and models. Across the fixed 16-view grid, **five views produced measurements and eleven were mask-excluded**: 0/4 at yaw 0°, 3/4 at 90°, 1/4 at 180° and 1/4 at 270°. All exclusions are retained. The first eligible four-row batch was repeated once; masks, labels, array values and missing-value patterns matched exactly. This is a selected engineering coverage/cost fixture, not independent confirmation or a test of the frequency of usable views nationally.

The five measured rows reached the existing saved-graph consumer and produced five perspective graphs. Their native node-distance arrays retain 4–16 NaNs out of 32 entries. Finite pooled attention matrices do not imply complete spatial relationships. Across their 140 part pairs, relative depth is determinate for 49, indeterminate for 20 and null for 71. Occlusion is non-null for 47 and null for 93. No missing depth or occlusion is imputed. The rendering, declared 90° field of view and complete preprocessing recipe are bound to each row. The engineering route is now demonstrated at this fixture scope; estimated monocular geometry, gravity, real-repeat correspondence and cross-seam relationships remain unvalidated.

## What can proceed, and what remains unresolved

| Representation family | Route retained by this package | Limit before stronger repeat claims |
|---|---|---|
| Dense/global | Frozen full-panorama teacher descriptor with measured seam sensitivity | Actual repeat correspondence; no transfer of these numbers to the three national encoders |
| Sparse atoms | Frozen Biel pool with explicit support and weight turnover | Pooling is not automatic yaw invariance; keep location-bearing outputs distinct |
| National content/configuration | Original H/Q and separate post-encoding transport diagnostic | Q restoration is insufficient; retain raster-coordinate scope until real correspondence/representation qualification |
| Attention | Original layer maps and known-transform native-grid correspondence | Real-view alignment, common support, residual context sensitivity and resolution response |
| Spatial relationships | Perspective geometry plus the bounded producer outcome above | No full-equirectangular depth model or cross-seam graph; missing relations must remain missing |

For the national objective, this closes the missing H/Q diagnostic and prevents an unqualified heading-dependent test from being used to reject a representation family. It does not complete independent repeat validation, configuration's incremental contribution, geographic-scale analyses or national five-family extraction.

The next collection package can retain original panoramas and coverage metadata under the fixed **24-area/72-anchor allocation**, prioritizing acquisition diversity, closest repeat offsets up to 10 m and the missing provider/date combinations. Retain lower-resolution images and partial support. Freeze each comparison's shared angular support and resolution before scoring; avoid irreversible commitment to unmatched directional crops. No collection, successor package or heartbeat starts from this handoff. The ledger retains unresolved producer/registration work separately from runnable acquisition work.

## Verification, cost and durable evidence

The original 15 score rows reproduced within 1.11 × 10⁻¹⁶ against the unchanged 1 × 10⁻⁶ tolerance, with exact CSR and support. Independent Sol checks reproduced the saved visual arithmetic, FP64 H/Q recovery, raw and normalized distances, quartet roles and corrected-coordinate summaries. Full-profile squared distance equals H distance plus Q distance to floating-point precision. The restored-path check independently verified the pooling permutation, all masks and score arithmetic; it did **not** run a second full model-scoring pass. Claude Fable reviewed the design and new-result interpretation, not the numerical arrays. Its overstatements about obligatory full coverage, monotonic heading effects and independent-unit counts were explicitly rejected.

| Measured operation | Cost and scope |
|---|---|
| Previously retained visual extraction, reused | 50.27 s process wall including 4.50 s load; RTX 4090 peak allocated 2.31 GB. Visual route only, no depth/graph. Its 4.43 GB feature bank was reused. |
| New raw 240-row CPU scoring | 700.36 s after admission; 5,094.37 worker CPU-seconds; four workers, maximum individual RSS 3.62 GiB; no CUDA. Original 15 rows were recomputed as references. |
| Raw output assembly correction | 4.13 s using completed checkpoints, no rescoring. The first combined file reused the original 15 reference rows; final output consistently uses all newly computed rows. Both executions are documented. |
| Separate 48-row coordinate-restored scoring | 132.03 s after admission; 1,021.93 worker CPU-seconds. Raw plus restored feature-read upper bound 13.29 GB; no new vision inference in this arm. |
| Perspective rendering | 0.925 s, peak 73.6 MiB RSS, about 3.97 MB output. This is rendering cost, not model extraction. |
| Full perspective teacher, initial four excluded views | 34.74 s process wall including 25.78 s load; the two batches took 0.599/0.086 s and stopped before depth. |
| Remaining 12 perspective views plus one identical batch repeat | 15.64 s process wall including 11.23 s load. Three first-pass batches took 1.923/0.274/0.271 s; repeat 0.484 s. Peak RSS 6.06 GiB, CUDA allocation 4.11 GB; about 18.5 MB output. Cost is conditional on five admitted views. |
| Five saved perspective graph conversions | 0.836 s wall, 1.049 CPU-seconds, peak RSS 1.88 GiB, 1.21 MB graph output; original qualified consumer reused. |
| Saved-vector analyses | About 1.4 s for the full primary summaries, with separate independent checks. Not national throughput. |

The gate waits are separate from these measured computation times. The projected nationwide cost cannot be obtained by multiplying saved-array timings: source reading, decoding, backbone choice, depth, missing support and downstream storage remain material.

**Operational deviations are separate from numerical correctness.** The transported-score reviewer exceeded a coordinator-set 256 MiB read allowance through redundant reads: at least 792 MB from the raw score file alone, with the full total uncertain. A perspective-route worker also searched beyond its named-file source allowance; the searched byte count is uncertain. These reviews are not described as fully resource-compliant. Neither allowance was a user-set monetary cap. One H/Q checker assumption about the centred rotated profile was corrected before its successful targeted retry; one root ray-check invocation used an interpreter without NumPy, failed before inputs, and succeeded using the declared environment. The graph-consumer wrapper also corrected a receipt-field mismatch before reading model arrays, then completed one targeted retry. The first producer shell redirection failed before the gate because its new output directory did not yet exist; it was created and the actual run completed. These are logged, not hidden.

The [checkpoint](qualification_broadening_B_checkpoint_20261230.json) binds code, inputs, measurement outputs, reviews and resource receipts. Bulk evidence remains under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_B_20261230/`. No source images, features or protected outcomes were deleted or overwritten. The national objective remains unfinished; this diagnostic ends at its explicit manual handoff.
