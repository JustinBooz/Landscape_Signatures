# Whole-panorama repeat fallback

29 December 2026. User-selected correction after the [orientation withdrawal](panorama_repeat_orientation_withdrawal_20261229.md). This is a new measurement on an already inspected and scored cohort, not untouched validation. Earlier directional results remain withdrawn. Automation remains paused.

## Finite question and end point

Do whole-panorama visual differences between nearby places in the same expert reference category recur across visits, and how sensitive is that answer to where the panorama seam falls? Score the 80 retained Google quartets (320 captures), report all three frozen encoders and all fixed sensitivities, then stop at a user-readable checkpoint. No extra harvesting, model fitting, geographic expansion, or search for significance is part of this package.

## Observations and exclusions

Reuse the exact eligible Google members of the four frozen expansion graphs, preserving their primary/supplemental allocation, fresh/pilot-adjacent labels, original temporal and spatial identities, tunnel exclusions, protected populations, and maximum 10 m repeat-position offset. All four original captures belong to one quartet. Reconstruct the entire 2:1 panorama from hash-verified retained tiles, removing only padding beyond declared image dimensions. Match source width within each quartet at its frozen 1,024 or 1,664 pixels, with full-frame downsampling and lossless PNG storage. No heading field supplies alignment. No perspective view, center crop, artificial padding, stretching, or invented sky/ground is permitted.

The three eligible Apple quartets are unrun in this fallback: retained faces 0–3 omit the separately calibrated zenith/nadir faces. This is missing spherical coverage, not a resolution exclusion. Keep all Apple originals and earlier calculations.

## Actual model inputs

Use one whole 448 × 224 RGB rectangle, bicubic full-frame resize, for each panorama. The dimensions preserve 2:1 proportions and are divisible by both model patch sizes (14 and 16). Retain the existing frozen DINOv3-7B, AIM-7B and V-JEPA2 weights, native readouts and their respective production normalization; bypass all center-cropping transforms. Native feature dimensions are 4,096, 4,096 and 1,664. Use the existing BF16 inference paths and save FP32 vectors; do not quantize outputs.

Before batch inference, inspect an actual input contact sheet and bind its pixels to the transform. Run one frozen quartet through each model to check actual tensor/grid/output dimensions, finiteness and norms. A shape failure stops that model; it does not authorize a silent square-image fallback. This rectangular equirectangular input differs from the perspective images used in national extraction. Lower angular detail and projection/model-domain effects are explicit limitations.

## Seam sensitivity, fixed before the new effects

For each resized whole panorama use eight exact cyclic horizontal rolls: 0, 56, 112, 168, 224, 280, 336 and 392 pixels (45° increments). Each input retains the complete image. These are not alignment estimates. Do not optimize offsets using image-feature agreement or the repeat statistic.

The main descriptor is the unit-normalized mean of the eight unit-normalized descriptors. Report separately the unit-normalized four-seam means at 0/90/180/270° and 45/135/225/315°, and the original-seam descriptor. Report same-image distance between the two four-seam means, their difference in quartet repeat statistics, sign changes, and leave-largest-geographic-group-out behavior. Eight-offset pooling is exactly invariant to permutations of this discrete seam grid, not to arbitrary rotations, pitch or roll; do not claim otherwise. No descriptor selection is based on which gives the strongest result.

## Analysis and interpretation

For each quartet, form place differences dA = XiA − XjA and dB = XiB − XjB. Record C = dA·dB, D = (||dA||² + ||dB||²)/2, and normalized repeat alignment sum(C)/sum(D). Report raw numerator/denominator, counts, equal-geographic-group summaries, per-quartet values and all fixed seam representations, encoders, source-resolution strata and four original graph allocations. Include same-place across-visit versus different-place within-visit distances. Reuse graph membership only; do not reuse directional descriptors or assume their numeric outcomes hold.

These measurements can support descriptive recurrence in the retained whole-panorama cohort. They do not by themselves isolate landscape content from camera/vehicle/nadir artifacts, acquisition conditions or route effects, establish nationwide generality, eliminate arbitrary yaw sensitivity, or validate the separate configuration family. The original unmatched-control and dependent-acquisition limitations remain. Report positive, null and negative outcomes together; no significance threshold governs continuation. Review the measurement premises, actual inputs and numerical calculations as distinct evidence scopes.

## Execution limits and evidence

One implementation worker and one bounded Claude Fable methods opinion; maximum three workers including coordinator. Existing mounted disks only; retain at least 40 GiB free. Use the registered memory-gated queue with 64 GiB available and the existing RTX 4090 (physical UUID recorded at inference), preserving live services. One model per process, batch at most four; 30 minutes total extraction wall time including canaries, no automatic retry or model substitution. CPU summaries: one thread, 180 seconds CPU per process. At most one diagnosed repair may be proposed within the same finite budget; retain every failure receipt.

Evidence lives under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/`: source-image manifest, exact preprocessing inputs, model/source hashes, extraction receipts, complete summary/per-quartet results, review scope and measured costs. Completion means a finite checked report, including any unrun arms or failed model checks, not a requirement to obtain a positive effect.
