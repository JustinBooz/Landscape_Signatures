# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | A | B |
|---|---|---|
| test rows | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.972 | 0.971 |
| refit margin full − prior | +0.058 [+0.053, +0.063] | +0.069 [+0.064, +0.075] |
| refit margin full − geometry-only | +0.035 [+0.033, +0.038] | +0.022 [+0.021, +0.024] |
| refit margin full − content-scrambled | +0.035 [+0.033, +0.038] | +0.023 [+0.022, +0.025] |
| refit margin full − relations reassigned | +0.001 [+0.001, +0.002] | -0.002 [-0.002, -0.001] |
| refit margin full − attention reassigned | -0.000 [-0.001, +0.000] | -0.003 [-0.003, -0.002] |
| image-code depth (own grid targets), full | 0.763 | 0.769 |
| code margin full − prior | +0.040 [+0.034, +0.045] | +0.077 [+0.071, +0.084] |
| code margin full − geometry-only | -0.030 [-0.035, -0.025] | -0.028 [-0.033, -0.023] |
| sensitivity arrangement / content / geometry | 0.39 / 0.79 / 0.53 | 0.45 / 0.76 / 0.54 |
| relation probes depth / occlusion / touch | 0.888 / 0.744 / 0.872 | 0.899 / 0.752 / 0.881 |
| patterns FVU val / test | 0.221 / 0.218 | 0.216 / 0.213 |
| patterns depend on both / arrangement only / content only | 0.496 / 0.223 / 0.141 | 0.383 / 0.391 / 0.117 |
| patterns stability (null max) | 0.629 (0.166) | 0.649 (0.166) |
| patterns within / across sequence cosine | 0.749 / 0.645 | 0.749 / 0.635 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| A | 8 | 0.763 [0.754, 0.773] | 0.737 |
| B | 11 | 0.774 [0.765, 0.785] | 0.750 |

paired B_minus_A: +0.011 [+0.007, +0.015]

paired B_minus_A_33x33: +0.012 [+0.009, +0.016]

## Cross-arm paired block bootstraps on the 5918 shared test rows (arm minus reference)

- B_minus_A sensitivity_arrangement_reassignment: +0.059 [+0.056, +0.064]
- B_minus_A sensitivity_content_replacement: -0.032 [-0.037, -0.027]
- B_minus_A sensitivity_geometry_replacement: +0.005 [-0.003, +0.012]
- B_minus_A relation_depth_per_image_correctness: +0.011 [+0.008, +0.013]
- B_minus_A relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.899, paired +0.011 [+0.009, +0.013]; ordinary acc ref 0.892 arm 0.902, paired +0.011 [+0.009, +0.013]
- B_minus_A relation_occlusion_per_image_correctness: -0.009 [-0.014, -0.002]
- B_minus_A relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.752, paired +0.008 [+0.000, +0.015]; ordinary acc ref 0.647 arm 0.640, paired -0.007 [-0.013, +0.000]
- B_minus_A relation_touch_per_image_correctness: +0.008 [+0.006, +0.009]
- B_minus_A relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.881, paired +0.009 [+0.007, +0.010]; ordinary acc ref 0.871 arm 0.879, paired +0.008 [+0.006, +0.009]
