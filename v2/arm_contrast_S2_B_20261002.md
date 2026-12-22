# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | B_S1b | B_S2 |
|---|---|---|
| test rows | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.975 | 0.973 |
| refit margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − content-scrambled | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − relations reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − attention reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] |
| image-code depth (own grid targets), full | 0.757 | 0.739 |
| code margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] |
| code margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] |
| sensitivity arrangement / content / geometry | 0.50 / 0.80 / 0.52 | 0.40 / 0.90 / 0.40 |
| relation probes depth / occlusion / touch | 0.900 / 0.748 / 0.882 | 0.895 / 0.743 / 0.878 |
| patterns FVU val / test | 0.248 / 0.244 | 0.286 / 0.282 |
| patterns depend on both / arrangement only / content only | 0.492 / 0.324 / 0.109 | 0.602 / 0.199 / 0.172 |
| patterns stability (null max) | 0.663 (0.167) | 0.667 (0.167) |
| patterns within / across sequence cosine | 0.718 / 0.598 | 0.669 / 0.524 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| B_S1b | 11 | 0.764 [0.753, 0.775] | 0.738 |
| B_S2 | 11 | 0.745 [0.735, 0.756] | 0.715 |

paired B_S2_minus_B_S1b: -0.019 [-0.022, -0.016]

paired B_S2_minus_B_S1b_33x33: -0.018 [-0.020, -0.015]

## Cross-arm paired block bootstraps on the 5919 shared test rows (arm minus reference)

- B_S2_minus_B_S1b sensitivity_arrangement_reassignment: -0.091 [-0.094, -0.087]
- B_S2_minus_B_S1b sensitivity_content_replacement: +0.087 [+0.083, +0.091]
- B_S2_minus_B_S1b sensitivity_geometry_replacement: -0.120 [-0.123, -0.117]
- B_S2_minus_B_S1b relation_depth_per_image_correctness: -0.004 [-0.006, -0.002]
- B_S2_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.895, paired -0.005 [-0.007, -0.004]; ordinary acc ref 0.904 arm 0.899, paired -0.005 [-0.007, -0.003]
- B_S2_minus_B_S1b relation_occlusion_per_image_correctness: -0.013 [-0.018, -0.009]
- B_S2_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.743, paired -0.005 [-0.013, +0.001]; ordinary acc ref 0.660 arm 0.647, paired -0.013 [-0.019, -0.008]
- B_S2_minus_B_S1b relation_touch_per_image_correctness: -0.003 [-0.004, -0.002]
- B_S2_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.878, paired -0.004 [-0.004, -0.003]; ordinary acc ref 0.880 arm 0.877, paired -0.003 [-0.004, -0.002]
