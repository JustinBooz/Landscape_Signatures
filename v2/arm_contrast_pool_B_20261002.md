# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | B_S1b | B_S2b | B_P4 | B_P4s |
|---|---|---|---|---|
| test rows | 5919 | 5919 | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.975 | 0.975 | 0.975 | 0.975 |
| refit margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − content-scrambled | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − relations reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − attention reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| image-code depth (own grid targets), full | 0.757 | 0.738 | 0.766 | 0.736 |
| code margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| code margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| sensitivity arrangement / content / geometry | 0.50 / 0.80 / 0.52 | 0.41 / 0.86 / 0.44 | 0.51 / 0.82 / 0.55 | 0.40 / 0.86 / 0.45 |
| relation probes depth / occlusion / touch | 0.900 / 0.748 / 0.882 | 0.894 / 0.731 / 0.879 | 0.901 / 0.755 / 0.882 | 0.896 / 0.737 / 0.881 |
| patterns FVU val / test | 0.248 / 0.244 | 0.273 / 0.270 | 0.253 / 0.251 | 0.271 / 0.267 |
| patterns depend on both / arrangement only / content only | 0.492 / 0.324 / 0.109 | 0.488 / 0.309 / 0.176 | 0.496 / 0.312 / 0.145 | 0.582 / 0.238 / 0.145 |
| patterns stability (null max) | 0.663 (0.167) | 0.674 (0.166) | 0.656 (0.169) | 0.674 (0.168) |
| patterns within / across sequence cosine | 0.718 / 0.598 | 0.741 / 0.623 | 0.723 / 0.596 | 0.723 / 0.600 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| B_S1b | 11 | 0.764 [0.753, 0.775] | 0.738 |
| B_S2b | 11 | 0.746 [0.737, 0.756] | 0.724 |
| B_P4 | 11 | 0.772 [0.762, 0.782] | 0.748 |
| B_P4s | 11 | 0.743 [0.734, 0.754] | 0.720 |

paired B_S2b_minus_B_S1b: -0.017 [-0.021, -0.014]

paired B_S2b_minus_B_S1b_33x33: -0.018 [-0.021, -0.014]

paired B_P4_minus_B_S1b: +0.008 [+0.006, +0.011]

paired B_P4_minus_B_S1b_33x33: +0.009 [+0.007, +0.011]

paired B_P4s_minus_B_S1b: -0.021 [-0.025, -0.017]

paired B_P4s_minus_B_S1b_33x33: -0.020 [-0.023, -0.016]

paired B_P4_minus_B_S2b: +0.025 [+0.022, +0.029]

paired B_P4_minus_B_S2b_33x33: +0.026 [+0.023, +0.030]

paired B_P4s_minus_B_S2b: -0.004 [-0.006, -0.001]

paired B_P4s_minus_B_S2b_33x33: -0.002 [-0.004, +0.000]

paired B_P4s_minus_B_P4: -0.029 [-0.032, -0.026]

paired B_P4s_minus_B_P4_33x33: -0.029 [-0.032, -0.026]

## Cross-arm paired block bootstraps on the 5919 shared test rows (arm minus reference)

- B_S2b_minus_B_S1b sensitivity_arrangement_reassignment: -0.088 [-0.090, -0.085]
- B_S2b_minus_B_S1b sensitivity_content_replacement: +0.052 [+0.046, +0.057]
- B_S2b_minus_B_S1b sensitivity_geometry_replacement: -0.077 [-0.079, -0.075]
- B_S2b_minus_B_S1b relation_depth_per_image_correctness: -0.004 [-0.006, -0.002]
- B_S2b_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.894, paired -0.006 [-0.007, -0.004]; ordinary acc ref 0.904 arm 0.898, paired -0.006 [-0.007, -0.004]
- B_S2b_minus_B_S1b relation_occlusion_per_image_correctness: +0.005 [+0.001, +0.009]
- B_S2b_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.731, paired -0.017 [-0.024, -0.010]; ordinary acc ref 0.660 arm 0.667, paired +0.007 [+0.003, +0.012]
- B_S2b_minus_B_S1b relation_touch_per_image_correctness: -0.002 [-0.003, -0.001]
- B_S2b_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.879, paired -0.002 [-0.003, -0.001]; ordinary acc ref 0.880 arm 0.878, paired -0.002 [-0.003, -0.001]
- B_P4_minus_B_S1b sensitivity_arrangement_reassignment: +0.018 [+0.015, +0.023]
- B_P4_minus_B_S1b sensitivity_content_replacement: +0.017 [+0.014, +0.021]
- B_P4_minus_B_S1b sensitivity_geometry_replacement: +0.039 [+0.037, +0.042]
- B_P4_minus_B_S1b relation_depth_per_image_correctness: +0.002 [+0.000, +0.003]
- B_P4_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.901, paired +0.001 [-0.000, +0.003]; ordinary acc ref 0.904 arm 0.905, paired +0.001 [-0.000, +0.002]
- B_P4_minus_B_S1b relation_occlusion_per_image_correctness: +0.003 [-0.000, +0.006]
- B_P4_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.755, paired +0.007 [+0.002, +0.013]; ordinary acc ref 0.660 arm 0.662, paired +0.003 [-0.001, +0.006]
- B_P4_minus_B_S1b relation_touch_per_image_correctness: -0.000 [-0.001, +0.001]
- B_P4_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.882, paired -0.000 [-0.001, +0.001]; ordinary acc ref 0.880 arm 0.880, paired -0.000 [-0.001, +0.001]
- B_P4s_minus_B_S1b sensitivity_arrangement_reassignment: -0.093 [-0.095, -0.091]
- B_P4s_minus_B_S1b sensitivity_content_replacement: +0.054 [+0.050, +0.059]
- B_P4s_minus_B_S1b sensitivity_geometry_replacement: -0.063 [-0.066, -0.060]
- B_P4s_minus_B_S1b relation_depth_per_image_correctness: -0.004 [-0.005, -0.002]
- B_P4s_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.896, paired -0.004 [-0.006, -0.002]; ordinary acc ref 0.904 arm 0.900, paired -0.004 [-0.005, -0.002]
- B_P4s_minus_B_S1b relation_occlusion_per_image_correctness: +0.004 [+0.000, +0.009]
- B_P4s_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.737, paired -0.011 [-0.019, -0.004]; ordinary acc ref 0.660 arm 0.665, paired +0.005 [+0.000, +0.010]
- B_P4s_minus_B_S1b relation_touch_per_image_correctness: -0.001 [-0.002, +0.000]
- B_P4s_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.881, paired -0.001 [-0.002, +0.000]; ordinary acc ref 0.880 arm 0.879, paired -0.001 [-0.002, +0.000]
- B_P4_minus_B_S2b sensitivity_arrangement_reassignment: +0.106 [+0.101, +0.112]
- B_P4_minus_B_S2b sensitivity_content_replacement: -0.034 [-0.040, -0.029]
- B_P4_minus_B_S2b sensitivity_geometry_replacement: +0.117 [+0.114, +0.119]
- B_P4_minus_B_S2b relation_depth_per_image_correctness: +0.006 [+0.004, +0.008]
- B_P4_minus_B_S2b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.894 arm 0.901, paired +0.007 [+0.005, +0.009]; ordinary acc ref 0.898 arm 0.905, paired +0.007 [+0.005, +0.008]
- B_P4_minus_B_S2b relation_occlusion_per_image_correctness: -0.002 [-0.007, +0.002]
- B_P4_minus_B_S2b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.731 arm 0.755, paired +0.024 [+0.017, +0.032]; ordinary acc ref 0.667 arm 0.662, paired -0.005 [-0.010, -0.000]
- B_P4_minus_B_S2b relation_touch_per_image_correctness: +0.002 [+0.001, +0.003]
- B_P4_minus_B_S2b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.879 arm 0.882, paired +0.002 [+0.001, +0.003]; ordinary acc ref 0.878 arm 0.880, paired +0.002 [+0.001, +0.003]
- B_P4s_minus_B_S2b sensitivity_arrangement_reassignment: -0.006 [-0.007, -0.003]
- B_P4s_minus_B_S2b sensitivity_content_replacement: +0.003 [+0.001, +0.004]
- B_P4s_minus_B_S2b sensitivity_geometry_replacement: +0.014 [+0.012, +0.015]
- B_P4s_minus_B_S2b relation_depth_per_image_correctness: +0.001 [-0.001, +0.003]
- B_P4s_minus_B_S2b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.894 arm 0.896, paired +0.002 [+0.000, +0.003]; ordinary acc ref 0.898 arm 0.900, paired +0.002 [+0.000, +0.003]
- B_P4s_minus_B_S2b relation_occlusion_per_image_correctness: -0.001 [-0.004, +0.002]
- B_P4s_minus_B_S2b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.731 arm 0.737, paired +0.006 [+0.001, +0.011]; ordinary acc ref 0.667 arm 0.665, paired -0.002 [-0.005, +0.001]
- B_P4s_minus_B_S2b relation_touch_per_image_correctness: +0.001 [+0.000, +0.002]
- B_P4s_minus_B_S2b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.879 arm 0.881, paired +0.002 [+0.001, +0.002]; ordinary acc ref 0.878 arm 0.879, paired +0.001 [+0.000, +0.002]
- B_P4s_minus_B_P4 sensitivity_arrangement_reassignment: -0.112 [-0.116, -0.107]
- B_P4s_minus_B_P4 sensitivity_content_replacement: +0.037 [+0.032, +0.042]
- B_P4s_minus_B_P4 sensitivity_geometry_replacement: -0.103 [-0.106, -0.100]
- B_P4s_minus_B_P4 relation_depth_per_image_correctness: -0.005 [-0.007, -0.004]
- B_P4s_minus_B_P4 relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.901 arm 0.896, paired -0.005 [-0.007, -0.004]; ordinary acc ref 0.905 arm 0.900, paired -0.005 [-0.006, -0.004]
- B_P4s_minus_B_P4 relation_occlusion_per_image_correctness: +0.001 [-0.003, +0.006]
- B_P4s_minus_B_P4 relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.755 arm 0.737, paired -0.019 [-0.026, -0.011]; ordinary acc ref 0.662 arm 0.665, paired +0.002 [-0.003, +0.008]
- B_P4s_minus_B_P4 relation_touch_per_image_correctness: -0.001 [-0.002, +0.000]
- B_P4s_minus_B_P4 relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.881, paired -0.001 [-0.002, +0.000]; ordinary acc ref 0.880 arm 0.879, paired -0.001 [-0.002, +0.000]
