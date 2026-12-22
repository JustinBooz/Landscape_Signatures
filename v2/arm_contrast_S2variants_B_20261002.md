# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | B_S1b | B_S2 | B_S2b | B_S2c |
|---|---|---|---|---|
| test rows | 5919 | 5919 | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.975 | 0.973 | 0.975 | 0.974 |
| refit margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − content-scrambled | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − relations reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − attention reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| image-code depth (own grid targets), full | 0.757 | 0.739 | 0.738 | 0.733 |
| code margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| code margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| sensitivity arrangement / content / geometry | 0.50 / 0.80 / 0.52 | 0.40 / 0.90 / 0.40 | 0.41 / 0.86 / 0.44 | 0.35 / 0.90 / 0.34 |
| relation probes depth / occlusion / touch | 0.900 / 0.748 / 0.882 | 0.895 / 0.743 / 0.878 | 0.894 / 0.731 / 0.879 | 0.894 / 0.734 / 0.877 |
| patterns FVU val / test | 0.248 / 0.244 | 0.286 / 0.282 | 0.273 / 0.270 | 0.294 / 0.290 |
| patterns depend on both / arrangement only / content only | 0.492 / 0.324 / 0.109 | 0.602 / 0.199 / 0.172 | 0.488 / 0.309 / 0.176 | 0.617 / 0.129 / 0.227 |
| patterns stability (null max) | 0.663 (0.167) | 0.667 (0.167) | 0.674 (0.166) | 0.677 (0.168) |
| patterns within / across sequence cosine | 0.718 / 0.598 | 0.669 / 0.524 | 0.741 / 0.623 | 0.697 / 0.552 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| B_S1b | 11 | 0.764 [0.753, 0.775] | 0.738 |
| B_S2 | 11 | 0.745 [0.735, 0.756] | 0.715 |
| B_S2b | 11 | 0.746 [0.737, 0.756] | 0.724 |
| B_S2c | 11 | 0.740 [0.730, 0.751] | 0.716 |

paired B_S2_minus_B_S1b: -0.019 [-0.022, -0.016]

paired B_S2_minus_B_S1b_33x33: -0.018 [-0.020, -0.015]

paired B_S2b_minus_B_S1b: -0.017 [-0.021, -0.014]

paired B_S2b_minus_B_S1b_33x33: -0.018 [-0.021, -0.014]

paired B_S2c_minus_B_S1b: -0.023 [-0.027, -0.020]

paired B_S2c_minus_B_S1b_33x33: -0.024 [-0.027, -0.021]

paired B_S2b_minus_B_S2: +0.002 [-0.002, +0.005]

paired B_S2b_minus_B_S2_33x33: -0.000 [-0.004, +0.003]

paired B_S2c_minus_B_S2: -0.004 [-0.008, -0.001]

paired B_S2c_minus_B_S2_33x33: -0.006 [-0.009, -0.003]

paired B_S2c_minus_B_S2b: -0.006 [-0.009, -0.003]

paired B_S2c_minus_B_S2b_33x33: -0.006 [-0.009, -0.003]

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
- B_S2b_minus_B_S1b sensitivity_arrangement_reassignment: -0.088 [-0.090, -0.085]
- B_S2b_minus_B_S1b sensitivity_content_replacement: +0.052 [+0.046, +0.057]
- B_S2b_minus_B_S1b sensitivity_geometry_replacement: -0.077 [-0.079, -0.075]
- B_S2b_minus_B_S1b relation_depth_per_image_correctness: -0.004 [-0.006, -0.002]
- B_S2b_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.894, paired -0.006 [-0.007, -0.004]; ordinary acc ref 0.904 arm 0.898, paired -0.006 [-0.007, -0.004]
- B_S2b_minus_B_S1b relation_occlusion_per_image_correctness: +0.005 [+0.001, +0.009]
- B_S2b_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.731, paired -0.017 [-0.024, -0.010]; ordinary acc ref 0.660 arm 0.667, paired +0.007 [+0.003, +0.012]
- B_S2b_minus_B_S1b relation_touch_per_image_correctness: -0.002 [-0.003, -0.001]
- B_S2b_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.879, paired -0.002 [-0.003, -0.001]; ordinary acc ref 0.880 arm 0.878, paired -0.002 [-0.003, -0.001]
- B_S2c_minus_B_S1b sensitivity_arrangement_reassignment: -0.144 [-0.147, -0.141]
- B_S2c_minus_B_S1b sensitivity_content_replacement: +0.097 [+0.091, +0.102]
- B_S2c_minus_B_S1b sensitivity_geometry_replacement: -0.188 [-0.192, -0.184]
- B_S2c_minus_B_S1b relation_depth_per_image_correctness: -0.005 [-0.007, -0.004]
- B_S2c_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.894, paired -0.006 [-0.008, -0.005]; ordinary acc ref 0.904 arm 0.897, paired -0.007 [-0.008, -0.005]
- B_S2c_minus_B_S1b relation_occlusion_per_image_correctness: -0.010 [-0.015, -0.004]
- B_S2c_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.734, paired -0.014 [-0.022, -0.006]; ordinary acc ref 0.660 arm 0.654, paired -0.006 [-0.011, -0.001]
- B_S2c_minus_B_S1b relation_touch_per_image_correctness: -0.004 [-0.005, -0.003]
- B_S2c_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.877, paired -0.005 [-0.006, -0.003]; ordinary acc ref 0.880 arm 0.876, paired -0.004 [-0.005, -0.003]
- B_S2b_minus_B_S2 sensitivity_arrangement_reassignment: +0.003 [-0.001, +0.007]
- B_S2b_minus_B_S2 sensitivity_content_replacement: -0.036 [-0.040, -0.032]
- B_S2b_minus_B_S2 sensitivity_geometry_replacement: +0.043 [+0.041, +0.045]
- B_S2b_minus_B_S2 relation_depth_per_image_correctness: -0.000 [-0.002, +0.001]
- B_S2b_minus_B_S2 relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.895 arm 0.894, paired -0.001 [-0.002, +0.001]; ordinary acc ref 0.899 arm 0.898, paired -0.001 [-0.002, +0.001]
- B_S2b_minus_B_S2 relation_occlusion_per_image_correctness: +0.018 [+0.013, +0.024]
- B_S2b_minus_B_S2 relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.743 arm 0.731, paired -0.011 [-0.019, -0.003]; ordinary acc ref 0.647 arm 0.667, paired +0.021 [+0.015, +0.027]
- B_S2b_minus_B_S2 relation_touch_per_image_correctness: +0.001 [-0.000, +0.002]
- B_S2b_minus_B_S2 relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.878 arm 0.879, paired +0.001 [+0.000, +0.002]; ordinary acc ref 0.877 arm 0.878, paired +0.001 [-0.000, +0.002]
- B_S2c_minus_B_S2 sensitivity_arrangement_reassignment: -0.053 [-0.057, -0.049]
- B_S2c_minus_B_S2 sensitivity_content_replacement: +0.009 [+0.005, +0.014]
- B_S2c_minus_B_S2 sensitivity_geometry_replacement: -0.067 [-0.070, -0.064]
- B_S2c_minus_B_S2 relation_depth_per_image_correctness: -0.001 [-0.003, +0.000]
- B_S2c_minus_B_S2 relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.895 arm 0.894, paired -0.001 [-0.003, +0.000]; ordinary acc ref 0.899 arm 0.897, paired -0.002 [-0.003, -0.000]
- B_S2c_minus_B_S2 relation_occlusion_per_image_correctness: +0.004 [-0.002, +0.009]
- B_S2c_minus_B_S2 relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.743 arm 0.734, paired -0.009 [-0.017, -0.000]; ordinary acc ref 0.647 arm 0.654, paired +0.007 [+0.002, +0.013]
- B_S2c_minus_B_S2 relation_touch_per_image_correctness: -0.001 [-0.002, -0.000]
- B_S2c_minus_B_S2 relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.878 arm 0.877, paired -0.001 [-0.002, +0.000]; ordinary acc ref 0.877 arm 0.876, paired -0.001 [-0.002, -0.000]
- B_S2c_minus_B_S2b sensitivity_arrangement_reassignment: -0.056 [-0.058, -0.054]
- B_S2c_minus_B_S2b sensitivity_content_replacement: +0.045 [+0.042, +0.048]
- B_S2c_minus_B_S2b sensitivity_geometry_replacement: -0.110 [-0.114, -0.108]
- B_S2c_minus_B_S2b relation_depth_per_image_correctness: -0.001 [-0.003, +0.000]
- B_S2c_minus_B_S2b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.894 arm 0.894, paired -0.001 [-0.002, +0.001]; ordinary acc ref 0.898 arm 0.897, paired -0.001 [-0.002, +0.000]
- B_S2c_minus_B_S2b relation_occlusion_per_image_correctness: -0.015 [-0.019, -0.010]
- B_S2c_minus_B_S2b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.731 arm 0.734, paired +0.003 [-0.004, +0.010]; ordinary acc ref 0.667 arm 0.654, paired -0.013 [-0.018, -0.008]
- B_S2c_minus_B_S2b relation_touch_per_image_correctness: -0.002 [-0.003, -0.001]
- B_S2c_minus_B_S2b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.879 arm 0.877, paired -0.002 [-0.003, -0.001]; ordinary acc ref 0.878 arm 0.876, paired -0.002 [-0.003, -0.001]
