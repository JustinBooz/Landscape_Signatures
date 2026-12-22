# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | A | B | C | D |
|---|---|---|---|---|
| test rows | 5919 | 5919 | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.972 | 0.971 | 0.975 | 0.974 |
| refit margin full − prior | +0.058 [+0.053, +0.063] | +0.069 [+0.064, +0.075] | +0.079 [+0.072, +0.086] | +0.129 [+0.120, +0.139] |
| refit margin full − geometry-only | +0.035 [+0.033, +0.038] | +0.022 [+0.021, +0.024] | +0.025 [+0.023, +0.026] | +0.013 [+0.011, +0.015] |
| refit margin full − content-scrambled | +0.035 [+0.033, +0.038] | +0.023 [+0.022, +0.025] | +0.027 [+0.026, +0.029] | +0.014 [+0.012, +0.016] |
| refit margin full − relations reassigned | +0.001 [+0.001, +0.002] | -0.002 [-0.002, -0.001] | +0.002 [+0.002, +0.003] | -0.002 [-0.003, -0.001] |
| refit margin full − attention reassigned | -0.000 [-0.001, +0.000] | -0.003 [-0.003, -0.002] | +0.003 [+0.002, +0.003] | -0.003 [-0.003, -0.002] |
| image-code depth (own grid targets), full | 0.763 | 0.769 | 0.762 | 0.735 |
| code margin full − prior | +0.040 [+0.034, +0.045] | +0.077 [+0.071, +0.084] | +0.077 [+0.070, +0.082] | +0.097 [+0.089, +0.105] |
| code margin full − geometry-only | -0.030 [-0.035, -0.025] | -0.028 [-0.033, -0.023] | -0.036 [-0.042, -0.030] | -0.042 [-0.047, -0.037] |
| sensitivity arrangement / content / geometry | 0.39 / 0.79 / 0.53 | 0.45 / 0.76 / 0.54 | 0.57 / 0.82 / 0.54 | 0.97 / 0.79 / 0.60 |
| relation probes depth / occlusion / touch | 0.888 / 0.744 / 0.872 | 0.899 / 0.752 / 0.881 | 0.899 / 0.738 / 0.881 | 0.917 / 0.765 / 0.887 |
| patterns FVU val / test | 0.221 / 0.218 | 0.216 / 0.213 | 0.239 / 0.236 | 0.193 / 0.190 |
| patterns depend on both / arrangement only / content only | 0.496 / 0.223 / 0.141 | 0.383 / 0.391 / 0.117 | 0.555 / 0.297 / 0.098 | 0.418 / 0.453 / 0.062 |
| patterns stability (null max) | 0.629 (0.166) | 0.649 (0.166) | 0.661 (0.167) | 0.617 (0.167) |
| patterns within / across sequence cosine | 0.749 / 0.645 | 0.749 / 0.635 | 0.745 / 0.644 | 0.773 / 0.679 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| A | 8 | 0.763 [0.754, 0.773] | 0.737 |
| B | 11 | 0.774 [0.765, 0.785] | 0.750 |
| C | 11 | 0.768 [0.758, 0.779] | 0.744 |
| D | 33 | 0.772 [0.763, 0.782] | 0.752 |

paired B_minus_A: +0.011 [+0.007, +0.015]

paired B_minus_A_33x33: +0.012 [+0.009, +0.016]

paired C_minus_A: +0.005 [+0.001, +0.009]

paired C_minus_A_33x33: +0.005 [+0.001, +0.009]

paired D_minus_A: +0.009 [+0.006, +0.012]

paired D_minus_A_33x33: +0.011 [+0.008, +0.014]

paired C_minus_B: -0.006 [-0.009, -0.004]

paired C_minus_B_33x33: -0.007 [-0.010, -0.004]

paired D_minus_B: -0.002 [-0.006, +0.001]

paired D_minus_B_33x33: -0.002 [-0.005, +0.002]

paired D_minus_C: +0.004 [+0.000, +0.008]

paired D_minus_C_33x33: +0.005 [+0.002, +0.009]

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
- C_minus_A sensitivity_arrangement_reassignment: +0.170 [+0.167, +0.173]
- C_minus_A sensitivity_content_replacement: +0.028 [+0.023, +0.033]
- C_minus_A sensitivity_geometry_replacement: +0.006 [-0.000, +0.012]
- C_minus_A relation_depth_per_image_correctness: +0.012 [+0.010, +0.015]
- C_minus_A relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.899, paired +0.011 [+0.009, +0.013]; ordinary acc ref 0.892 arm 0.903, paired +0.011 [+0.009, +0.013]
- C_minus_A relation_occlusion_per_image_correctness: +0.028 [+0.023, +0.034]
- C_minus_A relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.739, paired -0.006 [-0.014, +0.003]; ordinary acc ref 0.647 arm 0.674, paired +0.027 [+0.021, +0.034]
- C_minus_A relation_touch_per_image_correctness: +0.009 [+0.007, +0.010]
- C_minus_A relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.881, paired +0.009 [+0.007, +0.010]; ordinary acc ref 0.871 arm 0.880, paired +0.009 [+0.007, +0.010]
- D_minus_A sensitivity_arrangement_reassignment: +0.566 [+0.556, +0.578]
- D_minus_A sensitivity_content_replacement: -0.000 [-0.006, +0.005]
- D_minus_A sensitivity_geometry_replacement: +0.080 [+0.072, +0.088]
- D_minus_A relation_depth_per_image_correctness: +0.030 [+0.028, +0.032]
- D_minus_A relation_depth_identical_records: 181952 identical records (ref-only 0, arm-only 920); balanced acc ref 0.888 arm 0.917, paired +0.029 [+0.027, +0.031]; ordinary acc ref 0.892 arm 0.920, paired +0.028 [+0.026, +0.030]
- D_minus_A relation_occlusion_per_image_correctness: +0.028 [+0.024, +0.033]
- D_minus_A relation_occlusion_identical_records: 117054 identical records (ref-only 0, arm-only 632); balanced acc ref 0.745 arm 0.764, paired +0.019 [+0.010, +0.029]; ordinary acc ref 0.647 arm 0.674, paired +0.028 [+0.022, +0.033]
- D_minus_A relation_touch_per_image_correctness: +0.014 [+0.013, +0.016]
- D_minus_A relation_touch_identical_records: 328614 identical records (ref-only 0, arm-only 2794); balanced acc ref 0.872 arm 0.887, paired +0.015 [+0.013, +0.016]; ordinary acc ref 0.871 arm 0.885, paired +0.014 [+0.013, +0.015]
- C_minus_B sensitivity_arrangement_reassignment: +0.111 [+0.108, +0.113]
- C_minus_B sensitivity_content_replacement: +0.060 [+0.056, +0.064]
- C_minus_B sensitivity_geometry_replacement: +0.002 [-0.003, +0.007]
- C_minus_B relation_depth_per_image_correctness: +0.001 [-0.000, +0.003]
- C_minus_B relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.899, paired +0.000 [-0.001, +0.002]; ordinary acc ref 0.902 arm 0.902, paired +0.000 [-0.001, +0.002]
- C_minus_B relation_occlusion_per_image_correctness: +0.037 [+0.032, +0.042]
- C_minus_B relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.752 arm 0.738, paired -0.014 [-0.022, -0.005]; ordinary acc ref 0.639 arm 0.673, paired +0.034 [+0.027, +0.040]
- C_minus_B relation_touch_per_image_correctness: +0.001 [-0.000, +0.002]
- C_minus_B relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.881, paired +0.001 [-0.001, +0.002]; ordinary acc ref 0.879 arm 0.880, paired +0.001 [-0.000, +0.002]
- D_minus_B sensitivity_arrangement_reassignment: +0.506 [+0.499, +0.515]
- D_minus_B sensitivity_content_replacement: +0.032 [+0.027, +0.038]
- D_minus_B sensitivity_geometry_replacement: +0.075 [+0.071, +0.079]
- D_minus_B relation_depth_per_image_correctness: +0.019 [+0.017, +0.021]
- D_minus_B relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.902 arm 0.920, paired +0.018 [+0.016, +0.020]
- D_minus_B relation_occlusion_per_image_correctness: +0.037 [+0.032, +0.042]
- D_minus_B relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.752 arm 0.765, paired +0.013 [+0.005, +0.021]; ordinary acc ref 0.639 arm 0.674, paired +0.035 [+0.029, +0.041]
- D_minus_B relation_touch_per_image_correctness: +0.006 [+0.005, +0.008]
- D_minus_B relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.887, paired +0.006 [+0.005, +0.008]; ordinary acc ref 0.879 arm 0.885, paired +0.006 [+0.005, +0.008]
- D_minus_C sensitivity_arrangement_reassignment: +0.396 [+0.387, +0.406]
- D_minus_C sensitivity_content_replacement: -0.028 [-0.032, -0.024]
- D_minus_C sensitivity_geometry_replacement: +0.074 [+0.069, +0.078]
- D_minus_C relation_depth_per_image_correctness: +0.017 [+0.015, +0.020]
- D_minus_C relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.902 arm 0.920, paired +0.018 [+0.016, +0.020]
- D_minus_C relation_occlusion_per_image_correctness: -0.000 [-0.006, +0.006]
- D_minus_C relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.738 arm 0.765, paired +0.027 [+0.018, +0.034]; ordinary acc ref 0.673 arm 0.674, paired +0.001 [-0.005, +0.007]
- D_minus_C relation_touch_per_image_correctness: +0.005 [+0.004, +0.007]
- D_minus_C relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.887, paired +0.006 [+0.004, +0.007]; ordinary acc ref 0.880 arm 0.885, paired +0.005 [+0.004, +0.007]
