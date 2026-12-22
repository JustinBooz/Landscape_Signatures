# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | A25 | B25 | C25 | D25 | A | B | C | D |
|---|---|---|---|---|---|---|---|---|
| test rows | 5919 | 5919 | 5919 | 5919 | 5919 | 5919 | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.972 | 0.971 | 0.975 | 0.974 | 0.973 | 0.975 | 0.974 | 0.978 |
| refit margin full − prior | +0.058 [+0.053, +0.063] | +0.069 [+0.064, +0.075] | +0.079 [+0.072, +0.086] | +0.129 [+0.120, +0.139] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − geometry-only | +0.035 [+0.033, +0.038] | +0.022 [+0.021, +0.024] | +0.025 [+0.023, +0.026] | +0.013 [+0.011, +0.015] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − content-scrambled | +0.035 [+0.033, +0.038] | +0.023 [+0.022, +0.025] | +0.027 [+0.026, +0.029] | +0.014 [+0.012, +0.016] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − relations reassigned | +0.001 [+0.001, +0.002] | -0.002 [-0.002, -0.001] | +0.002 [+0.002, +0.003] | -0.002 [-0.003, -0.001] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − attention reassigned | -0.000 [-0.001, +0.000] | -0.003 [-0.003, -0.002] | +0.003 [+0.002, +0.003] | -0.003 [-0.003, -0.002] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| image-code depth (own grid targets), full | 0.763 | 0.769 | 0.762 | 0.735 | 0.752 | 0.757 | 0.759 | 0.716 |
| code margin full − prior | +0.040 [+0.034, +0.045] | +0.077 [+0.071, +0.084] | +0.077 [+0.070, +0.082] | +0.097 [+0.089, +0.105] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| code margin full − geometry-only | -0.030 [-0.035, -0.025] | -0.028 [-0.033, -0.023] | -0.036 [-0.042, -0.030] | -0.042 [-0.047, -0.037] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| sensitivity arrangement / content / geometry | 0.39 / 0.79 / 0.53 | 0.45 / 0.76 / 0.54 | 0.57 / 0.82 / 0.54 | 0.97 / 0.79 / 0.60 | 0.45 / 0.82 / 0.50 | 0.50 / 0.80 / 0.52 | 0.61 / 0.80 / 0.55 | 0.91 / 0.81 / 0.59 |
| relation probes depth / occlusion / touch | 0.888 / 0.744 / 0.872 | 0.899 / 0.752 / 0.881 | 0.899 / 0.738 / 0.881 | 0.917 / 0.765 / 0.887 | 0.886 / 0.738 / 0.873 | 0.900 / 0.748 / 0.882 | 0.900 / 0.743 / 0.880 | 0.917 / 0.755 / 0.888 |
| patterns FVU val / test | 0.221 / 0.218 | 0.216 / 0.213 | 0.239 / 0.236 | 0.193 / 0.190 | 0.255 / 0.252 | 0.248 / 0.244 | 0.238 / 0.235 | 0.227 / 0.224 |
| patterns depend on both / arrangement only / content only | 0.496 / 0.223 / 0.141 | 0.383 / 0.391 / 0.117 | 0.555 / 0.297 / 0.098 | 0.418 / 0.453 / 0.062 | 0.578 / 0.227 / 0.113 | 0.492 / 0.324 / 0.109 | 0.520 / 0.297 / 0.121 | 0.516 / 0.363 / 0.051 |
| patterns stability (null max) | 0.629 (0.166) | 0.649 (0.166) | 0.661 (0.167) | 0.617 (0.167) | 0.654 (0.168) | 0.663 (0.167) | 0.656 (0.168) | 0.657 (0.167) |
| patterns within / across sequence cosine | 0.749 / 0.645 | 0.749 / 0.635 | 0.745 / 0.644 | 0.773 / 0.679 | 0.737 / 0.619 | 0.718 / 0.598 | 0.729 / 0.625 | 0.732 / 0.622 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| A25 | 8 | 0.763 [0.754, 0.773] | 0.737 |
| B25 | 11 | 0.774 [0.765, 0.785] | 0.750 |
| C25 | 11 | 0.768 [0.758, 0.779] | 0.744 |
| D25 | 33 | 0.772 [0.763, 0.782] | 0.752 |
| A | 8 | 0.752 [0.741, 0.762] | 0.724 |
| B | 11 | 0.764 [0.753, 0.775] | 0.738 |
| C | 11 | 0.765 [0.755, 0.775] | 0.738 |
| D | 33 | 0.751 [0.742, 0.762] | 0.736 |

paired B25_minus_A25: +0.011 [+0.007, +0.015]

paired B25_minus_A25_33x33: +0.012 [+0.009, +0.016]

paired C25_minus_A25: +0.005 [+0.001, +0.009]

paired C25_minus_A25_33x33: +0.005 [+0.001, +0.009]

paired D25_minus_A25: +0.009 [+0.006, +0.012]

paired D25_minus_A25_33x33: +0.011 [+0.008, +0.014]

paired A_minus_A25: -0.012 [-0.014, -0.009]

paired A_minus_A25_33x33: -0.010 [-0.013, -0.008]

paired B_minus_A25: +0.001 [-0.004, +0.005]

paired B_minus_A25_33x33: +0.001 [-0.003, +0.005]

paired C_minus_A25: +0.002 [-0.003, +0.006]

paired C_minus_A25_33x33: +0.002 [-0.002, +0.007]

paired D_minus_A25: -0.012 [-0.016, -0.007]

paired D_minus_A25_33x33: -0.009 [-0.013, -0.005]

paired C25_minus_B25: -0.006 [-0.009, -0.004]

paired C25_minus_B25_33x33: -0.007 [-0.010, -0.004]

paired D25_minus_B25: -0.002 [-0.006, +0.001]

paired D25_minus_B25_33x33: -0.002 [-0.005, +0.002]

paired A_minus_B25: -0.023 [-0.026, -0.019]

paired A_minus_B25_33x33: -0.023 [-0.026, -0.019]

paired B_minus_B25: -0.011 [-0.013, -0.008]

paired B_minus_B25_33x33: -0.011 [-0.013, -0.009]

paired C_minus_B25: -0.010 [-0.012, -0.007]

paired C_minus_B25_33x33: -0.010 [-0.013, -0.007]

paired D_minus_B25: -0.023 [-0.027, -0.019]

paired D_minus_B25_33x33: -0.021 [-0.025, -0.017]

paired D25_minus_C25: +0.004 [+0.000, +0.008]

paired D25_minus_C25_33x33: +0.005 [+0.002, +0.009]

paired A_minus_C25: -0.017 [-0.021, -0.012]

paired A_minus_C25_33x33: -0.016 [-0.020, -0.012]

paired B_minus_C25: -0.004 [-0.008, -0.001]

paired B_minus_C25_33x33: -0.004 [-0.008, -0.001]

paired C_minus_C25: -0.003 [-0.006, -0.001]

paired C_minus_C25_33x33: -0.003 [-0.005, -0.001]

paired D_minus_C25: -0.017 [-0.021, -0.013]

paired D_minus_C25_33x33: -0.014 [-0.018, -0.011]

paired A_minus_D25: -0.021 [-0.024, -0.017]

paired A_minus_D25_33x33: -0.021 [-0.024, -0.018]

paired B_minus_D25: -0.009 [-0.013, -0.005]

paired B_minus_D25_33x33: -0.009 [-0.013, -0.006]

paired C_minus_D25: -0.008 [-0.011, -0.004]

paired C_minus_D25_33x33: -0.008 [-0.012, -0.005]

paired D_minus_D25: -0.021 [-0.024, -0.018]

paired D_minus_D25_33x33: -0.020 [-0.023, -0.017]

paired B_minus_A: +0.012 [+0.009, +0.015]

paired B_minus_A_33x33: +0.012 [+0.009, +0.015]

paired C_minus_A: +0.013 [+0.009, +0.017]

paired C_minus_A_33x33: +0.013 [+0.009, +0.017]

paired D_minus_A: -0.000 [-0.005, +0.004]

paired D_minus_A_33x33: +0.001 [-0.003, +0.006]

paired C_minus_B: +0.001 [-0.002, +0.004]

paired C_minus_B_33x33: +0.001 [-0.002, +0.004]

paired D_minus_B: -0.013 [-0.017, -0.008]

paired D_minus_B_33x33: -0.010 [-0.014, -0.006]

paired D_minus_C: -0.013 [-0.017, -0.009]

paired D_minus_C_33x33: -0.011 [-0.015, -0.007]

## Cross-arm paired block bootstraps on the 5918 shared test rows (arm minus reference)

- B25_minus_A25 sensitivity_arrangement_reassignment: +0.059 [+0.056, +0.064]
- B25_minus_A25 sensitivity_content_replacement: -0.032 [-0.037, -0.027]
- B25_minus_A25 sensitivity_geometry_replacement: +0.005 [-0.003, +0.012]
- B25_minus_A25 relation_depth_per_image_correctness: +0.011 [+0.008, +0.013]
- B25_minus_A25 relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.899, paired +0.011 [+0.009, +0.013]; ordinary acc ref 0.892 arm 0.902, paired +0.011 [+0.009, +0.013]
- B25_minus_A25 relation_occlusion_per_image_correctness: -0.009 [-0.014, -0.002]
- B25_minus_A25 relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.752, paired +0.008 [+0.000, +0.015]; ordinary acc ref 0.647 arm 0.640, paired -0.007 [-0.013, +0.000]
- B25_minus_A25 relation_touch_per_image_correctness: +0.008 [+0.006, +0.009]
- B25_minus_A25 relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.881, paired +0.009 [+0.007, +0.010]; ordinary acc ref 0.871 arm 0.879, paired +0.008 [+0.006, +0.009]
- C25_minus_A25 sensitivity_arrangement_reassignment: +0.170 [+0.167, +0.173]
- C25_minus_A25 sensitivity_content_replacement: +0.028 [+0.023, +0.033]
- C25_minus_A25 sensitivity_geometry_replacement: +0.006 [-0.000, +0.012]
- C25_minus_A25 relation_depth_per_image_correctness: +0.012 [+0.010, +0.015]
- C25_minus_A25 relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.899, paired +0.011 [+0.009, +0.013]; ordinary acc ref 0.892 arm 0.903, paired +0.011 [+0.009, +0.013]
- C25_minus_A25 relation_occlusion_per_image_correctness: +0.028 [+0.023, +0.034]
- C25_minus_A25 relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.739, paired -0.006 [-0.014, +0.003]; ordinary acc ref 0.647 arm 0.674, paired +0.027 [+0.021, +0.034]
- C25_minus_A25 relation_touch_per_image_correctness: +0.009 [+0.007, +0.010]
- C25_minus_A25 relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.881, paired +0.009 [+0.007, +0.010]; ordinary acc ref 0.871 arm 0.880, paired +0.009 [+0.007, +0.010]
- D25_minus_A25 sensitivity_arrangement_reassignment: +0.566 [+0.556, +0.578]
- D25_minus_A25 sensitivity_content_replacement: -0.000 [-0.006, +0.005]
- D25_minus_A25 sensitivity_geometry_replacement: +0.080 [+0.072, +0.088]
- D25_minus_A25 relation_depth_per_image_correctness: +0.030 [+0.028, +0.032]
- D25_minus_A25 relation_depth_identical_records: 181952 identical records (ref-only 0, arm-only 920); balanced acc ref 0.888 arm 0.917, paired +0.029 [+0.027, +0.031]; ordinary acc ref 0.892 arm 0.920, paired +0.028 [+0.026, +0.030]
- D25_minus_A25 relation_occlusion_per_image_correctness: +0.028 [+0.024, +0.033]
- D25_minus_A25 relation_occlusion_identical_records: 117054 identical records (ref-only 0, arm-only 632); balanced acc ref 0.745 arm 0.764, paired +0.019 [+0.010, +0.029]; ordinary acc ref 0.647 arm 0.674, paired +0.028 [+0.022, +0.033]
- D25_minus_A25 relation_touch_per_image_correctness: +0.014 [+0.013, +0.016]
- D25_minus_A25 relation_touch_identical_records: 328614 identical records (ref-only 0, arm-only 2794); balanced acc ref 0.872 arm 0.887, paired +0.015 [+0.013, +0.016]; ordinary acc ref 0.871 arm 0.885, paired +0.014 [+0.013, +0.015]
- A_minus_A25 sensitivity_arrangement_reassignment: +0.055 [+0.051, +0.058]
- A_minus_A25 sensitivity_content_replacement: +0.031 [+0.028, +0.033]
- A_minus_A25 sensitivity_geometry_replacement: -0.033 [-0.035, -0.031]
- A_minus_A25 relation_depth_per_image_correctness: -0.001 [-0.003, +0.001]
- A_minus_A25 relation_depth_identical_records: 181952 identical records (ref-only 0, arm-only 0); balanced acc ref 0.888 arm 0.886, paired -0.003 [-0.004, -0.001]; ordinary acc ref 0.892 arm 0.890, paired -0.002 [-0.004, -0.001]
- A_minus_A25 relation_occlusion_per_image_correctness: +0.017 [+0.013, +0.020]
- A_minus_A25 relation_occlusion_identical_records: 117054 identical records (ref-only 0, arm-only 0); balanced acc ref 0.745 arm 0.738, paired -0.007 [-0.012, -0.002]; ordinary acc ref 0.647 arm 0.664, paired +0.017 [+0.013, +0.021]
- A_minus_A25 relation_touch_per_image_correctness: -0.000 [-0.001, +0.001]
- A_minus_A25 relation_touch_identical_records: 328614 identical records (ref-only 0, arm-only 0); balanced acc ref 0.872 arm 0.873, paired +0.000 [-0.001, +0.001]; ordinary acc ref 0.871 arm 0.871, paired -0.000 [-0.001, +0.001]
- B_minus_A25 sensitivity_arrangement_reassignment: +0.101 [+0.097, +0.105]
- B_minus_A25 sensitivity_content_replacement: +0.008 [+0.003, +0.014]
- B_minus_A25 sensitivity_geometry_replacement: -0.018 [-0.025, -0.012]
- B_minus_A25 relation_depth_per_image_correctness: +0.012 [+0.010, +0.015]
- B_minus_A25 relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.900, paired +0.012 [+0.010, +0.014]; ordinary acc ref 0.892 arm 0.904, paired +0.012 [+0.010, +0.014]
- B_minus_A25 relation_occlusion_per_image_correctness: +0.012 [+0.007, +0.018]
- B_minus_A25 relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.749, paired +0.004 [-0.003, +0.012]; ordinary acc ref 0.647 arm 0.661, paired +0.014 [+0.008, +0.020]
- B_minus_A25 relation_touch_per_image_correctness: +0.009 [+0.007, +0.010]
- B_minus_A25 relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.882, paired +0.009 [+0.008, +0.011]; ordinary acc ref 0.871 arm 0.880, paired +0.009 [+0.007, +0.010]
- C_minus_A25 sensitivity_arrangement_reassignment: +0.213 [+0.208, +0.217]
- C_minus_A25 sensitivity_content_replacement: +0.007 [+0.001, +0.012]
- C_minus_A25 sensitivity_geometry_replacement: +0.022 [+0.015, +0.028]
- C_minus_A25 relation_depth_per_image_correctness: +0.012 [+0.010, +0.014]
- C_minus_A25 relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.888 arm 0.900, paired +0.011 [+0.010, +0.014]; ordinary acc ref 0.892 arm 0.903, paired +0.011 [+0.009, +0.013]
- C_minus_A25 relation_occlusion_per_image_correctness: +0.028 [+0.023, +0.034]
- C_minus_A25 relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.745 arm 0.743, paired -0.001 [-0.010, +0.008]; ordinary acc ref 0.647 arm 0.675, paired +0.028 [+0.022, +0.034]
- C_minus_A25 relation_touch_per_image_correctness: +0.007 [+0.006, +0.009]
- C_minus_A25 relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.872 arm 0.880, paired +0.007 [+0.006, +0.009]; ordinary acc ref 0.871 arm 0.878, paired +0.007 [+0.006, +0.008]
- D_minus_A25 sensitivity_arrangement_reassignment: +0.519 [+0.509, +0.529]
- D_minus_A25 sensitivity_content_replacement: +0.027 [+0.021, +0.033]
- D_minus_A25 sensitivity_geometry_replacement: +0.073 [+0.064, +0.082]
- D_minus_A25 relation_depth_per_image_correctness: +0.030 [+0.028, +0.032]
- D_minus_A25 relation_depth_identical_records: 181952 identical records (ref-only 0, arm-only 920); balanced acc ref 0.888 arm 0.917, paired +0.029 [+0.027, +0.031]; ordinary acc ref 0.892 arm 0.921, paired +0.029 [+0.027, +0.031]
- D_minus_A25 relation_occlusion_per_image_correctness: +0.051 [+0.045, +0.058]
- D_minus_A25 relation_occlusion_identical_records: 117054 identical records (ref-only 0, arm-only 632); balanced acc ref 0.745 arm 0.754, paired +0.009 [-0.001, +0.020]; ordinary acc ref 0.647 arm 0.699, paired +0.052 [+0.046, +0.059]
- D_minus_A25 relation_touch_per_image_correctness: +0.015 [+0.014, +0.016]
- D_minus_A25 relation_touch_identical_records: 328614 identical records (ref-only 0, arm-only 2794); balanced acc ref 0.872 arm 0.888, paired +0.016 [+0.014, +0.017]; ordinary acc ref 0.871 arm 0.886, paired +0.015 [+0.014, +0.016]
- C25_minus_B25 sensitivity_arrangement_reassignment: +0.111 [+0.108, +0.113]
- C25_minus_B25 sensitivity_content_replacement: +0.060 [+0.056, +0.064]
- C25_minus_B25 sensitivity_geometry_replacement: +0.002 [-0.003, +0.007]
- C25_minus_B25 relation_depth_per_image_correctness: +0.001 [-0.000, +0.003]
- C25_minus_B25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.899, paired +0.000 [-0.001, +0.002]; ordinary acc ref 0.902 arm 0.902, paired +0.000 [-0.001, +0.002]
- C25_minus_B25 relation_occlusion_per_image_correctness: +0.037 [+0.032, +0.042]
- C25_minus_B25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.752 arm 0.738, paired -0.014 [-0.022, -0.005]; ordinary acc ref 0.639 arm 0.673, paired +0.034 [+0.027, +0.040]
- C25_minus_B25 relation_touch_per_image_correctness: +0.001 [-0.000, +0.002]
- C25_minus_B25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.881, paired +0.001 [-0.001, +0.002]; ordinary acc ref 0.879 arm 0.880, paired +0.001 [-0.000, +0.002]
- D25_minus_B25 sensitivity_arrangement_reassignment: +0.506 [+0.499, +0.515]
- D25_minus_B25 sensitivity_content_replacement: +0.032 [+0.027, +0.038]
- D25_minus_B25 sensitivity_geometry_replacement: +0.075 [+0.071, +0.079]
- D25_minus_B25 relation_depth_per_image_correctness: +0.019 [+0.017, +0.021]
- D25_minus_B25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.902 arm 0.920, paired +0.018 [+0.016, +0.020]
- D25_minus_B25 relation_occlusion_per_image_correctness: +0.037 [+0.032, +0.042]
- D25_minus_B25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.752 arm 0.765, paired +0.013 [+0.005, +0.021]; ordinary acc ref 0.639 arm 0.674, paired +0.035 [+0.029, +0.041]
- D25_minus_B25 relation_touch_per_image_correctness: +0.006 [+0.005, +0.008]
- D25_minus_B25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.887, paired +0.006 [+0.005, +0.008]; ordinary acc ref 0.879 arm 0.885, paired +0.006 [+0.005, +0.008]
- A_minus_B25 sensitivity_arrangement_reassignment: -0.005 [-0.008, -0.001]
- A_minus_B25 sensitivity_content_replacement: +0.063 [+0.058, +0.068]
- A_minus_B25 sensitivity_geometry_replacement: -0.037 [-0.045, -0.031]
- A_minus_B25 relation_depth_per_image_correctness: -0.012 [-0.015, -0.010]
- A_minus_B25 relation_depth_identical_records: 181924 identical records (ref-only 868, arm-only 28); balanced acc ref 0.899 arm 0.886, paired -0.013 [-0.016, -0.011]; ordinary acc ref 0.902 arm 0.890, paired -0.013 [-0.015, -0.010]
- A_minus_B25 relation_occlusion_per_image_correctness: +0.025 [+0.019, +0.031]
- A_minus_B25 relation_occlusion_identical_records: 117038 identical records (ref-only 596, arm-only 16); balanced acc ref 0.752 arm 0.738, paired -0.015 [-0.022, -0.007]; ordinary acc ref 0.640 arm 0.664, paired +0.024 [+0.016, +0.030]
- A_minus_B25 relation_touch_per_image_correctness: -0.008 [-0.010, -0.006]
- A_minus_B25 relation_touch_identical_records: 328544 identical records (ref-only 2598, arm-only 70); balanced acc ref 0.881 arm 0.873, paired -0.008 [-0.010, -0.007]; ordinary acc ref 0.879 arm 0.871, paired -0.008 [-0.010, -0.006]
- B_minus_B25 sensitivity_arrangement_reassignment: +0.042 [+0.039, +0.044]
- B_minus_B25 sensitivity_content_replacement: +0.041 [+0.038, +0.044]
- B_minus_B25 sensitivity_geometry_replacement: -0.023 [-0.025, -0.020]
- B_minus_B25 relation_depth_per_image_correctness: +0.001 [-0.000, +0.003]
- B_minus_B25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.900, paired +0.001 [-0.000, +0.002]; ordinary acc ref 0.902 arm 0.904, paired +0.001 [-0.000, +0.003]
- B_minus_B25 relation_occlusion_per_image_correctness: +0.021 [+0.017, +0.024]
- B_minus_B25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.752 arm 0.748, paired -0.004 [-0.009, +0.001]; ordinary acc ref 0.639 arm 0.660, paired +0.021 [+0.017, +0.024]
- B_minus_B25 relation_touch_per_image_correctness: +0.001 [+0.000, +0.002]
- B_minus_B25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.882, paired +0.001 [+0.000, +0.002]; ordinary acc ref 0.879 arm 0.880, paired +0.001 [+0.000, +0.002]
- C_minus_B25 sensitivity_arrangement_reassignment: +0.153 [+0.150, +0.156]
- C_minus_B25 sensitivity_content_replacement: +0.039 [+0.035, +0.043]
- C_minus_B25 sensitivity_geometry_replacement: +0.017 [+0.013, +0.022]
- C_minus_B25 relation_depth_per_image_correctness: +0.001 [-0.001, +0.003]
- C_minus_B25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.900, paired +0.001 [-0.001, +0.002]; ordinary acc ref 0.902 arm 0.903, paired +0.001 [-0.001, +0.002]
- C_minus_B25 relation_occlusion_per_image_correctness: +0.037 [+0.031, +0.042]
- C_minus_B25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.752 arm 0.743, paired -0.009 [-0.017, -0.000]; ordinary acc ref 0.639 arm 0.674, paired +0.035 [+0.028, +0.040]
- C_minus_B25 relation_touch_per_image_correctness: -0.001 [-0.002, +0.001]
- C_minus_B25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.880, paired -0.001 [-0.002, +0.000]; ordinary acc ref 0.879 arm 0.878, paired -0.001 [-0.002, +0.001]
- D_minus_B25 sensitivity_arrangement_reassignment: +0.459 [+0.451, +0.467]
- D_minus_B25 sensitivity_content_replacement: +0.059 [+0.054, +0.065]
- D_minus_B25 sensitivity_geometry_replacement: +0.068 [+0.064, +0.073]
- D_minus_B25 relation_depth_per_image_correctness: +0.019 [+0.017, +0.021]
- D_minus_B25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.021]; ordinary acc ref 0.902 arm 0.921, paired +0.018 [+0.016, +0.020]
- D_minus_B25 relation_occlusion_per_image_correctness: +0.060 [+0.054, +0.065]
- D_minus_B25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.752 arm 0.755, paired +0.003 [-0.009, +0.013]; ordinary acc ref 0.639 arm 0.698, paired +0.059 [+0.053, +0.065]
- D_minus_B25 relation_touch_per_image_correctness: +0.007 [+0.006, +0.009]
- D_minus_B25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.888, paired +0.007 [+0.006, +0.009]; ordinary acc ref 0.879 arm 0.886, paired +0.007 [+0.006, +0.009]
- D25_minus_C25 sensitivity_arrangement_reassignment: +0.396 [+0.387, +0.406]
- D25_minus_C25 sensitivity_content_replacement: -0.028 [-0.032, -0.024]
- D25_minus_C25 sensitivity_geometry_replacement: +0.074 [+0.069, +0.078]
- D25_minus_C25 relation_depth_per_image_correctness: +0.017 [+0.015, +0.020]
- D25_minus_C25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.902 arm 0.920, paired +0.018 [+0.016, +0.020]
- D25_minus_C25 relation_occlusion_per_image_correctness: -0.000 [-0.006, +0.006]
- D25_minus_C25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.738 arm 0.765, paired +0.027 [+0.018, +0.034]; ordinary acc ref 0.673 arm 0.674, paired +0.001 [-0.005, +0.007]
- D25_minus_C25 relation_touch_per_image_correctness: +0.005 [+0.004, +0.007]
- D25_minus_C25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.887, paired +0.006 [+0.004, +0.007]; ordinary acc ref 0.880 arm 0.885, paired +0.005 [+0.004, +0.007]
- A_minus_C25 sensitivity_arrangement_reassignment: -0.115 [-0.119, -0.112]
- A_minus_C25 sensitivity_content_replacement: +0.003 [-0.002, +0.008]
- A_minus_C25 sensitivity_geometry_replacement: -0.039 [-0.046, -0.033]
- A_minus_C25 relation_depth_per_image_correctness: -0.014 [-0.016, -0.011]
- A_minus_C25 relation_depth_identical_records: 181924 identical records (ref-only 868, arm-only 28); balanced acc ref 0.899 arm 0.886, paired -0.014 [-0.016, -0.012]; ordinary acc ref 0.903 arm 0.890, paired -0.013 [-0.015, -0.011]
- A_minus_C25 relation_occlusion_per_image_correctness: -0.012 [-0.018, -0.006]
- A_minus_C25 relation_occlusion_identical_records: 117038 identical records (ref-only 596, arm-only 16); balanced acc ref 0.739 arm 0.738, paired -0.001 [-0.009, +0.007]; ordinary acc ref 0.674 arm 0.664, paired -0.010 [-0.017, -0.005]
- A_minus_C25 relation_touch_per_image_correctness: -0.009 [-0.010, -0.007]
- A_minus_C25 relation_touch_identical_records: 328544 identical records (ref-only 2598, arm-only 70); balanced acc ref 0.881 arm 0.873, paired -0.009 [-0.010, -0.007]; ordinary acc ref 0.880 arm 0.871, paired -0.009 [-0.010, -0.007]
- B_minus_C25 sensitivity_arrangement_reassignment: -0.069 [-0.072, -0.066]
- B_minus_C25 sensitivity_content_replacement: -0.019 [-0.023, -0.015]
- B_minus_C25 sensitivity_geometry_replacement: -0.024 [-0.028, -0.021]
- B_minus_C25 relation_depth_per_image_correctness: -0.000 [-0.002, +0.002]
- B_minus_C25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.900, paired +0.001 [-0.001, +0.002]; ordinary acc ref 0.902 arm 0.904, paired +0.001 [-0.001, +0.003]
- B_minus_C25 relation_occlusion_per_image_correctness: -0.016 [-0.021, -0.010]
- B_minus_C25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.738 arm 0.748, paired +0.010 [+0.002, +0.018]; ordinary acc ref 0.673 arm 0.660, paired -0.013 [-0.019, -0.007]
- B_minus_C25 relation_touch_per_image_correctness: +0.000 [-0.001, +0.001]
- B_minus_C25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.882, paired +0.000 [-0.001, +0.002]; ordinary acc ref 0.880 arm 0.880, paired +0.000 [-0.001, +0.001]
- C_minus_C25 sensitivity_arrangement_reassignment: +0.043 [+0.039, +0.046]
- C_minus_C25 sensitivity_content_replacement: -0.021 [-0.024, -0.019]
- C_minus_C25 sensitivity_geometry_replacement: +0.016 [+0.013, +0.018]
- C_minus_C25 relation_depth_per_image_correctness: -0.000 [-0.002, +0.002]
- C_minus_C25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.899 arm 0.900, paired +0.000 [-0.001, +0.002]; ordinary acc ref 0.902 arm 0.903, paired +0.001 [-0.001, +0.002]
- C_minus_C25 relation_occlusion_per_image_correctness: -0.000 [-0.003, +0.003]
- C_minus_C25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.738 arm 0.743, paired +0.005 [-0.001, +0.011]; ordinary acc ref 0.673 arm 0.674, paired +0.001 [-0.002, +0.004]
- C_minus_C25 relation_touch_per_image_correctness: -0.001 [-0.002, -0.001]
- C_minus_C25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.881 arm 0.880, paired -0.002 [-0.003, -0.001]; ordinary acc ref 0.880 arm 0.878, paired -0.001 [-0.002, -0.001]
- D_minus_C25 sensitivity_arrangement_reassignment: +0.349 [+0.340, +0.357]
- D_minus_C25 sensitivity_content_replacement: -0.001 [-0.005, +0.003]
- D_minus_C25 sensitivity_geometry_replacement: +0.067 [+0.061, +0.072]
- D_minus_C25 relation_depth_per_image_correctness: +0.018 [+0.015, +0.020]
- D_minus_C25 relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.899 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.902 arm 0.921, paired +0.018 [+0.016, +0.020]
- D_minus_C25 relation_occlusion_per_image_correctness: +0.023 [+0.018, +0.028]
- D_minus_C25 relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.738 arm 0.755, paired +0.017 [+0.007, +0.025]; ordinary acc ref 0.673 arm 0.698, paired +0.025 [+0.021, +0.030]
- D_minus_C25 relation_touch_per_image_correctness: +0.006 [+0.005, +0.008]
- D_minus_C25 relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.881 arm 0.888, paired +0.007 [+0.006, +0.008]; ordinary acc ref 0.880 arm 0.886, paired +0.006 [+0.005, +0.008]
- A_minus_D25 sensitivity_arrangement_reassignment: -0.511 [-0.520, -0.502]
- A_minus_D25 sensitivity_content_replacement: +0.031 [+0.024, +0.037]
- A_minus_D25 sensitivity_geometry_replacement: -0.113 [-0.121, -0.105]
- A_minus_D25 relation_depth_per_image_correctness: -0.031 [-0.034, -0.029]
- A_minus_D25 relation_depth_identical_records: 181952 identical records (ref-only 920, arm-only 0); balanced acc ref 0.917 arm 0.886, paired -0.031 [-0.033, -0.029]; ordinary acc ref 0.920 arm 0.890, paired -0.030 [-0.032, -0.028]
- A_minus_D25 relation_occlusion_per_image_correctness: -0.012 [-0.017, -0.006]
- A_minus_D25 relation_occlusion_identical_records: 117054 identical records (ref-only 632, arm-only 0); balanced acc ref 0.764 arm 0.738, paired -0.026 [-0.035, -0.019]; ordinary acc ref 0.674 arm 0.664, paired -0.011 [-0.017, -0.005]
- A_minus_D25 relation_touch_per_image_correctness: -0.014 [-0.016, -0.013]
- A_minus_D25 relation_touch_identical_records: 328614 identical records (ref-only 2794, arm-only 0); balanced acc ref 0.887 arm 0.873, paired -0.015 [-0.016, -0.013]; ordinary acc ref 0.885 arm 0.871, paired -0.014 [-0.016, -0.012]
- B_minus_D25 sensitivity_arrangement_reassignment: -0.465 [-0.474, -0.457]
- B_minus_D25 sensitivity_content_replacement: +0.009 [+0.002, +0.014]
- B_minus_D25 sensitivity_geometry_replacement: -0.098 [-0.103, -0.093]
- B_minus_D25 relation_depth_per_image_correctness: -0.018 [-0.020, -0.015]
- B_minus_D25 relation_depth_identical_records: 182792 identical records (ref-only 80, arm-only 0); balanced acc ref 0.917 arm 0.900, paired -0.017 [-0.019, -0.014]; ordinary acc ref 0.920 arm 0.904, paired -0.016 [-0.019, -0.014]
- B_minus_D25 relation_occlusion_per_image_correctness: -0.016 [-0.022, -0.011]
- B_minus_D25 relation_occlusion_identical_records: 117634 identical records (ref-only 52, arm-only 0); balanced acc ref 0.765 arm 0.748, paired -0.016 [-0.024, -0.008]; ordinary acc ref 0.674 arm 0.660, paired -0.014 [-0.020, -0.008]
- B_minus_D25 relation_touch_per_image_correctness: -0.005 [-0.007, -0.004]
- B_minus_D25 relation_touch_identical_records: 331142 identical records (ref-only 266, arm-only 0); balanced acc ref 0.887 arm 0.882, paired -0.005 [-0.007, -0.004]; ordinary acc ref 0.885 arm 0.880, paired -0.005 [-0.007, -0.004]
- C_minus_D25 sensitivity_arrangement_reassignment: -0.353 [-0.363, -0.344]
- C_minus_D25 sensitivity_content_replacement: +0.007 [+0.003, +0.011]
- C_minus_D25 sensitivity_geometry_replacement: -0.058 [-0.062, -0.053]
- C_minus_D25 relation_depth_per_image_correctness: -0.018 [-0.020, -0.016]
- C_minus_D25 relation_depth_identical_records: 182792 identical records (ref-only 80, arm-only 0); balanced acc ref 0.917 arm 0.900, paired -0.017 [-0.019, -0.015]; ordinary acc ref 0.920 arm 0.903, paired -0.017 [-0.019, -0.015]
- C_minus_D25 relation_occlusion_per_image_correctness: -0.000 [-0.006, +0.006]
- C_minus_D25 relation_occlusion_identical_records: 117634 identical records (ref-only 52, arm-only 0); balanced acc ref 0.765 arm 0.743, paired -0.022 [-0.031, -0.013]; ordinary acc ref 0.674 arm 0.674, paired +0.000 [-0.006, +0.006]
- C_minus_D25 relation_touch_per_image_correctness: -0.007 [-0.008, -0.006]
- C_minus_D25 relation_touch_identical_records: 331142 identical records (ref-only 266, arm-only 0); balanced acc ref 0.887 arm 0.880, paired -0.007 [-0.009, -0.006]; ordinary acc ref 0.885 arm 0.878, paired -0.007 [-0.008, -0.006]
- D_minus_D25 sensitivity_arrangement_reassignment: -0.047 [-0.054, -0.041]
- D_minus_D25 sensitivity_content_replacement: +0.027 [+0.024, +0.030]
- D_minus_D25 sensitivity_geometry_replacement: -0.007 [-0.009, -0.005]
- D_minus_D25 relation_depth_per_image_correctness: +0.000 [-0.001, +0.002]
- D_minus_D25 relation_depth_identical_records: 182872 identical records (ref-only 0, arm-only 0); balanced acc ref 0.917 arm 0.917, paired +0.000 [-0.001, +0.001]; ordinary acc ref 0.920 arm 0.920, paired +0.001 [-0.000, +0.001]
- D_minus_D25 relation_occlusion_per_image_correctness: +0.023 [+0.019, +0.028]
- D_minus_D25 relation_occlusion_identical_records: 117686 identical records (ref-only 0, arm-only 0); balanced acc ref 0.765 arm 0.755, paired -0.010 [-0.016, -0.004]; ordinary acc ref 0.674 arm 0.698, paired +0.025 [+0.020, +0.030]
- D_minus_D25 relation_touch_per_image_correctness: +0.001 [+0.000, +0.002]
- D_minus_D25 relation_touch_identical_records: 331408 identical records (ref-only 0, arm-only 0); balanced acc ref 0.887 arm 0.888, paired +0.001 [+0.000, +0.002]; ordinary acc ref 0.885 arm 0.886, paired +0.001 [+0.000, +0.002]
- B_minus_A sensitivity_arrangement_reassignment: +0.047 [+0.044, +0.049]
- B_minus_A sensitivity_content_replacement: -0.022 [-0.027, -0.018]
- B_minus_A sensitivity_geometry_replacement: +0.015 [+0.009, +0.021]
- B_minus_A relation_depth_per_image_correctness: +0.014 [+0.011, +0.016]
- B_minus_A relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.886 arm 0.900, paired +0.015 [+0.012, +0.017]; ordinary acc ref 0.890 arm 0.904, paired +0.014 [+0.012, +0.016]
- B_minus_A relation_occlusion_per_image_correctness: -0.005 [-0.010, +0.001]
- B_minus_A relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.738 arm 0.749, paired +0.011 [+0.004, +0.019]; ordinary acc ref 0.664 arm 0.661, paired -0.003 [-0.009, +0.002]
- B_minus_A relation_touch_per_image_correctness: +0.009 [+0.007, +0.010]
- B_minus_A relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.873 arm 0.882, paired +0.009 [+0.008, +0.011]; ordinary acc ref 0.871 arm 0.880, paired +0.009 [+0.007, +0.010]
- C_minus_A sensitivity_arrangement_reassignment: +0.158 [+0.154, +0.162]
- C_minus_A sensitivity_content_replacement: -0.024 [-0.030, -0.019]
- C_minus_A sensitivity_geometry_replacement: +0.055 [+0.048, +0.061]
- C_minus_A relation_depth_per_image_correctness: +0.013 [+0.011, +0.016]
- C_minus_A relation_depth_identical_records: 181924 identical records (ref-only 28, arm-only 868); balanced acc ref 0.886 arm 0.900, paired +0.014 [+0.012, +0.016]; ordinary acc ref 0.890 arm 0.903, paired +0.013 [+0.011, +0.015]
- C_minus_A relation_occlusion_per_image_correctness: +0.012 [+0.006, +0.017]
- C_minus_A relation_occlusion_identical_records: 117038 identical records (ref-only 16, arm-only 596); balanced acc ref 0.738 arm 0.743, paired +0.006 [-0.002, +0.015]; ordinary acc ref 0.664 arm 0.675, paired +0.011 [+0.006, +0.017]
- C_minus_A relation_touch_per_image_correctness: +0.007 [+0.006, +0.009]
- C_minus_A relation_touch_identical_records: 328544 identical records (ref-only 70, arm-only 2598); balanced acc ref 0.873 arm 0.880, paired +0.007 [+0.006, +0.009]; ordinary acc ref 0.871 arm 0.878, paired +0.007 [+0.006, +0.009]
- D_minus_A sensitivity_arrangement_reassignment: +0.464 [+0.456, +0.472]
- D_minus_A sensitivity_content_replacement: -0.003 [-0.009, +0.003]
- D_minus_A sensitivity_geometry_replacement: +0.106 [+0.098, +0.114]
- D_minus_A relation_depth_per_image_correctness: +0.031 [+0.029, +0.033]
- D_minus_A relation_depth_identical_records: 181952 identical records (ref-only 0, arm-only 920); balanced acc ref 0.886 arm 0.917, paired +0.032 [+0.030, +0.034]; ordinary acc ref 0.890 arm 0.921, paired +0.031 [+0.029, +0.033]
- D_minus_A relation_occlusion_per_image_correctness: +0.035 [+0.028, +0.041]
- D_minus_A relation_occlusion_identical_records: 117054 identical records (ref-only 0, arm-only 632); balanced acc ref 0.738 arm 0.754, paired +0.016 [+0.006, +0.026]; ordinary acc ref 0.664 arm 0.699, paired +0.035 [+0.030, +0.042]
- D_minus_A relation_touch_per_image_correctness: +0.015 [+0.014, +0.017]
- D_minus_A relation_touch_identical_records: 328614 identical records (ref-only 0, arm-only 2794); balanced acc ref 0.873 arm 0.888, paired +0.016 [+0.014, +0.017]; ordinary acc ref 0.871 arm 0.886, paired +0.015 [+0.013, +0.017]
- C_minus_B sensitivity_arrangement_reassignment: +0.112 [+0.109, +0.114]
- C_minus_B sensitivity_content_replacement: -0.002 [-0.006, +0.003]
- C_minus_B sensitivity_geometry_replacement: +0.040 [+0.037, +0.043]
- C_minus_B relation_depth_per_image_correctness: -0.000 [-0.002, +0.002]
- C_minus_B relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.900, paired -0.000 [-0.002, +0.001]; ordinary acc ref 0.904 arm 0.903, paired -0.001 [-0.002, +0.001]
- C_minus_B relation_occlusion_per_image_correctness: +0.016 [+0.010, +0.022]
- C_minus_B relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.743, paired -0.005 [-0.013, +0.004]; ordinary acc ref 0.660 arm 0.674, paired +0.014 [+0.008, +0.020]
- C_minus_B relation_touch_per_image_correctness: -0.002 [-0.003, -0.001]
- C_minus_B relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.880, paired -0.002 [-0.003, -0.001]; ordinary acc ref 0.880 arm 0.878, paired -0.002 [-0.003, -0.001]
- D_minus_B sensitivity_arrangement_reassignment: +0.417 [+0.409, +0.425]
- D_minus_B sensitivity_content_replacement: +0.019 [+0.013, +0.025]
- D_minus_B sensitivity_geometry_replacement: +0.091 [+0.086, +0.096]
- D_minus_B relation_depth_per_image_correctness: +0.018 [+0.015, +0.020]
- D_minus_B relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.900 arm 0.917, paired +0.017 [+0.015, +0.020]; ordinary acc ref 0.904 arm 0.921, paired +0.017 [+0.015, +0.019]
- D_minus_B relation_occlusion_per_image_correctness: +0.039 [+0.034, +0.044]
- D_minus_B relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.748 arm 0.755, paired +0.007 [-0.003, +0.017]; ordinary acc ref 0.660 arm 0.698, paired +0.039 [+0.033, +0.045]
- D_minus_B relation_touch_per_image_correctness: +0.006 [+0.005, +0.008]
- D_minus_B relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.882 arm 0.888, paired +0.006 [+0.005, +0.008]; ordinary acc ref 0.880 arm 0.886, paired +0.006 [+0.005, +0.008]
- D_minus_C sensitivity_arrangement_reassignment: +0.306 [+0.295, +0.315]
- D_minus_C sensitivity_content_replacement: +0.020 [+0.016, +0.025]
- D_minus_C sensitivity_geometry_replacement: +0.051 [+0.046, +0.056]
- D_minus_C relation_depth_per_image_correctness: +0.018 [+0.016, +0.020]
- D_minus_C relation_depth_identical_records: 182792 identical records (ref-only 0, arm-only 80); balanced acc ref 0.900 arm 0.917, paired +0.018 [+0.016, +0.020]; ordinary acc ref 0.903 arm 0.921, paired +0.018 [+0.016, +0.019]
- D_minus_C relation_occlusion_per_image_correctness: +0.023 [+0.018, +0.028]
- D_minus_C relation_occlusion_identical_records: 117634 identical records (ref-only 0, arm-only 52); balanced acc ref 0.743 arm 0.755, paired +0.012 [+0.001, +0.020]; ordinary acc ref 0.674 arm 0.698, paired +0.025 [+0.020, +0.029]
- D_minus_C relation_touch_per_image_correctness: +0.008 [+0.007, +0.009]
- D_minus_C relation_touch_identical_records: 331142 identical records (ref-only 0, arm-only 266); balanced acc ref 0.880 arm 0.888, paired +0.009 [+0.007, +0.010]; ordinary acc ref 0.878 arm 0.886, paired +0.008 [+0.007, +0.009]
