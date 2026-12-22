# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)

| measure | B_S1b | B_S2b | B_W128 | B_W128skip |
|---|---|---|---|---|
| test rows | 5919 | 5919 | 5919 | 5919 |
| full model withheld depth, matched exposure (PER-GRID) | 0.975 | 0.975 | 0.978 | 0.978 |
| refit margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − content-scrambled | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − relations reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| refit margin full − attention reassigned | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| image-code depth (own grid targets), full | 0.757 | 0.738 | 0.796 | 0.767 |
| code margin full − prior | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| code margin full − geometry-only | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] | +nan [+nan, +nan] |
| sensitivity arrangement / content / geometry | 0.50 / 0.80 / 0.52 | 0.41 / 0.86 / 0.44 | 0.50 / 0.86 / 0.56 | 0.47 / 0.87 / 0.48 |
| relation probes depth / occlusion / touch | 0.900 / 0.748 / 0.882 | 0.894 / 0.731 / 0.879 | 0.905 / 0.755 / 0.886 | 0.902 / 0.746 / 0.885 |
| patterns FVU val / test | 0.248 / 0.244 | 0.273 / 0.270 | 0.351 / 0.345 | 0.357 / 0.352 |
| patterns depend on both / arrangement only / content only | 0.492 / 0.324 / 0.109 | 0.488 / 0.309 / 0.176 | 0.406 / 0.285 / 0.172 | 0.453 / 0.270 / 0.188 |
| patterns stability (null max) | 0.663 (0.167) | 0.674 (0.166) | 0.710 (0.118) | 0.687 (0.118) |
| patterns within / across sequence cosine | 0.718 / 0.598 | 0.741 / 0.623 | 0.725 / 0.580 | 0.700 / 0.572 |

## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)

| arm | grid | deviation R² | scale-free R² |
|---|---|---|---|
| B_S1b | 11 | 0.764 [0.753, 0.775] | 0.738 |
| B_S2b | 11 | 0.746 [0.737, 0.756] | 0.724 |
| B_W128 | 11 | 0.800 [0.791, 0.809] | 0.777 |
| B_W128skip | 11 | 0.772 [0.763, 0.782] | 0.746 |

paired B_S2b_minus_B_S1b: -0.017 [-0.021, -0.014]

paired B_S2b_minus_B_S1b_33x33: -0.018 [-0.021, -0.014]

paired B_W128_minus_B_S1b: +0.036 [+0.032, +0.040]

paired B_W128_minus_B_S1b_33x33: +0.037 [+0.034, +0.041]

paired B_W128skip_minus_B_S1b: +0.009 [+0.006, +0.012]

paired B_W128skip_minus_B_S1b_33x33: +0.010 [+0.007, +0.013]

paired B_W128_minus_B_S2b: +0.053 [+0.050, +0.057]

paired B_W128_minus_B_S2b_33x33: +0.055 [+0.051, +0.059]

paired B_W128skip_minus_B_S2b: +0.026 [+0.023, +0.029]

paired B_W128skip_minus_B_S2b_33x33: +0.028 [+0.024, +0.031]

paired B_W128skip_minus_B_W128: -0.028 [-0.032, -0.024]

paired B_W128skip_minus_B_W128_33x33: -0.027 [-0.031, -0.023]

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
- B_W128_minus_B_S1b sensitivity_arrangement_reassignment: +0.003 [-0.000, +0.006]
- B_W128_minus_B_S1b sensitivity_content_replacement: +0.053 [+0.049, +0.056]
- B_W128_minus_B_S1b sensitivity_geometry_replacement: +0.044 [+0.041, +0.047]
- B_W128_minus_B_S1b relation_depth_per_image_correctness: +0.005 [+0.003, +0.007]
- B_W128_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.905, paired +0.005 [+0.003, +0.007]; ordinary acc ref 0.904 arm 0.908, paired +0.004 [+0.003, +0.006]
- B_W128_minus_B_S1b relation_occlusion_per_image_correctness: +0.016 [+0.012, +0.020]
- B_W128_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.755, paired +0.007 [-0.001, +0.016]; ordinary acc ref 0.660 arm 0.675, paired +0.015 [+0.011, +0.019]
- B_W128_minus_B_S1b relation_touch_per_image_correctness: +0.003 [+0.002, +0.004]
- B_W128_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.886, paired +0.004 [+0.003, +0.005]; ordinary acc ref 0.880 arm 0.883, paired +0.003 [+0.002, +0.004]
- B_W128skip_minus_B_S1b sensitivity_arrangement_reassignment: -0.027 [-0.029, -0.024]
- B_W128skip_minus_B_S1b sensitivity_content_replacement: +0.061 [+0.056, +0.065]
- B_W128skip_minus_B_S1b sensitivity_geometry_replacement: -0.037 [-0.039, -0.034]
- B_W128skip_minus_B_S1b relation_depth_per_image_correctness: +0.002 [+0.001, +0.004]
- B_W128skip_minus_B_S1b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.900 arm 0.902, paired +0.002 [+0.001, +0.004]; ordinary acc ref 0.904 arm 0.906, paired +0.002 [+0.001, +0.004]
- B_W128skip_minus_B_S1b relation_occlusion_per_image_correctness: +0.010 [+0.007, +0.014]
- B_W128skip_minus_B_S1b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.748 arm 0.746, paired -0.002 [-0.009, +0.004]; ordinary acc ref 0.660 arm 0.670, paired +0.010 [+0.006, +0.014]
- B_W128skip_minus_B_S1b relation_touch_per_image_correctness: +0.003 [+0.002, +0.004]
- B_W128skip_minus_B_S1b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.882 arm 0.885, paired +0.003 [+0.002, +0.004]; ordinary acc ref 0.880 arm 0.883, paired +0.003 [+0.002, +0.004]
- B_W128_minus_B_S2b sensitivity_arrangement_reassignment: +0.090 [+0.088, +0.093]
- B_W128_minus_B_S2b sensitivity_content_replacement: +0.001 [-0.003, +0.005]
- B_W128_minus_B_S2b sensitivity_geometry_replacement: +0.121 [+0.119, +0.124]
- B_W128_minus_B_S2b relation_depth_per_image_correctness: +0.010 [+0.008, +0.012]
- B_W128_minus_B_S2b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.894 arm 0.905, paired +0.010 [+0.009, +0.012]; ordinary acc ref 0.898 arm 0.908, paired +0.010 [+0.008, +0.012]
- B_W128_minus_B_S2b relation_occlusion_per_image_correctness: +0.011 [+0.007, +0.016]
- B_W128_minus_B_S2b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.731 arm 0.755, paired +0.024 [+0.017, +0.031]; ordinary acc ref 0.667 arm 0.675, paired +0.008 [+0.004, +0.012]
- B_W128_minus_B_S2b relation_touch_per_image_correctness: +0.006 [+0.005, +0.007]
- B_W128_minus_B_S2b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.879 arm 0.886, paired +0.006 [+0.005, +0.007]; ordinary acc ref 0.878 arm 0.883, paired +0.006 [+0.005, +0.007]
- B_W128skip_minus_B_S2b sensitivity_arrangement_reassignment: +0.061 [+0.058, +0.064]
- B_W128skip_minus_B_S2b sensitivity_content_replacement: +0.009 [+0.005, +0.014]
- B_W128skip_minus_B_S2b sensitivity_geometry_replacement: +0.040 [+0.038, +0.042]
- B_W128skip_minus_B_S2b relation_depth_per_image_correctness: +0.007 [+0.005, +0.008]
- B_W128skip_minus_B_S2b relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.894 arm 0.902, paired +0.008 [+0.007, +0.010]; ordinary acc ref 0.898 arm 0.906, paired +0.008 [+0.007, +0.010]
- B_W128skip_minus_B_S2b relation_occlusion_per_image_correctness: +0.005 [+0.001, +0.010]
- B_W128skip_minus_B_S2b relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.731 arm 0.746, paired +0.015 [+0.007, +0.022]; ordinary acc ref 0.667 arm 0.670, paired +0.002 [-0.002, +0.007]
- B_W128skip_minus_B_S2b relation_touch_per_image_correctness: +0.005 [+0.004, +0.006]
- B_W128skip_minus_B_S2b relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.879 arm 0.885, paired +0.006 [+0.005, +0.007]; ordinary acc ref 0.878 arm 0.883, paired +0.005 [+0.004, +0.006]
- B_W128skip_minus_B_W128 sensitivity_arrangement_reassignment: -0.029 [-0.032, -0.027]
- B_W128skip_minus_B_W128 sensitivity_content_replacement: +0.008 [+0.005, +0.012]
- B_W128skip_minus_B_W128 sensitivity_geometry_replacement: -0.081 [-0.084, -0.079]
- B_W128skip_minus_B_W128 relation_depth_per_image_correctness: -0.003 [-0.005, -0.001]
- B_W128skip_minus_B_W128 relation_depth_identical_records: 182798 identical records (ref-only 0, arm-only 0); balanced acc ref 0.905 arm 0.902, paired -0.002 [-0.004, -0.001]; ordinary acc ref 0.908 arm 0.906, paired -0.002 [-0.003, -0.001]
- B_W128skip_minus_B_W128 relation_occlusion_per_image_correctness: -0.006 [-0.010, -0.002]
- B_W128skip_minus_B_W128 relation_occlusion_identical_records: 117640 identical records (ref-only 0, arm-only 0); balanced acc ref 0.755 arm 0.746, paired -0.009 [-0.017, -0.003]; ordinary acc ref 0.675 arm 0.670, paired -0.005 [-0.010, -0.001]
- B_W128skip_minus_B_W128 relation_touch_per_image_correctness: -0.001 [-0.002, +0.000]
- B_W128skip_minus_B_W128 relation_touch_identical_records: 331198 identical records (ref-only 0, arm-only 0); balanced acc ref 0.886 arm 0.885, paired -0.000 [-0.001, +0.001]; ordinary acc ref 0.883 arm 0.883, paired -0.001 [-0.002, +0.000]
