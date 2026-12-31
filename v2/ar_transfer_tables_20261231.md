# Attention/relationship transfer: fixed result tables

Generated from the bound completed analysis. Primary bands are simultaneous across eligible members of the fixed 15-endpoint family. Other intervals are pointwise, exploratory selected-block uncertainty. C/D is not variance explained.

## Primary cross-provider layout expectation

| Measurement | C/D | Simultaneous 95% band | Areas | Blocks | Status |
|---|---:|---|---:|---:|---|
| CLS-to-patch attention, layer 12 | 0.4931 | 0.3417 to 0.6444 | 43 | 29 | positive |
| CLS-to-patch attention, layer 18 | 0.4745 | 0.3151 to 0.6339 | 43 | 29 | positive |
| Angular separation of parts | 0.4146 | 0.2098 to 0.6194 | 42 | 28 | positive |
| Part elevation | 0.1727 | -0.1076 to 0.4531 | 42 | 28 | not_detected |
| Cosine of part azimuth difference | 0.2628 | 0.1152 to 0.4104 | 42 | 28 | positive |
| Part-to-part attention | 0.3283 | 0.1196 to 0.537 | 42 | 28 | positive |
| Attention × angular separation | 0.3349 | 0.1192 to 0.5506 | 42 | 28 | positive |
| Attention × source elevation | 0.2074 | -0.03234 to 0.4471 | 42 | 28 | not_detected |
| Attention × target elevation | 0.1499 | -0.07843 to 0.3782 | 42 | 28 | not_detected |
| Attention × cosine of azimuth difference | 0.3434 | 0.126 to 0.5607 | 42 | 28 | positive |
| Attention × sine of azimuth difference | 0.06356 | -0.1067 to 0.2338 | 42 | 28 | not_detected |
| Fraction of touching part pairs | 0.2503 | 0.08326 to 0.4173 | 42 | 28 | positive |
| Attention × touching | 0.2302 | 0.01479 to 0.4455 | 42 | 28 | positive |
| Depth order × sine of azimuth difference | 0.04444 | -0.1303 to 0.2192 | 42 | 28 | not_detected |
| Occlusion order × sine of azimuth difference | -0.03026 | -0.1557 to 0.09516 | 42 | 28 | not_detected |

## all: all registered aggregate cells

Intervals below use the primary 20 km scheme. The bound JSON retains all four geographic schemes, per-quartet C/D/energy, area scores and missing support.

| Arm | Stratum | Layout | Endpoint | Areas | Quartets | C/D | Pointwise 95% |
|---|---|---|---|---:|---:|---:|---|
| apple_repeat | common3 | AA | attention_conditional_L12 | 5 | 14 | 0.1277 | suppressed |
| apple_repeat | common3 | AA | attention_conditional_L18 | 5 | 14 | 0.3103 | suppressed |
| apple_repeat | common3 | AA | attention_raw_L12 | 5 | 14 | 0.09688 | suppressed |
| apple_repeat | common3 | AA | attention_raw_L18 | 5 | 14 | 0.2948 | suppressed |
| apple_repeat | common3 | AA | relation_angular_separation_rad | 5 | 14 | 0.2116 | suppressed |
| apple_repeat | common3 | AA | relation_attention | 5 | 14 | 0.804 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_angular_separation | 5 | 14 | 0.4366 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_cos_delta_azimuth | 5 | 14 | 0.7456 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_sin_delta_azimuth | 5 | 14 | -0.3464 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_source_elevation | 5 | 14 | 0.3855 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_target_elevation | 5 | 14 | 0.3447 | suppressed |
| apple_repeat | common3 | AA | relation_attention_x_touch | 5 | 14 | 0.592 | suppressed |
| apple_repeat | common3 | AA | relation_cos_delta_azimuth | 5 | 14 | 0.2763 | suppressed |
| apple_repeat | common3 | AA | relation_depth_order_x_sin_delta_azimuth | 5 | 14 | 0.3759 | suppressed |
| apple_repeat | common3 | AA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 14 | 0.0377 | suppressed |
| apple_repeat | common3 | AA | relation_source_elevation_rad | 5 | 14 | 0.4139 | suppressed |
| apple_repeat | common3 | AA | relation_touch_fraction | 5 | 14 | 0.2385 | suppressed |
| apple_repeat | common3 | AA | unitnorm_attention_conditional_L12 | 5 | 14 | 0.1956 | suppressed |
| apple_repeat | common3 | AA | unitnorm_attention_conditional_L18 | 5 | 14 | 0.4014 | suppressed |
| apple_repeat | common3 | AB | attention_conditional_L12 | 5 | 14 | 0.1621 | suppressed |
| apple_repeat | common3 | AB | attention_conditional_L18 | 5 | 14 | 0.2239 | suppressed |
| apple_repeat | common3 | AB | attention_raw_L12 | 5 | 14 | 0.1726 | suppressed |
| apple_repeat | common3 | AB | attention_raw_L18 | 5 | 14 | 0.2487 | suppressed |
| apple_repeat | common3 | AB | relation_angular_separation_rad | 5 | 14 | 0.4221 | suppressed |
| apple_repeat | common3 | AB | relation_attention | 5 | 14 | 0.676 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_angular_separation | 5 | 14 | 0.7235 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_cos_delta_azimuth | 5 | 14 | 0.6747 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_sin_delta_azimuth | 5 | 14 | 0.04059 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_source_elevation | 5 | 14 | 0.4695 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_target_elevation | 5 | 14 | 0.5682 | suppressed |
| apple_repeat | common3 | AB | relation_attention_x_touch | 5 | 14 | 0.6672 | suppressed |
| apple_repeat | common3 | AB | relation_cos_delta_azimuth | 5 | 14 | 0.3546 | suppressed |
| apple_repeat | common3 | AB | relation_depth_order_x_sin_delta_azimuth | 5 | 14 | 0.3861 | suppressed |
| apple_repeat | common3 | AB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 14 | 0.1165 | suppressed |
| apple_repeat | common3 | AB | relation_source_elevation_rad | 5 | 14 | 0.4723 | suppressed |
| apple_repeat | common3 | AB | relation_touch_fraction | 5 | 14 | 0.1686 | suppressed |
| apple_repeat | common3 | AB | unitnorm_attention_conditional_L12 | 5 | 14 | 0.2948 | suppressed |
| apple_repeat | common3 | AB | unitnorm_attention_conditional_L18 | 5 | 14 | 0.3109 | suppressed |
| apple_repeat | common3 | BA | attention_conditional_L12 | 5 | 14 | 0.2171 | suppressed |
| apple_repeat | common3 | BA | attention_conditional_L18 | 5 | 14 | 0.2932 | suppressed |
| apple_repeat | common3 | BA | attention_raw_L12 | 5 | 14 | 0.1804 | suppressed |
| apple_repeat | common3 | BA | attention_raw_L18 | 5 | 14 | 0.2859 | suppressed |
| apple_repeat | common3 | BA | relation_angular_separation_rad | 5 | 14 | 0.1172 | suppressed |
| apple_repeat | common3 | BA | relation_attention | 5 | 14 | 0.5997 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_angular_separation | 5 | 14 | 0.6741 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_cos_delta_azimuth | 5 | 14 | 0.6059 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_sin_delta_azimuth | 5 | 14 | 0.03473 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_source_elevation | 5 | 14 | 0.6294 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_target_elevation | 5 | 14 | 0.3998 | suppressed |
| apple_repeat | common3 | BA | relation_attention_x_touch | 5 | 14 | 0.5629 | suppressed |
| apple_repeat | common3 | BA | relation_cos_delta_azimuth | 5 | 14 | 0.2582 | suppressed |
| apple_repeat | common3 | BA | relation_depth_order_x_sin_delta_azimuth | 5 | 14 | 0.06575 | suppressed |
| apple_repeat | common3 | BA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 14 | 0.4049 | suppressed |
| apple_repeat | common3 | BA | relation_source_elevation_rad | 5 | 14 | 0.695 | suppressed |
| apple_repeat | common3 | BA | relation_touch_fraction | 5 | 14 | 0.333 | suppressed |
| apple_repeat | common3 | BA | unitnorm_attention_conditional_L12 | 5 | 14 | 0.2574 | suppressed |
| apple_repeat | common3 | BA | unitnorm_attention_conditional_L18 | 5 | 14 | 0.4833 | suppressed |
| apple_repeat | common3 | BB | attention_conditional_L12 | 5 | 14 | 0.2571 | suppressed |
| apple_repeat | common3 | BB | attention_conditional_L18 | 5 | 14 | 0.215 | suppressed |
| apple_repeat | common3 | BB | attention_raw_L12 | 5 | 14 | 0.2485 | suppressed |
| apple_repeat | common3 | BB | attention_raw_L18 | 5 | 14 | 0.2367 | suppressed |
| apple_repeat | common3 | BB | relation_angular_separation_rad | 5 | 14 | 0.238 | suppressed |
| apple_repeat | common3 | BB | relation_attention | 5 | 14 | 0.5261 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_angular_separation | 5 | 14 | 0.4041 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_cos_delta_azimuth | 5 | 14 | 0.6109 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_sin_delta_azimuth | 5 | 14 | 0.06418 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_source_elevation | 5 | 14 | 0.7086 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_target_elevation | 5 | 14 | 0.6001 | suppressed |
| apple_repeat | common3 | BB | relation_attention_x_touch | 5 | 14 | 0.7403 | suppressed |
| apple_repeat | common3 | BB | relation_cos_delta_azimuth | 5 | 14 | 0.1424 | suppressed |
| apple_repeat | common3 | BB | relation_depth_order_x_sin_delta_azimuth | 5 | 14 | 0.2821 | suppressed |
| apple_repeat | common3 | BB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 14 | 0.1826 | suppressed |
| apple_repeat | common3 | BB | relation_source_elevation_rad | 5 | 14 | 0.6913 | suppressed |
| apple_repeat | common3 | BB | relation_touch_fraction | 5 | 14 | 0.5005 | suppressed |
| apple_repeat | common3 | BB | unitnorm_attention_conditional_L12 | 5 | 14 | 0.3307 | suppressed |
| apple_repeat | common3 | BB | unitnorm_attention_conditional_L18 | 5 | 14 | 0.3994 | suppressed |
| apple_repeat | common3 | layout_expectation | attention_conditional_L12 | 5 | 14 | 0.1824 | suppressed |
| apple_repeat | common3 | layout_expectation | attention_conditional_L18 | 5 | 14 | 0.258 | suppressed |
| apple_repeat | common3 | layout_expectation | attention_raw_L12 | 5 | 14 | 0.1649 | suppressed |
| apple_repeat | common3 | layout_expectation | attention_raw_L18 | 5 | 14 | 0.2637 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_angular_separation_rad | 5 | 14 | 0.2466 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention | 5 | 14 | 0.6495 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_angular_separation | 5 | 14 | 0.5711 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_cos_delta_azimuth | 5 | 14 | 0.6661 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_sin_delta_azimuth | 5 | 14 | -0.06289 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_source_elevation | 5 | 14 | 0.5263 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_target_elevation | 5 | 14 | 0.4607 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_attention_x_touch | 5 | 14 | 0.6529 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_cos_delta_azimuth | 5 | 14 | 0.2955 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 5 | 14 | 0.285 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 5 | 14 | 0.143 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_source_elevation_rad | 5 | 14 | 0.5547 | suppressed |
| apple_repeat | common3 | layout_expectation | relation_touch_fraction | 5 | 14 | 0.3326 | suppressed |
| apple_repeat | common3 | layout_expectation | unitnorm_attention_conditional_L12 | 5 | 14 | 0.2675 | suppressed |
| apple_repeat | common3 | layout_expectation | unitnorm_attention_conditional_L18 | 5 | 14 | 0.4082 | suppressed |
| cross_provider | common3 | AA | attention_conditional_L12 | 5 | 29 | 0.7004 | suppressed |
| cross_provider | common3 | AA | attention_conditional_L18 | 5 | 29 | 0.5693 | suppressed |
| cross_provider | common3 | AA | attention_raw_L12 | 5 | 29 | 0.7448 | suppressed |
| cross_provider | common3 | AA | attention_raw_L18 | 5 | 29 | 0.6601 | suppressed |
| cross_provider | common3 | AA | relation_angular_separation_rad | 5 | 29 | 0.7417 | suppressed |
| cross_provider | common3 | AA | relation_attention | 5 | 29 | 0.6406 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_angular_separation | 5 | 29 | 0.744 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_cos_delta_azimuth | 5 | 29 | 0.7255 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_sin_delta_azimuth | 5 | 29 | 0.08197 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_source_elevation | 5 | 29 | 0.7775 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_target_elevation | 5 | 29 | 0.6856 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_touch | 5 | 29 | 0.5362 | suppressed |
| cross_provider | common3 | AA | relation_cos_delta_azimuth | 5 | 29 | 0.1695 | suppressed |
| cross_provider | common3 | AA | relation_depth_order_x_sin_delta_azimuth | 5 | 29 | 0.4521 | suppressed |
| cross_provider | common3 | AA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 29 | 0.1447 | suppressed |
| cross_provider | common3 | AA | relation_source_elevation_rad | 5 | 29 | 0.7501 | suppressed |
| cross_provider | common3 | AA | relation_touch_fraction | 5 | 29 | 0.2298 | suppressed |
| cross_provider | common3 | AA | unitnorm_attention_conditional_L12 | 5 | 29 | 0.4922 | suppressed |
| cross_provider | common3 | AA | unitnorm_attention_conditional_L18 | 5 | 29 | 0.5348 | suppressed |
| cross_provider | common3 | AB | attention_conditional_L12 | 5 | 29 | 0.682 | suppressed |
| cross_provider | common3 | AB | attention_conditional_L18 | 5 | 29 | 0.5376 | suppressed |
| cross_provider | common3 | AB | attention_raw_L12 | 5 | 29 | 0.7045 | suppressed |
| cross_provider | common3 | AB | attention_raw_L18 | 5 | 29 | 0.6059 | suppressed |
| cross_provider | common3 | AB | relation_angular_separation_rad | 5 | 29 | 0.5862 | suppressed |
| cross_provider | common3 | AB | relation_attention | 5 | 29 | 0.595 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_angular_separation | 5 | 29 | 0.5479 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_cos_delta_azimuth | 5 | 29 | 0.6793 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_sin_delta_azimuth | 5 | 29 | -0.2341 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_source_elevation | 5 | 29 | 0.8084 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_target_elevation | 5 | 29 | 0.7132 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_touch | 5 | 29 | 0.304 | suppressed |
| cross_provider | common3 | AB | relation_cos_delta_azimuth | 5 | 29 | 0.3299 | suppressed |
| cross_provider | common3 | AB | relation_depth_order_x_sin_delta_azimuth | 5 | 29 | -0.00331 | suppressed |
| cross_provider | common3 | AB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 29 | 0.2927 | suppressed |
| cross_provider | common3 | AB | relation_source_elevation_rad | 5 | 29 | 0.82 | suppressed |
| cross_provider | common3 | AB | relation_touch_fraction | 5 | 29 | 0.07059 | suppressed |
| cross_provider | common3 | AB | unitnorm_attention_conditional_L12 | 5 | 29 | 0.4674 | suppressed |
| cross_provider | common3 | AB | unitnorm_attention_conditional_L18 | 5 | 29 | 0.5937 | suppressed |
| cross_provider | common3 | BA | attention_conditional_L12 | 5 | 29 | 0.7072 | suppressed |
| cross_provider | common3 | BA | attention_conditional_L18 | 5 | 29 | 0.5922 | suppressed |
| cross_provider | common3 | BA | attention_raw_L12 | 5 | 29 | 0.7445 | suppressed |
| cross_provider | common3 | BA | attention_raw_L18 | 5 | 29 | 0.6601 | suppressed |
| cross_provider | common3 | BA | relation_angular_separation_rad | 5 | 29 | 0.7429 | suppressed |
| cross_provider | common3 | BA | relation_attention | 5 | 29 | 0.2206 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_angular_separation | 5 | 29 | 0.6064 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_cos_delta_azimuth | 5 | 29 | 0.5342 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_sin_delta_azimuth | 5 | 29 | -0.1247 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_source_elevation | 5 | 29 | 0.7358 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_target_elevation | 5 | 29 | 0.5892 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_touch | 5 | 29 | 0.3031 | suppressed |
| cross_provider | common3 | BA | relation_cos_delta_azimuth | 5 | 29 | 0.5354 | suppressed |
| cross_provider | common3 | BA | relation_depth_order_x_sin_delta_azimuth | 5 | 29 | 0.01232 | suppressed |
| cross_provider | common3 | BA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 29 | 0.1053 | suppressed |
| cross_provider | common3 | BA | relation_source_elevation_rad | 5 | 29 | 0.7359 | suppressed |
| cross_provider | common3 | BA | relation_touch_fraction | 5 | 29 | 0.5467 | suppressed |
| cross_provider | common3 | BA | unitnorm_attention_conditional_L12 | 5 | 29 | 0.4836 | suppressed |
| cross_provider | common3 | BA | unitnorm_attention_conditional_L18 | 5 | 29 | 0.5443 | suppressed |
| cross_provider | common3 | BB | attention_conditional_L12 | 5 | 29 | 0.6735 | suppressed |
| cross_provider | common3 | BB | attention_conditional_L18 | 5 | 29 | 0.5669 | suppressed |
| cross_provider | common3 | BB | attention_raw_L12 | 5 | 29 | 0.6984 | suppressed |
| cross_provider | common3 | BB | attention_raw_L18 | 5 | 29 | 0.6227 | suppressed |
| cross_provider | common3 | BB | relation_angular_separation_rad | 5 | 29 | 0.7564 | suppressed |
| cross_provider | common3 | BB | relation_attention | 5 | 29 | 0.3026 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_angular_separation | 5 | 29 | 0.5058 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_cos_delta_azimuth | 5 | 29 | 0.6896 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_sin_delta_azimuth | 5 | 29 | -0.2898 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_source_elevation | 5 | 29 | 0.7538 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_target_elevation | 5 | 29 | 0.6283 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_touch | 5 | 29 | 0.1886 | suppressed |
| cross_provider | common3 | BB | relation_cos_delta_azimuth | 5 | 29 | 0.2693 | suppressed |
| cross_provider | common3 | BB | relation_depth_order_x_sin_delta_azimuth | 5 | 29 | -0.03535 | suppressed |
| cross_provider | common3 | BB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 29 | -0.01767 | suppressed |
| cross_provider | common3 | BB | relation_source_elevation_rad | 5 | 29 | 0.7856 | suppressed |
| cross_provider | common3 | BB | relation_touch_fraction | 5 | 29 | 0.3677 | suppressed |
| cross_provider | common3 | BB | unitnorm_attention_conditional_L12 | 5 | 29 | 0.4413 | suppressed |
| cross_provider | common3 | BB | unitnorm_attention_conditional_L18 | 5 | 29 | 0.6074 | suppressed |
| cross_provider | common3 | layout_expectation | attention_conditional_L12 | 5 | 29 | 0.6921 | suppressed |
| cross_provider | common3 | layout_expectation | attention_conditional_L18 | 5 | 29 | 0.5657 | suppressed |
| cross_provider | common3 | layout_expectation | attention_raw_L12 | 5 | 29 | 0.723 | suppressed |
| cross_provider | common3 | layout_expectation | attention_raw_L18 | 5 | 29 | 0.6359 | suppressed |
| cross_provider | common3 | layout_expectation | relation_angular_separation_rad | 5 | 29 | 0.7261 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention | 5 | 29 | 0.4638 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_angular_separation | 5 | 29 | 0.6263 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_cos_delta_azimuth | 5 | 29 | 0.661 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_sin_delta_azimuth | 5 | 29 | -0.08051 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_source_elevation | 5 | 29 | 0.7642 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_target_elevation | 5 | 29 | 0.6492 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_touch | 5 | 29 | 0.3355 | suppressed |
| cross_provider | common3 | layout_expectation | relation_cos_delta_azimuth | 5 | 29 | 0.2913 | suppressed |
| cross_provider | common3 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 5 | 29 | 0.1544 | suppressed |
| cross_provider | common3 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 5 | 29 | 0.2133 | suppressed |
| cross_provider | common3 | layout_expectation | relation_source_elevation_rad | 5 | 29 | 0.7616 | suppressed |
| cross_provider | common3 | layout_expectation | relation_touch_fraction | 5 | 29 | 0.2937 | suppressed |
| cross_provider | common3 | layout_expectation | unitnorm_attention_conditional_L12 | 5 | 29 | 0.4728 | suppressed |
| cross_provider | common3 | layout_expectation | unitnorm_attention_conditional_L18 | 5 | 29 | 0.5679 | suppressed |
| google_repeat | common3 | AA | attention_conditional_L12 | 5 | 5 | 0.1426 | suppressed |
| google_repeat | common3 | AA | attention_conditional_L18 | 5 | 5 | -0.02529 | suppressed |
| google_repeat | common3 | AA | attention_raw_L12 | 5 | 5 | 0.09967 | suppressed |
| google_repeat | common3 | AA | attention_raw_L18 | 5 | 5 | -0.03255 | suppressed |
| google_repeat | common3 | AA | relation_angular_separation_rad | 5 | 5 | -0.1131 | suppressed |
| google_repeat | common3 | AA | relation_attention | 5 | 5 | -0.2124 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_angular_separation | 5 | 5 | 0.4479 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_cos_delta_azimuth | 5 | 5 | -0.6274 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_sin_delta_azimuth | 5 | 5 | 0.1884 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_source_elevation | 5 | 5 | 0.1729 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_target_elevation | 5 | 5 | 0.5166 | suppressed |
| google_repeat | common3 | AA | relation_attention_x_touch | 5 | 5 | -0.4148 | suppressed |
| google_repeat | common3 | AA | relation_cos_delta_azimuth | 5 | 5 | 0.1769 | suppressed |
| google_repeat | common3 | AA | relation_depth_order_x_sin_delta_azimuth | 5 | 5 | -0.05316 | suppressed |
| google_repeat | common3 | AA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 5 | -0.02533 | suppressed |
| google_repeat | common3 | AA | relation_source_elevation_rad | 5 | 5 | 0.5985 | suppressed |
| google_repeat | common3 | AA | relation_touch_fraction | 5 | 5 | -0.1495 | suppressed |
| google_repeat | common3 | AA | unitnorm_attention_conditional_L12 | 5 | 5 | 0.2183 | suppressed |
| google_repeat | common3 | AA | unitnorm_attention_conditional_L18 | 5 | 5 | 0.01729 | suppressed |
| google_repeat | common3 | AB | attention_conditional_L12 | 5 | 5 | -0.04058 | suppressed |
| google_repeat | common3 | AB | attention_conditional_L18 | 5 | 5 | -0.05195 | suppressed |
| google_repeat | common3 | AB | attention_raw_L12 | 5 | 5 | -0.01698 | suppressed |
| google_repeat | common3 | AB | attention_raw_L18 | 5 | 5 | -0.05199 | suppressed |
| google_repeat | common3 | AB | relation_angular_separation_rad | 5 | 5 | 0.09377 | suppressed |
| google_repeat | common3 | AB | relation_attention | 5 | 5 | -0.02126 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_angular_separation | 5 | 5 | 0.05699 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_cos_delta_azimuth | 5 | 5 | -0.407 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_sin_delta_azimuth | 5 | 5 | -0.09107 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_source_elevation | 5 | 5 | 0.2457 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_target_elevation | 5 | 5 | 0.266 | suppressed |
| google_repeat | common3 | AB | relation_attention_x_touch | 5 | 5 | -0.4221 | suppressed |
| google_repeat | common3 | AB | relation_cos_delta_azimuth | 5 | 5 | -0.3608 | suppressed |
| google_repeat | common3 | AB | relation_depth_order_x_sin_delta_azimuth | 5 | 5 | -0.1782 | suppressed |
| google_repeat | common3 | AB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 5 | 0.2204 | suppressed |
| google_repeat | common3 | AB | relation_source_elevation_rad | 5 | 5 | 0.1492 | suppressed |
| google_repeat | common3 | AB | relation_touch_fraction | 5 | 5 | -0.1889 | suppressed |
| google_repeat | common3 | AB | unitnorm_attention_conditional_L12 | 5 | 5 | 0.1428 | suppressed |
| google_repeat | common3 | AB | unitnorm_attention_conditional_L18 | 5 | 5 | 0.01327 | suppressed |
| google_repeat | common3 | BA | attention_conditional_L12 | 5 | 5 | 0.09511 | suppressed |
| google_repeat | common3 | BA | attention_conditional_L18 | 5 | 5 | -0.05244 | suppressed |
| google_repeat | common3 | BA | attention_raw_L12 | 5 | 5 | 0.04216 | suppressed |
| google_repeat | common3 | BA | attention_raw_L18 | 5 | 5 | -0.07679 | suppressed |
| google_repeat | common3 | BA | relation_angular_separation_rad | 5 | 5 | 0.04887 | suppressed |
| google_repeat | common3 | BA | relation_attention | 5 | 5 | -0.7138 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_angular_separation | 5 | 5 | 0.331 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_cos_delta_azimuth | 5 | 5 | -0.4696 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_sin_delta_azimuth | 5 | 5 | 0.2917 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_source_elevation | 5 | 5 | 0.05559 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_target_elevation | 5 | 5 | 0.2025 | suppressed |
| google_repeat | common3 | BA | relation_attention_x_touch | 5 | 5 | -0.202 | suppressed |
| google_repeat | common3 | BA | relation_cos_delta_azimuth | 5 | 5 | -0.07954 | suppressed |
| google_repeat | common3 | BA | relation_depth_order_x_sin_delta_azimuth | 5 | 5 | -0.03943 | suppressed |
| google_repeat | common3 | BA | relation_occlusion_order_x_sin_delta_azimuth | 5 | 5 | 0.1237 | suppressed |
| google_repeat | common3 | BA | relation_source_elevation_rad | 5 | 5 | -0.02071 | suppressed |
| google_repeat | common3 | BA | relation_touch_fraction | 5 | 5 | 0.3069 | suppressed |
| google_repeat | common3 | BA | unitnorm_attention_conditional_L12 | 5 | 5 | 0.05172 | suppressed |
| google_repeat | common3 | BA | unitnorm_attention_conditional_L18 | 5 | 5 | 0.07267 | suppressed |
| google_repeat | common3 | BB | attention_conditional_L12 | 5 | 5 | -0.09098 | suppressed |
| google_repeat | common3 | BB | attention_conditional_L18 | 5 | 5 | -0.08964 | suppressed |
| google_repeat | common3 | BB | attention_raw_L12 | 5 | 5 | -0.05983 | suppressed |
| google_repeat | common3 | BB | attention_raw_L18 | 5 | 5 | -0.09621 | suppressed |
| google_repeat | common3 | BB | relation_angular_separation_rad | 5 | 5 | 0.1099 | suppressed |
| google_repeat | common3 | BB | relation_attention | 5 | 5 | -0.1552 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_angular_separation | 5 | 5 | 0.1853 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_cos_delta_azimuth | 5 | 5 | -0.08254 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_sin_delta_azimuth | 5 | 5 | 0.5548 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_source_elevation | 5 | 5 | 0.1022 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_target_elevation | 5 | 5 | 0.1268 | suppressed |
| google_repeat | common3 | BB | relation_attention_x_touch | 5 | 5 | -0.04989 | suppressed |
| google_repeat | common3 | BB | relation_cos_delta_azimuth | 5 | 5 | 0.1436 | suppressed |
| google_repeat | common3 | BB | relation_depth_order_x_sin_delta_azimuth | 5 | 5 | 0.5198 | suppressed |
| google_repeat | common3 | BB | relation_occlusion_order_x_sin_delta_azimuth | 5 | 5 | 0.2248 | suppressed |
| google_repeat | common3 | BB | relation_source_elevation_rad | 5 | 5 | -0.1566 | suppressed |
| google_repeat | common3 | BB | relation_touch_fraction | 5 | 5 | 0.165 | suppressed |
| google_repeat | common3 | BB | unitnorm_attention_conditional_L12 | 5 | 5 | -0.02321 | suppressed |
| google_repeat | common3 | BB | unitnorm_attention_conditional_L18 | 5 | 5 | 0.04516 | suppressed |
| google_repeat | common3 | layout_expectation | attention_conditional_L12 | 5 | 5 | 0.02813 | suppressed |
| google_repeat | common3 | layout_expectation | attention_conditional_L18 | 5 | 5 | -0.0569 | suppressed |
| google_repeat | common3 | layout_expectation | attention_raw_L12 | 5 | 5 | 0.01755 | suppressed |
| google_repeat | common3 | layout_expectation | attention_raw_L18 | 5 | 5 | -0.06535 | suppressed |
| google_repeat | common3 | layout_expectation | relation_angular_separation_rad | 5 | 5 | -0.06023 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention | 5 | 5 | -0.3323 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_angular_separation | 5 | 5 | 0.2711 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_cos_delta_azimuth | 5 | 5 | -0.264 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_sin_delta_azimuth | 5 | 5 | 0.2976 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_source_elevation | 5 | 5 | 0.232 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_target_elevation | 5 | 5 | 0.263 | suppressed |
| google_repeat | common3 | layout_expectation | relation_attention_x_touch | 5 | 5 | -0.2051 | suppressed |
| google_repeat | common3 | layout_expectation | relation_cos_delta_azimuth | 5 | 5 | 0.02151 | suppressed |
| google_repeat | common3 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 5 | 5 | 0.05915 | suppressed |
| google_repeat | common3 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 5 | 5 | 0.1716 | suppressed |
| google_repeat | common3 | layout_expectation | relation_source_elevation_rad | 5 | 5 | 0.1344 | suppressed |
| google_repeat | common3 | layout_expectation | relation_touch_fraction | 5 | 5 | 0.06074 | suppressed |
| google_repeat | common3 | layout_expectation | unitnorm_attention_conditional_L12 | 5 | 5 | 0.1009 | suppressed |
| google_repeat | common3 | layout_expectation | unitnorm_attention_conditional_L18 | 5 | 5 | 0.04005 | suppressed |
| cross_provider | crossgap180 | AA | attention_conditional_L12 | 1 | 6 | 0.8873 | suppressed |
| cross_provider | crossgap180 | AA | attention_conditional_L18 | 1 | 6 | 0.8281 | suppressed |
| cross_provider | crossgap180 | AA | attention_raw_L12 | 1 | 6 | 0.868 | suppressed |
| cross_provider | crossgap180 | AA | attention_raw_L18 | 1 | 6 | 0.8825 | suppressed |
| cross_provider | crossgap180 | AA | relation_angular_separation_rad | 1 | 6 | 0.9518 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention | 1 | 6 | -0.5375 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_angular_separation | 1 | 6 | 0.5965 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_cos_delta_azimuth | 1 | 6 | 0.2673 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_sin_delta_azimuth | 1 | 6 | 0.3327 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_source_elevation | 1 | 6 | 0.2872 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_target_elevation | 1 | 6 | 0.3967 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_touch | 1 | 6 | 0.9549 | suppressed |
| cross_provider | crossgap180 | AA | relation_cos_delta_azimuth | 1 | 6 | 0.7873 | suppressed |
| cross_provider | crossgap180 | AA | relation_depth_order_x_sin_delta_azimuth | 1 | 6 | 0.5268 | suppressed |
| cross_provider | crossgap180 | AA | relation_occlusion_order_x_sin_delta_azimuth | 1 | 6 | 0.9097 | suppressed |
| cross_provider | crossgap180 | AA | relation_source_elevation_rad | 1 | 6 | 0.4894 | suppressed |
| cross_provider | crossgap180 | AA | relation_touch_fraction | 1 | 6 | 0.8691 | suppressed |
| cross_provider | crossgap180 | AA | unitnorm_attention_conditional_L12 | 1 | 6 | 0.9376 | suppressed |
| cross_provider | crossgap180 | AA | unitnorm_attention_conditional_L18 | 1 | 6 | 0.7937 | suppressed |
| cross_provider | crossgap180 | AB | attention_conditional_L12 | 1 | 6 | 0.861 | suppressed |
| cross_provider | crossgap180 | AB | attention_conditional_L18 | 1 | 6 | 0.7447 | suppressed |
| cross_provider | crossgap180 | AB | attention_raw_L12 | 1 | 6 | 0.8689 | suppressed |
| cross_provider | crossgap180 | AB | attention_raw_L18 | 1 | 6 | 0.7875 | suppressed |
| cross_provider | crossgap180 | AB | relation_angular_separation_rad | 1 | 6 | 0.7233 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention | 1 | 6 | -0.6534 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_angular_separation | 1 | 6 | 0.4464 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_cos_delta_azimuth | 1 | 6 | 0.8871 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_sin_delta_azimuth | 1 | 6 | 0.06021 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_source_elevation | 1 | 6 | 0.2411 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_target_elevation | 1 | 6 | 0.835 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_touch | 1 | 6 | 0.9427 | suppressed |
| cross_provider | crossgap180 | AB | relation_cos_delta_azimuth | 1 | 6 | 0.7212 | suppressed |
| cross_provider | crossgap180 | AB | relation_depth_order_x_sin_delta_azimuth | 1 | 6 | -0.09967 | suppressed |
| cross_provider | crossgap180 | AB | relation_occlusion_order_x_sin_delta_azimuth | 1 | 6 | -0.5182 | suppressed |
| cross_provider | crossgap180 | AB | relation_source_elevation_rad | 1 | 6 | 0.4865 | suppressed |
| cross_provider | crossgap180 | AB | relation_touch_fraction | 1 | 6 | 0.6789 | suppressed |
| cross_provider | crossgap180 | AB | unitnorm_attention_conditional_L12 | 1 | 6 | 0.9311 | suppressed |
| cross_provider | crossgap180 | AB | unitnorm_attention_conditional_L18 | 1 | 6 | 0.7888 | suppressed |
| cross_provider | crossgap180 | BA | attention_conditional_L12 | 1 | 6 | 0.8683 | suppressed |
| cross_provider | crossgap180 | BA | attention_conditional_L18 | 1 | 6 | 0.809 | suppressed |
| cross_provider | crossgap180 | BA | attention_raw_L12 | 1 | 6 | 0.8686 | suppressed |
| cross_provider | crossgap180 | BA | attention_raw_L18 | 1 | 6 | 0.8502 | suppressed |
| cross_provider | crossgap180 | BA | relation_angular_separation_rad | 1 | 6 | 0.9568 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention | 1 | 6 | -0.1506 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_angular_separation | 1 | 6 | 0.9865 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_cos_delta_azimuth | 1 | 6 | 0.301 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_sin_delta_azimuth | 1 | 6 | 0.07359 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_source_elevation | 1 | 6 | 0.6395 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_target_elevation | 1 | 6 | 0.4708 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_touch | 1 | 6 | 0.987 | suppressed |
| cross_provider | crossgap180 | BA | relation_cos_delta_azimuth | 1 | 6 | 0.6362 | suppressed |
| cross_provider | crossgap180 | BA | relation_depth_order_x_sin_delta_azimuth | 1 | 6 | -0.2321 | suppressed |
| cross_provider | crossgap180 | BA | relation_occlusion_order_x_sin_delta_azimuth | 1 | 6 | 0.02606 | suppressed |
| cross_provider | crossgap180 | BA | relation_source_elevation_rad | 1 | 6 | 0.7096 | suppressed |
| cross_provider | crossgap180 | BA | relation_touch_fraction | 1 | 6 | 0.9712 | suppressed |
| cross_provider | crossgap180 | BA | unitnorm_attention_conditional_L12 | 1 | 6 | 0.9284 | suppressed |
| cross_provider | crossgap180 | BA | unitnorm_attention_conditional_L18 | 1 | 6 | 0.7668 | suppressed |
| cross_provider | crossgap180 | BB | attention_conditional_L12 | 1 | 6 | 0.8617 | suppressed |
| cross_provider | crossgap180 | BB | attention_conditional_L18 | 1 | 6 | 0.8129 | suppressed |
| cross_provider | crossgap180 | BB | attention_raw_L12 | 1 | 6 | 0.8795 | suppressed |
| cross_provider | crossgap180 | BB | attention_raw_L18 | 1 | 6 | 0.8207 | suppressed |
| cross_provider | crossgap180 | BB | relation_angular_separation_rad | 1 | 6 | 0.7568 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention | 1 | 6 | -0.2843 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_angular_separation | 1 | 6 | 0.9285 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_cos_delta_azimuth | 1 | 6 | 0.8376 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_sin_delta_azimuth | 1 | 6 | 0.1543 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_source_elevation | 1 | 6 | 0.6152 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_target_elevation | 1 | 6 | 0.9084 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_touch | 1 | 6 | 0.9966 | suppressed |
| cross_provider | crossgap180 | BB | relation_cos_delta_azimuth | 1 | 6 | 0.4746 | suppressed |
| cross_provider | crossgap180 | BB | relation_depth_order_x_sin_delta_azimuth | 1 | 6 | -0.3997 | suppressed |
| cross_provider | crossgap180 | BB | relation_occlusion_order_x_sin_delta_azimuth | 1 | 6 | -0.2887 | suppressed |
| cross_provider | crossgap180 | BB | relation_source_elevation_rad | 1 | 6 | 0.7154 | suppressed |
| cross_provider | crossgap180 | BB | relation_touch_fraction | 1 | 6 | 0.8525 | suppressed |
| cross_provider | crossgap180 | BB | unitnorm_attention_conditional_L12 | 1 | 6 | 0.9248 | suppressed |
| cross_provider | crossgap180 | BB | unitnorm_attention_conditional_L18 | 1 | 6 | 0.7955 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_conditional_L12 | 1 | 6 | 0.8702 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_conditional_L18 | 1 | 6 | 0.7968 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_raw_L12 | 1 | 6 | 0.8712 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_raw_L18 | 1 | 6 | 0.8349 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_angular_separation_rad | 1 | 6 | 0.85 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention | 1 | 6 | -0.3842 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_angular_separation | 1 | 6 | 0.7493 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_cos_delta_azimuth | 1 | 6 | 0.5796 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_sin_delta_azimuth | 1 | 6 | 0.1395 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_source_elevation | 1 | 6 | 0.4598 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_target_elevation | 1 | 6 | 0.648 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_touch | 1 | 6 | 0.9687 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_cos_delta_azimuth | 1 | 6 | 0.6561 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 1 | 6 | 0.1381 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 1 | 6 | 0.1508 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_source_elevation_rad | 1 | 6 | 0.6081 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_touch_fraction | 1 | 6 | 0.8377 | suppressed |
| cross_provider | crossgap180 | layout_expectation | unitnorm_attention_conditional_L12 | 1 | 6 | 0.9304 | suppressed |
| cross_provider | crossgap180 | layout_expectation | unitnorm_attention_conditional_L18 | 1 | 6 | 0.7853 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | attention_conditional_L12 | 10 | 21 | 0.01681 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | attention_conditional_L18 | 10 | 21 | 0.2865 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | attention_raw_L12 | 10 | 21 | -0.002381 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | attention_raw_L18 | 10 | 21 | 0.2755 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_angular_separation_rad | 10 | 21 | 0.03839 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention | 10 | 21 | 0.1966 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_angular_separation | 10 | 21 | 0.2558 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3291 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.3639 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_source_elevation | 10 | 21 | 0.1491 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_target_elevation | 10 | 21 | 0.2459 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_attention_x_touch | 10 | 21 | 0.1644 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_cos_delta_azimuth | 10 | 21 | 0.1406 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.2004 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.02996 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_source_elevation_rad | 10 | 21 | 0.1836 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | relation_touch_fraction | 10 | 21 | 0.2615 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L12 | 10 | 21 | 0.07188 | suppressed |
| apple_repeat | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L18 | 10 | 21 | 0.283 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | attention_conditional_L12 | 10 | 21 | 0.06934 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | attention_conditional_L18 | 10 | 21 | 0.2082 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | attention_raw_L12 | 10 | 21 | 0.07663 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | attention_raw_L18 | 10 | 21 | 0.2316 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_angular_separation_rad | 10 | 21 | 0.146 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention | 10 | 21 | 0.1685 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_angular_separation | 10 | 21 | 0.2577 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.4732 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_sin_delta_azimuth | 10 | 21 | 0.1935 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_source_elevation | 10 | 21 | 0.1721 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_target_elevation | 10 | 21 | 0.3269 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_attention_x_touch | 10 | 21 | 0.2962 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_cos_delta_azimuth | 10 | 21 | 0.06193 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.3127 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.05311 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_source_elevation_rad | 10 | 21 | 0.3317 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | relation_touch_fraction | 10 | 21 | 0.1884 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L12 | 10 | 21 | 0.1721 | suppressed |
| apple_repeat | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L18 | 10 | 21 | 0.1674 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | attention_conditional_L12 | 10 | 21 | 0.05039 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | attention_conditional_L18 | 10 | 21 | 0.2284 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | attention_raw_L12 | 10 | 21 | 0.03608 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | attention_raw_L18 | 10 | 21 | 0.1922 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_angular_separation_rad | 10 | 21 | -0.06847 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention | 10 | 21 | 0.3571 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_angular_separation | 10 | 21 | 0.5863 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.4534 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.2408 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_source_elevation | 10 | 21 | 0.417 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_target_elevation | 10 | 21 | 0.1223 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_attention_x_touch | 10 | 21 | 0.544 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_cos_delta_azimuth | 10 | 21 | 0.1082 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | -0.3403 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | 0.5383 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_source_elevation_rad | 10 | 21 | 0.2774 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | relation_touch_fraction | 10 | 21 | 0.3498 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L12 | 10 | 21 | 0.05131 | suppressed |
| apple_repeat | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L18 | 10 | 21 | 0.3439 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | attention_conditional_L12 | 10 | 21 | 0.112 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | attention_conditional_L18 | 10 | 21 | 0.1305 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | attention_raw_L12 | 10 | 21 | 0.1107 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | attention_raw_L18 | 10 | 21 | 0.1212 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_angular_separation_rad | 10 | 21 | 0.1663 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention | 10 | 21 | 0.3301 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_angular_separation | 10 | 21 | 0.2077 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3145 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_sin_delta_azimuth | 10 | 21 | 0.1234 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_source_elevation | 10 | 21 | 0.4894 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_target_elevation | 10 | 21 | 0.2599 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_attention_x_touch | 10 | 21 | 0.3748 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_cos_delta_azimuth | 10 | 21 | 0.1015 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.02576 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.04377 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_source_elevation_rad | 10 | 21 | 0.3944 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | relation_touch_fraction | 10 | 21 | 0.1353 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L12 | 10 | 21 | 0.1372 | suppressed |
| apple_repeat | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L18 | 10 | 21 | 0.2215 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | attention_conditional_L12 | 10 | 21 | 0.05569 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | attention_conditional_L18 | 10 | 21 | 0.2091 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | attention_raw_L12 | 10 | 21 | 0.0493 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | attention_raw_L18 | 10 | 21 | 0.2021 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_angular_separation_rad | 10 | 21 | 0.05913 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention | 10 | 21 | 0.2455 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_angular_separation | 10 | 21 | 0.4131 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3798 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.1544 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_source_elevation | 10 | 21 | 0.2749 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_target_elevation | 10 | 21 | 0.2834 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_touch | 10 | 21 | 0.3973 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_cos_delta_azimuth | 10 | 21 | 0.08028 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.1058 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | 0.05617 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_source_elevation_rad | 10 | 21 | 0.2468 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | relation_touch_fraction | 10 | 21 | 0.3149 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L12 | 10 | 21 | 0.114 | suppressed |
| apple_repeat | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L18 | 10 | 21 | 0.2602 | suppressed |
| cross_provider | no_severe_source_pixelation | AA | attention_conditional_L12 | 42 | 160 | 0.4701 | 0.3477 to 0.5807 |
| cross_provider | no_severe_source_pixelation | AA | attention_conditional_L18 | 42 | 160 | 0.5098 | 0.4094 to 0.6091 |
| cross_provider | no_severe_source_pixelation | AA | attention_raw_L12 | 42 | 160 | 0.4848 | 0.3675 to 0.5922 |
| cross_provider | no_severe_source_pixelation | AA | attention_raw_L18 | 42 | 160 | 0.4573 | 0.3147 to 0.596 |
| cross_provider | no_severe_source_pixelation | AA | relation_angular_separation_rad | 42 | 160 | 0.4523 | 0.295 to 0.6013 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention | 42 | 160 | 0.2417 | 0.03977 to 0.4257 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_angular_separation | 42 | 160 | 0.3298 | 0.1384 to 0.5014 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.3305 | 0.1291 to 0.508 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.05689 | -0.1117 to 0.2108 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_source_elevation | 42 | 160 | 0.2666 | 0.0774 to 0.4354 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_target_elevation | 42 | 160 | 0.2249 | 0.07023 to 0.3646 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_touch | 42 | 160 | 0.206 | 0.02601 to 0.3797 |
| cross_provider | no_severe_source_pixelation | AA | relation_cos_delta_azimuth | 42 | 160 | 0.1884 | 0.03386 to 0.3408 |
| cross_provider | no_severe_source_pixelation | AA | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.1249 | -0.06745 to 0.3131 |
| cross_provider | no_severe_source_pixelation | AA | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | 0.02842 | -0.1734 to 0.2495 |
| cross_provider | no_severe_source_pixelation | AA | relation_source_elevation_rad | 42 | 160 | 0.165 | -0.05142 to 0.3613 |
| cross_provider | no_severe_source_pixelation | AA | relation_touch_fraction | 42 | 160 | 0.1505 | 0.009636 to 0.281 |
| cross_provider | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L12 | 42 | 160 | 0.3184 | 0.2031 to 0.4149 |
| cross_provider | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L18 | 42 | 160 | 0.4399 | 0.3511 to 0.5194 |
| cross_provider | no_severe_source_pixelation | AB | attention_conditional_L12 | 42 | 160 | 0.5003 | 0.3778 to 0.6136 |
| cross_provider | no_severe_source_pixelation | AB | attention_conditional_L18 | 42 | 160 | 0.5001 | 0.3847 to 0.6084 |
| cross_provider | no_severe_source_pixelation | AB | attention_raw_L12 | 42 | 160 | 0.5014 | 0.3872 to 0.6083 |
| cross_provider | no_severe_source_pixelation | AB | attention_raw_L18 | 42 | 160 | 0.4602 | 0.3358 to 0.5821 |
| cross_provider | no_severe_source_pixelation | AB | relation_angular_separation_rad | 42 | 160 | 0.3204 | 0.1684 to 0.4667 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention | 42 | 160 | 0.3081 | 0.1274 to 0.4705 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_angular_separation | 42 | 160 | 0.2558 | 0.04326 to 0.4348 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.296 | 0.1281 to 0.4439 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.03595 | -0.1436 to 0.1913 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_source_elevation | 42 | 160 | 0.157 | -0.03177 to 0.3335 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_target_elevation | 42 | 160 | 0.1473 | -0.0241 to 0.3099 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_touch | 42 | 160 | 0.1861 | 0.01351 to 0.3396 |
| cross_provider | no_severe_source_pixelation | AB | relation_cos_delta_azimuth | 42 | 160 | 0.3219 | 0.2123 to 0.446 |
| cross_provider | no_severe_source_pixelation | AB | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | -0.02708 | -0.2118 to 0.1455 |
| cross_provider | no_severe_source_pixelation | AB | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.07834 | -0.2419 to 0.07398 |
| cross_provider | no_severe_source_pixelation | AB | relation_source_elevation_rad | 42 | 160 | 0.118 | -0.1123 to 0.3252 |
| cross_provider | no_severe_source_pixelation | AB | relation_touch_fraction | 42 | 160 | 0.2269 | 0.06158 to 0.3814 |
| cross_provider | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L12 | 42 | 160 | 0.299 | 0.1803 to 0.4028 |
| cross_provider | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L18 | 42 | 160 | 0.4156 | 0.3239 to 0.5049 |
| cross_provider | no_severe_source_pixelation | BA | attention_conditional_L12 | 42 | 160 | 0.5002 | 0.3901 to 0.6008 |
| cross_provider | no_severe_source_pixelation | BA | attention_conditional_L18 | 42 | 160 | 0.4676 | 0.3617 to 0.5722 |
| cross_provider | no_severe_source_pixelation | BA | attention_raw_L12 | 42 | 160 | 0.5055 | 0.3944 to 0.6068 |
| cross_provider | no_severe_source_pixelation | BA | attention_raw_L18 | 42 | 160 | 0.4334 | 0.2926 to 0.5672 |
| cross_provider | no_severe_source_pixelation | BA | relation_angular_separation_rad | 42 | 160 | 0.3716 | 0.1946 to 0.5376 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention | 42 | 160 | 0.2837 | 0.1032 to 0.447 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_angular_separation | 42 | 160 | 0.3789 | 0.2206 to 0.5182 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.302 | 0.1107 to 0.4608 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.07704 | -0.1296 to 0.2632 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_source_elevation | 42 | 160 | 0.2617 | 0.08407 to 0.4225 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_target_elevation | 42 | 160 | 0.1232 | -0.06388 to 0.2894 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_touch | 42 | 160 | 0.2208 | 0.03661 to 0.3907 |
| cross_provider | no_severe_source_pixelation | BA | relation_cos_delta_azimuth | 42 | 160 | 0.3247 | 0.1484 to 0.494 |
| cross_provider | no_severe_source_pixelation | BA | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.0003043 | -0.1945 to 0.1807 |
| cross_provider | no_severe_source_pixelation | BA | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.1345 | -0.3165 to 0.06181 |
| cross_provider | no_severe_source_pixelation | BA | relation_source_elevation_rad | 42 | 160 | 0.2056 | 0.007484 to 0.394 |
| cross_provider | no_severe_source_pixelation | BA | relation_touch_fraction | 42 | 160 | 0.172 | -0.01503 to 0.3414 |
| cross_provider | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L12 | 42 | 160 | 0.3259 | 0.2222 to 0.4138 |
| cross_provider | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L18 | 42 | 160 | 0.4107 | 0.3065 to 0.5001 |
| cross_provider | no_severe_source_pixelation | BB | attention_conditional_L12 | 42 | 160 | 0.5686 | 0.4723 to 0.6618 |
| cross_provider | no_severe_source_pixelation | BB | attention_conditional_L18 | 42 | 160 | 0.4662 | 0.3445 to 0.5775 |
| cross_provider | no_severe_source_pixelation | BB | attention_raw_L12 | 42 | 160 | 0.5534 | 0.4598 to 0.6435 |
| cross_provider | no_severe_source_pixelation | BB | attention_raw_L18 | 42 | 160 | 0.432 | 0.3021 to 0.5564 |
| cross_provider | no_severe_source_pixelation | BB | relation_angular_separation_rad | 42 | 160 | 0.44 | 0.2539 to 0.6027 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention | 42 | 160 | 0.3202 | 0.1407 to 0.4765 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_angular_separation | 42 | 160 | 0.3787 | 0.21 to 0.5259 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.4002 | 0.1987 to 0.5615 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.06523 | -0.09577 to 0.2497 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_source_elevation | 42 | 160 | 0.1988 | 0.009338 to 0.3763 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_target_elevation | 42 | 160 | 0.1281 | -0.0604 to 0.2997 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_touch | 42 | 160 | 0.2528 | 0.05091 to 0.4333 |
| cross_provider | no_severe_source_pixelation | BB | relation_cos_delta_azimuth | 42 | 160 | 0.2716 | 0.119 to 0.4369 |
| cross_provider | no_severe_source_pixelation | BB | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.06785 | -0.09742 to 0.213 |
| cross_provider | no_severe_source_pixelation | BB | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.07755 | -0.2829 to 0.1171 |
| cross_provider | no_severe_source_pixelation | BB | relation_source_elevation_rad | 42 | 160 | 0.2209 | 0.009852 to 0.4145 |
| cross_provider | no_severe_source_pixelation | BB | relation_touch_fraction | 41 | 159 | 0.3273 | 0.1503 to 0.4924 |
| cross_provider | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L12 | 42 | 160 | 0.3412 | 0.2315 to 0.4384 |
| cross_provider | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L18 | 42 | 160 | 0.398 | 0.2896 to 0.4953 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_conditional_L12 | 42 | 160 | 0.5066 | 0.4039 to 0.6021 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_conditional_L18 | 42 | 160 | 0.4857 | 0.3807 to 0.5884 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_raw_L12 | 42 | 160 | 0.5043 | 0.3977 to 0.603 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_raw_L18 | 42 | 160 | 0.4473 | 0.3168 to 0.5733 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_angular_separation_rad | 42 | 160 | 0.4146 | 0.2752 to 0.5451 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention | 42 | 160 | 0.3283 | 0.1786 to 0.4612 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_angular_separation | 42 | 160 | 0.3349 | 0.1838 to 0.4716 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.3434 | 0.1837 to 0.4766 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.06356 | -0.06055 to 0.1662 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_source_elevation | 42 | 160 | 0.2074 | 0.03788 to 0.3575 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_target_elevation | 42 | 160 | 0.1499 | -0.006265 to 0.2958 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_touch | 42 | 160 | 0.2302 | 0.07647 to 0.3701 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_cos_delta_azimuth | 42 | 160 | 0.2628 | 0.1683 to 0.3683 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.04444 | -0.07658 to 0.1598 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.03026 | -0.1136 to 0.05546 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_source_elevation_rad | 42 | 160 | 0.1727 | -0.02192 to 0.3475 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_touch_fraction | 42 | 160 | 0.2503 | 0.1342 to 0.3573 |
| cross_provider | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L12 | 42 | 160 | 0.3194 | 0.2117 to 0.4125 |
| cross_provider | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L18 | 42 | 160 | 0.4161 | 0.3205 to 0.5004 |
| google_repeat | no_severe_source_pixelation | AA | attention_conditional_L12 | 7 | 9 | 0.1988 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | attention_conditional_L18 | 7 | 9 | 8.928e-05 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | attention_raw_L12 | 7 | 9 | 0.1661 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | attention_raw_L18 | 7 | 9 | 0.01191 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_angular_separation_rad | 7 | 9 | 0.1635 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention | 7 | 9 | -0.2015 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_angular_separation | 7 | 9 | 0.4192 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.5469 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.3884 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_source_elevation | 7 | 9 | 0.1921 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_target_elevation | 7 | 9 | 0.4463 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_attention_x_touch | 7 | 9 | -0.3849 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_cos_delta_azimuth | 7 | 9 | 0.1501 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | -0.0136 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | -0.0682 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_source_elevation_rad | 7 | 9 | 0.4796 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | relation_touch_fraction | 7 | 9 | 0.05426 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L12 | 7 | 9 | 0.2123 | suppressed |
| google_repeat | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L18 | 7 | 9 | -0.0586 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | attention_conditional_L12 | 7 | 9 | 0.09008 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | attention_conditional_L18 | 7 | 9 | -0.009254 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | attention_raw_L12 | 7 | 9 | 0.06848 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | attention_raw_L18 | 7 | 9 | -0.001653 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_angular_separation_rad | 7 | 9 | 0.09284 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention | 7 | 9 | -0.006191 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_angular_separation | 7 | 9 | 0.09069 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.2644 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.02225 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_source_elevation | 7 | 9 | 0.2131 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_target_elevation | 7 | 9 | 0.2222 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_attention_x_touch | 7 | 9 | -0.2287 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_cos_delta_azimuth | 7 | 9 | -0.07882 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | -0.1123 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1865 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_source_elevation_rad | 7 | 9 | 0.1502 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | relation_touch_fraction | 7 | 9 | -0.1233 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L12 | 7 | 9 | 0.213 | suppressed |
| google_repeat | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L18 | 7 | 9 | -0.006028 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | attention_conditional_L12 | 7 | 9 | 0.1549 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | attention_conditional_L18 | 7 | 9 | -0.0271 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | attention_raw_L12 | 7 | 9 | 0.1163 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | attention_raw_L18 | 7 | 9 | -0.002937 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_angular_separation_rad | 7 | 9 | 0.3015 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention | 7 | 9 | -0.7132 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_angular_separation | 7 | 9 | 0.3282 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.572 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.04606 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_source_elevation | 7 | 9 | 0.0434 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_target_elevation | 7 | 9 | 0.2126 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_attention_x_touch | 7 | 9 | -0.4219 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_cos_delta_azimuth | 7 | 9 | -0.03229 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.04737 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1025 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_source_elevation_rad | 7 | 9 | 0.004544 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | relation_touch_fraction | 7 | 9 | 0.2145 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L12 | 7 | 9 | 0.09285 | suppressed |
| google_repeat | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L18 | 7 | 9 | -0.01946 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | attention_conditional_L12 | 7 | 9 | 0.04537 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | attention_conditional_L18 | 7 | 9 | -0.04333 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | attention_raw_L12 | 7 | 9 | 0.03596 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | attention_raw_L18 | 7 | 9 | -0.01598 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_angular_separation_rad | 7 | 9 | 0.08879 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention | 7 | 9 | -0.1856 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_angular_separation | 7 | 9 | 0.1737 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.147 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.3388 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_source_elevation | 7 | 9 | 0.05934 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_target_elevation | 7 | 9 | 0.122 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_attention_x_touch | 7 | 9 | -0.1077 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_cos_delta_azimuth | 7 | 9 | 0.3731 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.4984 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1725 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_source_elevation_rad | 7 | 9 | -0.09657 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | relation_touch_fraction | 7 | 9 | -0.0677 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L12 | 7 | 9 | 0.08248 | suppressed |
| google_repeat | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L18 | 7 | 9 | -0.003435 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | attention_conditional_L12 | 7 | 9 | 0.1227 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | attention_conditional_L18 | 7 | 9 | -0.0219 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | attention_raw_L12 | 7 | 9 | 0.09615 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | attention_raw_L18 | 7 | 9 | -0.002722 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_angular_separation_rad | 7 | 9 | 0.09547 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention | 7 | 9 | -0.3162 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_angular_separation | 7 | 9 | 0.2514 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.3005 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.1923 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_source_elevation | 7 | 9 | 0.1931 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_target_elevation | 7 | 9 | 0.2456 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_attention_x_touch | 7 | 9 | -0.246 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_cos_delta_azimuth | 7 | 9 | 0.1802 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.1092 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.13 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_source_elevation_rad | 7 | 9 | 0.1338 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | relation_touch_fraction | 7 | 9 | 0.1087 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L12 | 7 | 9 | 0.1495 | suppressed |
| google_repeat | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L18 | 7 | 9 | -0.02334 | suppressed |
| apple_repeat | offset5 | AA | attention_conditional_L12 | 3 | 3 | -0.02631 | suppressed |
| apple_repeat | offset5 | AA | attention_conditional_L18 | 3 | 3 | 0.3988 | suppressed |
| apple_repeat | offset5 | AA | attention_raw_L12 | 3 | 3 | -0.02415 | suppressed |
| apple_repeat | offset5 | AA | attention_raw_L18 | 3 | 3 | 0.2783 | suppressed |
| apple_repeat | offset5 | AA | relation_angular_separation_rad | 3 | 3 | 0.3599 | suppressed |
| apple_repeat | offset5 | AA | relation_attention | 3 | 3 | 0.4334 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_angular_separation | 3 | 3 | 0.8889 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.5075 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.6085 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_source_elevation | 3 | 3 | 0.1819 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_target_elevation | 3 | 3 | -0.1917 | suppressed |
| apple_repeat | offset5 | AA | relation_attention_x_touch | 3 | 3 | 0.2938 | suppressed |
| apple_repeat | offset5 | AA | relation_cos_delta_azimuth | 3 | 3 | -0.03203 | suppressed |
| apple_repeat | offset5 | AA | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | -0.321 | suppressed |
| apple_repeat | offset5 | AA | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.2499 | suppressed |
| apple_repeat | offset5 | AA | relation_source_elevation_rad | 3 | 3 | 0.1918 | suppressed |
| apple_repeat | offset5 | AA | relation_touch_fraction | 3 | 3 | 0.1063 | suppressed |
| apple_repeat | offset5 | AA | unitnorm_attention_conditional_L12 | 3 | 3 | 0.2077 | suppressed |
| apple_repeat | offset5 | AA | unitnorm_attention_conditional_L18 | 3 | 3 | 0.4635 | suppressed |
| apple_repeat | offset5 | AB | attention_conditional_L12 | 3 | 3 | 0.1408 | suppressed |
| apple_repeat | offset5 | AB | attention_conditional_L18 | 3 | 3 | 0.2278 | suppressed |
| apple_repeat | offset5 | AB | attention_raw_L12 | 3 | 3 | 0.2042 | suppressed |
| apple_repeat | offset5 | AB | attention_raw_L18 | 3 | 3 | 0.1484 | suppressed |
| apple_repeat | offset5 | AB | relation_angular_separation_rad | 3 | 3 | 0.6032 | suppressed |
| apple_repeat | offset5 | AB | relation_attention | 3 | 3 | -0.1304 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_angular_separation | 3 | 3 | -0.006699 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.3938 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_sin_delta_azimuth | 3 | 3 | 0.1702 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_source_elevation | 3 | 3 | 0.045 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_target_elevation | 3 | 3 | -0.1272 | suppressed |
| apple_repeat | offset5 | AB | relation_attention_x_touch | 3 | 3 | 0.7042 | suppressed |
| apple_repeat | offset5 | AB | relation_cos_delta_azimuth | 3 | 3 | -0.3824 | suppressed |
| apple_repeat | offset5 | AB | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | 0.5726 | suppressed |
| apple_repeat | offset5 | AB | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | -0.2273 | suppressed |
| apple_repeat | offset5 | AB | relation_source_elevation_rad | 3 | 3 | 0.1321 | suppressed |
| apple_repeat | offset5 | AB | relation_touch_fraction | 3 | 3 | 0.7484 | suppressed |
| apple_repeat | offset5 | AB | unitnorm_attention_conditional_L12 | 3 | 3 | 0.2863 | suppressed |
| apple_repeat | offset5 | AB | unitnorm_attention_conditional_L18 | 3 | 3 | 0.2423 | suppressed |
| apple_repeat | offset5 | BA | attention_conditional_L12 | 3 | 3 | 0.1093 | suppressed |
| apple_repeat | offset5 | BA | attention_conditional_L18 | 3 | 3 | 0.4166 | suppressed |
| apple_repeat | offset5 | BA | attention_raw_L12 | 3 | 3 | 0.1903 | suppressed |
| apple_repeat | offset5 | BA | attention_raw_L18 | 3 | 3 | 0.3194 | suppressed |
| apple_repeat | offset5 | BA | relation_angular_separation_rad | 3 | 3 | 0.04569 | suppressed |
| apple_repeat | offset5 | BA | relation_attention | 3 | 3 | 0.6613 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_angular_separation | 3 | 3 | 0.9122 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.7328 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.3947 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_source_elevation | 3 | 3 | -0.01826 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_target_elevation | 3 | 3 | -0.5924 | suppressed |
| apple_repeat | offset5 | BA | relation_attention_x_touch | 3 | 3 | 0.8065 | suppressed |
| apple_repeat | offset5 | BA | relation_cos_delta_azimuth | 3 | 3 | -0.4276 | suppressed |
| apple_repeat | offset5 | BA | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | -0.9485 | suppressed |
| apple_repeat | offset5 | BA | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.794 | suppressed |
| apple_repeat | offset5 | BA | relation_source_elevation_rad | 3 | 3 | 0.06559 | suppressed |
| apple_repeat | offset5 | BA | relation_touch_fraction | 3 | 3 | 0.7505 | suppressed |
| apple_repeat | offset5 | BA | unitnorm_attention_conditional_L12 | 3 | 3 | 0.2908 | suppressed |
| apple_repeat | offset5 | BA | unitnorm_attention_conditional_L18 | 3 | 3 | 0.5178 | suppressed |
| apple_repeat | offset5 | BB | attention_conditional_L12 | 3 | 3 | 0.2661 | suppressed |
| apple_repeat | offset5 | BB | attention_conditional_L18 | 3 | 3 | 0.2619 | suppressed |
| apple_repeat | offset5 | BB | attention_raw_L12 | 3 | 3 | 0.3259 | suppressed |
| apple_repeat | offset5 | BB | attention_raw_L18 | 3 | 3 | 0.1532 | suppressed |
| apple_repeat | offset5 | BB | relation_angular_separation_rad | 3 | 3 | 0.2272 | suppressed |
| apple_repeat | offset5 | BB | relation_attention | 3 | 3 | 0.3135 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_angular_separation | 3 | 3 | 0.03527 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.1596 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_sin_delta_azimuth | 3 | 3 | 0.4028 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_source_elevation | 3 | 3 | 0.1157 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_target_elevation | 3 | 3 | -0.2755 | suppressed |
| apple_repeat | offset5 | BB | relation_attention_x_touch | 3 | 3 | 0.5631 | suppressed |
| apple_repeat | offset5 | BB | relation_cos_delta_azimuth | 3 | 3 | -0.1729 | suppressed |
| apple_repeat | offset5 | BB | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | 0.3857 | suppressed |
| apple_repeat | offset5 | BB | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.1126 | suppressed |
| apple_repeat | offset5 | BB | relation_source_elevation_rad | 3 | 3 | 0.09222 | suppressed |
| apple_repeat | offset5 | BB | relation_touch_fraction | 3 | 3 | 0.4594 | suppressed |
| apple_repeat | offset5 | BB | unitnorm_attention_conditional_L12 | 3 | 3 | 0.2996 | suppressed |
| apple_repeat | offset5 | BB | unitnorm_attention_conditional_L18 | 3 | 3 | 0.2637 | suppressed |
| apple_repeat | offset5 | layout_expectation | attention_conditional_L12 | 3 | 3 | 0.1167 | suppressed |
| apple_repeat | offset5 | layout_expectation | attention_conditional_L18 | 3 | 3 | 0.3097 | suppressed |
| apple_repeat | offset5 | layout_expectation | attention_raw_L12 | 3 | 3 | 0.1506 | suppressed |
| apple_repeat | offset5 | layout_expectation | attention_raw_L18 | 3 | 3 | 0.2141 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_angular_separation_rad | 3 | 3 | 0.4486 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention | 3 | 3 | 0.3685 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_angular_separation | 3 | 3 | 0.5814 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.4421 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.2787 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_source_elevation | 3 | 3 | 0.1289 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_target_elevation | 3 | 3 | -0.254 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_attention_x_touch | 3 | 3 | 0.6019 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_cos_delta_azimuth | 3 | 3 | -0.3036 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | 0.08536 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.2843 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_source_elevation_rad | 3 | 3 | 0.147 | suppressed |
| apple_repeat | offset5 | layout_expectation | relation_touch_fraction | 3 | 3 | 0.5574 | suppressed |
| apple_repeat | offset5 | layout_expectation | unitnorm_attention_conditional_L12 | 3 | 3 | 0.268 | suppressed |
| apple_repeat | offset5 | layout_expectation | unitnorm_attention_conditional_L18 | 3 | 3 | 0.374 | suppressed |
| cross_provider | offset5 | AA | attention_conditional_L12 | 42 | 150 | 0.4442 | 0.3226 to 0.5586 |
| cross_provider | offset5 | AA | attention_conditional_L18 | 42 | 150 | 0.4866 | 0.3778 to 0.5898 |
| cross_provider | offset5 | AA | attention_raw_L12 | 42 | 150 | 0.4578 | 0.3387 to 0.5711 |
| cross_provider | offset5 | AA | attention_raw_L18 | 42 | 150 | 0.4508 | 0.3162 to 0.5784 |
| cross_provider | offset5 | AA | relation_angular_separation_rad | 41 | 149 | 0.4923 | 0.3354 to 0.6343 |
| cross_provider | offset5 | AA | relation_attention | 41 | 149 | 0.2474 | 0.03788 to 0.4402 |
| cross_provider | offset5 | AA | relation_attention_x_angular_separation | 41 | 149 | 0.3667 | 0.1764 to 0.5352 |
| cross_provider | offset5 | AA | relation_attention_x_cos_delta_azimuth | 41 | 149 | 0.3189 | 0.1143 to 0.4995 |
| cross_provider | offset5 | AA | relation_attention_x_sin_delta_azimuth | 41 | 149 | 0.04503 | -0.1216 to 0.1986 |
| cross_provider | offset5 | AA | relation_attention_x_source_elevation | 41 | 149 | 0.2637 | 0.06585 to 0.4351 |
| cross_provider | offset5 | AA | relation_attention_x_target_elevation | 41 | 149 | 0.2271 | 0.05525 to 0.3863 |
| cross_provider | offset5 | AA | relation_attention_x_touch | 41 | 149 | 0.2567 | 0.07386 to 0.4297 |
| cross_provider | offset5 | AA | relation_cos_delta_azimuth | 41 | 149 | 0.2126 | 0.06616 to 0.3596 |
| cross_provider | offset5 | AA | relation_depth_order_x_sin_delta_azimuth | 41 | 149 | 0.1046 | -0.09569 to 0.2979 |
| cross_provider | offset5 | AA | relation_occlusion_order_x_sin_delta_azimuth | 41 | 149 | 0.01363 | -0.177 to 0.2244 |
| cross_provider | offset5 | AA | relation_source_elevation_rad | 41 | 149 | 0.1832 | -0.03582 to 0.3752 |
| cross_provider | offset5 | AA | relation_touch_fraction | 41 | 149 | 0.1737 | 0.01932 to 0.3183 |
| cross_provider | offset5 | AA | unitnorm_attention_conditional_L12 | 42 | 150 | 0.2857 | 0.1758 to 0.3793 |
| cross_provider | offset5 | AA | unitnorm_attention_conditional_L18 | 42 | 150 | 0.4356 | 0.3449 to 0.5151 |
| cross_provider | offset5 | AB | attention_conditional_L12 | 42 | 150 | 0.4723 | 0.3448 to 0.592 |
| cross_provider | offset5 | AB | attention_conditional_L18 | 42 | 150 | 0.4949 | 0.3873 to 0.5942 |
| cross_provider | offset5 | AB | attention_raw_L12 | 42 | 150 | 0.4706 | 0.3485 to 0.5829 |
| cross_provider | offset5 | AB | attention_raw_L18 | 42 | 150 | 0.4376 | 0.3151 to 0.5583 |
| cross_provider | offset5 | AB | relation_angular_separation_rad | 41 | 149 | 0.3396 | 0.1881 to 0.4871 |
| cross_provider | offset5 | AB | relation_attention | 41 | 149 | 0.3073 | 0.1252 to 0.4737 |
| cross_provider | offset5 | AB | relation_attention_x_angular_separation | 41 | 149 | 0.2812 | 0.06574 to 0.4653 |
| cross_provider | offset5 | AB | relation_attention_x_cos_delta_azimuth | 41 | 149 | 0.2811 | 0.111 to 0.4298 |
| cross_provider | offset5 | AB | relation_attention_x_sin_delta_azimuth | 41 | 149 | 0.03507 | -0.1433 to 0.196 |
| cross_provider | offset5 | AB | relation_attention_x_source_elevation | 41 | 149 | 0.174 | -0.01245 to 0.3478 |
| cross_provider | offset5 | AB | relation_attention_x_target_elevation | 41 | 149 | 0.1521 | -0.03035 to 0.3215 |
| cross_provider | offset5 | AB | relation_attention_x_touch | 41 | 149 | 0.2334 | 0.04679 to 0.4025 |
| cross_provider | offset5 | AB | relation_cos_delta_azimuth | 41 | 149 | 0.2718 | 0.1509 to 0.4079 |
| cross_provider | offset5 | AB | relation_depth_order_x_sin_delta_azimuth | 41 | 149 | 0.009606 | -0.1735 to 0.1755 |
| cross_provider | offset5 | AB | relation_occlusion_order_x_sin_delta_azimuth | 41 | 149 | -0.06928 | -0.2425 to 0.09034 |
| cross_provider | offset5 | AB | relation_source_elevation_rad | 41 | 149 | 0.1598 | -0.05699 to 0.3493 |
| cross_provider | offset5 | AB | relation_touch_fraction | 41 | 149 | 0.2302 | 0.04624 to 0.3954 |
| cross_provider | offset5 | AB | unitnorm_attention_conditional_L12 | 42 | 150 | 0.258 | 0.1424 to 0.358 |
| cross_provider | offset5 | AB | unitnorm_attention_conditional_L18 | 42 | 150 | 0.4092 | 0.316 to 0.4988 |
| cross_provider | offset5 | BA | attention_conditional_L12 | 42 | 150 | 0.4681 | 0.358 to 0.57 |
| cross_provider | offset5 | BA | attention_conditional_L18 | 42 | 150 | 0.4412 | 0.318 to 0.5503 |
| cross_provider | offset5 | BA | attention_raw_L12 | 42 | 150 | 0.4768 | 0.3621 to 0.5812 |
| cross_provider | offset5 | BA | attention_raw_L18 | 42 | 150 | 0.416 | 0.2722 to 0.5445 |
| cross_provider | offset5 | BA | relation_angular_separation_rad | 41 | 149 | 0.4013 | 0.2127 to 0.5715 |
| cross_provider | offset5 | BA | relation_attention | 41 | 149 | 0.2898 | 0.1106 to 0.4541 |
| cross_provider | offset5 | BA | relation_attention_x_angular_separation | 41 | 149 | 0.4007 | 0.2517 to 0.5304 |
| cross_provider | offset5 | BA | relation_attention_x_cos_delta_azimuth | 41 | 149 | 0.2923 | 0.1067 to 0.4524 |
| cross_provider | offset5 | BA | relation_attention_x_sin_delta_azimuth | 41 | 149 | 0.03879 | -0.1697 to 0.2314 |
| cross_provider | offset5 | BA | relation_attention_x_source_elevation | 41 | 149 | 0.279 | 0.09221 to 0.4433 |
| cross_provider | offset5 | BA | relation_attention_x_target_elevation | 41 | 149 | 0.1547 | -0.03313 to 0.3189 |
| cross_provider | offset5 | BA | relation_attention_x_touch | 41 | 149 | 0.2529 | 0.06172 to 0.4274 |
| cross_provider | offset5 | BA | relation_cos_delta_azimuth | 41 | 149 | 0.2947 | 0.1019 to 0.4765 |
| cross_provider | offset5 | BA | relation_depth_order_x_sin_delta_azimuth | 41 | 149 | 0.04302 | -0.1515 to 0.218 |
| cross_provider | offset5 | BA | relation_occlusion_order_x_sin_delta_azimuth | 41 | 149 | -0.1179 | -0.3094 to 0.09213 |
| cross_provider | offset5 | BA | relation_source_elevation_rad | 41 | 149 | 0.2351 | 0.03142 to 0.4187 |
| cross_provider | offset5 | BA | relation_touch_fraction | 41 | 149 | 0.1735 | -0.01908 to 0.3527 |
| cross_provider | offset5 | BA | unitnorm_attention_conditional_L12 | 42 | 150 | 0.3046 | 0.2036 to 0.3887 |
| cross_provider | offset5 | BA | unitnorm_attention_conditional_L18 | 42 | 150 | 0.4082 | 0.3008 to 0.4987 |
| cross_provider | offset5 | BB | attention_conditional_L12 | 42 | 150 | 0.5372 | 0.4344 to 0.6398 |
| cross_provider | offset5 | BB | attention_conditional_L18 | 42 | 150 | 0.455 | 0.3315 to 0.5623 |
| cross_provider | offset5 | BB | attention_raw_L12 | 42 | 150 | 0.5225 | 0.4215 to 0.6198 |
| cross_provider | offset5 | BB | attention_raw_L18 | 42 | 150 | 0.4049 | 0.2687 to 0.5278 |
| cross_provider | offset5 | BB | relation_angular_separation_rad | 41 | 149 | 0.4456 | 0.2622 to 0.6065 |
| cross_provider | offset5 | BB | relation_attention | 41 | 149 | 0.3312 | 0.152 to 0.4943 |
| cross_provider | offset5 | BB | relation_attention_x_angular_separation | 41 | 149 | 0.4214 | 0.2642 to 0.5546 |
| cross_provider | offset5 | BB | relation_attention_x_cos_delta_azimuth | 41 | 149 | 0.3796 | 0.1713 to 0.555 |
| cross_provider | offset5 | BB | relation_attention_x_sin_delta_azimuth | 41 | 149 | 0.01044 | -0.1622 to 0.206 |
| cross_provider | offset5 | BB | relation_attention_x_source_elevation | 41 | 149 | 0.2075 | 0.01563 to 0.3828 |
| cross_provider | offset5 | BB | relation_attention_x_target_elevation | 41 | 149 | 0.1597 | -0.02125 to 0.3208 |
| cross_provider | offset5 | BB | relation_attention_x_touch | 41 | 149 | 0.2636 | 0.05981 to 0.4497 |
| cross_provider | offset5 | BB | relation_cos_delta_azimuth | 41 | 149 | 0.2858 | 0.131 to 0.4517 |
| cross_provider | offset5 | BB | relation_depth_order_x_sin_delta_azimuth | 41 | 149 | 0.03417 | -0.1407 to 0.1864 |
| cross_provider | offset5 | BB | relation_occlusion_order_x_sin_delta_azimuth | 41 | 149 | -0.1062 | -0.3014 to 0.07718 |
| cross_provider | offset5 | BB | relation_source_elevation_rad | 41 | 149 | 0.2479 | 0.05001 to 0.4289 |
| cross_provider | offset5 | BB | relation_touch_fraction | 40 | 148 | 0.3097 | 0.1161 to 0.4863 |
| cross_provider | offset5 | BB | unitnorm_attention_conditional_L12 | 42 | 150 | 0.3091 | 0.2019 to 0.4032 |
| cross_provider | offset5 | BB | unitnorm_attention_conditional_L18 | 42 | 150 | 0.3908 | 0.2787 to 0.4894 |
| cross_provider | offset5 | layout_expectation | attention_conditional_L12 | 42 | 150 | 0.4774 | 0.372 to 0.5781 |
| cross_provider | offset5 | layout_expectation | attention_conditional_L18 | 42 | 150 | 0.4694 | 0.3561 to 0.5711 |
| cross_provider | offset5 | layout_expectation | attention_raw_L12 | 42 | 150 | 0.4748 | 0.3637 to 0.5791 |
| cross_provider | offset5 | layout_expectation | attention_raw_L18 | 42 | 150 | 0.4291 | 0.3002 to 0.5508 |
| cross_provider | offset5 | layout_expectation | relation_angular_separation_rad | 41 | 149 | 0.4414 | 0.3043 to 0.5646 |
| cross_provider | offset5 | layout_expectation | relation_attention | 41 | 149 | 0.3333 | 0.1829 to 0.4683 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_angular_separation | 41 | 149 | 0.3665 | 0.2166 to 0.4966 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_cos_delta_azimuth | 41 | 149 | 0.3268 | 0.1625 to 0.4687 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_sin_delta_azimuth | 41 | 149 | 0.03475 | -0.09086 to 0.1405 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_source_elevation | 41 | 149 | 0.2088 | 0.03878 to 0.3594 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_target_elevation | 41 | 149 | 0.1788 | 0.02365 to 0.3222 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_touch | 41 | 149 | 0.26 | 0.09905 to 0.4029 |
| cross_provider | offset5 | layout_expectation | relation_cos_delta_azimuth | 41 | 149 | 0.2549 | 0.1576 to 0.3639 |
| cross_provider | offset5 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 41 | 149 | 0.04301 | -0.08549 to 0.1605 |
| cross_provider | offset5 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 41 | 149 | -0.03375 | -0.1193 to 0.05737 |
| cross_provider | offset5 | layout_expectation | relation_source_elevation_rad | 41 | 149 | 0.1974 | 0.006864 to 0.3673 |
| cross_provider | offset5 | layout_expectation | relation_touch_fraction | 41 | 149 | 0.2429 | 0.1175 to 0.3551 |
| cross_provider | offset5 | layout_expectation | unitnorm_attention_conditional_L12 | 42 | 150 | 0.2867 | 0.1808 to 0.3762 |
| cross_provider | offset5 | layout_expectation | unitnorm_attention_conditional_L18 | 42 | 150 | 0.411 | 0.3129 to 0.4962 |
| apple_repeat | primary | AA | attention_conditional_L12 | 10 | 21 | 0.01681 | suppressed |
| apple_repeat | primary | AA | attention_conditional_L18 | 10 | 21 | 0.2865 | suppressed |
| apple_repeat | primary | AA | attention_raw_L12 | 10 | 21 | -0.002381 | suppressed |
| apple_repeat | primary | AA | attention_raw_L18 | 10 | 21 | 0.2755 | suppressed |
| apple_repeat | primary | AA | relation_angular_separation_rad | 10 | 21 | 0.03839 | suppressed |
| apple_repeat | primary | AA | relation_attention | 10 | 21 | 0.1966 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_angular_separation | 10 | 21 | 0.2558 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3291 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.3639 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_source_elevation | 10 | 21 | 0.1491 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_target_elevation | 10 | 21 | 0.2459 | suppressed |
| apple_repeat | primary | AA | relation_attention_x_touch | 10 | 21 | 0.1644 | suppressed |
| apple_repeat | primary | AA | relation_cos_delta_azimuth | 10 | 21 | 0.1406 | suppressed |
| apple_repeat | primary | AA | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.2004 | suppressed |
| apple_repeat | primary | AA | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.02996 | suppressed |
| apple_repeat | primary | AA | relation_source_elevation_rad | 10 | 21 | 0.1836 | suppressed |
| apple_repeat | primary | AA | relation_touch_fraction | 10 | 21 | 0.2615 | suppressed |
| apple_repeat | primary | AA | unitnorm_attention_conditional_L12 | 10 | 21 | 0.07188 | suppressed |
| apple_repeat | primary | AA | unitnorm_attention_conditional_L18 | 10 | 21 | 0.283 | suppressed |
| apple_repeat | primary | AB | attention_conditional_L12 | 10 | 21 | 0.06934 | suppressed |
| apple_repeat | primary | AB | attention_conditional_L18 | 10 | 21 | 0.2082 | suppressed |
| apple_repeat | primary | AB | attention_raw_L12 | 10 | 21 | 0.07663 | suppressed |
| apple_repeat | primary | AB | attention_raw_L18 | 10 | 21 | 0.2316 | suppressed |
| apple_repeat | primary | AB | relation_angular_separation_rad | 10 | 21 | 0.146 | suppressed |
| apple_repeat | primary | AB | relation_attention | 10 | 21 | 0.1685 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_angular_separation | 10 | 21 | 0.2577 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.4732 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_sin_delta_azimuth | 10 | 21 | 0.1935 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_source_elevation | 10 | 21 | 0.1721 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_target_elevation | 10 | 21 | 0.3269 | suppressed |
| apple_repeat | primary | AB | relation_attention_x_touch | 10 | 21 | 0.2962 | suppressed |
| apple_repeat | primary | AB | relation_cos_delta_azimuth | 10 | 21 | 0.06193 | suppressed |
| apple_repeat | primary | AB | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.3127 | suppressed |
| apple_repeat | primary | AB | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.05311 | suppressed |
| apple_repeat | primary | AB | relation_source_elevation_rad | 10 | 21 | 0.3317 | suppressed |
| apple_repeat | primary | AB | relation_touch_fraction | 10 | 21 | 0.1884 | suppressed |
| apple_repeat | primary | AB | unitnorm_attention_conditional_L12 | 10 | 21 | 0.1721 | suppressed |
| apple_repeat | primary | AB | unitnorm_attention_conditional_L18 | 10 | 21 | 0.1674 | suppressed |
| apple_repeat | primary | BA | attention_conditional_L12 | 10 | 21 | 0.05039 | suppressed |
| apple_repeat | primary | BA | attention_conditional_L18 | 10 | 21 | 0.2284 | suppressed |
| apple_repeat | primary | BA | attention_raw_L12 | 10 | 21 | 0.03608 | suppressed |
| apple_repeat | primary | BA | attention_raw_L18 | 10 | 21 | 0.1922 | suppressed |
| apple_repeat | primary | BA | relation_angular_separation_rad | 10 | 21 | -0.06847 | suppressed |
| apple_repeat | primary | BA | relation_attention | 10 | 21 | 0.3571 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_angular_separation | 10 | 21 | 0.5863 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.4534 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.2408 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_source_elevation | 10 | 21 | 0.417 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_target_elevation | 10 | 21 | 0.1223 | suppressed |
| apple_repeat | primary | BA | relation_attention_x_touch | 10 | 21 | 0.544 | suppressed |
| apple_repeat | primary | BA | relation_cos_delta_azimuth | 10 | 21 | 0.1082 | suppressed |
| apple_repeat | primary | BA | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | -0.3403 | suppressed |
| apple_repeat | primary | BA | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | 0.5383 | suppressed |
| apple_repeat | primary | BA | relation_source_elevation_rad | 10 | 21 | 0.2774 | suppressed |
| apple_repeat | primary | BA | relation_touch_fraction | 10 | 21 | 0.3498 | suppressed |
| apple_repeat | primary | BA | unitnorm_attention_conditional_L12 | 10 | 21 | 0.05131 | suppressed |
| apple_repeat | primary | BA | unitnorm_attention_conditional_L18 | 10 | 21 | 0.3439 | suppressed |
| apple_repeat | primary | BB | attention_conditional_L12 | 10 | 21 | 0.112 | suppressed |
| apple_repeat | primary | BB | attention_conditional_L18 | 10 | 21 | 0.1305 | suppressed |
| apple_repeat | primary | BB | attention_raw_L12 | 10 | 21 | 0.1107 | suppressed |
| apple_repeat | primary | BB | attention_raw_L18 | 10 | 21 | 0.1212 | suppressed |
| apple_repeat | primary | BB | relation_angular_separation_rad | 10 | 21 | 0.1663 | suppressed |
| apple_repeat | primary | BB | relation_attention | 10 | 21 | 0.3301 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_angular_separation | 10 | 21 | 0.2077 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3145 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_sin_delta_azimuth | 10 | 21 | 0.1234 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_source_elevation | 10 | 21 | 0.4894 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_target_elevation | 10 | 21 | 0.2599 | suppressed |
| apple_repeat | primary | BB | relation_attention_x_touch | 10 | 21 | 0.3748 | suppressed |
| apple_repeat | primary | BB | relation_cos_delta_azimuth | 10 | 21 | 0.1015 | suppressed |
| apple_repeat | primary | BB | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.02576 | suppressed |
| apple_repeat | primary | BB | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | -0.04377 | suppressed |
| apple_repeat | primary | BB | relation_source_elevation_rad | 10 | 21 | 0.3944 | suppressed |
| apple_repeat | primary | BB | relation_touch_fraction | 10 | 21 | 0.1353 | suppressed |
| apple_repeat | primary | BB | unitnorm_attention_conditional_L12 | 10 | 21 | 0.1372 | suppressed |
| apple_repeat | primary | BB | unitnorm_attention_conditional_L18 | 10 | 21 | 0.2215 | suppressed |
| apple_repeat | primary | layout_expectation | attention_conditional_L12 | 10 | 21 | 0.05569 | suppressed |
| apple_repeat | primary | layout_expectation | attention_conditional_L18 | 10 | 21 | 0.2091 | suppressed |
| apple_repeat | primary | layout_expectation | attention_raw_L12 | 10 | 21 | 0.0493 | suppressed |
| apple_repeat | primary | layout_expectation | attention_raw_L18 | 10 | 21 | 0.2021 | suppressed |
| apple_repeat | primary | layout_expectation | relation_angular_separation_rad | 10 | 21 | 0.05913 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention | 10 | 21 | 0.2455 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_angular_separation | 10 | 21 | 0.4131 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_cos_delta_azimuth | 10 | 21 | 0.3798 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_sin_delta_azimuth | 10 | 21 | -0.1544 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_source_elevation | 10 | 21 | 0.2749 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_target_elevation | 10 | 21 | 0.2834 | suppressed |
| apple_repeat | primary | layout_expectation | relation_attention_x_touch | 10 | 21 | 0.3973 | suppressed |
| apple_repeat | primary | layout_expectation | relation_cos_delta_azimuth | 10 | 21 | 0.08028 | suppressed |
| apple_repeat | primary | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 10 | 21 | 0.1058 | suppressed |
| apple_repeat | primary | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 10 | 21 | 0.05617 | suppressed |
| apple_repeat | primary | layout_expectation | relation_source_elevation_rad | 10 | 21 | 0.2468 | suppressed |
| apple_repeat | primary | layout_expectation | relation_touch_fraction | 10 | 21 | 0.3149 | suppressed |
| apple_repeat | primary | layout_expectation | unitnorm_attention_conditional_L12 | 10 | 21 | 0.114 | suppressed |
| apple_repeat | primary | layout_expectation | unitnorm_attention_conditional_L18 | 10 | 21 | 0.2602 | suppressed |
| cross_provider | primary | AA | attention_conditional_L12 | 43 | 161 | 0.4577 | 0.3382 to 0.5688 |
| cross_provider | primary | AA | attention_conditional_L18 | 43 | 161 | 0.4985 | 0.395 to 0.5995 |
| cross_provider | primary | AA | attention_raw_L12 | 43 | 161 | 0.4718 | 0.3568 to 0.5811 |
| cross_provider | primary | AA | attention_raw_L18 | 43 | 161 | 0.445 | 0.2973 to 0.5831 |
| cross_provider | primary | AA | relation_angular_separation_rad | 42 | 160 | 0.4523 | 0.295 to 0.6013 |
| cross_provider | primary | AA | relation_attention | 42 | 160 | 0.2417 | 0.03977 to 0.4257 |
| cross_provider | primary | AA | relation_attention_x_angular_separation | 42 | 160 | 0.3298 | 0.1384 to 0.5014 |
| cross_provider | primary | AA | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.3305 | 0.1291 to 0.508 |
| cross_provider | primary | AA | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.05689 | -0.1117 to 0.2108 |
| cross_provider | primary | AA | relation_attention_x_source_elevation | 42 | 160 | 0.2666 | 0.0774 to 0.4354 |
| cross_provider | primary | AA | relation_attention_x_target_elevation | 42 | 160 | 0.2249 | 0.07023 to 0.3646 |
| cross_provider | primary | AA | relation_attention_x_touch | 42 | 160 | 0.206 | 0.02601 to 0.3797 |
| cross_provider | primary | AA | relation_cos_delta_azimuth | 42 | 160 | 0.1884 | 0.03386 to 0.3408 |
| cross_provider | primary | AA | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.1249 | -0.06745 to 0.3131 |
| cross_provider | primary | AA | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | 0.02842 | -0.1734 to 0.2495 |
| cross_provider | primary | AA | relation_source_elevation_rad | 42 | 160 | 0.165 | -0.05142 to 0.3613 |
| cross_provider | primary | AA | relation_touch_fraction | 42 | 160 | 0.1505 | 0.009636 to 0.281 |
| cross_provider | primary | AA | unitnorm_attention_conditional_L12 | 43 | 161 | 0.3101 | 0.1962 to 0.404 |
| cross_provider | primary | AA | unitnorm_attention_conditional_L18 | 43 | 161 | 0.4326 | 0.3442 to 0.5122 |
| cross_provider | primary | AB | attention_conditional_L12 | 43 | 161 | 0.487 | 0.3632 to 0.6036 |
| cross_provider | primary | AB | attention_conditional_L18 | 43 | 161 | 0.4883 | 0.3689 to 0.5977 |
| cross_provider | primary | AB | attention_raw_L12 | 43 | 161 | 0.4871 | 0.371 to 0.597 |
| cross_provider | primary | AB | attention_raw_L18 | 43 | 161 | 0.4475 | 0.323 to 0.573 |
| cross_provider | primary | AB | relation_angular_separation_rad | 42 | 160 | 0.3204 | 0.1684 to 0.4667 |
| cross_provider | primary | AB | relation_attention | 42 | 160 | 0.3081 | 0.1274 to 0.4705 |
| cross_provider | primary | AB | relation_attention_x_angular_separation | 42 | 160 | 0.2558 | 0.04326 to 0.4348 |
| cross_provider | primary | AB | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.296 | 0.1281 to 0.4439 |
| cross_provider | primary | AB | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.03595 | -0.1436 to 0.1913 |
| cross_provider | primary | AB | relation_attention_x_source_elevation | 42 | 160 | 0.157 | -0.03177 to 0.3335 |
| cross_provider | primary | AB | relation_attention_x_target_elevation | 42 | 160 | 0.1473 | -0.0241 to 0.3099 |
| cross_provider | primary | AB | relation_attention_x_touch | 42 | 160 | 0.1861 | 0.01351 to 0.3396 |
| cross_provider | primary | AB | relation_cos_delta_azimuth | 42 | 160 | 0.3219 | 0.2123 to 0.446 |
| cross_provider | primary | AB | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | -0.02708 | -0.2118 to 0.1455 |
| cross_provider | primary | AB | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.07834 | -0.2419 to 0.07398 |
| cross_provider | primary | AB | relation_source_elevation_rad | 42 | 160 | 0.118 | -0.1123 to 0.3252 |
| cross_provider | primary | AB | relation_touch_fraction | 42 | 160 | 0.2269 | 0.06158 to 0.3814 |
| cross_provider | primary | AB | unitnorm_attention_conditional_L12 | 43 | 161 | 0.2861 | 0.1654 to 0.3886 |
| cross_provider | primary | AB | unitnorm_attention_conditional_L18 | 43 | 161 | 0.407 | 0.3144 to 0.4973 |
| cross_provider | primary | BA | attention_conditional_L12 | 43 | 161 | 0.4867 | 0.3758 to 0.5868 |
| cross_provider | primary | BA | attention_conditional_L18 | 43 | 161 | 0.4569 | 0.3474 to 0.561 |
| cross_provider | primary | BA | attention_raw_L12 | 43 | 161 | 0.4916 | 0.3783 to 0.5916 |
| cross_provider | primary | BA | attention_raw_L18 | 43 | 161 | 0.4208 | 0.2749 to 0.5561 |
| cross_provider | primary | BA | relation_angular_separation_rad | 42 | 160 | 0.3716 | 0.1946 to 0.5376 |
| cross_provider | primary | BA | relation_attention | 42 | 160 | 0.2837 | 0.1032 to 0.447 |
| cross_provider | primary | BA | relation_attention_x_angular_separation | 42 | 160 | 0.3789 | 0.2206 to 0.5182 |
| cross_provider | primary | BA | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.302 | 0.1107 to 0.4608 |
| cross_provider | primary | BA | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.07704 | -0.1296 to 0.2632 |
| cross_provider | primary | BA | relation_attention_x_source_elevation | 42 | 160 | 0.2617 | 0.08407 to 0.4225 |
| cross_provider | primary | BA | relation_attention_x_target_elevation | 42 | 160 | 0.1232 | -0.06388 to 0.2894 |
| cross_provider | primary | BA | relation_attention_x_touch | 42 | 160 | 0.2208 | 0.03661 to 0.3907 |
| cross_provider | primary | BA | relation_cos_delta_azimuth | 42 | 160 | 0.3247 | 0.1484 to 0.494 |
| cross_provider | primary | BA | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.0003043 | -0.1945 to 0.1807 |
| cross_provider | primary | BA | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.1345 | -0.3165 to 0.06181 |
| cross_provider | primary | BA | relation_source_elevation_rad | 42 | 160 | 0.2056 | 0.007484 to 0.394 |
| cross_provider | primary | BA | relation_touch_fraction | 42 | 160 | 0.172 | -0.01503 to 0.3414 |
| cross_provider | primary | BA | unitnorm_attention_conditional_L12 | 43 | 161 | 0.3206 | 0.2177 to 0.4057 |
| cross_provider | primary | BA | unitnorm_attention_conditional_L18 | 43 | 161 | 0.4031 | 0.3013 to 0.4922 |
| cross_provider | primary | BB | attention_conditional_L12 | 43 | 161 | 0.5532 | 0.4536 to 0.6502 |
| cross_provider | primary | BB | attention_conditional_L18 | 43 | 161 | 0.4548 | 0.3293 to 0.567 |
| cross_provider | primary | BB | attention_raw_L12 | 43 | 161 | 0.5371 | 0.439 to 0.6303 |
| cross_provider | primary | BB | attention_raw_L18 | 43 | 161 | 0.4189 | 0.2853 to 0.5445 |
| cross_provider | primary | BB | relation_angular_separation_rad | 42 | 160 | 0.44 | 0.2539 to 0.6027 |
| cross_provider | primary | BB | relation_attention | 42 | 160 | 0.3202 | 0.1407 to 0.4765 |
| cross_provider | primary | BB | relation_attention_x_angular_separation | 42 | 160 | 0.3787 | 0.21 to 0.5259 |
| cross_provider | primary | BB | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.4002 | 0.1987 to 0.5615 |
| cross_provider | primary | BB | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.06523 | -0.09577 to 0.2497 |
| cross_provider | primary | BB | relation_attention_x_source_elevation | 42 | 160 | 0.1988 | 0.009338 to 0.3763 |
| cross_provider | primary | BB | relation_attention_x_target_elevation | 42 | 160 | 0.1281 | -0.0604 to 0.2997 |
| cross_provider | primary | BB | relation_attention_x_touch | 42 | 160 | 0.2528 | 0.05091 to 0.4333 |
| cross_provider | primary | BB | relation_cos_delta_azimuth | 42 | 160 | 0.2716 | 0.119 to 0.4369 |
| cross_provider | primary | BB | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.06785 | -0.09742 to 0.213 |
| cross_provider | primary | BB | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.07755 | -0.2829 to 0.1171 |
| cross_provider | primary | BB | relation_source_elevation_rad | 42 | 160 | 0.2209 | 0.009852 to 0.4145 |
| cross_provider | primary | BB | relation_touch_fraction | 41 | 159 | 0.3273 | 0.1503 to 0.4924 |
| cross_provider | primary | BB | unitnorm_attention_conditional_L12 | 43 | 161 | 0.331 | 0.22 to 0.4263 |
| cross_provider | primary | BB | unitnorm_attention_conditional_L18 | 43 | 161 | 0.3891 | 0.2817 to 0.4879 |
| cross_provider | primary | layout_expectation | attention_conditional_L12 | 43 | 161 | 0.4931 | 0.388 to 0.5923 |
| cross_provider | primary | layout_expectation | attention_conditional_L18 | 43 | 161 | 0.4745 | 0.3639 to 0.5782 |
| cross_provider | primary | layout_expectation | attention_raw_L12 | 43 | 161 | 0.4901 | 0.3829 to 0.5902 |
| cross_provider | primary | layout_expectation | attention_raw_L18 | 43 | 161 | 0.4347 | 0.3009 to 0.5617 |
| cross_provider | primary | layout_expectation | relation_angular_separation_rad | 42 | 160 | 0.4146 | 0.2752 to 0.5451 |
| cross_provider | primary | layout_expectation | relation_attention | 42 | 160 | 0.3283 | 0.1786 to 0.4612 |
| cross_provider | primary | layout_expectation | relation_attention_x_angular_separation | 42 | 160 | 0.3349 | 0.1838 to 0.4716 |
| cross_provider | primary | layout_expectation | relation_attention_x_cos_delta_azimuth | 42 | 160 | 0.3434 | 0.1837 to 0.4766 |
| cross_provider | primary | layout_expectation | relation_attention_x_sin_delta_azimuth | 42 | 160 | 0.06356 | -0.06055 to 0.1662 |
| cross_provider | primary | layout_expectation | relation_attention_x_source_elevation | 42 | 160 | 0.2074 | 0.03788 to 0.3575 |
| cross_provider | primary | layout_expectation | relation_attention_x_target_elevation | 42 | 160 | 0.1499 | -0.006265 to 0.2958 |
| cross_provider | primary | layout_expectation | relation_attention_x_touch | 42 | 160 | 0.2302 | 0.07647 to 0.3701 |
| cross_provider | primary | layout_expectation | relation_cos_delta_azimuth | 42 | 160 | 0.2628 | 0.1683 to 0.3683 |
| cross_provider | primary | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 42 | 160 | 0.04444 | -0.07658 to 0.1598 |
| cross_provider | primary | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 42 | 160 | -0.03026 | -0.1136 to 0.05546 |
| cross_provider | primary | layout_expectation | relation_source_elevation_rad | 42 | 160 | 0.1727 | -0.02192 to 0.3475 |
| cross_provider | primary | layout_expectation | relation_touch_fraction | 42 | 160 | 0.2503 | 0.1342 to 0.3573 |
| cross_provider | primary | layout_expectation | unitnorm_attention_conditional_L12 | 43 | 161 | 0.3091 | 0.1997 to 0.4002 |
| cross_provider | primary | layout_expectation | unitnorm_attention_conditional_L18 | 43 | 161 | 0.408 | 0.3127 to 0.494 |
| google_repeat | primary | AA | attention_conditional_L12 | 7 | 9 | 0.1988 | suppressed |
| google_repeat | primary | AA | attention_conditional_L18 | 7 | 9 | 8.928e-05 | suppressed |
| google_repeat | primary | AA | attention_raw_L12 | 7 | 9 | 0.1661 | suppressed |
| google_repeat | primary | AA | attention_raw_L18 | 7 | 9 | 0.01191 | suppressed |
| google_repeat | primary | AA | relation_angular_separation_rad | 7 | 9 | 0.1635 | suppressed |
| google_repeat | primary | AA | relation_attention | 7 | 9 | -0.2015 | suppressed |
| google_repeat | primary | AA | relation_attention_x_angular_separation | 7 | 9 | 0.4192 | suppressed |
| google_repeat | primary | AA | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.5469 | suppressed |
| google_repeat | primary | AA | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.3884 | suppressed |
| google_repeat | primary | AA | relation_attention_x_source_elevation | 7 | 9 | 0.1921 | suppressed |
| google_repeat | primary | AA | relation_attention_x_target_elevation | 7 | 9 | 0.4463 | suppressed |
| google_repeat | primary | AA | relation_attention_x_touch | 7 | 9 | -0.3849 | suppressed |
| google_repeat | primary | AA | relation_cos_delta_azimuth | 7 | 9 | 0.1501 | suppressed |
| google_repeat | primary | AA | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | -0.0136 | suppressed |
| google_repeat | primary | AA | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | -0.0682 | suppressed |
| google_repeat | primary | AA | relation_source_elevation_rad | 7 | 9 | 0.4796 | suppressed |
| google_repeat | primary | AA | relation_touch_fraction | 7 | 9 | 0.05426 | suppressed |
| google_repeat | primary | AA | unitnorm_attention_conditional_L12 | 7 | 9 | 0.2123 | suppressed |
| google_repeat | primary | AA | unitnorm_attention_conditional_L18 | 7 | 9 | -0.0586 | suppressed |
| google_repeat | primary | AB | attention_conditional_L12 | 7 | 9 | 0.09008 | suppressed |
| google_repeat | primary | AB | attention_conditional_L18 | 7 | 9 | -0.009254 | suppressed |
| google_repeat | primary | AB | attention_raw_L12 | 7 | 9 | 0.06848 | suppressed |
| google_repeat | primary | AB | attention_raw_L18 | 7 | 9 | -0.001653 | suppressed |
| google_repeat | primary | AB | relation_angular_separation_rad | 7 | 9 | 0.09284 | suppressed |
| google_repeat | primary | AB | relation_attention | 7 | 9 | -0.006191 | suppressed |
| google_repeat | primary | AB | relation_attention_x_angular_separation | 7 | 9 | 0.09069 | suppressed |
| google_repeat | primary | AB | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.2644 | suppressed |
| google_repeat | primary | AB | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.02225 | suppressed |
| google_repeat | primary | AB | relation_attention_x_source_elevation | 7 | 9 | 0.2131 | suppressed |
| google_repeat | primary | AB | relation_attention_x_target_elevation | 7 | 9 | 0.2222 | suppressed |
| google_repeat | primary | AB | relation_attention_x_touch | 7 | 9 | -0.2287 | suppressed |
| google_repeat | primary | AB | relation_cos_delta_azimuth | 7 | 9 | -0.07882 | suppressed |
| google_repeat | primary | AB | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | -0.1123 | suppressed |
| google_repeat | primary | AB | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1865 | suppressed |
| google_repeat | primary | AB | relation_source_elevation_rad | 7 | 9 | 0.1502 | suppressed |
| google_repeat | primary | AB | relation_touch_fraction | 7 | 9 | -0.1233 | suppressed |
| google_repeat | primary | AB | unitnorm_attention_conditional_L12 | 7 | 9 | 0.213 | suppressed |
| google_repeat | primary | AB | unitnorm_attention_conditional_L18 | 7 | 9 | -0.006028 | suppressed |
| google_repeat | primary | BA | attention_conditional_L12 | 7 | 9 | 0.1549 | suppressed |
| google_repeat | primary | BA | attention_conditional_L18 | 7 | 9 | -0.0271 | suppressed |
| google_repeat | primary | BA | attention_raw_L12 | 7 | 9 | 0.1163 | suppressed |
| google_repeat | primary | BA | attention_raw_L18 | 7 | 9 | -0.002937 | suppressed |
| google_repeat | primary | BA | relation_angular_separation_rad | 7 | 9 | 0.3015 | suppressed |
| google_repeat | primary | BA | relation_attention | 7 | 9 | -0.7132 | suppressed |
| google_repeat | primary | BA | relation_attention_x_angular_separation | 7 | 9 | 0.3282 | suppressed |
| google_repeat | primary | BA | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.572 | suppressed |
| google_repeat | primary | BA | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.04606 | suppressed |
| google_repeat | primary | BA | relation_attention_x_source_elevation | 7 | 9 | 0.0434 | suppressed |
| google_repeat | primary | BA | relation_attention_x_target_elevation | 7 | 9 | 0.2126 | suppressed |
| google_repeat | primary | BA | relation_attention_x_touch | 7 | 9 | -0.4219 | suppressed |
| google_repeat | primary | BA | relation_cos_delta_azimuth | 7 | 9 | -0.03229 | suppressed |
| google_repeat | primary | BA | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.04737 | suppressed |
| google_repeat | primary | BA | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1025 | suppressed |
| google_repeat | primary | BA | relation_source_elevation_rad | 7 | 9 | 0.004544 | suppressed |
| google_repeat | primary | BA | relation_touch_fraction | 7 | 9 | 0.2145 | suppressed |
| google_repeat | primary | BA | unitnorm_attention_conditional_L12 | 7 | 9 | 0.09285 | suppressed |
| google_repeat | primary | BA | unitnorm_attention_conditional_L18 | 7 | 9 | -0.01946 | suppressed |
| google_repeat | primary | BB | attention_conditional_L12 | 7 | 9 | 0.04537 | suppressed |
| google_repeat | primary | BB | attention_conditional_L18 | 7 | 9 | -0.04333 | suppressed |
| google_repeat | primary | BB | attention_raw_L12 | 7 | 9 | 0.03596 | suppressed |
| google_repeat | primary | BB | attention_raw_L18 | 7 | 9 | -0.01598 | suppressed |
| google_repeat | primary | BB | relation_angular_separation_rad | 7 | 9 | 0.08879 | suppressed |
| google_repeat | primary | BB | relation_attention | 7 | 9 | -0.1856 | suppressed |
| google_repeat | primary | BB | relation_attention_x_angular_separation | 7 | 9 | 0.1737 | suppressed |
| google_repeat | primary | BB | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.147 | suppressed |
| google_repeat | primary | BB | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.3388 | suppressed |
| google_repeat | primary | BB | relation_attention_x_source_elevation | 7 | 9 | 0.05934 | suppressed |
| google_repeat | primary | BB | relation_attention_x_target_elevation | 7 | 9 | 0.122 | suppressed |
| google_repeat | primary | BB | relation_attention_x_touch | 7 | 9 | -0.1077 | suppressed |
| google_repeat | primary | BB | relation_cos_delta_azimuth | 7 | 9 | 0.3731 | suppressed |
| google_repeat | primary | BB | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.4984 | suppressed |
| google_repeat | primary | BB | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.1725 | suppressed |
| google_repeat | primary | BB | relation_source_elevation_rad | 7 | 9 | -0.09657 | suppressed |
| google_repeat | primary | BB | relation_touch_fraction | 7 | 9 | -0.0677 | suppressed |
| google_repeat | primary | BB | unitnorm_attention_conditional_L12 | 7 | 9 | 0.08248 | suppressed |
| google_repeat | primary | BB | unitnorm_attention_conditional_L18 | 7 | 9 | -0.003435 | suppressed |
| google_repeat | primary | layout_expectation | attention_conditional_L12 | 7 | 9 | 0.1227 | suppressed |
| google_repeat | primary | layout_expectation | attention_conditional_L18 | 7 | 9 | -0.0219 | suppressed |
| google_repeat | primary | layout_expectation | attention_raw_L12 | 7 | 9 | 0.09615 | suppressed |
| google_repeat | primary | layout_expectation | attention_raw_L18 | 7 | 9 | -0.002722 | suppressed |
| google_repeat | primary | layout_expectation | relation_angular_separation_rad | 7 | 9 | 0.09547 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention | 7 | 9 | -0.3162 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_angular_separation | 7 | 9 | 0.2514 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_cos_delta_azimuth | 7 | 9 | -0.3005 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_sin_delta_azimuth | 7 | 9 | 0.1923 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_source_elevation | 7 | 9 | 0.1931 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_target_elevation | 7 | 9 | 0.2456 | suppressed |
| google_repeat | primary | layout_expectation | relation_attention_x_touch | 7 | 9 | -0.246 | suppressed |
| google_repeat | primary | layout_expectation | relation_cos_delta_azimuth | 7 | 9 | 0.1802 | suppressed |
| google_repeat | primary | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 7 | 9 | 0.1092 | suppressed |
| google_repeat | primary | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 7 | 9 | 0.13 | suppressed |
| google_repeat | primary | layout_expectation | relation_source_elevation_rad | 7 | 9 | 0.1338 | suppressed |
| google_repeat | primary | layout_expectation | relation_touch_fraction | 7 | 9 | 0.1087 | suppressed |
| google_repeat | primary | layout_expectation | unitnorm_attention_conditional_L12 | 7 | 9 | 0.1495 | suppressed |
| google_repeat | primary | layout_expectation | unitnorm_attention_conditional_L18 | 7 | 9 | -0.02334 | suppressed |
| apple_repeat | repeat_season | AA | attention_conditional_L12 | 3 | 3 | -0.1606 | suppressed |
| apple_repeat | repeat_season | AA | attention_conditional_L18 | 3 | 3 | 0.05467 | suppressed |
| apple_repeat | repeat_season | AA | attention_raw_L12 | 3 | 3 | -0.2857 | suppressed |
| apple_repeat | repeat_season | AA | attention_raw_L18 | 3 | 3 | 0.07837 | suppressed |
| apple_repeat | repeat_season | AA | relation_angular_separation_rad | 3 | 3 | 0.1668 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention | 3 | 3 | 0.3899 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_angular_separation | 3 | 3 | 0.2972 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.3823 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.997 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_source_elevation | 3 | 3 | -0.2442 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_target_elevation | 3 | 3 | 0.6477 | suppressed |
| apple_repeat | repeat_season | AA | relation_attention_x_touch | 3 | 3 | 0.4169 | suppressed |
| apple_repeat | repeat_season | AA | relation_cos_delta_azimuth | 3 | 3 | 0.3282 | suppressed |
| apple_repeat | repeat_season | AA | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | 0.7848 | suppressed |
| apple_repeat | repeat_season | AA | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | -0.7811 | suppressed |
| apple_repeat | repeat_season | AA | relation_source_elevation_rad | 3 | 3 | -0.1253 | suppressed |
| apple_repeat | repeat_season | AA | relation_touch_fraction | 3 | 3 | 0.6674 | suppressed |
| apple_repeat | repeat_season | AA | unitnorm_attention_conditional_L12 | 3 | 3 | -0.0429 | suppressed |
| apple_repeat | repeat_season | AA | unitnorm_attention_conditional_L18 | 3 | 3 | 0.106 | suppressed |
| apple_repeat | repeat_season | AB | attention_conditional_L12 | 3 | 3 | -0.08938 | suppressed |
| apple_repeat | repeat_season | AB | attention_conditional_L18 | 3 | 3 | 0.039 | suppressed |
| apple_repeat | repeat_season | AB | attention_raw_L12 | 3 | 3 | -0.1647 | suppressed |
| apple_repeat | repeat_season | AB | attention_raw_L18 | 3 | 3 | 0.09846 | suppressed |
| apple_repeat | repeat_season | AB | relation_angular_separation_rad | 3 | 3 | 0.1094 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention | 3 | 3 | 0.06253 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_angular_separation | 3 | 3 | 0.1086 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.1817 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_sin_delta_azimuth | 3 | 3 | 0.1783 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_source_elevation | 3 | 3 | -0.1541 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_target_elevation | 3 | 3 | 0.163 | suppressed |
| apple_repeat | repeat_season | AB | relation_attention_x_touch | 3 | 3 | 0.4247 | suppressed |
| apple_repeat | repeat_season | AB | relation_cos_delta_azimuth | 3 | 3 | 0.09697 | suppressed |
| apple_repeat | repeat_season | AB | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | 0.1405 | suppressed |
| apple_repeat | repeat_season | AB | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.1485 | suppressed |
| apple_repeat | repeat_season | AB | relation_source_elevation_rad | 3 | 3 | 0.3367 | suppressed |
| apple_repeat | repeat_season | AB | relation_touch_fraction | 3 | 3 | 0.6084 | suppressed |
| apple_repeat | repeat_season | AB | unitnorm_attention_conditional_L12 | 3 | 3 | 0.06497 | suppressed |
| apple_repeat | repeat_season | AB | unitnorm_attention_conditional_L18 | 3 | 3 | 0.07073 | suppressed |
| apple_repeat | repeat_season | BA | attention_conditional_L12 | 3 | 3 | -0.02812 | suppressed |
| apple_repeat | repeat_season | BA | attention_conditional_L18 | 3 | 3 | 0.02323 | suppressed |
| apple_repeat | repeat_season | BA | attention_raw_L12 | 3 | 3 | -0.1459 | suppressed |
| apple_repeat | repeat_season | BA | attention_raw_L18 | 3 | 3 | -0.02487 | suppressed |
| apple_repeat | repeat_season | BA | relation_angular_separation_rad | 3 | 3 | 0.3594 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention | 3 | 3 | 0.3439 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_angular_separation | 3 | 3 | 0.7011 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.2992 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.8953 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_source_elevation | 3 | 3 | 0.09065 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_target_elevation | 3 | 3 | 0.2008 | suppressed |
| apple_repeat | repeat_season | BA | relation_attention_x_touch | 3 | 3 | 0.3515 | suppressed |
| apple_repeat | repeat_season | BA | relation_cos_delta_azimuth | 3 | 3 | 0.3231 | suppressed |
| apple_repeat | repeat_season | BA | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | -0.512 | suppressed |
| apple_repeat | repeat_season | BA | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | 0.7454 | suppressed |
| apple_repeat | repeat_season | BA | relation_source_elevation_rad | 3 | 3 | 0.196 | suppressed |
| apple_repeat | repeat_season | BA | relation_touch_fraction | 3 | 3 | 0.322 | suppressed |
| apple_repeat | repeat_season | BA | unitnorm_attention_conditional_L12 | 3 | 3 | -0.01199 | suppressed |
| apple_repeat | repeat_season | BA | unitnorm_attention_conditional_L18 | 3 | 3 | 0.1397 | suppressed |
| apple_repeat | repeat_season | BB | attention_conditional_L12 | 3 | 3 | 0.04272 | suppressed |
| apple_repeat | repeat_season | BB | attention_conditional_L18 | 3 | 3 | -0.06971 | suppressed |
| apple_repeat | repeat_season | BB | attention_raw_L12 | 3 | 3 | -0.01628 | suppressed |
| apple_repeat | repeat_season | BB | attention_raw_L18 | 3 | 3 | -0.09251 | suppressed |
| apple_repeat | repeat_season | BB | relation_angular_separation_rad | 3 | 3 | 0.2494 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention | 3 | 3 | -0.02943 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_angular_separation | 3 | 3 | -0.6006 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.0795 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_sin_delta_azimuth | 3 | 3 | 0.2057 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_source_elevation | 3 | 3 | 0.263 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_target_elevation | 3 | 3 | 0.1038 | suppressed |
| apple_repeat | repeat_season | BB | relation_attention_x_touch | 3 | 3 | 0.3395 | suppressed |
| apple_repeat | repeat_season | BB | relation_cos_delta_azimuth | 3 | 3 | 0.3692 | suppressed |
| apple_repeat | repeat_season | BB | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | -0.5531 | suppressed |
| apple_repeat | repeat_season | BB | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | -0.2528 | suppressed |
| apple_repeat | repeat_season | BB | relation_source_elevation_rad | 3 | 3 | 0.574 | suppressed |
| apple_repeat | repeat_season | BB | relation_touch_fraction | 3 | 3 | 0.3038 | suppressed |
| apple_repeat | repeat_season | BB | unitnorm_attention_conditional_L12 | 3 | 3 | 0.09782 | suppressed |
| apple_repeat | repeat_season | BB | unitnorm_attention_conditional_L18 | 3 | 3 | 0.102 | suppressed |
| apple_repeat | repeat_season | layout_expectation | attention_conditional_L12 | 3 | 3 | -0.07244 | suppressed |
| apple_repeat | repeat_season | layout_expectation | attention_conditional_L18 | 3 | 3 | 0.003893 | suppressed |
| apple_repeat | repeat_season | layout_expectation | attention_raw_L12 | 3 | 3 | -0.166 | suppressed |
| apple_repeat | repeat_season | layout_expectation | attention_raw_L18 | 3 | 3 | 0.008112 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_angular_separation_rad | 3 | 3 | 0.2202 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention | 3 | 3 | 0.2187 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_angular_separation | 3 | 3 | 0.1478 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_cos_delta_azimuth | 3 | 3 | 0.2659 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_sin_delta_azimuth | 3 | 3 | -0.5852 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_source_elevation | 3 | 3 | -0.02375 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_target_elevation | 3 | 3 | 0.4508 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_attention_x_touch | 3 | 3 | 0.3564 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_cos_delta_azimuth | 3 | 3 | 0.2235 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 3 | 3 | -0.01133 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 3 | 3 | -0.01627 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_source_elevation_rad | 3 | 3 | 0.1424 | suppressed |
| apple_repeat | repeat_season | layout_expectation | relation_touch_fraction | 3 | 3 | 0.6491 | suppressed |
| apple_repeat | repeat_season | layout_expectation | unitnorm_attention_conditional_L12 | 3 | 3 | 0.02527 | suppressed |
| apple_repeat | repeat_season | layout_expectation | unitnorm_attention_conditional_L18 | 3 | 3 | 0.107 | suppressed |

## content_similar80: all registered aggregate cells

Intervals below use the primary 20 km scheme. The bound JSON retains all four geographic schemes, per-quartet C/D/energy, area scores and missing support.

| Arm | Stratum | Layout | Endpoint | Areas | Quartets | C/D | Pointwise 95% |
|---|---|---|---|---:|---:|---:|---|
| cross_provider | common3 | AA | attention_conditional_L12 | 4 | 9 | 0.4049 | suppressed |
| cross_provider | common3 | AA | attention_conditional_L18 | 4 | 9 | 0.3697 | suppressed |
| cross_provider | common3 | AA | attention_raw_L12 | 4 | 9 | 0.5499 | suppressed |
| cross_provider | common3 | AA | attention_raw_L18 | 4 | 9 | 0.4325 | suppressed |
| cross_provider | common3 | AA | relation_angular_separation_rad | 4 | 9 | 0.7921 | suppressed |
| cross_provider | common3 | AA | relation_attention | 4 | 9 | 0.287 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_angular_separation | 4 | 9 | 0.4354 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_cos_delta_azimuth | 4 | 9 | 0.0244 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_sin_delta_azimuth | 4 | 9 | 0.09224 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_source_elevation | 4 | 9 | 0.4807 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_target_elevation | 4 | 9 | 0.00408 | suppressed |
| cross_provider | common3 | AA | relation_attention_x_touch | 4 | 9 | 0.4047 | suppressed |
| cross_provider | common3 | AA | relation_cos_delta_azimuth | 4 | 9 | 0.339 | suppressed |
| cross_provider | common3 | AA | relation_depth_order_x_sin_delta_azimuth | 4 | 9 | 0.063 | suppressed |
| cross_provider | common3 | AA | relation_occlusion_order_x_sin_delta_azimuth | 4 | 9 | 0.3585 | suppressed |
| cross_provider | common3 | AA | relation_source_elevation_rad | 4 | 9 | 0.4295 | suppressed |
| cross_provider | common3 | AA | relation_touch_fraction | 4 | 9 | -0.132 | suppressed |
| cross_provider | common3 | AA | unitnorm_attention_conditional_L12 | 4 | 9 | 0.2388 | suppressed |
| cross_provider | common3 | AA | unitnorm_attention_conditional_L18 | 4 | 9 | 0.3497 | suppressed |
| cross_provider | common3 | AB | attention_conditional_L12 | 4 | 9 | 0.5951 | suppressed |
| cross_provider | common3 | AB | attention_conditional_L18 | 4 | 9 | 0.3539 | suppressed |
| cross_provider | common3 | AB | attention_raw_L12 | 4 | 9 | 0.6651 | suppressed |
| cross_provider | common3 | AB | attention_raw_L18 | 4 | 9 | 0.4292 | suppressed |
| cross_provider | common3 | AB | relation_angular_separation_rad | 4 | 9 | 0.7148 | suppressed |
| cross_provider | common3 | AB | relation_attention | 4 | 9 | -0.2337 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_angular_separation | 4 | 9 | 0.09479 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_cos_delta_azimuth | 4 | 9 | 0.5095 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_sin_delta_azimuth | 4 | 9 | 0.1489 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_source_elevation | 4 | 9 | 0.555 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_target_elevation | 4 | 9 | 0.22 | suppressed |
| cross_provider | common3 | AB | relation_attention_x_touch | 4 | 9 | -0.1878 | suppressed |
| cross_provider | common3 | AB | relation_cos_delta_azimuth | 4 | 9 | 0.4788 | suppressed |
| cross_provider | common3 | AB | relation_depth_order_x_sin_delta_azimuth | 4 | 9 | -0.1663 | suppressed |
| cross_provider | common3 | AB | relation_occlusion_order_x_sin_delta_azimuth | 4 | 9 | 0.04668 | suppressed |
| cross_provider | common3 | AB | relation_source_elevation_rad | 4 | 9 | 0.4659 | suppressed |
| cross_provider | common3 | AB | relation_touch_fraction | 4 | 9 | -0.01969 | suppressed |
| cross_provider | common3 | AB | unitnorm_attention_conditional_L12 | 4 | 9 | 0.2626 | suppressed |
| cross_provider | common3 | AB | unitnorm_attention_conditional_L18 | 4 | 9 | 0.4358 | suppressed |
| cross_provider | common3 | BA | attention_conditional_L12 | 4 | 9 | 0.356 | suppressed |
| cross_provider | common3 | BA | attention_conditional_L18 | 4 | 9 | 0.3335 | suppressed |
| cross_provider | common3 | BA | attention_raw_L12 | 4 | 9 | 0.4377 | suppressed |
| cross_provider | common3 | BA | attention_raw_L18 | 4 | 9 | 0.3819 | suppressed |
| cross_provider | common3 | BA | relation_angular_separation_rad | 4 | 9 | 0.8374 | suppressed |
| cross_provider | common3 | BA | relation_attention | 4 | 9 | -0.1128 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_angular_separation | 4 | 9 | 0.3721 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_cos_delta_azimuth | 4 | 9 | 0.1899 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_sin_delta_azimuth | 4 | 9 | -0.5245 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_source_elevation | 4 | 9 | 0.6297 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_target_elevation | 4 | 9 | 0.09757 | suppressed |
| cross_provider | common3 | BA | relation_attention_x_touch | 4 | 9 | 0.2676 | suppressed |
| cross_provider | common3 | BA | relation_cos_delta_azimuth | 4 | 9 | 0.554 | suppressed |
| cross_provider | common3 | BA | relation_depth_order_x_sin_delta_azimuth | 4 | 9 | -0.1988 | suppressed |
| cross_provider | common3 | BA | relation_occlusion_order_x_sin_delta_azimuth | 4 | 9 | 0.6099 | suppressed |
| cross_provider | common3 | BA | relation_source_elevation_rad | 4 | 9 | 0.4571 | suppressed |
| cross_provider | common3 | BA | relation_touch_fraction | 4 | 9 | 0.5839 | suppressed |
| cross_provider | common3 | BA | unitnorm_attention_conditional_L12 | 4 | 9 | 0.1692 | suppressed |
| cross_provider | common3 | BA | unitnorm_attention_conditional_L18 | 4 | 9 | 0.2903 | suppressed |
| cross_provider | common3 | BB | attention_conditional_L12 | 4 | 9 | 0.511 | suppressed |
| cross_provider | common3 | BB | attention_conditional_L18 | 4 | 9 | 0.3837 | suppressed |
| cross_provider | common3 | BB | attention_raw_L12 | 4 | 9 | 0.5353 | suppressed |
| cross_provider | common3 | BB | attention_raw_L18 | 4 | 9 | 0.4309 | suppressed |
| cross_provider | common3 | BB | relation_angular_separation_rad | 4 | 9 | 0.7078 | suppressed |
| cross_provider | common3 | BB | relation_attention | 4 | 9 | -0.1875 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_angular_separation | 4 | 9 | 0.08022 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_cos_delta_azimuth | 4 | 9 | 0.1998 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_sin_delta_azimuth | 4 | 9 | -0.597 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_source_elevation | 4 | 9 | 0.8265 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_target_elevation | 4 | 9 | 0.2408 | suppressed |
| cross_provider | common3 | BB | relation_attention_x_touch | 4 | 9 | -0.2982 | suppressed |
| cross_provider | common3 | BB | relation_cos_delta_azimuth | 4 | 9 | 0.7342 | suppressed |
| cross_provider | common3 | BB | relation_depth_order_x_sin_delta_azimuth | 4 | 9 | 0.000875 | suppressed |
| cross_provider | common3 | BB | relation_occlusion_order_x_sin_delta_azimuth | 4 | 9 | 0.266 | suppressed |
| cross_provider | common3 | BB | relation_source_elevation_rad | 4 | 9 | 0.4775 | suppressed |
| cross_provider | common3 | BB | relation_touch_fraction | 4 | 9 | -0.06071 | suppressed |
| cross_provider | common3 | BB | unitnorm_attention_conditional_L12 | 4 | 9 | 0.195 | suppressed |
| cross_provider | common3 | BB | unitnorm_attention_conditional_L18 | 4 | 9 | 0.379 | suppressed |
| cross_provider | common3 | layout_expectation | attention_conditional_L12 | 4 | 9 | 0.4723 | suppressed |
| cross_provider | common3 | layout_expectation | attention_conditional_L18 | 4 | 9 | 0.3538 | suppressed |
| cross_provider | common3 | layout_expectation | attention_raw_L12 | 4 | 9 | 0.5498 | suppressed |
| cross_provider | common3 | layout_expectation | attention_raw_L18 | 4 | 9 | 0.4138 | suppressed |
| cross_provider | common3 | layout_expectation | relation_angular_separation_rad | 4 | 9 | 0.7892 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention | 4 | 9 | -0.04975 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_angular_separation | 4 | 9 | 0.209 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_cos_delta_azimuth | 4 | 9 | 0.2232 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_sin_delta_azimuth | 4 | 9 | -0.2039 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_source_elevation | 4 | 9 | 0.5937 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_target_elevation | 4 | 9 | 0.1323 | suppressed |
| cross_provider | common3 | layout_expectation | relation_attention_x_touch | 4 | 9 | 0.07567 | suppressed |
| cross_provider | common3 | layout_expectation | relation_cos_delta_azimuth | 4 | 9 | 0.3834 | suppressed |
| cross_provider | common3 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 4 | 9 | -0.08194 | suppressed |
| cross_provider | common3 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 4 | 9 | 0.2961 | suppressed |
| cross_provider | common3 | layout_expectation | relation_source_elevation_rad | 4 | 9 | 0.4732 | suppressed |
| cross_provider | common3 | layout_expectation | relation_touch_fraction | 4 | 9 | 0.04859 | suppressed |
| cross_provider | common3 | layout_expectation | unitnorm_attention_conditional_L12 | 4 | 9 | 0.217 | suppressed |
| cross_provider | common3 | layout_expectation | unitnorm_attention_conditional_L18 | 4 | 9 | 0.3498 | suppressed |
| cross_provider | crossgap180 | AA | attention_conditional_L12 | 1 | 2 | 0.9028 | suppressed |
| cross_provider | crossgap180 | AA | attention_conditional_L18 | 1 | 2 | 0.8453 | suppressed |
| cross_provider | crossgap180 | AA | attention_raw_L12 | 1 | 2 | 0.8979 | suppressed |
| cross_provider | crossgap180 | AA | attention_raw_L18 | 1 | 2 | 0.8863 | suppressed |
| cross_provider | crossgap180 | AA | relation_angular_separation_rad | 1 | 2 | 0.7523 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention | 1 | 2 | -0.4793 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_angular_separation | 1 | 2 | -0.1658 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_cos_delta_azimuth | 1 | 2 | 0.726 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_sin_delta_azimuth | 1 | 2 | 0.07058 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_source_elevation | 1 | 2 | 0.1754 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_target_elevation | 1 | 2 | 0.2656 | suppressed |
| cross_provider | crossgap180 | AA | relation_attention_x_touch | 1 | 2 | 0.435 | suppressed |
| cross_provider | crossgap180 | AA | relation_cos_delta_azimuth | 1 | 2 | 0.7795 | suppressed |
| cross_provider | crossgap180 | AA | relation_depth_order_x_sin_delta_azimuth | 1 | 2 | 0.5931 | suppressed |
| cross_provider | crossgap180 | AA | relation_occlusion_order_x_sin_delta_azimuth | 1 | 2 | 0.889 | suppressed |
| cross_provider | crossgap180 | AA | relation_source_elevation_rad | 1 | 2 | 0.277 | suppressed |
| cross_provider | crossgap180 | AA | relation_touch_fraction | 1 | 2 | 0.418 | suppressed |
| cross_provider | crossgap180 | AA | unitnorm_attention_conditional_L12 | 1 | 2 | 0.929 | suppressed |
| cross_provider | crossgap180 | AA | unitnorm_attention_conditional_L18 | 1 | 2 | 0.7329 | suppressed |
| cross_provider | crossgap180 | AB | attention_conditional_L12 | 1 | 2 | 0.8617 | suppressed |
| cross_provider | crossgap180 | AB | attention_conditional_L18 | 1 | 2 | 0.846 | suppressed |
| cross_provider | crossgap180 | AB | attention_raw_L12 | 1 | 2 | 0.8861 | suppressed |
| cross_provider | crossgap180 | AB | attention_raw_L18 | 1 | 2 | 0.8661 | suppressed |
| cross_provider | crossgap180 | AB | relation_angular_separation_rad | 1 | 2 | 0.1397 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention | 1 | 2 | -0.6442 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_angular_separation | 1 | 2 | -0.2483 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_cos_delta_azimuth | 1 | 2 | 0.8531 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_sin_delta_azimuth | 1 | 2 | 0.1555 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_source_elevation | 1 | 2 | -0.2814 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_target_elevation | 1 | 2 | 0.9594 | suppressed |
| cross_provider | crossgap180 | AB | relation_attention_x_touch | 1 | 2 | 0.4724 | suppressed |
| cross_provider | crossgap180 | AB | relation_cos_delta_azimuth | 1 | 2 | 0.7732 | suppressed |
| cross_provider | crossgap180 | AB | relation_depth_order_x_sin_delta_azimuth | 1 | 2 | 0.05065 | suppressed |
| cross_provider | crossgap180 | AB | relation_occlusion_order_x_sin_delta_azimuth | 1 | 2 | -0.04831 | suppressed |
| cross_provider | crossgap180 | AB | relation_source_elevation_rad | 1 | 2 | -0.003267 | suppressed |
| cross_provider | crossgap180 | AB | relation_touch_fraction | 1 | 2 | 0.03096 | suppressed |
| cross_provider | crossgap180 | AB | unitnorm_attention_conditional_L12 | 1 | 2 | 0.9331 | suppressed |
| cross_provider | crossgap180 | AB | unitnorm_attention_conditional_L18 | 1 | 2 | 0.7287 | suppressed |
| cross_provider | crossgap180 | BA | attention_conditional_L12 | 1 | 2 | 0.8969 | suppressed |
| cross_provider | crossgap180 | BA | attention_conditional_L18 | 1 | 2 | 0.8396 | suppressed |
| cross_provider | crossgap180 | BA | attention_raw_L12 | 1 | 2 | 0.8994 | suppressed |
| cross_provider | crossgap180 | BA | attention_raw_L18 | 1 | 2 | 0.8747 | suppressed |
| cross_provider | crossgap180 | BA | relation_angular_separation_rad | 1 | 2 | 0.8401 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention | 1 | 2 | -0.02375 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_angular_separation | 1 | 2 | 0.9592 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_cos_delta_azimuth | 1 | 2 | 0.7413 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_sin_delta_azimuth | 1 | 2 | 0.3743 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_source_elevation | 1 | 2 | 0.01569 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_target_elevation | 1 | 2 | 0.2839 | suppressed |
| cross_provider | crossgap180 | BA | relation_attention_x_touch | 1 | 2 | 0.9682 | suppressed |
| cross_provider | crossgap180 | BA | relation_cos_delta_azimuth | 1 | 2 | 0.6576 | suppressed |
| cross_provider | crossgap180 | BA | relation_depth_order_x_sin_delta_azimuth | 1 | 2 | -0.268 | suppressed |
| cross_provider | crossgap180 | BA | relation_occlusion_order_x_sin_delta_azimuth | 1 | 2 | -0.2034 | suppressed |
| cross_provider | crossgap180 | BA | relation_source_elevation_rad | 1 | 2 | -0.02212 | suppressed |
| cross_provider | crossgap180 | BA | relation_touch_fraction | 1 | 2 | 0.6766 | suppressed |
| cross_provider | crossgap180 | BA | unitnorm_attention_conditional_L12 | 1 | 2 | 0.922 | suppressed |
| cross_provider | crossgap180 | BA | unitnorm_attention_conditional_L18 | 1 | 2 | 0.7605 | suppressed |
| cross_provider | crossgap180 | BB | attention_conditional_L12 | 1 | 2 | 0.8704 | suppressed |
| cross_provider | crossgap180 | BB | attention_conditional_L18 | 1 | 2 | 0.8268 | suppressed |
| cross_provider | crossgap180 | BB | attention_raw_L12 | 1 | 2 | 0.8974 | suppressed |
| cross_provider | crossgap180 | BB | attention_raw_L18 | 1 | 2 | 0.8438 | suppressed |
| cross_provider | crossgap180 | BB | relation_angular_separation_rad | 1 | 2 | 0.2865 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention | 1 | 2 | -0.2575 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_angular_separation | 1 | 2 | 0.8275 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_cos_delta_azimuth | 1 | 2 | 0.791 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_sin_delta_azimuth | 1 | 2 | 0.1152 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_source_elevation | 1 | 2 | -0.4189 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_target_elevation | 1 | 2 | 0.6434 | suppressed |
| cross_provider | crossgap180 | BB | relation_attention_x_touch | 1 | 2 | 0.8883 | suppressed |
| cross_provider | crossgap180 | BB | relation_cos_delta_azimuth | 1 | 2 | 0.4911 | suppressed |
| cross_provider | crossgap180 | BB | relation_depth_order_x_sin_delta_azimuth | 1 | 2 | -0.3371 | suppressed |
| cross_provider | crossgap180 | BB | relation_occlusion_order_x_sin_delta_azimuth | 1 | 2 | 0.5662 | suppressed |
| cross_provider | crossgap180 | BB | relation_source_elevation_rad | 1 | 2 | -0.2906 | suppressed |
| cross_provider | crossgap180 | BB | relation_touch_fraction | 1 | 2 | 0.1778 | suppressed |
| cross_provider | crossgap180 | BB | unitnorm_attention_conditional_L12 | 1 | 2 | 0.9272 | suppressed |
| cross_provider | crossgap180 | BB | unitnorm_attention_conditional_L18 | 1 | 2 | 0.7898 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_conditional_L12 | 1 | 2 | 0.8836 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_conditional_L18 | 1 | 2 | 0.8398 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_raw_L12 | 1 | 2 | 0.8952 | suppressed |
| cross_provider | crossgap180 | layout_expectation | attention_raw_L18 | 1 | 2 | 0.868 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_angular_separation_rad | 1 | 2 | 0.4475 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention | 1 | 2 | -0.327 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_angular_separation | 1 | 2 | 0.3578 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_cos_delta_azimuth | 1 | 2 | 0.7794 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_sin_delta_azimuth | 1 | 2 | 0.1588 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_source_elevation | 1 | 2 | -0.1405 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_target_elevation | 1 | 2 | 0.418 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_attention_x_touch | 1 | 2 | 0.5352 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_cos_delta_azimuth | 1 | 2 | 0.6758 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 1 | 2 | 0.158 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 1 | 2 | 0.3533 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_source_elevation_rad | 1 | 2 | 0.001026 | suppressed |
| cross_provider | crossgap180 | layout_expectation | relation_touch_fraction | 1 | 2 | 0.2692 | suppressed |
| cross_provider | crossgap180 | layout_expectation | unitnorm_attention_conditional_L12 | 1 | 2 | 0.9278 | suppressed |
| cross_provider | crossgap180 | layout_expectation | unitnorm_attention_conditional_L18 | 1 | 2 | 0.7578 | suppressed |
| cross_provider | no_severe_source_pixelation | AA | attention_conditional_L12 | 36 | 80 | 0.3809 | 0.2532 to 0.507 |
| cross_provider | no_severe_source_pixelation | AA | attention_conditional_L18 | 36 | 80 | 0.4665 | 0.3436 to 0.5846 |
| cross_provider | no_severe_source_pixelation | AA | attention_raw_L12 | 36 | 80 | 0.4237 | 0.3055 to 0.5418 |
| cross_provider | no_severe_source_pixelation | AA | attention_raw_L18 | 36 | 80 | 0.3891 | 0.2366 to 0.5401 |
| cross_provider | no_severe_source_pixelation | AA | relation_angular_separation_rad | 36 | 80 | 0.3735 | 0.1957 to 0.5366 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention | 36 | 80 | 0.2379 | 0.008616 to 0.4551 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_angular_separation | 36 | 80 | 0.2054 | -0.02244 to 0.4262 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.2514 | 0.05005 to 0.4361 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.04997 | -0.1405 to 0.2246 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_source_elevation | 36 | 80 | 0.187 | 0.005883 to 0.3569 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_target_elevation | 36 | 80 | 0.1139 | -0.06823 to 0.275 |
| cross_provider | no_severe_source_pixelation | AA | relation_attention_x_touch | 36 | 80 | 0.1579 | -0.04266 to 0.3655 |
| cross_provider | no_severe_source_pixelation | AA | relation_cos_delta_azimuth | 36 | 80 | 0.1887 | -0.008815 to 0.3597 |
| cross_provider | no_severe_source_pixelation | AA | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.03379 | -0.1659 to 0.225 |
| cross_provider | no_severe_source_pixelation | AA | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.08066 | -0.1336 to 0.2972 |
| cross_provider | no_severe_source_pixelation | AA | relation_source_elevation_rad | 36 | 80 | 0.07958 | -0.1759 to 0.3151 |
| cross_provider | no_severe_source_pixelation | AA | relation_touch_fraction | 36 | 80 | 0.04851 | -0.1588 to 0.2388 |
| cross_provider | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2885 | 0.1701 to 0.4007 |
| cross_provider | no_severe_source_pixelation | AA | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4323 | 0.342 to 0.5206 |
| cross_provider | no_severe_source_pixelation | AB | attention_conditional_L12 | 36 | 80 | 0.4272 | 0.2927 to 0.5599 |
| cross_provider | no_severe_source_pixelation | AB | attention_conditional_L18 | 36 | 80 | 0.4556 | 0.3024 to 0.5945 |
| cross_provider | no_severe_source_pixelation | AB | attention_raw_L12 | 36 | 80 | 0.4473 | 0.3229 to 0.5713 |
| cross_provider | no_severe_source_pixelation | AB | attention_raw_L18 | 36 | 80 | 0.3968 | 0.2557 to 0.5411 |
| cross_provider | no_severe_source_pixelation | AB | relation_angular_separation_rad | 36 | 80 | 0.164 | -0.01515 to 0.3436 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention | 36 | 80 | 0.1482 | -0.0663 to 0.36 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_angular_separation | 36 | 80 | 0.1618 | -0.07255 to 0.3739 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.28 | 0.1 to 0.4494 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.04525 | -0.1662 to 0.2299 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_source_elevation | 36 | 80 | 0.00872 | -0.1712 to 0.1869 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_target_elevation | 36 | 80 | 0.007147 | -0.1654 to 0.1689 |
| cross_provider | no_severe_source_pixelation | AB | relation_attention_x_touch | 36 | 80 | 0.05081 | -0.1675 to 0.2596 |
| cross_provider | no_severe_source_pixelation | AB | relation_cos_delta_azimuth | 36 | 80 | 0.3177 | 0.1956 to 0.4561 |
| cross_provider | no_severe_source_pixelation | AB | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | -0.1242 | -0.3704 to 0.0973 |
| cross_provider | no_severe_source_pixelation | AB | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | -0.05896 | -0.2261 to 0.1174 |
| cross_provider | no_severe_source_pixelation | AB | relation_source_elevation_rad | 36 | 80 | -0.07169 | -0.3197 to 0.1612 |
| cross_provider | no_severe_source_pixelation | AB | relation_touch_fraction | 36 | 80 | 0.07887 | -0.1605 to 0.2943 |
| cross_provider | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2706 | 0.1433 to 0.3929 |
| cross_provider | no_severe_source_pixelation | AB | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4259 | 0.3351 to 0.5184 |
| cross_provider | no_severe_source_pixelation | BA | attention_conditional_L12 | 36 | 80 | 0.42 | 0.2975 to 0.5392 |
| cross_provider | no_severe_source_pixelation | BA | attention_conditional_L18 | 36 | 80 | 0.4313 | 0.3081 to 0.5479 |
| cross_provider | no_severe_source_pixelation | BA | attention_raw_L12 | 36 | 80 | 0.4379 | 0.3123 to 0.5567 |
| cross_provider | no_severe_source_pixelation | BA | attention_raw_L18 | 36 | 80 | 0.374 | 0.2231 to 0.5179 |
| cross_provider | no_severe_source_pixelation | BA | relation_angular_separation_rad | 36 | 80 | 0.2478 | 0.05448 to 0.4308 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention | 36 | 80 | 0.2651 | 0.06828 to 0.4448 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_angular_separation | 36 | 80 | 0.2939 | 0.1552 to 0.4299 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3249 | 0.144 to 0.4793 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.07764 | -0.1229 to 0.2487 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_source_elevation | 36 | 80 | 0.1147 | -0.08252 to 0.2991 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_target_elevation | 36 | 80 | 0.05254 | -0.153 to 0.2556 |
| cross_provider | no_severe_source_pixelation | BA | relation_attention_x_touch | 36 | 80 | 0.2374 | 0.02579 to 0.4286 |
| cross_provider | no_severe_source_pixelation | BA | relation_cos_delta_azimuth | 36 | 80 | 0.3027 | 0.1235 to 0.4644 |
| cross_provider | no_severe_source_pixelation | BA | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | -0.06328 | -0.2743 to 0.1411 |
| cross_provider | no_severe_source_pixelation | BA | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | -0.03729 | -0.2283 to 0.1655 |
| cross_provider | no_severe_source_pixelation | BA | relation_source_elevation_rad | 36 | 80 | 0.0984 | -0.1281 to 0.3279 |
| cross_provider | no_severe_source_pixelation | BA | relation_touch_fraction | 36 | 80 | 0.1399 | -0.07166 to 0.3457 |
| cross_provider | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2885 | 0.1844 to 0.3906 |
| cross_provider | no_severe_source_pixelation | BA | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4006 | 0.3064 to 0.4921 |
| cross_provider | no_severe_source_pixelation | BB | attention_conditional_L12 | 36 | 80 | 0.5137 | 0.4108 to 0.6201 |
| cross_provider | no_severe_source_pixelation | BB | attention_conditional_L18 | 36 | 80 | 0.4374 | 0.281 to 0.5739 |
| cross_provider | no_severe_source_pixelation | BB | attention_raw_L12 | 36 | 80 | 0.5028 | 0.3964 to 0.6085 |
| cross_provider | no_severe_source_pixelation | BB | attention_raw_L18 | 36 | 80 | 0.3789 | 0.2312 to 0.5222 |
| cross_provider | no_severe_source_pixelation | BB | relation_angular_separation_rad | 36 | 80 | 0.2423 | 0.04634 to 0.435 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention | 36 | 80 | 0.224 | 0.01912 to 0.411 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_angular_separation | 36 | 80 | 0.2656 | 0.09783 to 0.4164 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3162 | 0.09431 to 0.509 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.08577 | -0.08497 to 0.2709 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_source_elevation | 36 | 80 | 0.1024 | -0.1102 to 0.3198 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_target_elevation | 36 | 80 | 0.01266 | -0.168 to 0.1868 |
| cross_provider | no_severe_source_pixelation | BB | relation_attention_x_touch | 36 | 80 | 0.1887 | -0.04588 to 0.3993 |
| cross_provider | no_severe_source_pixelation | BB | relation_cos_delta_azimuth | 36 | 80 | 0.2603 | 0.1129 to 0.4292 |
| cross_provider | no_severe_source_pixelation | BB | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.08743 | -0.1279 to 0.2881 |
| cross_provider | no_severe_source_pixelation | BB | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.007123 | -0.2316 to 0.253 |
| cross_provider | no_severe_source_pixelation | BB | relation_source_elevation_rad | 36 | 80 | -0.01426 | -0.2576 to 0.2277 |
| cross_provider | no_severe_source_pixelation | BB | relation_touch_fraction | 35 | 79 | 0.123 | -0.08945 to 0.3215 |
| cross_provider | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L12 | 36 | 80 | 0.3041 | 0.1898 to 0.4141 |
| cross_provider | no_severe_source_pixelation | BB | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4096 | 0.313 to 0.5032 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_conditional_L12 | 36 | 80 | 0.4308 | 0.3236 to 0.5443 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_conditional_L18 | 36 | 80 | 0.4447 | 0.3066 to 0.5714 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_raw_L12 | 36 | 80 | 0.4438 | 0.3307 to 0.5571 |
| cross_provider | no_severe_source_pixelation | layout_expectation | attention_raw_L18 | 36 | 80 | 0.3841 | 0.2381 to 0.5281 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_angular_separation_rad | 36 | 80 | 0.2672 | 0.1129 to 0.414 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention | 36 | 80 | 0.242 | 0.0673 to 0.409 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_angular_separation | 36 | 80 | 0.2164 | 0.05722 to 0.3685 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3091 | 0.1449 to 0.4521 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.06778 | -0.06504 to 0.1855 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_source_elevation | 36 | 80 | 0.0909 | -0.06444 to 0.2398 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_target_elevation | 36 | 80 | 0.02319 | -0.1287 to 0.166 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_attention_x_touch | 36 | 80 | 0.169 | 3.732e-05 to 0.3272 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_cos_delta_azimuth | 36 | 80 | 0.2386 | 0.1309 to 0.3471 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.0078 | -0.131 to 0.1328 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.01052 | -0.09216 to 0.117 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_source_elevation_rad | 36 | 80 | 0.006553 | -0.2068 to 0.2101 |
| cross_provider | no_severe_source_pixelation | layout_expectation | relation_touch_fraction | 36 | 80 | 0.1243 | -0.01426 to 0.2528 |
| cross_provider | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2849 | 0.173 to 0.3932 |
| cross_provider | no_severe_source_pixelation | layout_expectation | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4152 | 0.3276 to 0.5013 |
| cross_provider | offset5 | AA | attention_conditional_L12 | 35 | 74 | 0.3706 | 0.24 to 0.5023 |
| cross_provider | offset5 | AA | attention_conditional_L18 | 35 | 74 | 0.4614 | 0.3277 to 0.5863 |
| cross_provider | offset5 | AA | attention_raw_L12 | 35 | 74 | 0.413 | 0.289 to 0.5366 |
| cross_provider | offset5 | AA | attention_raw_L18 | 35 | 74 | 0.4107 | 0.2659 to 0.5534 |
| cross_provider | offset5 | AA | relation_angular_separation_rad | 35 | 74 | 0.4182 | 0.2402 to 0.5767 |
| cross_provider | offset5 | AA | relation_attention | 35 | 74 | 0.2394 | 0.002958 to 0.4672 |
| cross_provider | offset5 | AA | relation_attention_x_angular_separation | 35 | 74 | 0.25 | 0.01291 to 0.4776 |
| cross_provider | offset5 | AA | relation_attention_x_cos_delta_azimuth | 35 | 74 | 0.2275 | 0.03078 to 0.4154 |
| cross_provider | offset5 | AA | relation_attention_x_sin_delta_azimuth | 35 | 74 | 0.03438 | -0.1612 to 0.2155 |
| cross_provider | offset5 | AA | relation_attention_x_source_elevation | 35 | 74 | 0.1811 | -0.01265 to 0.3551 |
| cross_provider | offset5 | AA | relation_attention_x_target_elevation | 35 | 74 | 0.1089 | -0.08518 to 0.2848 |
| cross_provider | offset5 | AA | relation_attention_x_touch | 35 | 74 | 0.2017 | -0.004336 to 0.4077 |
| cross_provider | offset5 | AA | relation_cos_delta_azimuth | 35 | 74 | 0.222 | 0.02661 to 0.3794 |
| cross_provider | offset5 | AA | relation_depth_order_x_sin_delta_azimuth | 35 | 74 | -0.0008336 | -0.2049 to 0.1955 |
| cross_provider | offset5 | AA | relation_occlusion_order_x_sin_delta_azimuth | 35 | 74 | 0.05912 | -0.1451 to 0.2724 |
| cross_provider | offset5 | AA | relation_source_elevation_rad | 35 | 74 | 0.1075 | -0.1448 to 0.3379 |
| cross_provider | offset5 | AA | relation_touch_fraction | 35 | 74 | 0.0713 | -0.145 to 0.2714 |
| cross_provider | offset5 | AA | unitnorm_attention_conditional_L12 | 35 | 74 | 0.2742 | 0.1528 to 0.3887 |
| cross_provider | offset5 | AA | unitnorm_attention_conditional_L18 | 35 | 74 | 0.4393 | 0.346 to 0.5295 |
| cross_provider | offset5 | AB | attention_conditional_L12 | 35 | 74 | 0.4141 | 0.2726 to 0.5546 |
| cross_provider | offset5 | AB | attention_conditional_L18 | 35 | 74 | 0.4677 | 0.3203 to 0.5982 |
| cross_provider | offset5 | AB | attention_raw_L12 | 35 | 74 | 0.4349 | 0.3 to 0.5666 |
| cross_provider | offset5 | AB | attention_raw_L18 | 35 | 74 | 0.3964 | 0.2509 to 0.5413 |
| cross_provider | offset5 | AB | relation_angular_separation_rad | 35 | 74 | 0.1867 | 0.00365 to 0.3701 |
| cross_provider | offset5 | AB | relation_attention | 35 | 74 | 0.1395 | -0.07621 to 0.3555 |
| cross_provider | offset5 | AB | relation_attention_x_angular_separation | 35 | 74 | 0.1926 | -0.05374 to 0.4164 |
| cross_provider | offset5 | AB | relation_attention_x_cos_delta_azimuth | 35 | 74 | 0.2556 | 0.07434 to 0.4318 |
| cross_provider | offset5 | AB | relation_attention_x_sin_delta_azimuth | 35 | 74 | 0.04535 | -0.1774 to 0.2417 |
| cross_provider | offset5 | AB | relation_attention_x_source_elevation | 35 | 74 | 0.02401 | -0.1628 to 0.2021 |
| cross_provider | offset5 | AB | relation_attention_x_target_elevation | 35 | 74 | -0.01068 | -0.1962 to 0.1622 |
| cross_provider | offset5 | AB | relation_attention_x_touch | 35 | 74 | 0.08415 | -0.1317 to 0.2932 |
| cross_provider | offset5 | AB | relation_cos_delta_azimuth | 35 | 74 | 0.2777 | 0.1454 to 0.4259 |
| cross_provider | offset5 | AB | relation_depth_order_x_sin_delta_azimuth | 35 | 74 | -0.09477 | -0.3465 to 0.122 |
| cross_provider | offset5 | AB | relation_occlusion_order_x_sin_delta_azimuth | 35 | 74 | -0.05531 | -0.2309 to 0.1262 |
| cross_provider | offset5 | AB | relation_source_elevation_rad | 35 | 74 | -0.04614 | -0.2854 to 0.1715 |
| cross_provider | offset5 | AB | relation_touch_fraction | 35 | 74 | 0.0767 | -0.1776 to 0.2991 |
| cross_provider | offset5 | AB | unitnorm_attention_conditional_L12 | 35 | 74 | 0.2517 | 0.1266 to 0.374 |
| cross_provider | offset5 | AB | unitnorm_attention_conditional_L18 | 35 | 74 | 0.4323 | 0.3396 to 0.5239 |
| cross_provider | offset5 | BA | attention_conditional_L12 | 35 | 74 | 0.4077 | 0.2855 to 0.5274 |
| cross_provider | offset5 | BA | attention_conditional_L18 | 35 | 74 | 0.4201 | 0.2767 to 0.5462 |
| cross_provider | offset5 | BA | attention_raw_L12 | 35 | 74 | 0.4276 | 0.3004 to 0.5516 |
| cross_provider | offset5 | BA | attention_raw_L18 | 35 | 74 | 0.382 | 0.2302 to 0.5218 |
| cross_provider | offset5 | BA | relation_angular_separation_rad | 35 | 74 | 0.2794 | 0.08093 to 0.4713 |
| cross_provider | offset5 | BA | relation_attention | 35 | 74 | 0.2722 | 0.07861 to 0.4467 |
| cross_provider | offset5 | BA | relation_attention_x_angular_separation | 35 | 74 | 0.3191 | 0.1794 to 0.4513 |
| cross_provider | offset5 | BA | relation_attention_x_cos_delta_azimuth | 35 | 74 | 0.3129 | 0.1344 to 0.4701 |
| cross_provider | offset5 | BA | relation_attention_x_sin_delta_azimuth | 35 | 74 | 0.04812 | -0.1612 to 0.2298 |
| cross_provider | offset5 | BA | relation_attention_x_source_elevation | 35 | 74 | 0.1255 | -0.07924 to 0.313 |
| cross_provider | offset5 | BA | relation_attention_x_target_elevation | 35 | 74 | 0.0854 | -0.1264 to 0.2872 |
| cross_provider | offset5 | BA | relation_attention_x_touch | 35 | 74 | 0.2736 | 0.0542 to 0.4688 |
| cross_provider | offset5 | BA | relation_cos_delta_azimuth | 35 | 74 | 0.2771 | 0.08718 to 0.4493 |
| cross_provider | offset5 | BA | relation_depth_order_x_sin_delta_azimuth | 35 | 74 | -0.01623 | -0.2256 to 0.1832 |
| cross_provider | offset5 | BA | relation_occlusion_order_x_sin_delta_azimuth | 35 | 74 | -0.008902 | -0.2129 to 0.2091 |
| cross_provider | offset5 | BA | relation_source_elevation_rad | 35 | 74 | 0.1265 | -0.1115 to 0.3614 |
| cross_provider | offset5 | BA | relation_touch_fraction | 35 | 74 | 0.1482 | -0.07031 to 0.362 |
| cross_provider | offset5 | BA | unitnorm_attention_conditional_L12 | 35 | 74 | 0.2778 | 0.1719 to 0.3823 |
| cross_provider | offset5 | BA | unitnorm_attention_conditional_L18 | 35 | 74 | 0.4075 | 0.3063 to 0.5013 |
| cross_provider | offset5 | BB | attention_conditional_L12 | 35 | 74 | 0.5009 | 0.3922 to 0.6132 |
| cross_provider | offset5 | BB | attention_conditional_L18 | 35 | 74 | 0.4392 | 0.2821 to 0.5721 |
| cross_provider | offset5 | BB | attention_raw_L12 | 35 | 74 | 0.4935 | 0.38 to 0.6055 |
| cross_provider | offset5 | BB | attention_raw_L18 | 35 | 74 | 0.3731 | 0.2147 to 0.5199 |
| cross_provider | offset5 | BB | relation_angular_separation_rad | 35 | 74 | 0.2548 | 0.05829 to 0.4427 |
| cross_provider | offset5 | BB | relation_attention | 35 | 74 | 0.2346 | 0.02692 to 0.4203 |
| cross_provider | offset5 | BB | relation_attention_x_angular_separation | 35 | 74 | 0.3123 | 0.1537 to 0.4529 |
| cross_provider | offset5 | BB | relation_attention_x_cos_delta_azimuth | 35 | 74 | 0.2895 | 0.05193 to 0.4975 |
| cross_provider | offset5 | BB | relation_attention_x_sin_delta_azimuth | 35 | 74 | 0.04181 | -0.148 to 0.2386 |
| cross_provider | offset5 | BB | relation_attention_x_source_elevation | 35 | 74 | 0.1086 | -0.1097 to 0.3291 |
| cross_provider | offset5 | BB | relation_attention_x_target_elevation | 35 | 74 | 0.0383 | -0.136 to 0.2078 |
| cross_provider | offset5 | BB | relation_attention_x_touch | 35 | 74 | 0.1957 | -0.04538 to 0.4153 |
| cross_provider | offset5 | BB | relation_cos_delta_azimuth | 35 | 74 | 0.276 | 0.1277 to 0.4436 |
| cross_provider | offset5 | BB | relation_depth_order_x_sin_delta_azimuth | 35 | 74 | 0.05466 | -0.1697 to 0.2622 |
| cross_provider | offset5 | BB | relation_occlusion_order_x_sin_delta_azimuth | 35 | 74 | -0.02407 | -0.2518 to 0.2115 |
| cross_provider | offset5 | BB | relation_source_elevation_rad | 35 | 74 | 0.009846 | -0.2299 to 0.2467 |
| cross_provider | offset5 | BB | relation_touch_fraction | 34 | 73 | 0.1006 | -0.1234 to 0.3114 |
| cross_provider | offset5 | BB | unitnorm_attention_conditional_L12 | 35 | 74 | 0.2895 | 0.1766 to 0.401 |
| cross_provider | offset5 | BB | unitnorm_attention_conditional_L18 | 35 | 74 | 0.4133 | 0.3108 to 0.5078 |
| cross_provider | offset5 | layout_expectation | attention_conditional_L12 | 35 | 74 | 0.4188 | 0.3086 to 0.5366 |
| cross_provider | offset5 | layout_expectation | attention_conditional_L18 | 35 | 74 | 0.4441 | 0.2997 to 0.5719 |
| cross_provider | offset5 | layout_expectation | attention_raw_L12 | 35 | 74 | 0.4329 | 0.3138 to 0.5515 |
| cross_provider | offset5 | layout_expectation | attention_raw_L18 | 35 | 74 | 0.3901 | 0.2423 to 0.5315 |
| cross_provider | offset5 | layout_expectation | relation_angular_separation_rad | 35 | 74 | 0.2975 | 0.1484 to 0.4362 |
| cross_provider | offset5 | layout_expectation | relation_attention | 35 | 74 | 0.2431 | 0.06838 to 0.4105 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_angular_separation | 35 | 74 | 0.2529 | 0.08808 to 0.4052 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_cos_delta_azimuth | 35 | 74 | 0.284 | 0.1117 to 0.4371 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_sin_delta_azimuth | 35 | 74 | 0.04388 | -0.09392 to 0.1689 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_source_elevation | 35 | 74 | 0.08762 | -0.07449 to 0.2414 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_target_elevation | 35 | 74 | 0.04513 | -0.1055 to 0.1868 |
| cross_provider | offset5 | layout_expectation | relation_attention_x_touch | 35 | 74 | 0.1943 | 0.01732 to 0.3603 |
| cross_provider | offset5 | layout_expectation | relation_cos_delta_azimuth | 35 | 74 | 0.2376 | 0.1289 to 0.3471 |
| cross_provider | offset5 | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 35 | 74 | 0.001767 | -0.1476 to 0.1335 |
| cross_provider | offset5 | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 35 | 74 | 0.002896 | -0.1024 to 0.1154 |
| cross_provider | offset5 | layout_expectation | relation_source_elevation_rad | 35 | 74 | 0.02824 | -0.1868 to 0.2291 |
| cross_provider | offset5 | layout_expectation | relation_touch_fraction | 35 | 74 | 0.1158 | -0.01808 to 0.2433 |
| cross_provider | offset5 | layout_expectation | unitnorm_attention_conditional_L12 | 35 | 74 | 0.2707 | 0.1579 to 0.3806 |
| cross_provider | offset5 | layout_expectation | unitnorm_attention_conditional_L18 | 35 | 74 | 0.4214 | 0.3296 to 0.5087 |
| cross_provider | primary | AA | attention_conditional_L12 | 36 | 80 | 0.3809 | 0.2532 to 0.507 |
| cross_provider | primary | AA | attention_conditional_L18 | 36 | 80 | 0.4665 | 0.3436 to 0.5846 |
| cross_provider | primary | AA | attention_raw_L12 | 36 | 80 | 0.4237 | 0.3055 to 0.5418 |
| cross_provider | primary | AA | attention_raw_L18 | 36 | 80 | 0.3891 | 0.2366 to 0.5401 |
| cross_provider | primary | AA | relation_angular_separation_rad | 36 | 80 | 0.3735 | 0.1957 to 0.5366 |
| cross_provider | primary | AA | relation_attention | 36 | 80 | 0.2379 | 0.008616 to 0.4551 |
| cross_provider | primary | AA | relation_attention_x_angular_separation | 36 | 80 | 0.2054 | -0.02244 to 0.4262 |
| cross_provider | primary | AA | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.2514 | 0.05005 to 0.4361 |
| cross_provider | primary | AA | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.04997 | -0.1405 to 0.2246 |
| cross_provider | primary | AA | relation_attention_x_source_elevation | 36 | 80 | 0.187 | 0.005883 to 0.3569 |
| cross_provider | primary | AA | relation_attention_x_target_elevation | 36 | 80 | 0.1139 | -0.06823 to 0.275 |
| cross_provider | primary | AA | relation_attention_x_touch | 36 | 80 | 0.1579 | -0.04266 to 0.3655 |
| cross_provider | primary | AA | relation_cos_delta_azimuth | 36 | 80 | 0.1887 | -0.008815 to 0.3597 |
| cross_provider | primary | AA | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.03379 | -0.1659 to 0.225 |
| cross_provider | primary | AA | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.08066 | -0.1336 to 0.2972 |
| cross_provider | primary | AA | relation_source_elevation_rad | 36 | 80 | 0.07958 | -0.1759 to 0.3151 |
| cross_provider | primary | AA | relation_touch_fraction | 36 | 80 | 0.04851 | -0.1588 to 0.2388 |
| cross_provider | primary | AA | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2885 | 0.1701 to 0.4007 |
| cross_provider | primary | AA | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4323 | 0.342 to 0.5206 |
| cross_provider | primary | AB | attention_conditional_L12 | 36 | 80 | 0.4272 | 0.2927 to 0.5599 |
| cross_provider | primary | AB | attention_conditional_L18 | 36 | 80 | 0.4556 | 0.3024 to 0.5945 |
| cross_provider | primary | AB | attention_raw_L12 | 36 | 80 | 0.4473 | 0.3229 to 0.5713 |
| cross_provider | primary | AB | attention_raw_L18 | 36 | 80 | 0.3968 | 0.2557 to 0.5411 |
| cross_provider | primary | AB | relation_angular_separation_rad | 36 | 80 | 0.164 | -0.01515 to 0.3436 |
| cross_provider | primary | AB | relation_attention | 36 | 80 | 0.1482 | -0.0663 to 0.36 |
| cross_provider | primary | AB | relation_attention_x_angular_separation | 36 | 80 | 0.1618 | -0.07255 to 0.3739 |
| cross_provider | primary | AB | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.28 | 0.1 to 0.4494 |
| cross_provider | primary | AB | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.04525 | -0.1662 to 0.2299 |
| cross_provider | primary | AB | relation_attention_x_source_elevation | 36 | 80 | 0.00872 | -0.1712 to 0.1869 |
| cross_provider | primary | AB | relation_attention_x_target_elevation | 36 | 80 | 0.007147 | -0.1654 to 0.1689 |
| cross_provider | primary | AB | relation_attention_x_touch | 36 | 80 | 0.05081 | -0.1675 to 0.2596 |
| cross_provider | primary | AB | relation_cos_delta_azimuth | 36 | 80 | 0.3177 | 0.1956 to 0.4561 |
| cross_provider | primary | AB | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | -0.1242 | -0.3704 to 0.0973 |
| cross_provider | primary | AB | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | -0.05896 | -0.2261 to 0.1174 |
| cross_provider | primary | AB | relation_source_elevation_rad | 36 | 80 | -0.07169 | -0.3197 to 0.1612 |
| cross_provider | primary | AB | relation_touch_fraction | 36 | 80 | 0.07887 | -0.1605 to 0.2943 |
| cross_provider | primary | AB | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2706 | 0.1433 to 0.3929 |
| cross_provider | primary | AB | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4259 | 0.3351 to 0.5184 |
| cross_provider | primary | BA | attention_conditional_L12 | 36 | 80 | 0.42 | 0.2975 to 0.5392 |
| cross_provider | primary | BA | attention_conditional_L18 | 36 | 80 | 0.4313 | 0.3081 to 0.5479 |
| cross_provider | primary | BA | attention_raw_L12 | 36 | 80 | 0.4379 | 0.3123 to 0.5567 |
| cross_provider | primary | BA | attention_raw_L18 | 36 | 80 | 0.374 | 0.2231 to 0.5179 |
| cross_provider | primary | BA | relation_angular_separation_rad | 36 | 80 | 0.2478 | 0.05448 to 0.4308 |
| cross_provider | primary | BA | relation_attention | 36 | 80 | 0.2651 | 0.06828 to 0.4448 |
| cross_provider | primary | BA | relation_attention_x_angular_separation | 36 | 80 | 0.2939 | 0.1552 to 0.4299 |
| cross_provider | primary | BA | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3249 | 0.144 to 0.4793 |
| cross_provider | primary | BA | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.07764 | -0.1229 to 0.2487 |
| cross_provider | primary | BA | relation_attention_x_source_elevation | 36 | 80 | 0.1147 | -0.08252 to 0.2991 |
| cross_provider | primary | BA | relation_attention_x_target_elevation | 36 | 80 | 0.05254 | -0.153 to 0.2556 |
| cross_provider | primary | BA | relation_attention_x_touch | 36 | 80 | 0.2374 | 0.02579 to 0.4286 |
| cross_provider | primary | BA | relation_cos_delta_azimuth | 36 | 80 | 0.3027 | 0.1235 to 0.4644 |
| cross_provider | primary | BA | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | -0.06328 | -0.2743 to 0.1411 |
| cross_provider | primary | BA | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | -0.03729 | -0.2283 to 0.1655 |
| cross_provider | primary | BA | relation_source_elevation_rad | 36 | 80 | 0.0984 | -0.1281 to 0.3279 |
| cross_provider | primary | BA | relation_touch_fraction | 36 | 80 | 0.1399 | -0.07166 to 0.3457 |
| cross_provider | primary | BA | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2885 | 0.1844 to 0.3906 |
| cross_provider | primary | BA | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4006 | 0.3064 to 0.4921 |
| cross_provider | primary | BB | attention_conditional_L12 | 36 | 80 | 0.5137 | 0.4108 to 0.6201 |
| cross_provider | primary | BB | attention_conditional_L18 | 36 | 80 | 0.4374 | 0.281 to 0.5739 |
| cross_provider | primary | BB | attention_raw_L12 | 36 | 80 | 0.5028 | 0.3964 to 0.6085 |
| cross_provider | primary | BB | attention_raw_L18 | 36 | 80 | 0.3789 | 0.2312 to 0.5222 |
| cross_provider | primary | BB | relation_angular_separation_rad | 36 | 80 | 0.2423 | 0.04634 to 0.435 |
| cross_provider | primary | BB | relation_attention | 36 | 80 | 0.224 | 0.01912 to 0.411 |
| cross_provider | primary | BB | relation_attention_x_angular_separation | 36 | 80 | 0.2656 | 0.09783 to 0.4164 |
| cross_provider | primary | BB | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3162 | 0.09431 to 0.509 |
| cross_provider | primary | BB | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.08577 | -0.08497 to 0.2709 |
| cross_provider | primary | BB | relation_attention_x_source_elevation | 36 | 80 | 0.1024 | -0.1102 to 0.3198 |
| cross_provider | primary | BB | relation_attention_x_target_elevation | 36 | 80 | 0.01266 | -0.168 to 0.1868 |
| cross_provider | primary | BB | relation_attention_x_touch | 36 | 80 | 0.1887 | -0.04588 to 0.3993 |
| cross_provider | primary | BB | relation_cos_delta_azimuth | 36 | 80 | 0.2603 | 0.1129 to 0.4292 |
| cross_provider | primary | BB | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.08743 | -0.1279 to 0.2881 |
| cross_provider | primary | BB | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.007123 | -0.2316 to 0.253 |
| cross_provider | primary | BB | relation_source_elevation_rad | 36 | 80 | -0.01426 | -0.2576 to 0.2277 |
| cross_provider | primary | BB | relation_touch_fraction | 35 | 79 | 0.123 | -0.08945 to 0.3215 |
| cross_provider | primary | BB | unitnorm_attention_conditional_L12 | 36 | 80 | 0.3041 | 0.1898 to 0.4141 |
| cross_provider | primary | BB | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4096 | 0.313 to 0.5032 |
| cross_provider | primary | layout_expectation | attention_conditional_L12 | 36 | 80 | 0.4308 | 0.3236 to 0.5443 |
| cross_provider | primary | layout_expectation | attention_conditional_L18 | 36 | 80 | 0.4447 | 0.3066 to 0.5714 |
| cross_provider | primary | layout_expectation | attention_raw_L12 | 36 | 80 | 0.4438 | 0.3307 to 0.5571 |
| cross_provider | primary | layout_expectation | attention_raw_L18 | 36 | 80 | 0.3841 | 0.2381 to 0.5281 |
| cross_provider | primary | layout_expectation | relation_angular_separation_rad | 36 | 80 | 0.2672 | 0.1129 to 0.414 |
| cross_provider | primary | layout_expectation | relation_attention | 36 | 80 | 0.242 | 0.0673 to 0.409 |
| cross_provider | primary | layout_expectation | relation_attention_x_angular_separation | 36 | 80 | 0.2164 | 0.05722 to 0.3685 |
| cross_provider | primary | layout_expectation | relation_attention_x_cos_delta_azimuth | 36 | 80 | 0.3091 | 0.1449 to 0.4521 |
| cross_provider | primary | layout_expectation | relation_attention_x_sin_delta_azimuth | 36 | 80 | 0.06778 | -0.06504 to 0.1855 |
| cross_provider | primary | layout_expectation | relation_attention_x_source_elevation | 36 | 80 | 0.0909 | -0.06444 to 0.2398 |
| cross_provider | primary | layout_expectation | relation_attention_x_target_elevation | 36 | 80 | 0.02319 | -0.1287 to 0.166 |
| cross_provider | primary | layout_expectation | relation_attention_x_touch | 36 | 80 | 0.169 | 3.732e-05 to 0.3272 |
| cross_provider | primary | layout_expectation | relation_cos_delta_azimuth | 36 | 80 | 0.2386 | 0.1309 to 0.3471 |
| cross_provider | primary | layout_expectation | relation_depth_order_x_sin_delta_azimuth | 36 | 80 | 0.0078 | -0.131 to 0.1328 |
| cross_provider | primary | layout_expectation | relation_occlusion_order_x_sin_delta_azimuth | 36 | 80 | 0.01052 | -0.09216 to 0.117 |
| cross_provider | primary | layout_expectation | relation_source_elevation_rad | 36 | 80 | 0.006553 | -0.2068 to 0.2101 |
| cross_provider | primary | layout_expectation | relation_touch_fraction | 36 | 80 | 0.1243 | -0.01426 to 0.2528 |
| cross_provider | primary | layout_expectation | unitnorm_attention_conditional_L12 | 36 | 80 | 0.2849 | 0.173 to 0.3932 |
| cross_provider | primary | layout_expectation | unitnorm_attention_conditional_L18 | 36 | 80 | 0.4152 | 0.3276 to 0.5013 |
