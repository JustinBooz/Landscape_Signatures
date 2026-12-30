# Step 9 completed relationship measurement: all numerical columns

30 December 2026. Tables are direct renderings of the fixed development and repeat readouts. No selection by sign or crop-phase result. All values are descriptive. Quartets overlap; their count is not independent N.

Unweighted `sin_delta_azimuth` is algebraically zero and `target_elevation_rad` duplicates source elevation. Both remain in the audit tables and are not interpreted. Attention-weighted source and target elevations are distinct.

## Balanced eight-view crop-phase comparison

Layout A averages the original 0°/45° rings; layout B averages 22.5°/67.5°. The phase numerator is the four-capture mean squared A-versus-B displacement. The denominator is the mean same-visit between-place squared difference, computed separately within each layout. A ratio below one means less measured displacement from this grid shift than the specified between-place variation; it does not establish heading invariance or semantic validity.

### Source width 512

| Column | Supported quartets | Phase mean squared | Between-place mean squared | Ratio | Across-quartet classification |
|---|---:|---:|---:|---:|---|
| angular_separation_rad | 12 | 0.0001093706 | 0.0003211917 | 0.3405149 | mixed_across_quartets |
| source_elevation_rad | 12 | 0.0001484427 | 0.001075159 | 0.1380659 | mixed_across_quartets |
| target_elevation_rad | 12 | 0.0001484427 | 0.001075159 | 0.1380659 | mixed_across_quartets |
| cos_delta_azimuth | 12 | 6.115948e-05 | 0.0001003473 | 0.6094783 | mixed_across_quartets |
| sin_delta_azimuth | 0 | unavailable | unavailable | unavailable | unavailable |
| attention | 12 | 9.730507e-07 | 6.118812e-06 | 0.1590261 | mixed_across_quartets |
| attention_x_angular_separation | 12 | 6.76586e-07 | 3.840728e-06 | 0.1761609 | mixed_across_quartets |
| attention_x_source_elevation | 12 | 1.12644e-06 | 6.647801e-06 | 0.1694456 | mixed_across_quartets |
| attention_x_target_elevation | 12 | 6.847953e-07 | 5.574742e-06 | 0.1228389 | mixed_across_quartets |
| attention_x_cos_delta_azimuth | 12 | 7.770762e-07 | 4.756233e-06 | 0.1633806 | mixed_across_quartets |
| attention_x_sin_delta_azimuth | 12 | 4.293398e-07 | 4.658137e-07 | 0.9216986 | mixed_across_quartets |
| touch_fraction | 12 | 0.0006722171 | 0.001642967 | 0.4091483 | mixed_across_quartets |
| attention_x_touch | 12 | 2.331605e-06 | 7.495398e-06 | 0.3110715 | mixed_across_quartets |
| depth_order_x_sin_delta_azimuth | 12 | 0.001715219 | 0.001787223 | 0.9597121 | mixed_across_quartets |
| occlusion_order_x_sin_delta_azimuth | 12 | 0.001103665 | 0.0007771048 | 1.420227 | mixed_across_quartets |

### Source width 1024

| Column | Supported quartets | Phase mean squared | Between-place mean squared | Ratio | Across-quartet classification |
|---|---:|---:|---:|---:|---|
| angular_separation_rad | 12 | 8.468694e-05 | 0.0002555602 | 0.3313776 | mixed_across_quartets |
| source_elevation_rad | 12 | 0.0001353153 | 0.001332944 | 0.1015161 | consistently_below_1 |
| target_elevation_rad | 12 | 0.0001353153 | 0.001332944 | 0.1015161 | consistently_below_1 |
| cos_delta_azimuth | 12 | 3.996224e-05 | 8.187863e-05 | 0.4880668 | mixed_across_quartets |
| sin_delta_azimuth | 0 | unavailable | unavailable | unavailable | unavailable |
| attention | 12 | 7.412873e-07 | 3.724644e-06 | 0.1990223 | mixed_across_quartets |
| attention_x_angular_separation | 12 | 5.596632e-07 | 2.35267e-06 | 0.2378843 | mixed_across_quartets |
| attention_x_source_elevation | 12 | 9.953997e-07 | 8.251779e-06 | 0.1206285 | consistently_below_1 |
| attention_x_target_elevation | 12 | 7.549353e-07 | 5.685401e-06 | 0.1327849 | consistently_below_1 |
| attention_x_cos_delta_azimuth | 12 | 7.253895e-07 | 2.995902e-06 | 0.2421272 | mixed_across_quartets |
| attention_x_sin_delta_azimuth | 12 | 3.991846e-07 | 5.319054e-07 | 0.7504805 | mixed_across_quartets |
| touch_fraction | 12 | 0.0005638486 | 0.001508025 | 0.3738987 | mixed_across_quartets |
| attention_x_touch | 12 | 1.599582e-06 | 5.526389e-06 | 0.2894444 | mixed_across_quartets |
| depth_order_x_sin_delta_azimuth | 12 | 0.001672071 | 0.001831635 | 0.9128843 | mixed_across_quartets |
| occlusion_order_x_sin_delta_azimuth | 12 | 0.001086274 | 0.001045014 | 1.039483 | mixed_across_quartets |

## Repeat summaries

For captures iA, iB, jA, jB, the contrast is (iA−jA)(iB−jB). Positive values mean the two places retain their ordering across the visits for that scalar. The cross-visit between-place distance minus the same-place distance equals the contrast. The contrast/within-visit-distance ratio below is only a scale-free display of the same reported means, not a fitted coefficient, significance test or new qualification gate.

The other-month summaries weight date-pair strata equally within area, then areas equally. The same-calendar-month primary arm is reported separately and has only one area/date pair.

### primary_season_matched — all_quartets

| Column | Areas | Contrast | Same-place distance | Within-visit between-place | Cross-visit between-place | Contrast / within-visit |
|---|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 1 | 6.615094e-05 | 0.0003278947 | 0.0001749883 | 0.0003940456 | 0.3780307 |
| attention | 1 | 5.397276e-07 | 2.327616e-06 | 1.812683e-06 | 2.867343e-06 | 0.2977506 |
| attention_x_angular_separation | 1 | 4.892555e-07 | 2.521301e-06 | 1.345432e-06 | 3.010556e-06 | 0.3636419 |
| attention_x_cos_delta_azimuth | 1 | 6.551428e-07 | 1.761808e-06 | 1.813029e-06 | 2.416951e-06 | 0.3613526 |
| attention_x_sin_delta_azimuth | 1 | 6.518888e-08 | 4.009266e-07 | 4.620014e-07 | 4.661155e-07 | 0.1411011 |
| attention_x_source_elevation | 1 | 4.402972e-07 | 2.086277e-06 | 1.885987e-06 | 2.526574e-06 | 0.2334571 |
| attention_x_target_elevation | 1 | -3.278864e-09 | 2.90965e-06 | 1.811823e-06 | 2.906371e-06 | -0.001809704 |
| attention_x_touch | 1 | 1.592994e-06 | 3.018121e-06 | 4.671666e-06 | 4.611115e-06 | 0.3409906 |
| cos_delta_azimuth | 1 | 1.734733e-05 | 3.448191e-05 | 5.28515e-05 | 5.182924e-05 | 0.3282277 |
| depth_order_x_sin_delta_azimuth | 1 | 0.0007950678 | 0.001784082 | 0.002460023 | 0.00257915 | 0.3231953 |
| occlusion_order_x_sin_delta_azimuth | 1 | 0.0001892547 | 0.0006042472 | 0.0007840707 | 0.0007935019 | 0.2413746 |
| sin_delta_azimuth | 1 | 0 | 0 | 0 | 0 | unavailable |
| source_elevation_rad | 1 | 6.916642e-06 | 0.0004640254 | 0.0002094102 | 0.0004709421 | 0.03302916 |
| target_elevation_rad | 1 | 6.916642e-06 | 0.0004640254 | 0.0002094102 | 0.0004709421 | 0.03302916 |
| touch_fraction | 1 | 0.0008952815 | 0.0008151519 | 0.001697835 | 0.001710433 | 0.5273077 |

### primary_season_matched — greedy_quartets

| Column | Areas | Contrast | Same-place distance | Within-visit between-place | Cross-visit between-place | Contrast / within-visit |
|---|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 1 | 8.049107e-05 | 0.0003931015 | 0.0002054186 | 0.0004735926 | 0.3918392 |
| attention | 1 | 1.06524e-06 | 1.998705e-06 | 2.032395e-06 | 3.063944e-06 | 0.5241304 |
| attention_x_angular_separation | 1 | 8.625814e-07 | 2.456997e-06 | 1.520105e-06 | 3.319579e-06 | 0.5674485 |
| attention_x_cos_delta_azimuth | 1 | 1.018089e-06 | 1.543226e-06 | 1.91395e-06 | 2.561315e-06 | 0.5319306 |
| attention_x_sin_delta_azimuth | 1 | 1.827068e-08 | 4.598565e-07 | 4.816751e-07 | 4.781272e-07 | 0.03793155 |
| attention_x_source_elevation | 1 | 4.103847e-07 | 2.32082e-06 | 1.897786e-06 | 2.731204e-06 | 0.2162439 |
| attention_x_target_elevation | 1 | -1.757077e-08 | 3.043274e-06 | 1.79971e-06 | 3.025703e-06 | -0.00976311 |
| attention_x_touch | 1 | 2.459798e-06 | 2.175726e-06 | 4.772284e-06 | 4.635524e-06 | 0.515434 |
| cos_delta_azimuth | 1 | 2.476304e-05 | 3.135477e-05 | 5.578079e-05 | 5.611781e-05 | 0.4439349 |
| depth_order_x_sin_delta_azimuth | 1 | 0.001492376 | 0.001089182 | 0.002485724 | 0.002581558 | 0.6003787 |
| occlusion_order_x_sin_delta_azimuth | 1 | 0.0003092332 | 0.0004853102 | 0.0007986019 | 0.0007945434 | 0.3872182 |
| sin_delta_azimuth | 1 | 0 | 0 | 0 | 0 | unavailable |
| source_elevation_rad | 1 | -1.703037e-05 | 0.000529836 | 0.0002133767 | 0.0005128056 | -0.07981361 |
| target_elevation_rad | 1 | -1.703037e-05 | 0.000529836 | 0.0002133767 | 0.0005128056 | -0.07981361 |
| touch_fraction | 1 | 0.0009991645 | 0.0006993261 | 0.001642821 | 0.001698491 | 0.6082006 |

### other_month — all_quartets

| Column | Areas | Contrast | Same-place distance | Within-visit between-place | Cross-visit between-place | Contrast / within-visit |
|---|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 3 | 4.858984e-05 | 0.0005166259 | 0.0002933954 | 0.0005652157 | 0.1656121 |
| attention | 3 | 7.685675e-07 | 3.581558e-06 | 2.914336e-06 | 4.350125e-06 | 0.2637196 |
| attention_x_angular_separation | 3 | 5.297632e-07 | 4.652575e-06 | 2.175047e-06 | 5.182338e-06 | 0.243564 |
| attention_x_cos_delta_azimuth | 3 | 9.007968e-07 | 2.432964e-06 | 2.789718e-06 | 3.333761e-06 | 0.3228989 |
| attention_x_sin_delta_azimuth | 3 | -3.058379e-08 | 6.472475e-07 | 5.714291e-07 | 6.166637e-07 | -0.05352159 |
| attention_x_source_elevation | 3 | 1.157801e-06 | 1.087855e-05 | 4.344863e-06 | 1.203635e-05 | 0.2664758 |
| attention_x_target_elevation | 3 | 2.003745e-06 | 7.539981e-06 | 4.607777e-06 | 9.543727e-06 | 0.4348617 |
| attention_x_touch | 3 | 1.956164e-06 | 4.913808e-06 | 6.147241e-06 | 6.869972e-06 | 0.3182182 |
| cos_delta_azimuth | 3 | 4.094163e-05 | 5.891061e-05 | 9.489211e-05 | 9.985224e-05 | 0.4314545 |
| depth_order_x_sin_delta_azimuth | 3 | 0.0002085491 | 0.001753172 | 0.001812116 | 0.001961721 | 0.115086 |
| occlusion_order_x_sin_delta_azimuth | 3 | 9.481165e-06 | 0.001391561 | 0.001435031 | 0.001401042 | 0.006606941 |
| sin_delta_azimuth | 3 | 0 | 0 | 0 | 0 | unavailable |
| source_elevation_rad | 3 | 0.0001092607 | 0.001726912 | 0.0006123675 | 0.001836172 | 0.1784234 |
| target_elevation_rad | 3 | 0.0001092607 | 0.001726912 | 0.0006123675 | 0.001836172 | 0.1784234 |
| touch_fraction | 3 | 0.0008103077 | 0.001326136 | 0.002093396 | 0.002136443 | 0.3870781 |

### other_month — greedy_quartets

| Column | Areas | Contrast | Same-place distance | Within-visit between-place | Cross-visit between-place | Contrast / within-visit |
|---|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 3 | 5.78284e-05 | 0.0004824096 | 0.0002973577 | 0.000540238 | 0.1944742 |
| attention | 3 | 8.873974e-07 | 3.489003e-06 | 2.944053e-06 | 4.376401e-06 | 0.3014204 |
| attention_x_angular_separation | 3 | 5.195977e-07 | 4.49095e-06 | 2.187483e-06 | 5.010547e-06 | 0.2375322 |
| attention_x_cos_delta_azimuth | 3 | 1.045991e-06 | 2.302728e-06 | 2.764307e-06 | 3.348719e-06 | 0.3783918 |
| attention_x_sin_delta_azimuth | 3 | -2.216781e-08 | 6.45994e-07 | 5.886799e-07 | 6.238262e-07 | -0.03765682 |
| attention_x_source_elevation | 3 | 1.346012e-06 | 1.042652e-05 | 4.590182e-06 | 1.177254e-05 | 0.2932373 |
| attention_x_target_elevation | 3 | 2.260315e-06 | 7.095103e-06 | 4.78916e-06 | 9.355418e-06 | 0.4719647 |
| attention_x_touch | 3 | 2.265171e-06 | 4.870512e-06 | 6.269829e-06 | 7.135684e-06 | 0.3612812 |
| cos_delta_azimuth | 3 | 4.060698e-05 | 6.042983e-05 | 9.535684e-05 | 0.0001010368 | 0.4258423 |
| depth_order_x_sin_delta_azimuth | 3 | 0.0002651255 | 0.001751091 | 0.00185245 | 0.002016217 | 0.1431215 |
| occlusion_order_x_sin_delta_azimuth | 3 | 1.267474e-05 | 0.001326044 | 0.001379551 | 0.001338719 | 0.009187584 |
| sin_delta_azimuth | 3 | 0 | 0 | 0 | 0 | unavailable |
| source_elevation_rad | 3 | 0.0001401376 | 0.001641574 | 0.0006462969 | 0.001781712 | 0.2168316 |
| target_elevation_rad | 3 | 0.0001401376 | 0.001641574 | 0.0006462969 | 0.001781712 | 0.2168316 |
| touch_fraction | 3 | 0.0009114843 | 0.001332641 | 0.002189667 | 0.002244126 | 0.4162661 |

## Every original stratum and selection

### other_month|FRESH-STL03-A1|google|2013-08|2014-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 754 | 63 | 57 | 4.308037e-05 | 0.000421687 | 0.0002892707 | 0.0004647674 |
| attention | 754 | 63 | 57 | 5.079754e-07 | 1.303034e-06 | 1.612795e-06 | 1.811009e-06 |
| attention_x_angular_separation | 754 | 63 | 57 | 2.738685e-07 | 1.580455e-06 | 1.746724e-06 | 1.854324e-06 |
| attention_x_cos_delta_azimuth | 754 | 63 | 57 | 1.084073e-06 | 1.490256e-06 | 2.016732e-06 | 2.574329e-06 |
| attention_x_sin_delta_azimuth | 754 | 63 | 57 | -1.991624e-08 | 7.834029e-07 | 6.116209e-07 | 7.634867e-07 |
| attention_x_source_elevation | 754 | 63 | 57 | -6.771777e-07 | 4.683328e-06 | 3.825943e-06 | 4.00615e-06 |
| attention_x_target_elevation | 754 | 63 | 57 | -6.349885e-07 | 4.536227e-06 | 4.277777e-06 | 3.901238e-06 |
| attention_x_touch | 754 | 63 | 57 | 1.847028e-06 | 4.167196e-06 | 4.538436e-06 | 6.014224e-06 |
| cos_delta_azimuth | 754 | 63 | 57 | 2.238524e-05 | 7.822059e-05 | 8.611691e-05 | 0.0001006058 |
| depth_order_x_sin_delta_azimuth | 754 | 63 | 57 | 0.0006492856 | 0.001567562 | 0.002270736 | 0.002216848 |
| occlusion_order_x_sin_delta_azimuth | 754 | 63 | 57 | 0.0001111762 | 0.0007100509 | 0.0008065985 | 0.0008212271 |
| sin_delta_azimuth | 754 | 63 | 57 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 754 | 63 | 57 | -9.928661e-05 | 0.0008522277 | 0.0006676191 | 0.0007529411 |
| target_elevation_rad | 754 | 63 | 57 | -9.928661e-05 | 0.0008522277 | 0.0006676191 | 0.0007529411 |
| touch_fraction | 754 | 63 | 57 | 0.001131455 | 0.001086996 | 0.001853132 | 0.002218451 |

### other_month|FRESH-STL03-A1|google|2013-08|2014-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 223 | 62 | 31 | 4.669494e-05 | 0.0003834338 | 0.0002929781 | 0.0004301287 |
| attention | 223 | 62 | 31 | 3.151271e-07 | 1.578184e-06 | 1.705657e-06 | 1.893311e-06 |
| attention_x_angular_separation | 223 | 62 | 31 | 3.20404e-07 | 1.626981e-06 | 1.87968e-06 | 1.947385e-06 |
| attention_x_cos_delta_azimuth | 223 | 62 | 31 | 9.224386e-07 | 1.529996e-06 | 2.049665e-06 | 2.452434e-06 |
| attention_x_sin_delta_azimuth | 223 | 62 | 31 | 7.874007e-09 | 7.86236e-07 | 6.456864e-07 | 7.9411e-07 |
| attention_x_source_elevation | 223 | 62 | 31 | -5.424744e-07 | 4.297336e-06 | 3.80669e-06 | 3.754862e-06 |
| attention_x_target_elevation | 223 | 62 | 31 | -5.16869e-07 | 4.448855e-06 | 4.455431e-06 | 3.931986e-06 |
| attention_x_touch | 223 | 62 | 31 | 8.559203e-07 | 4.900234e-06 | 4.341998e-06 | 5.756155e-06 |
| cos_delta_azimuth | 223 | 62 | 31 | 2.843276e-05 | 5.696529e-05 | 7.893565e-05 | 8.539804e-05 |
| depth_order_x_sin_delta_azimuth | 223 | 62 | 31 | 0.001007596 | 0.001467352 | 0.002585035 | 0.002474948 |
| occlusion_order_x_sin_delta_azimuth | 223 | 62 | 31 | 0.0001727844 | 0.0006195589 | 0.000830954 | 0.0007923433 |
| sin_delta_azimuth | 223 | 62 | 31 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 223 | 62 | 31 | -8.943486e-05 | 0.0008103407 | 0.0006846397 | 0.0007209058 |
| target_elevation_rad | 223 | 62 | 31 | -8.943486e-05 | 0.0008103407 | 0.0006846397 | 0.0007209058 |
| touch_fraction | 223 | 62 | 31 | 0.0008195368 | 0.001278147 | 0.001752173 | 0.002097683 |

### other_month|FRESH-STL03-A1|google|2013-08|2022-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 705 | 62 | 58 | 0.00015685 | 0.0009247849 | 0.0003194446 | 0.001081635 |
| attention | 705 | 62 | 58 | 6.257942e-07 | 1.403097e-06 | 1.828003e-06 | 2.028892e-06 |
| attention_x_angular_separation | 705 | 62 | 58 | 7.180356e-07 | 3.823028e-06 | 1.964182e-06 | 4.541063e-06 |
| attention_x_cos_delta_azimuth | 705 | 62 | 58 | 9.854085e-07 | 9.79633e-07 | 1.976569e-06 | 1.965041e-06 |
| attention_x_sin_delta_azimuth | 705 | 62 | 58 | -6.981727e-08 | 9.037418e-07 | 7.25776e-07 | 8.339245e-07 |
| attention_x_source_elevation | 705 | 62 | 58 | 6.927637e-07 | 5.687534e-06 | 3.465838e-06 | 6.380298e-06 |
| attention_x_target_elevation | 705 | 62 | 58 | 2.093165e-06 | 4.653494e-06 | 4.89817e-06 | 6.746659e-06 |
| attention_x_touch | 705 | 62 | 58 | 2.150613e-06 | 2.708146e-06 | 4.348717e-06 | 4.858759e-06 |
| cos_delta_azimuth | 705 | 62 | 58 | 2.181855e-05 | 5.475324e-05 | 7.529465e-05 | 7.657179e-05 |
| depth_order_x_sin_delta_azimuth | 705 | 62 | 58 | 0.0004624229 | 0.001597104 | 0.002121062 | 0.002059526 |
| occlusion_order_x_sin_delta_azimuth | 705 | 62 | 58 | -0.0001633471 | 0.0008913101 | 0.0008444754 | 0.000727963 |
| sin_delta_azimuth | 705 | 62 | 58 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 705 | 62 | 58 | 0.0001648584 | 0.001232672 | 0.0006412335 | 0.001397531 |
| target_elevation_rad | 705 | 62 | 58 | 0.0001648584 | 0.001232672 | 0.0006412335 | 0.001397531 |
| touch_fraction | 705 | 62 | 58 | 0.0009269216 | 0.001716158 | 0.00181527 | 0.002643079 |

### other_month|FRESH-STL03-A1|google|2013-08|2022-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 182 | 58 | 29 | 0.0002104674 | 0.0009117923 | 0.0003704897 | 0.00112226 |
| attention | 182 | 58 | 29 | 5.084585e-07 | 1.825305e-06 | 2.12464e-06 | 2.333763e-06 |
| attention_x_angular_separation | 182 | 58 | 29 | 8.251667e-07 | 3.974869e-06 | 2.321528e-06 | 4.800036e-06 |
| attention_x_cos_delta_azimuth | 182 | 58 | 29 | 8.387785e-07 | 1.219265e-06 | 2.080937e-06 | 2.058043e-06 |
| attention_x_sin_delta_azimuth | 182 | 58 | 29 | -1.121923e-07 | 9.240458e-07 | 6.905266e-07 | 8.118535e-07 |
| attention_x_source_elevation | 182 | 58 | 29 | 6.956152e-07 | 4.866085e-06 | 3.600892e-06 | 5.5617e-06 |
| attention_x_target_elevation | 182 | 58 | 29 | 1.863231e-06 | 4.615296e-06 | 5.491522e-06 | 6.478527e-06 |
| attention_x_touch | 182 | 58 | 29 | 1.968323e-06 | 3.017652e-06 | 4.579816e-06 | 4.985975e-06 |
| cos_delta_azimuth | 182 | 58 | 29 | 2.81531e-05 | 4.377282e-05 | 6.885832e-05 | 7.192592e-05 |
| depth_order_x_sin_delta_azimuth | 182 | 58 | 29 | 0.0008660652 | 0.001369897 | 0.002318655 | 0.002235962 |
| occlusion_order_x_sin_delta_azimuth | 182 | 58 | 29 | -0.0001842236 | 0.0009093497 | 0.0008025695 | 0.0007251261 |
| sin_delta_azimuth | 182 | 58 | 29 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 182 | 58 | 29 | 0.0001777899 | 0.001111523 | 0.0007063121 | 0.001289312 |
| target_elevation_rad | 182 | 58 | 29 | 0.0001777899 | 0.001111523 | 0.0007063121 | 0.001289312 |
| touch_fraction | 182 | 58 | 29 | 0.0009029754 | 0.001573253 | 0.001712653 | 0.002476229 |

### other_month|FRESH-STL03-A1|google|2013-08|2023-04 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 1400 | 77 | 77 | 5.456017e-05 | 0.0004788026 | 0.0003314424 | 0.0005333628 |
| attention | 1400 | 77 | 77 | 1.461499e-06 | 3.182382e-06 | 2.98402e-06 | 4.643882e-06 |
| attention_x_angular_separation | 1400 | 77 | 77 | 3.834939e-07 | 4.382585e-06 | 1.344324e-06 | 4.766079e-06 |
| attention_x_cos_delta_azimuth | 1400 | 77 | 77 | 1.877481e-06 | 2.111619e-06 | 3.540182e-06 | 3.9891e-06 |
| attention_x_sin_delta_azimuth | 1400 | 77 | 77 | 1.594592e-07 | 6.941767e-07 | 6.76269e-07 | 8.536359e-07 |
| attention_x_source_elevation | 1400 | 77 | 77 | 1.057413e-06 | 8.819977e-06 | 3.665525e-06 | 9.87739e-06 |
| attention_x_target_elevation | 1400 | 77 | 77 | 2.222313e-06 | 7.858464e-06 | 4.20746e-06 | 1.008078e-05 |
| attention_x_touch | 1400 | 77 | 77 | 2.825309e-06 | 3.811948e-06 | 5.8758e-06 | 6.637257e-06 |
| cos_delta_azimuth | 1400 | 77 | 77 | 1.666439e-05 | 6.572613e-05 | 7.923245e-05 | 8.239052e-05 |
| depth_order_x_sin_delta_azimuth | 1400 | 77 | 77 | 0.0005481295 | 0.002351252 | 0.002240908 | 0.002899382 |
| occlusion_order_x_sin_delta_azimuth | 1400 | 77 | 77 | 4.081998e-05 | 0.00187231 | 0.00196555 | 0.00191313 |
| sin_delta_azimuth | 1400 | 77 | 77 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 1400 | 77 | 77 | 0.0001293934 | 0.001445691 | 0.00052038 | 0.001575085 |
| target_elevation_rad | 1400 | 77 | 77 | 0.0001293934 | 0.001445691 | 0.00052038 | 0.001575085 |
| touch_fraction | 1400 | 77 | 77 | 0.0009142248 | 0.001117011 | 0.002018068 | 0.002031236 |

### other_month|FRESH-STL03-A1|google|2013-08|2023-04 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 330 | 76 | 38 | 5.098706e-05 | 0.000465935 | 0.0003340386 | 0.0005169221 |
| attention | 330 | 76 | 38 | 1.408312e-06 | 3.080919e-06 | 3.009145e-06 | 4.489231e-06 |
| attention_x_angular_separation | 330 | 76 | 38 | 3.273318e-07 | 4.041675e-06 | 1.313671e-06 | 4.369007e-06 |
| attention_x_cos_delta_azimuth | 330 | 76 | 38 | 2.171515e-06 | 1.843127e-06 | 3.642118e-06 | 4.014641e-06 |
| attention_x_sin_delta_azimuth | 330 | 76 | 38 | 1.704747e-07 | 6.819602e-07 | 6.436635e-07 | 8.524349e-07 |
| attention_x_source_elevation | 330 | 76 | 38 | 1.202442e-06 | 8.299282e-06 | 3.772385e-06 | 9.501724e-06 |
| attention_x_target_elevation | 330 | 76 | 38 | 2.464394e-06 | 7.573583e-06 | 4.676095e-06 | 1.003798e-05 |
| attention_x_touch | 330 | 76 | 38 | 3.627243e-06 | 3.354971e-06 | 6.282518e-06 | 6.982214e-06 |
| cos_delta_azimuth | 330 | 76 | 38 | 2.482718e-05 | 5.759948e-05 | 7.957624e-05 | 8.242665e-05 |
| depth_order_x_sin_delta_azimuth | 330 | 76 | 38 | 0.0004867098 | 0.002344684 | 0.002096566 | 0.002831394 |
| occlusion_order_x_sin_delta_azimuth | 330 | 76 | 38 | 0.0002213613 | 0.001601129 | 0.00183581 | 0.001822491 |
| sin_delta_azimuth | 330 | 76 | 38 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 330 | 76 | 38 | 0.000151141 | 0.001352073 | 0.0005441936 | 0.001503214 |
| target_elevation_rad | 330 | 76 | 38 | 0.000151141 | 0.001352073 | 0.0005441936 | 0.001503214 |
| touch_fraction | 330 | 76 | 38 | 0.001200985 | 0.001012738 | 0.002210945 | 0.002213723 |

### other_month|FRESH-STL03-A1|google|2013-08|2023-07 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 520 | 59 | 50 | 0.0001631026 | 0.0007728921 | 0.0003257971 | 0.0009359947 |
| attention | 520 | 59 | 50 | 4.232887e-07 | 2.107371e-06 | 1.446822e-06 | 2.53066e-06 |
| attention_x_angular_separation | 520 | 59 | 50 | 7.120377e-07 | 4.953598e-06 | 1.82788e-06 | 5.665636e-06 |
| attention_x_cos_delta_azimuth | 520 | 59 | 50 | 7.320691e-07 | 1.093781e-06 | 1.652531e-06 | 1.82585e-06 |
| attention_x_sin_delta_azimuth | 520 | 59 | 50 | -5.591112e-08 | 6.699192e-07 | 5.906695e-07 | 6.140081e-07 |
| attention_x_source_elevation | 520 | 59 | 50 | 5.808259e-07 | 5.940657e-06 | 3.592274e-06 | 6.521483e-06 |
| attention_x_target_elevation | 520 | 59 | 50 | 1.186519e-06 | 2.507159e-06 | 3.807864e-06 | 3.693678e-06 |
| attention_x_touch | 520 | 59 | 50 | 1.55908e-06 | 2.715059e-06 | 4.232729e-06 | 4.274139e-06 |
| cos_delta_azimuth | 520 | 59 | 50 | 2.215527e-05 | 5.918012e-05 | 7.594414e-05 | 8.133539e-05 |
| depth_order_x_sin_delta_azimuth | 520 | 59 | 50 | -0.0003815131 | 0.002676905 | 0.002168864 | 0.002295392 |
| occlusion_order_x_sin_delta_azimuth | 520 | 59 | 50 | -2.560988e-05 | 0.001018291 | 0.001049045 | 0.0009926807 |
| sin_delta_azimuth | 520 | 59 | 50 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 520 | 59 | 50 | 0.00014417 | 0.001144176 | 0.0006487273 | 0.001288346 |
| target_elevation_rad | 520 | 59 | 50 | 0.00014417 | 0.001144176 | 0.0006487273 | 0.001288346 |
| touch_fraction | 520 | 59 | 50 | 0.00107924 | 0.001304523 | 0.002012148 | 0.002383763 |

### other_month|FRESH-STL03-A1|google|2013-08|2023-07 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 176 | 58 | 29 | 0.0001917417 | 0.0007956123 | 0.0003655177 | 0.000987354 |
| attention | 176 | 58 | 29 | 3.125432e-07 | 1.888877e-06 | 1.380808e-06 | 2.20142e-06 |
| attention_x_angular_separation | 176 | 58 | 29 | 6.476637e-07 | 4.868503e-06 | 1.815398e-06 | 5.516167e-06 |
| attention_x_cos_delta_azimuth | 176 | 58 | 29 | 7.308795e-07 | 9.302304e-07 | 1.615432e-06 | 1.66111e-06 |
| attention_x_sin_delta_azimuth | 176 | 58 | 29 | -7.517098e-08 | 7.378421e-07 | 6.053645e-07 | 6.626711e-07 |
| attention_x_source_elevation | 176 | 58 | 29 | 8.153185e-07 | 5.94644e-06 | 3.775482e-06 | 6.761759e-06 |
| attention_x_target_elevation | 176 | 58 | 29 | 1.331475e-06 | 2.684554e-06 | 4.092161e-06 | 4.016029e-06 |
| attention_x_touch | 176 | 58 | 29 | 1.482056e-06 | 3.108027e-06 | 4.452732e-06 | 4.590083e-06 |
| cos_delta_azimuth | 176 | 58 | 29 | 2.71628e-05 | 6.580911e-05 | 8.523348e-05 | 9.297191e-05 |
| depth_order_x_sin_delta_azimuth | 176 | 58 | 29 | -0.0001478758 | 0.00262468 | 0.002352251 | 0.002476804 |
| occlusion_order_x_sin_delta_azimuth | 176 | 58 | 29 | -2.918896e-06 | 0.0009808917 | 0.001023053 | 0.0009779728 |
| sin_delta_azimuth | 176 | 58 | 29 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 176 | 58 | 29 | 0.000162794 | 0.001172739 | 0.0006995344 | 0.001335533 |
| target_elevation_rad | 176 | 58 | 29 | 0.000162794 | 0.001172739 | 0.0006995344 | 0.001335533 |
| touch_fraction | 176 | 58 | 29 | 0.001025594 | 0.001576043 | 0.002108148 | 0.002601638 |

### other_month|FRESH-STL03-A1|google|2014-09|2023-07 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 650 | 61 | 53 | 7.243658e-05 | 0.0002737195 | 0.0002271499 | 0.0003461561 |
| attention | 650 | 61 | 53 | 5.761907e-07 | 2.664183e-06 | 1.426143e-06 | 3.240374e-06 |
| attention_x_angular_separation | 650 | 61 | 53 | 5.4785e-07 | 2.861329e-06 | 1.206722e-06 | 3.409179e-06 |
| attention_x_cos_delta_azimuth | 650 | 61 | 53 | 1.004148e-06 | 1.700105e-06 | 1.677559e-06 | 2.704253e-06 |
| attention_x_sin_delta_azimuth | 650 | 61 | 53 | 1.080979e-07 | 3.298488e-07 | 4.086842e-07 | 4.379467e-07 |
| attention_x_source_elevation | 650 | 61 | 53 | 1.041945e-06 | 2.52767e-06 | 2.330012e-06 | 3.569615e-06 |
| attention_x_target_elevation | 650 | 61 | 53 | 1.979393e-07 | 1.337855e-06 | 1.44043e-06 | 1.535795e-06 |
| attention_x_touch | 650 | 61 | 53 | 1.591571e-06 | 3.919206e-06 | 4.763285e-06 | 5.510777e-06 |
| cos_delta_azimuth | 650 | 61 | 53 | 2.587731e-05 | 3.731618e-05 | 6.401794e-05 | 6.319349e-05 |
| depth_order_x_sin_delta_azimuth | 650 | 61 | 53 | 0.0003613756 | 0.002045845 | 0.002481327 | 0.00240722 |
| occlusion_order_x_sin_delta_azimuth | 650 | 61 | 53 | 2.849662e-05 | 0.001046069 | 0.000949519 | 0.001074565 |
| sin_delta_azimuth | 650 | 61 | 53 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 650 | 61 | 53 | 7.306165e-05 | 0.0004535657 | 0.0003001391 | 0.0005266273 |
| target_elevation_rad | 650 | 61 | 53 | 7.306165e-05 | 0.0004535657 | 0.0003001391 | 0.0005266273 |
| touch_fraction | 650 | 61 | 53 | 0.001115673 | 0.0009451807 | 0.002061773 | 0.002060853 |

### other_month|FRESH-STL03-A1|google|2014-09|2023-07 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 193 | 60 | 30 | 7.057127e-05 | 0.0002927765 | 0.0002140215 | 0.0003633478 |
| attention | 193 | 60 | 30 | 3.161904e-07 | 3.02104e-06 | 1.377021e-06 | 3.33723e-06 |
| attention_x_angular_separation | 193 | 60 | 30 | 5.617186e-07 | 3.078781e-06 | 1.184091e-06 | 3.6405e-06 |
| attention_x_cos_delta_azimuth | 193 | 60 | 30 | 6.448859e-07 | 1.993952e-06 | 1.514543e-06 | 2.638838e-06 |
| attention_x_sin_delta_azimuth | 193 | 60 | 30 | 1.602548e-07 | 2.51446e-07 | 4.007134e-07 | 4.117008e-07 |
| attention_x_source_elevation | 193 | 60 | 30 | 7.99643e-07 | 2.839138e-06 | 2.432002e-06 | 3.638781e-06 |
| attention_x_target_elevation | 193 | 60 | 30 | 1.856907e-08 | 1.574503e-06 | 1.473901e-06 | 1.593072e-06 |
| attention_x_touch | 193 | 60 | 30 | 7.305446e-07 | 4.606709e-06 | 4.561245e-06 | 5.337253e-06 |
| cos_delta_azimuth | 193 | 60 | 30 | 2.547703e-05 | 4.003232e-05 | 6.478025e-05 | 6.550934e-05 |
| depth_order_x_sin_delta_azimuth | 193 | 60 | 30 | 0.000197731 | 0.002249319 | 0.002458059 | 0.00244705 |
| occlusion_order_x_sin_delta_azimuth | 193 | 60 | 30 | -0.0001344619 | 0.001203778 | 0.0009231868 | 0.001069316 |
| sin_delta_azimuth | 193 | 60 | 30 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 193 | 60 | 30 | 4.949875e-05 | 0.0004802644 | 0.0002946865 | 0.0005297632 |
| target_elevation_rad | 193 | 60 | 30 | 4.949875e-05 | 0.0004802644 | 0.0002946865 | 0.0005297632 |
| touch_fraction | 193 | 60 | 30 | 0.0008230097 | 0.001119169 | 0.001962315 | 0.001942179 |

### other_month|FRESH-STL05-A3|google|2013-11|2021-07 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 640 | 54 | 53 | 2.589209e-05 | 0.0002869332 | 0.0001636458 | 0.0003128253 |
| attention | 640 | 54 | 53 | 3.706306e-08 | 4.919379e-06 | 2.066844e-06 | 4.956442e-06 |
| attention_x_angular_separation | 640 | 54 | 53 | 1.612646e-07 | 4.566684e-06 | 1.420247e-06 | 4.727949e-06 |
| attention_x_cos_delta_azimuth | 640 | 54 | 53 | 1.313997e-07 | 3.820707e-06 | 2.395504e-06 | 3.952107e-06 |
| attention_x_sin_delta_azimuth | 640 | 54 | 53 | 6.71313e-08 | 3.287804e-07 | 3.989535e-07 | 3.959117e-07 |
| attention_x_source_elevation | 640 | 54 | 53 | 3.242969e-06 | 2.426691e-06 | 5.841233e-06 | 5.669659e-06 |
| attention_x_target_elevation | 640 | 54 | 53 | 1.713875e-06 | 2.422552e-06 | 4.193112e-06 | 4.136427e-06 |
| attention_x_touch | 640 | 54 | 53 | -5.417136e-08 | 5.28821e-06 | 2.564127e-06 | 5.234039e-06 |
| cos_delta_azimuth | 640 | 54 | 53 | -7.706974e-07 | 6.293421e-05 | 6.351042e-05 | 6.216351e-05 |
| depth_order_x_sin_delta_azimuth | 640 | 54 | 53 | -2.170442e-05 | 0.00202793 | 0.001976643 | 0.002006225 |
| occlusion_order_x_sin_delta_azimuth | 640 | 54 | 53 | -0.0004976932 | 0.001712356 | 0.00127117 | 0.001214663 |
| sin_delta_azimuth | 640 | 54 | 53 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 640 | 54 | 53 | 0.0001496107 | 0.0004502541 | 0.0006465251 | 0.0005998648 |
| target_elevation_rad | 640 | 54 | 53 | 0.0001496107 | 0.0004502541 | 0.0006465251 | 0.0005998648 |
| touch_fraction | 640 | 54 | 53 | 0.001025764 | 0.001258087 | 0.001635135 | 0.002283851 |

### other_month|FRESH-STL05-A3|google|2013-11|2021-07 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 165 | 54 | 27 | 3.691771e-05 | 0.0002646734 | 0.0001685476 | 0.0003015911 |
| attention | 165 | 54 | 27 | 2.24341e-07 | 5.365092e-06 | 2.025254e-06 | 5.589433e-06 |
| attention_x_angular_separation | 165 | 54 | 27 | 1.303468e-07 | 4.82762e-06 | 1.316082e-06 | 4.957967e-06 |
| attention_x_cos_delta_azimuth | 165 | 54 | 27 | 1.105973e-07 | 4.211621e-06 | 2.30431e-06 | 4.322219e-06 |
| attention_x_sin_delta_azimuth | 165 | 54 | 27 | 3.655557e-09 | 3.622043e-07 | 3.830576e-07 | 3.658598e-07 |
| attention_x_source_elevation | 165 | 54 | 27 | 3.284651e-06 | 2.580626e-06 | 6.033504e-06 | 5.865277e-06 |
| attention_x_target_elevation | 165 | 54 | 27 | 1.957668e-06 | 2.109584e-06 | 4.049074e-06 | 4.067252e-06 |
| attention_x_touch | 165 | 54 | 27 | -3.25402e-08 | 5.924712e-06 | 2.660272e-06 | 5.892172e-06 |
| cos_delta_azimuth | 165 | 54 | 27 | -3.043712e-06 | 6.920956e-05 | 6.72258e-05 | 6.616585e-05 |
| depth_order_x_sin_delta_azimuth | 165 | 54 | 27 | -5.807153e-05 | 0.002023127 | 0.0019036 | 0.001965055 |
| occlusion_order_x_sin_delta_azimuth | 165 | 54 | 27 | -0.0004771358 | 0.0018504 | 0.00140377 | 0.001373264 |
| sin_delta_azimuth | 165 | 54 | 27 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 165 | 54 | 27 | 0.0001519373 | 0.0004667551 | 0.0006628246 | 0.0006186924 |
| target_elevation_rad | 165 | 54 | 27 | 0.0001519373 | 0.0004667551 | 0.0006628246 | 0.0006186924 |
| touch_fraction | 165 | 54 | 27 | 0.0008955145 | 0.001351304 | 0.001586235 | 0.002246818 |

### other_month|FRESH-STL05-A3|google|2013-11|2022-06 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 537 | 54 | 48 | 4.131931e-05 | 0.0003635686 | 0.0001503673 | 0.0004048879 |
| attention | 537 | 54 | 48 | -8.745928e-08 | 3.80321e-06 | 1.22846e-06 | 3.71575e-06 |
| attention_x_angular_separation | 537 | 54 | 48 | 1.123622e-07 | 4.468903e-06 | 9.306888e-07 | 4.581265e-06 |
| attention_x_cos_delta_azimuth | 537 | 54 | 48 | -1.299505e-07 | 2.133074e-06 | 1.530405e-06 | 2.003124e-06 |
| attention_x_sin_delta_azimuth | 537 | 54 | 48 | 4.192405e-08 | 2.233429e-07 | 2.50842e-07 | 2.65267e-07 |
| attention_x_source_elevation | 537 | 54 | 48 | -5.414372e-07 | 3.851572e-06 | 3.143433e-06 | 3.310135e-06 |
| attention_x_target_elevation | 537 | 54 | 48 | 8.936843e-07 | 2.943172e-06 | 3.811017e-06 | 3.836856e-06 |
| attention_x_touch | 537 | 54 | 48 | -5.266795e-07 | 8.179861e-06 | 3.043736e-06 | 7.653181e-06 |
| cos_delta_azimuth | 537 | 54 | 48 | 6.136419e-06 | 8.065811e-05 | 6.813433e-05 | 8.679453e-05 |
| depth_order_x_sin_delta_azimuth | 537 | 54 | 48 | 4.35735e-05 | 0.003469948 | 0.002568382 | 0.003513522 |
| occlusion_order_x_sin_delta_azimuth | 537 | 54 | 48 | -0.0004092453 | 0.001799449 | 0.001691931 | 0.001390204 |
| sin_delta_azimuth | 537 | 54 | 48 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 537 | 54 | 48 | -6.884197e-05 | 0.0005406188 | 0.0005336054 | 0.0004717768 |
| target_elevation_rad | 537 | 54 | 48 | -6.884197e-05 | 0.0005406188 | 0.0005336054 | 0.0004717768 |
| touch_fraction | 537 | 54 | 48 | 0.0004400154 | 0.00221919 | 0.001948931 | 0.002659206 |

### other_month|FRESH-STL05-A3|google|2013-11|2022-06 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 139 | 50 | 25 | 4.510663e-05 | 0.0003582654 | 0.0001611323 | 0.0004033721 |
| attention | 139 | 50 | 25 | -1.24839e-07 | 3.969862e-06 | 1.070984e-06 | 3.845023e-06 |
| attention_x_angular_separation | 139 | 50 | 25 | 6.683415e-08 | 4.751905e-06 | 1.081298e-06 | 4.81874e-06 |
| attention_x_cos_delta_azimuth | 139 | 50 | 25 | -1.688085e-07 | 2.138111e-06 | 1.185251e-06 | 1.969303e-06 |
| attention_x_sin_delta_azimuth | 139 | 50 | 25 | 9.477931e-09 | 2.513608e-07 | 2.437745e-07 | 2.608388e-07 |
| attention_x_source_elevation | 139 | 50 | 25 | -5.756614e-07 | 4.168746e-06 | 3.134424e-06 | 3.593084e-06 |
| attention_x_target_elevation | 139 | 50 | 25 | 1.37527e-06 | 3.239524e-06 | 4.426787e-06 | 4.614795e-06 |
| attention_x_touch | 139 | 50 | 25 | -3.077012e-07 | 7.841368e-06 | 2.708779e-06 | 7.533667e-06 |
| cos_delta_azimuth | 139 | 50 | 25 | 1.489014e-05 | 7.90027e-05 | 7.59214e-05 | 9.389284e-05 |
| depth_order_x_sin_delta_azimuth | 139 | 50 | 25 | 6.872778e-05 | 0.00313405 | 0.002443749 | 0.003202777 |
| occlusion_order_x_sin_delta_azimuth | 139 | 50 | 25 | -0.0007168237 | 0.002203351 | 0.001752929 | 0.001486528 |
| sin_delta_azimuth | 139 | 50 | 25 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 139 | 50 | 25 | -1.573689e-05 | 0.0006123366 | 0.0006259671 | 0.0005965997 |
| target_elevation_rad | 139 | 50 | 25 | -1.573689e-05 | 0.0006123366 | 0.0006259671 | 0.0005965997 |
| touch_fraction | 139 | 50 | 25 | 0.0004788898 | 0.001947031 | 0.001812971 | 0.002425921 |

### other_month|FRESH-STL05-A3|google|2013-11|2023-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 118 | 29 | 28 | 4.181492e-05 | 0.0003932561 | 0.0002179303 | 0.0004350711 |
| attention | 118 | 29 | 28 | 6.26428e-07 | 4.928038e-06 | 1.639908e-06 | 5.554466e-06 |
| attention_x_angular_separation | 118 | 29 | 28 | 2.668307e-07 | 5.691873e-06 | 1.033573e-06 | 5.958703e-06 |
| attention_x_cos_delta_azimuth | 118 | 29 | 28 | 1.378103e-06 | 3.181513e-06 | 2.258136e-06 | 4.559616e-06 |
| attention_x_sin_delta_azimuth | 118 | 29 | 28 | 4.715436e-08 | 4.125951e-07 | 4.301874e-07 | 4.597494e-07 |
| attention_x_source_elevation | 118 | 29 | 28 | 1.641955e-07 | 4.13019e-06 | 1.587376e-06 | 4.294385e-06 |
| attention_x_target_elevation | 118 | 29 | 28 | 1.61254e-06 | 6.635184e-06 | 2.566219e-06 | 8.247724e-06 |
| attention_x_touch | 118 | 29 | 28 | 8.31592e-08 | 6.041331e-06 | 2.017027e-06 | 6.12449e-06 |
| cos_delta_azimuth | 118 | 29 | 28 | 5.817191e-06 | 2.341079e-05 | 3.045684e-05 | 2.922798e-05 |
| depth_order_x_sin_delta_azimuth | 118 | 29 | 28 | 0.0009049957 | 0.001878979 | 0.002118727 | 0.002783974 |
| occlusion_order_x_sin_delta_azimuth | 118 | 29 | 28 | 0.0004525755 | 0.0006663986 | 0.001168316 | 0.001118974 |
| sin_delta_azimuth | 118 | 29 | 28 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 118 | 29 | 28 | 5.661225e-05 | 0.0007777149 | 0.0003025267 | 0.0008343272 |
| target_elevation_rad | 118 | 29 | 28 | 5.661225e-05 | 0.0007777149 | 0.0003025267 | 0.0008343272 |
| touch_fraction | 118 | 29 | 28 | -0.0002732754 | 0.0009731846 | 0.0007591921 | 0.0006999092 |

### other_month|FRESH-STL05-A3|google|2013-11|2023-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 33 | 28 | 14 | 0.0001157367 | 0.0003137114 | 0.0002307612 | 0.0004294481 |
| attention | 33 | 28 | 14 | 6.984367e-07 | 4.310646e-06 | 1.600408e-06 | 5.009083e-06 |
| attention_x_angular_separation | 33 | 28 | 14 | 1.215117e-07 | 5.302314e-06 | 1.037399e-06 | 5.423826e-06 |
| attention_x_cos_delta_azimuth | 33 | 28 | 14 | 1.78443e-06 | 2.280975e-06 | 2.347277e-06 | 4.065404e-06 |
| attention_x_sin_delta_azimuth | 33 | 28 | 14 | 1.135232e-07 | 3.733812e-07 | 4.27151e-07 | 4.869044e-07 |
| attention_x_source_elevation | 33 | 28 | 14 | 1.987289e-08 | 4.453769e-06 | 2.056534e-06 | 4.473642e-06 |
| attention_x_target_elevation | 33 | 28 | 14 | 1.460256e-06 | 6.246131e-06 | 2.572361e-06 | 7.706387e-06 |
| attention_x_touch | 33 | 28 | 14 | -3.570196e-08 | 5.767553e-06 | 1.978234e-06 | 5.731851e-06 |
| cos_delta_azimuth | 33 | 28 | 14 | 3.226441e-06 | 2.945809e-05 | 2.977405e-05 | 3.268453e-05 |
| depth_order_x_sin_delta_azimuth | 33 | 28 | 14 | 0.0008961873 | 0.001682998 | 0.002101499 | 0.002579185 |
| occlusion_order_x_sin_delta_azimuth | 33 | 28 | 14 | 0.0003732628 | 0.0007423273 | 0.001160259 | 0.00111559 |
| sin_delta_azimuth | 33 | 28 | 14 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 33 | 28 | 14 | 3.135568e-05 | 0.0007774015 | 0.0003358691 | 0.0008087571 |
| target_elevation_rad | 33 | 28 | 14 | 3.135568e-05 | 0.0007774015 | 0.0003358691 | 0.0008087571 |
| touch_fraction | 33 | 28 | 14 | -0.000462614 | 0.001140531 | 0.0007292512 | 0.0006779168 |

### other_month|FRESH-STL05-A3|google|2014-10|2021-07 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 212 | 38 | 35 | 5.194736e-05 | 0.0002959423 | 0.0001953939 | 0.0003478897 |
| attention | 212 | 38 | 35 | 9.930598e-07 | 4.326737e-06 | 2.33178e-06 | 5.319796e-06 |
| attention_x_angular_separation | 212 | 38 | 35 | 4.459343e-08 | 5.794035e-06 | 1.315095e-06 | 5.838629e-06 |
| attention_x_cos_delta_azimuth | 212 | 38 | 35 | 1.530272e-06 | 2.540334e-06 | 2.871266e-06 | 4.070606e-06 |
| attention_x_sin_delta_azimuth | 212 | 38 | 35 | 1.686858e-07 | 7.048546e-07 | 8.345575e-07 | 8.735404e-07 |
| attention_x_source_elevation | 212 | 38 | 35 | 2.787187e-06 | 3.076288e-06 | 5.473237e-06 | 5.863475e-06 |
| attention_x_target_elevation | 212 | 38 | 35 | 4.400619e-07 | 4.519989e-06 | 3.180694e-06 | 4.96005e-06 |
| attention_x_touch | 212 | 38 | 35 | 1.551569e-06 | 3.727229e-06 | 4.723986e-06 | 5.278799e-06 |
| cos_delta_azimuth | 212 | 38 | 35 | 6.565873e-05 | 7.085282e-05 | 0.0001233976 | 0.0001365115 |
| depth_order_x_sin_delta_azimuth | 212 | 38 | 35 | -0.0003705889 | 0.001718713 | 0.001265301 | 0.001348124 |
| occlusion_order_x_sin_delta_azimuth | 212 | 38 | 35 | 0.0004295598 | 0.001473307 | 0.001707637 | 0.001902867 |
| sin_delta_azimuth | 212 | 38 | 35 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 212 | 38 | 35 | 0.0001939296 | 0.0005088123 | 0.0005339024 | 0.0007027419 |
| target_elevation_rad | 212 | 38 | 35 | 0.0001939296 | 0.0005088123 | 0.0005339024 | 0.0007027419 |
| touch_fraction | 212 | 38 | 35 | -0.0001635752 | 0.001203029 | 0.001266391 | 0.001039454 |

### other_month|FRESH-STL05-A3|google|2014-10|2021-07 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 63 | 38 | 19 | 6.709683e-06 | 0.0003456301 | 0.0002053753 | 0.0003523398 |
| attention | 63 | 38 | 19 | 1.280931e-06 | 4.210716e-06 | 2.371432e-06 | 5.491647e-06 |
| attention_x_angular_separation | 63 | 38 | 19 | 1.916693e-10 | 5.923438e-06 | 1.341743e-06 | 5.92363e-06 |
| attention_x_cos_delta_azimuth | 63 | 38 | 19 | 1.729276e-06 | 2.502455e-06 | 2.863903e-06 | 4.231731e-06 |
| attention_x_sin_delta_azimuth | 63 | 38 | 19 | 1.18006e-07 | 7.588745e-07 | 8.367855e-07 | 8.768805e-07 |
| attention_x_source_elevation | 63 | 38 | 19 | 2.989922e-06 | 3.182905e-06 | 5.890808e-06 | 6.172827e-06 |
| attention_x_target_elevation | 63 | 38 | 19 | 7.773107e-07 | 3.978221e-06 | 3.389956e-06 | 4.755532e-06 |
| attention_x_touch | 63 | 38 | 19 | 1.998703e-06 | 3.364706e-06 | 4.591509e-06 | 5.363409e-06 |
| cos_delta_azimuth | 63 | 38 | 19 | 7.419282e-05 | 6.861257e-05 | 0.0001244744 | 0.0001428054 |
| depth_order_x_sin_delta_azimuth | 63 | 38 | 19 | -0.0001771482 | 0.001547417 | 0.00123817 | 0.001370269 |
| occlusion_order_x_sin_delta_azimuth | 63 | 38 | 19 | 0.0003680174 | 0.001447153 | 0.001621878 | 0.001815171 |
| sin_delta_azimuth | 63 | 38 | 19 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 63 | 38 | 19 | 0.0002234821 | 0.0005170468 | 0.0005809651 | 0.0007405289 |
| target_elevation_rad | 63 | 38 | 19 | 0.0002234821 | 0.0005170468 | 0.0005809651 | 0.0007405289 |
| touch_fraction | 63 | 38 | 19 | -4.681932e-05 | 0.001021009 | 0.001169376 | 0.0009741899 |

### other_month|FRESH-STL05-A3|google|2014-10|2022-06 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 179 | 39 | 31 | 6.041672e-05 | 0.0002850426 | 0.0001652063 | 0.0003454593 |
| attention | 179 | 39 | 31 | 3.115751e-07 | 3.851186e-06 | 1.66639e-06 | 4.162761e-06 |
| attention_x_angular_separation | 179 | 39 | 31 | 2.527372e-07 | 5.254787e-06 | 1.021718e-06 | 5.507524e-06 |
| attention_x_cos_delta_azimuth | 179 | 39 | 31 | 1.103041e-06 | 1.653918e-06 | 2.266976e-06 | 2.756959e-06 |
| attention_x_sin_delta_azimuth | 179 | 39 | 31 | -7.604814e-08 | 6.722654e-07 | 6.490306e-07 | 5.962173e-07 |
| attention_x_source_elevation | 179 | 39 | 31 | 9.737739e-07 | 2.223096e-06 | 2.816181e-06 | 3.19687e-06 |
| attention_x_target_elevation | 179 | 39 | 31 | 7.771529e-07 | 2.949349e-06 | 2.773118e-06 | 3.726502e-06 |
| attention_x_touch | 179 | 39 | 31 | 2.114364e-06 | 6.858396e-06 | 6.271021e-06 | 8.97276e-06 |
| cos_delta_azimuth | 179 | 39 | 31 | 5.797826e-05 | 9.305436e-05 | 0.0001171774 | 0.0001510326 |
| depth_order_x_sin_delta_azimuth | 179 | 39 | 31 | 0.0001109533 | 0.001881028 | 0.001691593 | 0.001991981 |
| occlusion_order_x_sin_delta_azimuth | 179 | 39 | 31 | -0.0003219568 | 0.00262061 | 0.002334092 | 0.002298653 |
| sin_delta_azimuth | 179 | 39 | 31 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 179 | 39 | 31 | 1.857759e-05 | 0.0002992973 | 0.000339801 | 0.0003178749 |
| target_elevation_rad | 179 | 39 | 31 | 1.857759e-05 | 0.0002992973 | 0.000339801 | 0.0003178749 |
| touch_fraction | 179 | 39 | 31 | 0.0006036851 | 0.001928074 | 0.002404052 | 0.002531759 |

### other_month|FRESH-STL05-A3|google|2014-10|2022-06 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 63 | 38 | 19 | 8.983309e-05 | 0.0002762998 | 0.0001755121 | 0.0003661329 |
| attention | 63 | 38 | 19 | 2.775133e-07 | 3.578308e-06 | 1.519257e-06 | 3.855821e-06 |
| attention_x_angular_separation | 63 | 38 | 19 | 1.698662e-07 | 5.146976e-06 | 9.848696e-07 | 5.316842e-06 |
| attention_x_cos_delta_azimuth | 63 | 38 | 19 | 8.916022e-07 | 1.583832e-06 | 2.013105e-06 | 2.475434e-06 |
| attention_x_sin_delta_azimuth | 63 | 38 | 19 | -1.687108e-07 | 7.918864e-07 | 6.653128e-07 | 6.231755e-07 |
| attention_x_source_elevation | 63 | 38 | 19 | 9.906524e-07 | 2.473261e-06 | 2.958757e-06 | 3.463913e-06 |
| attention_x_target_elevation | 63 | 38 | 19 | 5.48377e-07 | 3.162707e-06 | 2.93134e-06 | 3.711084e-06 |
| attention_x_touch | 63 | 38 | 19 | 2.420804e-06 | 5.776798e-06 | 5.520376e-06 | 8.197602e-06 |
| cos_delta_azimuth | 63 | 38 | 19 | 6.56672e-05 | 9.039755e-05 | 0.0001197562 | 0.0001560647 |
| depth_order_x_sin_delta_azimuth | 63 | 38 | 19 | -0.0002211689 | 0.002073584 | 0.001496093 | 0.001852415 |
| occlusion_order_x_sin_delta_azimuth | 63 | 38 | 19 | -7.376864e-05 | 0.002217339 | 0.002400219 | 0.00214357 |
| sin_delta_azimuth | 63 | 38 | 19 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 63 | 38 | 19 | 4.30131e-06 | 0.0003645059 | 0.0003787781 | 0.0003688072 |
| target_elevation_rad | 63 | 38 | 19 | 4.30131e-06 | 0.0003645059 | 0.0003787781 | 0.0003688072 |
| touch_fraction | 63 | 38 | 19 | 0.000556454 | 0.001758888 | 0.00215274 | 0.002315342 |

### other_month|FRESH-STL05-A3|google|2014-10|2023-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 131 | 29 | 26 | 4.883558e-05 | 0.000365477 | 0.0001965928 | 0.0004143125 |
| attention | 131 | 29 | 26 | -1.441548e-07 | 4.168477e-06 | 1.998658e-06 | 4.024322e-06 |
| attention_x_angular_separation | 131 | 29 | 26 | -2.81201e-08 | 6.187745e-06 | 1.179473e-06 | 6.159625e-06 |
| attention_x_cos_delta_azimuth | 131 | 29 | 26 | 4.548841e-07 | 2.862223e-06 | 2.797137e-06 | 3.317107e-06 |
| attention_x_sin_delta_azimuth | 131 | 29 | 26 | -1.872401e-07 | 1.301466e-06 | 1.006899e-06 | 1.114226e-06 |
| attention_x_source_elevation | 131 | 29 | 26 | 1.642335e-06 | 7.709203e-06 | 2.815209e-06 | 9.351537e-06 |
| attention_x_target_elevation | 131 | 29 | 26 | -1.696319e-07 | 1.232563e-05 | 2.111211e-06 | 1.2156e-05 |
| attention_x_touch | 131 | 29 | 26 | 9.648993e-07 | 4.180396e-06 | 4.771623e-06 | 5.145296e-06 |
| cos_delta_azimuth | 131 | 29 | 26 | 1.264507e-05 | 8.137693e-05 | 0.0001003093 | 9.4022e-05 |
| depth_order_x_sin_delta_azimuth | 131 | 29 | 26 | 8.978758e-05 | 0.001510084 | 0.001602104 | 0.001599872 |
| occlusion_order_x_sin_delta_azimuth | 131 | 29 | 26 | -0.00071371 | 0.002335042 | 0.001614459 | 0.001621332 |
| sin_delta_azimuth | 131 | 29 | 26 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 131 | 29 | 26 | 0.0001031603 | 0.001268552 | 0.0002768668 | 0.001371712 |
| target_elevation_rad | 131 | 29 | 26 | 0.0001031603 | 0.001268552 | 0.0002768668 | 0.001371712 |
| touch_fraction | 131 | 29 | 26 | 0.0007486624 | 0.001019465 | 0.00184526 | 0.001768127 |

### other_month|FRESH-STL05-A3|google|2014-10|2023-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 36 | 28 | 14 | -8.696803e-06 | 0.0004367768 | 0.0001940107 | 0.00042808 |
| attention | 36 | 28 | 14 | 2.88522e-07 | 3.853514e-06 | 2.033432e-06 | 4.142036e-06 |
| attention_x_angular_separation | 36 | 28 | 14 | -7.992887e-08 | 6.138445e-06 | 1.158211e-06 | 6.058516e-06 |
| attention_x_cos_delta_azimuth | 36 | 28 | 14 | 9.485873e-07 | 2.640459e-06 | 2.797433e-06 | 3.589046e-06 |
| attention_x_sin_delta_azimuth | 36 | 28 | 14 | 4.336078e-09 | 1.043187e-06 | 9.838266e-07 | 1.047523e-06 |
| attention_x_source_elevation | 36 | 28 | 14 | 1.923372e-06 | 7.381431e-06 | 2.792924e-06 | 9.304804e-06 |
| attention_x_target_elevation | 36 | 28 | 14 | -4.441047e-07 | 1.183951e-05 | 2.199136e-06 | 1.13954e-05 |
| attention_x_touch | 36 | 28 | 14 | 6.105241e-07 | 4.596634e-06 | 4.473627e-06 | 5.207158e-06 |
| cos_delta_azimuth | 36 | 28 | 14 | 1.205357e-05 | 8.263324e-05 | 9.831941e-05 | 9.468681e-05 |
| depth_order_x_sin_delta_azimuth | 36 | 28 | 14 | 0.0002145185 | 0.001720083 | 0.001920303 | 0.001934601 |
| occlusion_order_x_sin_delta_azimuth | 36 | 28 | 14 | -0.001004869 | 0.002573865 | 0.001529804 | 0.001568996 |
| sin_delta_azimuth | 36 | 28 | 14 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 36 | 28 | 14 | 0.0001162434 | 0.001235346 | 0.0002709223 | 0.001351589 |
| target_elevation_rad | 36 | 28 | 14 | 0.0001162434 | 0.001235346 | 0.0002709223 | 0.001351589 |
| touch_fraction | 36 | 28 | 14 | 0.0003460043 | 0.001233159 | 0.001715351 | 0.001579164 |

### other_month|FRESH-STL05-A3|google|2021-07|2023-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 153 | 38 | 33 | 0.0001442893 | 0.0001332741 | 0.0002996895 | 0.0002775634 |
| attention | 153 | 38 | 33 | 3.580813e-07 | 1.356779e-06 | 1.90577e-06 | 1.714861e-06 |
| attention_x_angular_separation | 153 | 38 | 33 | 4.049096e-07 | 1.008144e-06 | 1.562261e-06 | 1.413054e-06 |
| attention_x_cos_delta_azimuth | 153 | 38 | 33 | 9.597809e-07 | 1.505277e-06 | 2.720957e-06 | 2.465058e-06 |
| attention_x_sin_delta_azimuth | 153 | 38 | 33 | -2.827757e-07 | 9.13273e-07 | 6.910019e-07 | 6.304973e-07 |
| attention_x_source_elevation | 153 | 38 | 33 | 2.335667e-06 | 4.183924e-06 | 3.839183e-06 | 6.519591e-06 |
| attention_x_target_elevation | 153 | 38 | 33 | 2.062957e-06 | 3.276232e-06 | 3.162119e-06 | 5.339189e-06 |
| attention_x_touch | 153 | 38 | 33 | 5.721079e-07 | 2.895083e-06 | 3.070169e-06 | 3.467191e-06 |
| cos_delta_azimuth | 153 | 38 | 33 | 5.238158e-06 | 4.762498e-05 | 4.969438e-05 | 5.286314e-05 |
| depth_order_x_sin_delta_azimuth | 153 | 38 | 33 | 0.0004561987 | 0.001249621 | 0.001738889 | 0.00170582 |
| occlusion_order_x_sin_delta_azimuth | 153 | 38 | 33 | -0.0003218157 | 0.002240896 | 0.001741922 | 0.00191908 |
| sin_delta_azimuth | 153 | 38 | 33 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 153 | 38 | 33 | 0.0002708443 | 0.0004977734 | 0.0004468092 | 0.0007686177 |
| target_elevation_rad | 153 | 38 | 33 | 0.0002708443 | 0.0004977734 | 0.0004468092 | 0.0007686177 |
| touch_fraction | 153 | 38 | 33 | 0.0003905208 | 0.0009036167 | 0.001307424 | 0.001294137 |

### other_month|FRESH-STL05-A3|google|2021-07|2023-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 57 | 38 | 19 | 0.0001353455 | 0.0001162148 | 0.0002778397 | 0.0002515603 |
| attention | 57 | 38 | 19 | 1.708299e-07 | 1.460222e-06 | 1.822796e-06 | 1.631051e-06 |
| attention_x_angular_separation | 57 | 38 | 19 | 2.048436e-07 | 9.981997e-07 | 1.416792e-06 | 1.203043e-06 |
| attention_x_cos_delta_azimuth | 57 | 38 | 19 | 7.219148e-07 | 1.529313e-06 | 2.453331e-06 | 2.251228e-06 |
| attention_x_sin_delta_azimuth | 57 | 38 | 19 | -3.684343e-07 | 9.818239e-07 | 7.355428e-07 | 6.133896e-07 |
| attention_x_source_elevation | 57 | 38 | 19 | 1.862397e-06 | 4.548234e-06 | 3.326761e-06 | 6.41063e-06 |
| attention_x_target_elevation | 57 | 38 | 19 | 1.79198e-06 | 3.837801e-06 | 3.027235e-06 | 5.629781e-06 |
| attention_x_touch | 57 | 38 | 19 | 4.964363e-07 | 2.871591e-06 | 3.015487e-06 | 3.368028e-06 |
| cos_delta_azimuth | 57 | 38 | 19 | 6.250774e-06 | 5.224126e-05 | 5.444156e-05 | 5.849203e-05 |
| depth_order_x_sin_delta_azimuth | 57 | 38 | 19 | 0.000234802 | 0.001517848 | 0.001782697 | 0.00175265 |
| occlusion_order_x_sin_delta_azimuth | 57 | 38 | 19 | -0.000355391 | 0.00226992 | 0.00178694 | 0.001914529 |
| sin_delta_azimuth | 57 | 38 | 19 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 57 | 38 | 19 | 0.0002211043 | 0.0005437615 | 0.000388808 | 0.0007648658 |
| target_elevation_rad | 57 | 38 | 19 | 0.0002211043 | 0.0005437615 | 0.000388808 | 0.0007648658 |
| touch_fraction | 57 | 38 | 19 | 0.0007339079 | 0.000811879 | 0.001518864 | 0.001545787 |

### other_month|FRESH-STL05-A3|google|2022-06|2023-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 99 | 30 | 25 | 0.0001039844 | 0.0001336089 | 0.0002419706 | 0.0002375934 |
| attention | 99 | 30 | 25 | 1.876491e-07 | 9.428669e-07 | 1.215127e-06 | 1.130516e-06 |
| attention_x_angular_separation | 99 | 30 | 25 | 6.689042e-07 | 5.578688e-07 | 1.168814e-06 | 1.226773e-06 |
| attention_x_cos_delta_azimuth | 99 | 30 | 25 | -9.141598e-08 | 1.556048e-06 | 1.875642e-06 | 1.464632e-06 |
| attention_x_sin_delta_azimuth | 99 | 30 | 25 | 5.925983e-08 | 7.436811e-07 | 4.68802e-07 | 8.029409e-07 |
| attention_x_source_elevation | 99 | 30 | 25 | 1.255193e-06 | 1.411509e-05 | 2.86349e-06 | 1.537028e-05 |
| attention_x_target_elevation | 99 | 30 | 25 | 7.933132e-07 | 6.074201e-06 | 1.662504e-06 | 6.867515e-06 |
| attention_x_touch | 99 | 30 | 25 | 1.145519e-07 | 1.846175e-06 | 1.915339e-06 | 1.960727e-06 |
| cos_delta_azimuth | 99 | 30 | 25 | 1.283213e-05 | 5.001889e-05 | 4.223853e-05 | 6.285102e-05 |
| depth_order_x_sin_delta_azimuth | 99 | 30 | 25 | 0.0001021136 | 0.001740306 | 0.001795295 | 0.001842419 |
| occlusion_order_x_sin_delta_azimuth | 99 | 30 | 25 | 0.0002473391 | 0.0009559992 | 0.001203981 | 0.001203338 |
| sin_delta_azimuth | 99 | 30 | 25 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 99 | 30 | 25 | 0.0001263148 | 0.001789547 | 0.000316332 | 0.001915862 |
| target_elevation_rad | 99 | 30 | 25 | 0.0001263148 | 0.001789547 | 0.000316332 | 0.001915862 |
| touch_fraction | 99 | 30 | 25 | 7.529053e-05 | 0.0008450054 | 0.0007904499 | 0.0009202959 |

### other_month|FRESH-STL05-A3|google|2022-06|2023-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 37 | 30 | 15 | 8.812656e-05 | 0.0001242293 | 0.0002162183 | 0.0002123558 |
| attention | 37 | 30 | 15 | 6.059348e-07 | 6.210507e-07 | 1.291446e-06 | 1.226986e-06 |
| attention_x_angular_separation | 37 | 30 | 15 | 8.530352e-07 | 2.971731e-07 | 1.054475e-06 | 1.150208e-06 |
| attention_x_cos_delta_azimuth | 37 | 30 | 15 | 3.237506e-07 | 1.266139e-06 | 1.871175e-06 | 1.589889e-06 |
| attention_x_sin_delta_azimuth | 37 | 30 | 15 | 7.815941e-08 | 6.962526e-07 | 4.580027e-07 | 7.74412e-07 |
| attention_x_source_elevation | 37 | 30 | 15 | 1.390339e-06 | 1.483139e-05 | 2.408422e-06 | 1.622173e-05 |
| attention_x_target_elevation | 37 | 30 | 15 | 1.415061e-06 | 5.616988e-06 | 1.710084e-06 | 7.032048e-06 |
| attention_x_touch | 37 | 30 | 15 | 7.290421e-07 | 1.43266e-06 | 2.143676e-06 | 2.161702e-06 |
| cos_delta_azimuth | 37 | 30 | 15 | 1.407197e-05 | 6.140025e-05 | 4.445802e-05 | 7.547222e-05 |
| depth_order_x_sin_delta_azimuth | 37 | 30 | 15 | 0.0001281547 | 0.0020473 | 0.001841195 | 0.002175454 |
| occlusion_order_x_sin_delta_azimuth | 37 | 30 | 15 | -1.785471e-05 | 0.001052427 | 0.001159843 | 0.001034573 |
| sin_delta_azimuth | 37 | 30 | 15 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 37 | 30 | 15 | 0.0001718737 | 0.001911248 | 0.0002899202 | 0.002083121 |
| target_elevation_rad | 37 | 30 | 15 | 0.0001718737 | 0.001911248 | 0.0002899202 | 0.002083121 |
| touch_fraction | 37 | 30 | 15 | 9.534008e-05 | 0.0009372415 | 0.001021809 | 0.001032582 |

### other_month|FRESH-STL12-A1|google|2013-08|2022-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 298 | 48 | 47 | -8.556397e-05 | 0.0009381918 | 0.0004457657 | 0.0008526278 |
| attention | 298 | 48 | 47 | 7.503328e-07 | 7.19031e-06 | 4.085105e-06 | 7.940643e-06 |
| attention_x_angular_separation | 298 | 48 | 47 | 1.421542e-06 | 8.777715e-06 | 3.913359e-06 | 1.019926e-05 |
| attention_x_cos_delta_azimuth | 298 | 48 | 47 | 3.201159e-07 | 4.357814e-06 | 2.905664e-06 | 4.67793e-06 |
| attention_x_sin_delta_azimuth | 298 | 48 | 47 | -1.403369e-07 | 6.155584e-07 | 5.014185e-07 | 4.752215e-07 |
| attention_x_source_elevation | 298 | 48 | 47 | 5.049386e-08 | 3.097691e-05 | 6.921656e-06 | 3.10274e-05 |
| attention_x_target_elevation | 298 | 48 | 47 | 4.786291e-06 | 1.906631e-05 | 8.244707e-06 | 2.38526e-05 |
| attention_x_touch | 298 | 48 | 47 | 1.169458e-06 | 7.891788e-06 | 8.26983e-06 | 9.061246e-06 |
| cos_delta_azimuth | 298 | 48 | 47 | 7.074432e-05 | 5.264749e-05 | 0.0001257791 | 0.0001233918 |
| depth_order_x_sin_delta_azimuth | 298 | 48 | 47 | 0.0002211312 | 0.001214674 | 0.001299554 | 0.001435805 |
| occlusion_order_x_sin_delta_azimuth | 298 | 48 | 47 | -4.56133e-05 | 0.00166543 | 0.001850601 | 0.001619817 |
| sin_delta_azimuth | 298 | 48 | 47 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 298 | 48 | 47 | 3.477381e-05 | 0.00465193 | 0.001018747 | 0.004686703 |
| target_elevation_rad | 298 | 48 | 47 | 3.477381e-05 | 0.00465193 | 0.001018747 | 0.004686703 |
| touch_fraction | 298 | 48 | 47 | 0.0009024609 | 0.001595357 | 0.002914941 | 0.002497818 |

### other_month|FRESH-STL12-A1|google|2013-08|2022-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 83 | 48 | 24 | -6.819333e-05 | 0.000778846 | 0.0004467353 | 0.0007106527 |
| attention | 83 | 48 | 24 | 3.794176e-07 | 7.408023e-06 | 4.243087e-06 | 7.787441e-06 |
| attention_x_angular_separation | 83 | 48 | 24 | 8.883293e-07 | 8.229534e-06 | 4.159123e-06 | 9.117863e-06 |
| attention_x_cos_delta_azimuth | 83 | 48 | 24 | 1.798749e-07 | 4.553534e-06 | 2.853857e-06 | 4.733409e-06 |
| attention_x_sin_delta_azimuth | 83 | 48 | 24 | -1.379711e-07 | 6.30778e-07 | 5.318919e-07 | 4.928069e-07 |
| attention_x_source_elevation | 83 | 48 | 24 | 2.511909e-07 | 2.779678e-05 | 7.393699e-06 | 2.804797e-05 |
| attention_x_target_elevation | 83 | 48 | 24 | 4.89914e-06 | 1.702007e-05 | 7.887575e-06 | 2.191921e-05 |
| attention_x_touch | 83 | 48 | 24 | 1.132038e-06 | 8.069973e-06 | 8.148676e-06 | 9.20201e-06 |
| cos_delta_azimuth | 83 | 48 | 24 | 5.784164e-05 | 6.42898e-05 | 0.0001236614 | 0.0001221314 |
| depth_order_x_sin_delta_azimuth | 83 | 48 | 24 | 0.000180146 | 0.001269982 | 0.001307017 | 0.001450128 |
| occlusion_order_x_sin_delta_azimuth | 83 | 48 | 24 | 0.0002499576 | 0.001212349 | 0.001629984 | 0.001462307 |
| sin_delta_azimuth | 83 | 48 | 24 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 83 | 48 | 24 | 3.0921e-05 | 0.004149516 | 0.001048155 | 0.004180437 |
| target_elevation_rad | 83 | 48 | 24 | 3.0921e-05 | 0.004149516 | 0.001048155 | 0.004180437 |
| touch_fraction | 83 | 48 | 24 | 0.00135595 | 0.001471207 | 0.003170526 | 0.002827157 |

### other_month|FRESH-STL12-A1|google|2013-08|2024-06 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 490 | 64 | 63 | -7.243937e-05 | 0.0009208508 | 0.0003593193 | 0.0008484114 |
| attention | 490 | 64 | 63 | 1.567849e-06 | 3.945373e-06 | 4.702081e-06 | 5.513222e-06 |
| attention_x_angular_separation | 490 | 64 | 63 | 8.863979e-07 | 7.156962e-06 | 3.376348e-06 | 8.04336e-06 |
| attention_x_cos_delta_azimuth | 490 | 64 | 63 | 1.201857e-06 | 2.416647e-06 | 3.626489e-06 | 3.618504e-06 |
| attention_x_sin_delta_azimuth | 490 | 64 | 63 | -1.818106e-07 | 7.577377e-07 | 5.780572e-07 | 5.759271e-07 |
| attention_x_source_elevation | 490 | 64 | 63 | 1.137385e-06 | 2.979162e-05 | 4.27905e-06 | 3.0929e-05 |
| attention_x_target_elevation | 490 | 64 | 63 | 2.472456e-06 | 1.787131e-05 | 5.597217e-06 | 2.034377e-05 |
| attention_x_touch | 490 | 64 | 63 | 1.659055e-06 | 5.940714e-06 | 8.606134e-06 | 7.59977e-06 |
| cos_delta_azimuth | 490 | 64 | 63 | 8.277955e-05 | 5.446406e-05 | 0.0001331471 | 0.0001372436 |
| depth_order_x_sin_delta_azimuth | 490 | 64 | 63 | 0.0001403015 | 0.001535725 | 0.00163949 | 0.001676027 |
| occlusion_order_x_sin_delta_azimuth | 490 | 64 | 63 | -0.0001957124 | 0.001428859 | 0.001151156 | 0.001233146 |
| sin_delta_azimuth | 490 | 64 | 63 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 490 | 64 | 63 | 8.00565e-05 | 0.004720014 | 0.0006189926 | 0.004800071 |
| target_elevation_rad | 490 | 64 | 63 | 8.00565e-05 | 0.004720014 | 0.0006189926 | 0.004800071 |
| touch_fraction | 490 | 64 | 63 | 0.0001657838 | 0.001664264 | 0.002083442 | 0.001830048 |

### other_month|FRESH-STL12-A1|google|2013-08|2024-06 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 145 | 64 | 32 | -7.780305e-05 | 0.0008309716 | 0.0003613944 | 0.0007531686 |
| attention | 145 | 64 | 32 | 2.035807e-06 | 3.602841e-06 | 4.785402e-06 | 5.638647e-06 |
| attention_x_angular_separation | 145 | 64 | 32 | 9.931332e-07 | 6.799193e-06 | 3.294371e-06 | 7.792327e-06 |
| attention_x_cos_delta_azimuth | 145 | 64 | 32 | 1.620566e-06 | 2.067954e-06 | 3.681257e-06 | 3.688521e-06 |
| attention_x_sin_delta_azimuth | 145 | 64 | 32 | -2.520685e-07 | 8.301297e-07 | 6.472271e-07 | 5.780612e-07 |
| attention_x_source_elevation | 145 | 64 | 32 | 1.236996e-06 | 2.966703e-05 | 4.940547e-06 | 3.090403e-05 |
| attention_x_target_elevation | 145 | 64 | 32 | 2.778089e-06 | 1.728816e-05 | 5.836064e-06 | 2.006625e-05 |
| attention_x_touch | 145 | 64 | 32 | 2.792217e-06 | 5.499831e-06 | 9.242746e-06 | 8.292048e-06 |
| cos_delta_azimuth | 145 | 64 | 32 | 7.63766e-05 | 6.25456e-05 | 0.0001374174 | 0.0001389222 |
| depth_order_x_sin_delta_azimuth | 145 | 64 | 32 | 0.0003716981 | 0.001376942 | 0.001651184 | 0.00174864 |
| occlusion_order_x_sin_delta_azimuth | 145 | 64 | 32 | -0.0001008769 | 0.00126639 | 0.001113145 | 0.001165513 |
| sin_delta_azimuth | 145 | 64 | 32 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 145 | 64 | 32 | 0.0001192955 | 0.004579843 | 0.0006698464 | 0.004699139 |
| target_elevation_rad | 145 | 64 | 32 | 0.0001192955 | 0.004579843 | 0.0006698464 | 0.004699139 |
| touch_fraction | 145 | 64 | 32 | 0.0003342716 | 0.001750184 | 0.002355777 | 0.002084456 |

### other_month|FRESH-STL12-A1|google|2022-09|2024-06 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 278 | 48 | 44 | 0.0001068567 | 0.0002210449 | 0.0003280624 | 0.0003279015 |
| attention | 278 | 48 | 44 | 1.586236e-06 | 4.091046e-06 | 6.593316e-06 | 5.677282e-06 |
| attention_x_angular_separation | 278 | 48 | 44 | 1.724523e-07 | 2.804136e-06 | 3.819865e-06 | 2.976588e-06 |
| attention_x_cos_delta_azimuth | 278 | 48 | 44 | 1.174248e-06 | 3.477072e-06 | 5.038658e-06 | 4.65132e-06 |
| attention_x_sin_delta_azimuth | 278 | 48 | 44 | 3.446159e-08 | 4.356809e-07 | 4.817219e-07 | 4.701425e-07 |
| attention_x_source_elevation | 278 | 48 | 44 | 3.167409e-06 | 4.899365e-06 | 7.133053e-06 | 8.066774e-06 |
| attention_x_target_elevation | 278 | 48 | 44 | 4.68951e-06 | 2.95642e-06 | 7.651546e-06 | 7.64593e-06 |
| attention_x_touch | 278 | 48 | 44 | 6.985375e-06 | 5.367583e-06 | 1.355244e-05 | 1.235296e-05 |
| cos_delta_azimuth | 278 | 48 | 44 | 8.753459e-05 | 5.474203e-05 | 0.0001436446 | 0.0001422766 |
| depth_order_x_sin_delta_azimuth | 278 | 48 | 44 | 3.844079e-05 | 0.00108122 | 0.001066412 | 0.001119661 |
| occlusion_order_x_sin_delta_azimuth | 278 | 48 | 44 | 0.0007573397 | 0.000930417 | 0.001769343 | 0.001687757 |
| sin_delta_azimuth | 278 | 48 | 44 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 278 | 48 | 44 | 0.0003023698 | 0.0007935487 | 0.0009330706 | 0.001095918 |
| target_elevation_rad | 278 | 48 | 44 | 0.0003023698 | 0.0007935487 | 0.0009330706 | 0.001095918 |
| touch_fraction | 278 | 48 | 44 | 0.002056359 | 0.001092557 | 0.003502133 | 0.003148916 |

### other_month|FRESH-STL12-A1|google|2022-09|2024-06 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 83 | 48 | 24 | 0.00013327 | 0.0001837135 | 0.0003108384 | 0.0003169835 |
| attention | 83 | 48 | 24 | 2.571848e-06 | 3.290044e-06 | 6.558995e-06 | 5.861892e-06 |
| attention_x_angular_separation | 83 | 48 | 24 | 6.355328e-07 | 2.315558e-06 | 3.603656e-06 | 2.95109e-06 |
| attention_x_cos_delta_azimuth | 83 | 48 | 24 | 2.050375e-06 | 2.785781e-06 | 5.113616e-06 | 4.836156e-06 |
| attention_x_sin_delta_azimuth | 83 | 48 | 24 | 1.785303e-07 | 3.520061e-07 | 5.523827e-07 | 5.305364e-07 |
| attention_x_source_elevation | 83 | 48 | 24 | 4.386518e-06 | 4.268288e-06 | 7.819122e-06 | 8.654807e-06 |
| attention_x_target_elevation | 83 | 48 | 24 | 6.238441e-06 | 1.998199e-06 | 8.1506e-06 | 8.236641e-06 |
| attention_x_touch | 83 | 48 | 24 | 9.058999e-06 | 4.781242e-06 | 1.434657e-05 | 1.384024e-05 |
| cos_delta_azimuth | 83 | 48 | 24 | 8.057191e-05 | 5.866748e-05 | 0.0001403134 | 0.0001392394 |
| depth_order_x_sin_delta_azimuth | 83 | 48 | 24 | -1.910149e-05 | 0.001174438 | 0.001104769 | 0.001155337 |
| occlusion_order_x_sin_delta_azimuth | 83 | 48 | 24 | 0.0006356782 | 0.0008830384 | 0.00161762 | 0.001518717 |
| sin_delta_azimuth | 83 | 48 | 24 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 83 | 48 | 24 | 0.0005007384 | 0.0006779937 | 0.001015781 | 0.001178732 |
| target_elevation_rad | 83 | 48 | 24 | 0.0005007384 | 0.0006779937 | 0.001015781 | 0.001178732 |
| touch_fraction | 83 | 48 | 24 | 0.002676122 | 0.00101138 | 0.003942988 | 0.003687502 |

### primary_season_matched|FRESH-STL03-A1|google|2014-09|2022-09 — all_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 753 | 61 | 59 | 6.615094e-05 | 0.0003278947 | 0.0001749883 | 0.0003940456 |
| attention | 753 | 61 | 59 | 5.397276e-07 | 2.327616e-06 | 1.812683e-06 | 2.867343e-06 |
| attention_x_angular_separation | 753 | 61 | 59 | 4.892555e-07 | 2.521301e-06 | 1.345432e-06 | 3.010556e-06 |
| attention_x_cos_delta_azimuth | 753 | 61 | 59 | 6.551428e-07 | 1.761808e-06 | 1.813029e-06 | 2.416951e-06 |
| attention_x_sin_delta_azimuth | 753 | 61 | 59 | 6.518888e-08 | 4.009266e-07 | 4.620014e-07 | 4.661155e-07 |
| attention_x_source_elevation | 753 | 61 | 59 | 4.402972e-07 | 2.086277e-06 | 1.885987e-06 | 2.526574e-06 |
| attention_x_target_elevation | 753 | 61 | 59 | -3.278864e-09 | 2.90965e-06 | 1.811823e-06 | 2.906371e-06 |
| attention_x_touch | 753 | 61 | 59 | 1.592994e-06 | 3.018121e-06 | 4.671666e-06 | 4.611115e-06 |
| cos_delta_azimuth | 753 | 61 | 59 | 1.734733e-05 | 3.448191e-05 | 5.28515e-05 | 5.182924e-05 |
| depth_order_x_sin_delta_azimuth | 753 | 61 | 59 | 0.0007950678 | 0.001784082 | 0.002460023 | 0.00257915 |
| occlusion_order_x_sin_delta_azimuth | 753 | 61 | 59 | 0.0001892547 | 0.0006042472 | 0.0007840707 | 0.0007935019 |
| sin_delta_azimuth | 753 | 61 | 59 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 753 | 61 | 59 | 6.916642e-06 | 0.0004640254 | 0.0002094102 | 0.0004709421 |
| target_elevation_rad | 753 | 61 | 59 | 6.916642e-06 | 0.0004640254 | 0.0002094102 | 0.0004709421 |
| touch_fraction | 753 | 61 | 59 | 0.0008952815 | 0.0008151519 | 0.001697835 | 0.001710433 |

### primary_season_matched|FRESH-STL03-A1|google|2014-09|2022-09 — greedy_quartets

| Column | Quartets | Distinct captures | Repeat pairs | Contrast | Same-place | Within-visit between-place | Cross-visit between-place |
|---|---:|---:|---:|---:|---:|---:|---:|
| angular_separation_rad | 179 | 58 | 29 | 8.049107e-05 | 0.0003931015 | 0.0002054186 | 0.0004735926 |
| attention | 179 | 58 | 29 | 1.06524e-06 | 1.998705e-06 | 2.032395e-06 | 3.063944e-06 |
| attention_x_angular_separation | 179 | 58 | 29 | 8.625814e-07 | 2.456997e-06 | 1.520105e-06 | 3.319579e-06 |
| attention_x_cos_delta_azimuth | 179 | 58 | 29 | 1.018089e-06 | 1.543226e-06 | 1.91395e-06 | 2.561315e-06 |
| attention_x_sin_delta_azimuth | 179 | 58 | 29 | 1.827068e-08 | 4.598565e-07 | 4.816751e-07 | 4.781272e-07 |
| attention_x_source_elevation | 179 | 58 | 29 | 4.103847e-07 | 2.32082e-06 | 1.897786e-06 | 2.731204e-06 |
| attention_x_target_elevation | 179 | 58 | 29 | -1.757077e-08 | 3.043274e-06 | 1.79971e-06 | 3.025703e-06 |
| attention_x_touch | 179 | 58 | 29 | 2.459798e-06 | 2.175726e-06 | 4.772284e-06 | 4.635524e-06 |
| cos_delta_azimuth | 179 | 58 | 29 | 2.476304e-05 | 3.135477e-05 | 5.578079e-05 | 5.611781e-05 |
| depth_order_x_sin_delta_azimuth | 179 | 58 | 29 | 0.001492376 | 0.001089182 | 0.002485724 | 0.002581558 |
| occlusion_order_x_sin_delta_azimuth | 179 | 58 | 29 | 0.0003092332 | 0.0004853102 | 0.0007986019 | 0.0007945434 |
| sin_delta_azimuth | 179 | 58 | 29 | 0 | 0 | 0 | 0 |
| source_elevation_rad | 179 | 58 | 29 | -1.703037e-05 | 0.000529836 | 0.0002133767 | 0.0005128056 |
| target_elevation_rad | 179 | 58 | 29 | -1.703037e-05 | 0.000529836 | 0.0002133767 | 0.0005128056 |
| touch_fraction | 179 | 58 | 29 | 0.0009991645 | 0.0006993261 | 0.001642821 | 0.001698491 |

## Every development quartet

Actual development separations are preserved; the development set is not silently restricted to the repeat panel’s 100–500 m criterion.

### Quartet 00, width 512, separation 232.32 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001245876 | 0.000369126 | 0.3375204 |
| attention | 7.244617e-07 | 3.199428e-06 | 0.2264348 |
| attention_x_angular_separation | 5.360191e-07 | 2.541487e-06 | 0.2109077 |
| attention_x_cos_delta_azimuth | 1.984702e-07 | 5.948496e-06 | 0.03336477 |
| attention_x_sin_delta_azimuth | 5.050493e-07 | 4.693119e-07 | 1.076149 |
| attention_x_source_elevation | 2.886158e-06 | 3.099004e-06 | 0.9313178 |
| attention_x_target_elevation | 7.699865e-07 | 2.819365e-06 | 0.2731064 |
| attention_x_touch | 3.933659e-06 | 4.504092e-06 | 0.8733523 |
| cos_delta_azimuth | 0.0001363476 | 0.0001123018 | 1.214118 |
| depth_order_x_sin_delta_azimuth | 0.003373897 | 0.0009833501 | 3.431023 |
| occlusion_order_x_sin_delta_azimuth | 0.001060089 | 0.0009288279 | 1.141319 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0003996625 | 9.590738e-05 | 4.167172 |
| target_elevation_rad | 0.0003996625 | 9.590738e-05 | 4.167172 |
| touch_fraction | 0.002137476 | 0.004319794 | 0.4948097 |

### Quartet 00, width 1024, separation 232.32 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001092419 | 0.0001730657 | 0.6312162 |
| attention | 4.929349e-07 | 9.619503e-07 | 0.5124328 |
| attention_x_angular_separation | 1.574282e-06 | 8.753755e-07 | 1.798407 |
| attention_x_cos_delta_azimuth | 3.673835e-07 | 3.986542e-06 | 0.09215594 |
| attention_x_sin_delta_azimuth | 8.283075e-07 | 1.899791e-06 | 0.4359991 |
| attention_x_source_elevation | 1.778953e-06 | 6.911581e-06 | 0.2573873 |
| attention_x_target_elevation | 1.175049e-06 | 1.548481e-06 | 0.7588397 |
| attention_x_touch | 2.506737e-07 | 2.133526e-06 | 0.1174927 |
| cos_delta_azimuth | 9.65037e-05 | 6.403173e-05 | 1.507123 |
| depth_order_x_sin_delta_azimuth | 0.000799721 | 0.001579584 | 0.5062857 |
| occlusion_order_x_sin_delta_azimuth | 0.001226898 | 0.001664543 | 0.737078 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0003724098 | 0.0004526054 | 0.8228135 |
| target_elevation_rad | 0.0003724098 | 0.0004526054 | 0.8228135 |
| touch_fraction | 4.982462e-05 | 0.003836496 | 0.01298701 |

### Quartet 01, width 512, separation 252.24 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0005472915 | 0.0003689586 | 1.483341 |
| attention | 1.019983e-06 | 6.821193e-07 | 1.495314 |
| attention_x_angular_separation | 8.969476e-07 | 4.342929e-07 | 2.065306 |
| attention_x_cos_delta_azimuth | 2.143782e-06 | 1.18444e-06 | 1.809955 |
| attention_x_sin_delta_azimuth | 2.716446e-07 | 5.246515e-07 | 0.517762 |
| attention_x_source_elevation | 7.772387e-07 | 2.890453e-06 | 0.2688985 |
| attention_x_target_elevation | 9.536065e-07 | 2.28028e-06 | 0.4181972 |
| attention_x_touch | 2.904054e-06 | 1.088032e-06 | 2.669088 |
| cos_delta_azimuth | 0.0002013297 | 4.902454e-05 | 4.106713 |
| depth_order_x_sin_delta_azimuth | 0.002469666 | 0.002572454 | 0.960043 |
| occlusion_order_x_sin_delta_azimuth | 0.001524348 | 0.0006131581 | 2.486059 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0001156926 | 0.0004421054 | 0.2616855 |
| target_elevation_rad | 0.0001156926 | 0.0004421054 | 0.2616855 |
| touch_fraction | 0.0005032286 | 0.0004633689 | 1.086022 |

### Quartet 01, width 1024, separation 252.24 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0003298093 | 0.0002440788 | 1.351241 |
| attention | 8.961428e-07 | 2.072057e-07 | 4.324894 |
| attention_x_angular_separation | 6.020599e-07 | 5.008251e-07 | 1.202136 |
| attention_x_cos_delta_azimuth | 1.742239e-06 | 4.076621e-07 | 4.273734 |
| attention_x_sin_delta_azimuth | 2.061302e-07 | 1.790079e-07 | 1.151514 |
| attention_x_source_elevation | 2.102077e-06 | 4.936276e-06 | 0.4258426 |
| attention_x_target_elevation | 1.368958e-06 | 3.862689e-06 | 0.3544055 |
| attention_x_touch | 1.817816e-06 | 1.832776e-06 | 0.9918377 |
| cos_delta_azimuth | 7.682703e-05 | 2.028953e-05 | 3.786536 |
| depth_order_x_sin_delta_azimuth | 0.00179728 | 0.002434787 | 0.738167 |
| occlusion_order_x_sin_delta_azimuth | 0.0009006834 | 0.0003635692 | 2.477337 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0002186085 | 0.0005732656 | 0.3813389 |
| target_elevation_rad | 0.0002186085 | 0.0005732656 | 0.3813389 |
| touch_fraction | 0.0004085619 | 0.0006875797 | 0.5942029 |

### Quartet 02, width 512, separation 107.68 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001686579 | 7.679178e-05 | 2.196301 |
| attention | 2.771957e-06 | 1.083966e-06 | 2.557236 |
| attention_x_angular_separation | 2.371463e-06 | 8.22211e-07 | 2.884251 |
| attention_x_cos_delta_azimuth | 1.412764e-06 | 1.343355e-06 | 1.051669 |
| attention_x_sin_delta_azimuth | 3.234864e-07 | 1.592102e-07 | 2.031819 |
| attention_x_source_elevation | 3.575631e-07 | 4.06413e-06 | 0.08798022 |
| attention_x_target_elevation | 3.750127e-07 | 3.96308e-06 | 0.09462656 |
| attention_x_touch | 1.583314e-06 | 1.284367e-06 | 1.232759 |
| cos_delta_azimuth | 7.050884e-05 | 1.910649e-05 | 3.690309 |
| depth_order_x_sin_delta_azimuth | 0.002215353 | 0.002043761 | 1.083959 |
| occlusion_order_x_sin_delta_azimuth | 0.000658283 | 0.0008268636 | 0.7961204 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 6.067743e-05 | 0.0004069359 | 0.1491081 |
| target_elevation_rad | 6.067743e-05 | 0.0004069359 | 0.1491081 |
| touch_fraction | 0.0002192283 | 0.002281967 | 0.09606987 |

### Quartet 02, width 1024, separation 107.68 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 7.098593e-05 | 2.999769e-05 | 2.36638 |
| attention | 1.391659e-06 | 1.005055e-06 | 1.38466 |
| attention_x_angular_separation | 7.413124e-07 | 1.794184e-07 | 4.131753 |
| attention_x_cos_delta_azimuth | 1.000002e-06 | 1.656282e-06 | 0.603763 |
| attention_x_sin_delta_azimuth | 3.121675e-08 | 2.82571e-07 | 0.110474 |
| attention_x_source_elevation | 7.013524e-07 | 1.538597e-06 | 0.455839 |
| attention_x_target_elevation | 1.136877e-06 | 1.335245e-06 | 0.8514368 |
| attention_x_touch | 1.784083e-06 | 9.946477e-07 | 1.793683 |
| cos_delta_azimuth | 6.666205e-05 | 2.439439e-05 | 2.732679 |
| depth_order_x_sin_delta_azimuth | 0.008976968 | 0.005329768 | 1.684308 |
| occlusion_order_x_sin_delta_azimuth | 0.001760267 | 0.003245308 | 0.5424037 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 7.724304e-05 | 0.0002952486 | 0.2616204 |
| target_elevation_rad | 7.724304e-05 | 0.0002952486 | 0.2616204 |
| touch_fraction | 0.0004733339 | 0.001728914 | 0.2737752 |

### Quartet 03, width 512, separation 367.22 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 3.429254e-05 | 0.0001012112 | 0.3388215 |
| attention | 9.339181e-07 | 9.618375e-07 | 0.9709728 |
| attention_x_angular_separation | 1.963919e-07 | 6.193496e-07 | 0.3170938 |
| attention_x_cos_delta_azimuth | 9.236852e-07 | 1.166326e-06 | 0.7919614 |
| attention_x_sin_delta_azimuth | 3.196283e-07 | 2.163962e-07 | 1.477051 |
| attention_x_source_elevation | 3.69824e-07 | 5.876753e-06 | 0.06292999 |
| attention_x_target_elevation | 1.355651e-07 | 1.126126e-05 | 0.01203819 |
| attention_x_touch | 2.233182e-07 | 4.167779e-07 | 0.5358205 |
| cos_delta_azimuth | 3.398351e-05 | 3.467849e-05 | 0.9799593 |
| depth_order_x_sin_delta_azimuth | 0.004655041 | 0.002905305 | 1.602255 |
| occlusion_order_x_sin_delta_azimuth | 0.00198115 | 0.0003494517 | 5.66931 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0001163588 | 0.001501843 | 0.07747737 |
| target_elevation_rad | 0.0001163588 | 0.001501843 | 0.07747737 |
| touch_fraction | 7.473693e-05 | 9.466677e-05 | 0.7894737 |

### Quartet 03, width 1024, separation 367.22 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 1.84714e-06 | 6.626766e-06 | 0.2787393 |
| attention | 6.522516e-07 | 2.066148e-07 | 3.156848 |
| attention_x_angular_separation | 5.296314e-07 | 1.14255e-07 | 4.635522 |
| attention_x_cos_delta_azimuth | 5.598354e-07 | 3.048154e-07 | 1.836638 |
| attention_x_sin_delta_azimuth | 5.195476e-08 | 6.531811e-08 | 0.7954113 |
| attention_x_source_elevation | 3.891038e-07 | 6.049647e-06 | 0.06431844 |
| attention_x_target_elevation | 3.716849e-07 | 1.129272e-05 | 0.03291366 |
| attention_x_touch | 1.337378e-06 | 5.303501e-07 | 2.521688 |
| cos_delta_azimuth | 1.662909e-05 | 1.399619e-05 | 1.188115 |
| depth_order_x_sin_delta_azimuth | 0.0008320752 | 0.0009477051 | 0.8779896 |
| occlusion_order_x_sin_delta_azimuth | 0.0004083061 | 0.0008824155 | 0.4627141 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 5.758543e-05 | 0.001462592 | 0.03937217 |
| target_elevation_rad | 5.758543e-05 | 0.001462592 | 0.03937217 |
| touch_fraction | 0.001380142 | 0.001001475 | 1.378109 |

### Quartet 04, width 512, separation 255.42 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 3.760864e-05 | 0.001068861 | 0.03518571 |
| attention | 6.044642e-08 | 1.664475e-05 | 0.00363156 |
| attention_x_angular_separation | 1.046351e-07 | 1.254441e-05 | 0.008341173 |
| attention_x_cos_delta_azimuth | 1.824543e-07 | 1.107878e-05 | 0.01646881 |
| attention_x_sin_delta_azimuth | 3.261627e-07 | 2.435504e-07 | 1.3392 |
| attention_x_source_elevation | 3.966713e-07 | 6.019337e-06 | 0.06589949 |
| attention_x_target_elevation | 2.030082e-07 | 1.426375e-05 | 0.01423246 |
| attention_x_touch | 2.860431e-06 | 9.8656e-06 | 0.2899399 |
| cos_delta_azimuth | 4.602076e-05 | 6.498768e-05 | 0.708146 |
| depth_order_x_sin_delta_azimuth | 0.0003101177 | 0.001602398 | 0.1935335 |
| occlusion_order_x_sin_delta_azimuth | 0.0005648145 | 0.001410338 | 0.4004816 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 3.828191e-05 | 0.001595981 | 0.02398645 |
| target_elevation_rad | 3.828191e-05 | 0.001595981 | 0.02398645 |
| touch_fraction | 0.00165916 | 0.001449896 | 1.14433 |

### Quartet 04, width 1024, separation 255.42 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 2.978923e-05 | 0.0002672683 | 0.1114582 |
| attention | 1.845514e-07 | 9.523893e-06 | 0.01937772 |
| attention_x_angular_separation | 2.560224e-07 | 4.713062e-06 | 0.05432188 |
| attention_x_cos_delta_azimuth | 1.531394e-07 | 7.923323e-06 | 0.01932767 |
| attention_x_sin_delta_azimuth | 1.204199e-07 | 1.349937e-07 | 0.8920406 |
| attention_x_source_elevation | 7.593523e-08 | 2.58424e-06 | 0.02938397 |
| attention_x_target_elevation | 1.21012e-07 | 3.773812e-06 | 0.03206624 |
| attention_x_touch | 7.94084e-07 | 6.504308e-06 | 0.1220858 |
| cos_delta_azimuth | 3.998111e-06 | 1.944164e-05 | 0.2056467 |
| depth_order_x_sin_delta_azimuth | 0.0001111698 | 0.0004745317 | 0.2342727 |
| occlusion_order_x_sin_delta_azimuth | 0.003736251 | 0.0003210656 | 11.63703 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 1.407312e-05 | 0.0005686016 | 0.02475041 |
| target_elevation_rad | 1.407312e-05 | 0.0005686016 | 0.02475041 |
| touch_fraction | 0.0003089126 | 0.0007473693 | 0.4133333 |

### Quartet 05, width 512, separation 307.39 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 3.666747e-05 | 4.467745e-05 | 0.8207152 |
| attention | 2.772809e-07 | 2.438698e-06 | 0.1137004 |
| attention_x_angular_separation | 4.14725e-07 | 5.368132e-07 | 0.7725684 |
| attention_x_cos_delta_azimuth | 3.032318e-07 | 2.24114e-06 | 0.1353025 |
| attention_x_sin_delta_azimuth | 2.733332e-07 | 4.68599e-07 | 0.5832986 |
| attention_x_source_elevation | 3.75756e-07 | 4.08763e-06 | 0.09192515 |
| attention_x_target_elevation | 3.691582e-07 | 3.279881e-06 | 0.1125523 |
| attention_x_touch | 1.249607e-06 | 3.7213e-06 | 0.3357985 |
| cos_delta_azimuth | 3.804105e-05 | 3.030607e-05 | 1.255229 |
| depth_order_x_sin_delta_azimuth | 0.0009200095 | 0.0002483479 | 3.704519 |
| occlusion_order_x_sin_delta_azimuth | 0.0001505321 | 0.0003670721 | 0.4100886 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 1.287712e-05 | 0.0004335243 | 0.02970334 |
| target_elevation_rad | 1.287712e-05 | 0.0004335243 | 0.02970334 |
| touch_fraction | 0.0002291932 | 0.0003487723 | 0.6571429 |

### Quartet 05, width 1024, separation 307.39 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 4.305052e-05 | 4.478277e-05 | 0.9613188 |
| attention | 1.646536e-06 | 4.612407e-06 | 0.3569799 |
| attention_x_angular_separation | 3.234511e-07 | 2.076501e-06 | 0.1557674 |
| attention_x_cos_delta_azimuth | 1.543559e-06 | 3.677357e-06 | 0.4197469 |
| attention_x_sin_delta_azimuth | 8.327684e-08 | 7.131549e-08 | 1.167725 |
| attention_x_source_elevation | 2.299082e-07 | 3.762706e-06 | 0.06110183 |
| attention_x_target_elevation | 1.509857e-07 | 2.993911e-06 | 0.05043093 |
| attention_x_touch | 1.041925e-06 | 5.932142e-06 | 0.1756406 |
| cos_delta_azimuth | 3.415867e-05 | 5.051918e-05 | 0.6761524 |
| depth_order_x_sin_delta_azimuth | 0.0001710832 | 0.0001263463 | 1.354082 |
| occlusion_order_x_sin_delta_azimuth | 0.0002688777 | 0.0003210478 | 0.8375005 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 4.053523e-05 | 0.000535168 | 0.075743 |
| target_elevation_rad | 4.053523e-05 | 0.000535168 | 0.075743 |
| touch_fraction | 0.0001096142 | 0.0004085619 | 0.2682927 |

### Quartet 06, width 512, separation 167.43 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 2.16484e-05 | 0.0009778194 | 0.02213946 |
| attention | 8.928202e-07 | 4.487199e-06 | 0.1989705 |
| attention_x_angular_separation | 3.409456e-07 | 4.105005e-06 | 0.08305608 |
| attention_x_cos_delta_azimuth | 8.323214e-07 | 3.0525e-06 | 0.2726687 |
| attention_x_sin_delta_azimuth | 3.545849e-07 | 5.061609e-07 | 0.7005379 |
| attention_x_source_elevation | 1.241815e-06 | 1.943422e-05 | 0.06389837 |
| attention_x_target_elevation | 9.286207e-07 | 1.69137e-05 | 0.05490345 |
| attention_x_touch | 1.575624e-06 | 6.155132e-06 | 0.2559855 |
| cos_delta_azimuth | 2.110959e-05 | 2.802778e-05 | 0.7531668 |
| depth_order_x_sin_delta_azimuth | 0.001082029 | 0.001464543 | 0.7388169 |
| occlusion_order_x_sin_delta_azimuth | 0.0004530904 | 0.000725481 | 0.6245378 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.000237103 | 0.003721119 | 0.06371819 |
| target_elevation_rad | 0.000237103 | 0.003721119 | 0.06371819 |
| touch_fraction | 0.0002939652 | 0.0003936145 | 0.7468354 |

### Quartet 06, width 1024, separation 167.43 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 3.395103e-05 | 0.001562926 | 0.02172274 |
| attention | 1.293484e-06 | 5.829484e-06 | 0.2218865 |
| attention_x_angular_separation | 4.073863e-07 | 7.190733e-06 | 0.05665436 |
| attention_x_cos_delta_azimuth | 1.301844e-06 | 2.717498e-06 | 0.4790598 |
| attention_x_sin_delta_azimuth | 4.240992e-07 | 3.3284e-07 | 1.274183 |
| attention_x_source_elevation | 1.428425e-06 | 2.666978e-05 | 0.05355967 |
| attention_x_target_elevation | 1.216518e-06 | 2.957324e-05 | 0.04113579 |
| attention_x_touch | 2.354234e-06 | 3.914142e-06 | 0.6014687 |
| cos_delta_azimuth | 8.127649e-06 | 5.83097e-05 | 0.1393876 |
| depth_order_x_sin_delta_azimuth | 0.0006605615 | 0.0005622311 | 1.174893 |
| occlusion_order_x_sin_delta_azimuth | 0.000583065 | 0.0008445562 | 0.6903804 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0002498698 | 0.005168492 | 0.04834482 |
| target_elevation_rad | 0.0002498698 | 0.005168492 | 0.04834482 |
| touch_fraction | 0.0004484216 | 0.000129544 | 3.461538 |

### Quartet 07, width 512, separation 536.83 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001095857 | 0.000236282 | 0.4637919 |
| attention | 7.442078e-07 | 2.938572e-06 | 0.2532549 |
| attention_x_angular_separation | 1.079796e-06 | 2.9256e-06 | 0.3690854 |
| attention_x_cos_delta_azimuth | 5.573618e-07 | 1.488786e-06 | 0.3743733 |
| attention_x_sin_delta_azimuth | 1.076195e-06 | 1.449784e-06 | 0.7423143 |
| attention_x_source_elevation | 7.372892e-07 | 1.91242e-05 | 0.03855269 |
| attention_x_target_elevation | 8.539475e-07 | 2.633617e-06 | 0.3242489 |
| attention_x_touch | 1.123133e-06 | 4.124845e-06 | 0.272285 |
| cos_delta_azimuth | 5.176722e-05 | 0.0005499159 | 0.09413661 |
| depth_order_x_sin_delta_azimuth | 0.0008102239 | 0.0005435199 | 1.490698 |
| occlusion_order_x_sin_delta_azimuth | 0.003735962 | 0.001262742 | 2.95861 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0001171528 | 0.002211408 | 0.05297658 |
| target_elevation_rad | 0.0001171528 | 0.002211408 | 0.05297658 |
| touch_fraction | 0.0003039302 | 0.0009117905 | 0.3333333 |

### Quartet 07, width 1024, separation 536.83 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001432766 | 0.000251262 | 0.5702281 |
| attention | 3.148533e-07 | 7.158288e-06 | 0.04398445 |
| attention_x_angular_separation | 6.414662e-07 | 5.941602e-06 | 0.1079618 |
| attention_x_cos_delta_azimuth | 3.296158e-07 | 1.764243e-06 | 0.1868313 |
| attention_x_sin_delta_azimuth | 2.009436e-07 | 1.971946e-07 | 1.019012 |
| attention_x_source_elevation | 1.721246e-07 | 2.533137e-05 | 0.006794919 |
| attention_x_target_elevation | 3.405549e-07 | 2.903691e-06 | 0.1172834 |
| attention_x_touch | 1.653968e-06 | 1.688436e-05 | 0.09795854 |
| cos_delta_azimuth | 8.028243e-05 | 0.000453281 | 0.177114 |
| depth_order_x_sin_delta_azimuth | 0.0003716666 | 0.0007422861 | 0.5007053 |
| occlusion_order_x_sin_delta_azimuth | 0.001233346 | 0.001228469 | 1.00397 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 3.042765e-05 | 0.00285684 | 0.01065081 |
| target_elevation_rad | 3.042765e-05 | 0.00285684 | 0.01065081 |
| touch_fraction | 0.0006427376 | 0.003482741 | 0.1845494 |

### Quartet 08, width 512, separation 146.02 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 2.430319e-05 | 0.0001186784 | 0.2047819 |
| attention | 1.598352e-06 | 1.217364e-06 | 1.312961 |
| attention_x_angular_separation | 5.58412e-07 | 7.412521e-07 | 0.7533362 |
| attention_x_cos_delta_azimuth | 9.628545e-07 | 1.649795e-06 | 0.5836207 |
| attention_x_sin_delta_azimuth | 8.443908e-08 | 6.912614e-07 | 0.1221522 |
| attention_x_source_elevation | 4.853314e-07 | 7.85869e-07 | 0.6175729 |
| attention_x_target_elevation | 2.325495e-07 | 2.218367e-07 | 1.048291 |
| attention_x_touch | 3.603994e-06 | 1.930474e-06 | 1.866896 |
| cos_delta_azimuth | 5.777318e-06 | 9.393234e-05 | 0.0615051 |
| depth_order_x_sin_delta_azimuth | 0.0008630207 | 0.0006676867 | 1.292553 |
| occlusion_order_x_sin_delta_azimuth | 0.001123006 | 0.001390643 | 0.8075447 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 7.890441e-05 | 7.372757e-05 | 1.070216 |
| target_elevation_rad | 7.890441e-05 | 7.372757e-05 | 1.070216 |
| touch_fraction | 0.0001345265 | 0.0006028779 | 0.2231405 |

### Quartet 08, width 1024, separation 146.02 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 7.417263e-05 | 6.787952e-05 | 1.09271 |
| attention | 4.023779e-07 | 3.253594e-07 | 1.236718 |
| attention_x_angular_separation | 5.063298e-07 | 6.63468e-07 | 0.7631563 |
| attention_x_cos_delta_azimuth | 3.162169e-07 | 3.137983e-07 | 1.007708 |
| attention_x_sin_delta_azimuth | 1.411539e-07 | 7.841796e-07 | 0.180002 |
| attention_x_source_elevation | 9.859884e-07 | 1.446624e-06 | 0.6815788 |
| attention_x_target_elevation | 5.743548e-07 | 5.821434e-07 | 0.9866209 |
| attention_x_touch | 3.025442e-07 | 6.966965e-07 | 0.4342553 |
| cos_delta_azimuth | 1.300684e-05 | 9.204723e-05 | 0.1413061 |
| depth_order_x_sin_delta_azimuth | 0.000163881 | 0.0004430214 | 0.3699167 |
| occlusion_order_x_sin_delta_azimuth | 0.0003381209 | 0.0004403682 | 0.767814 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.000135572 | 0.000233935 | 0.5795285 |
| target_elevation_rad | 0.000135572 | 0.000233935 | 0.5795285 |
| touch_fraction | 0.0001345265 | 0.0008719308 | 0.1542857 |

### Quartet 09, width 512, separation 386.17 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001056327 | 0.0001979675 | 0.533586 |
| attention | 1.896204e-06 | 1.863588e-05 | 0.1017502 |
| attention_x_angular_separation | 8.416251e-07 | 1.021105e-05 | 0.08242297 |
| attention_x_cos_delta_azimuth | 1.437371e-06 | 1.121332e-05 | 0.1281842 |
| attention_x_sin_delta_azimuth | 9.504018e-07 | 4.198459e-07 | 2.263692 |
| attention_x_source_elevation | 2.337336e-07 | 4.19599e-06 | 0.05570404 |
| attention_x_target_elevation | 3.099165e-07 | 2.72054e-06 | 0.1139173 |
| attention_x_touch | 6.93309e-06 | 2.214268e-05 | 0.3131098 |
| cos_delta_azimuth | 5.726973e-05 | 0.0001151165 | 0.4974938 |
| depth_order_x_sin_delta_azimuth | 0.0005212287 | 0.004390702 | 0.118712 |
| occlusion_order_x_sin_delta_azimuth | 3.944964e-05 | 0.0001951313 | 0.2021697 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 1.272197e-05 | 0.001100665 | 0.01155844 |
| target_elevation_rad | 1.272197e-05 | 0.001100665 | 0.01155844 |
| touch_fraction | 0.002037827 | 0.002067722 | 0.9855422 |

### Quartet 09, width 1024, separation 386.17 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 0.0001316435 | 0.0001371024 | 0.9601835 |
| attention | 5.953978e-07 | 4.122098e-06 | 0.1444405 |
| attention_x_angular_separation | 5.496117e-07 | 2.031904e-06 | 0.270491 |
| attention_x_cos_delta_azimuth | 5.206286e-07 | 3.257782e-06 | 0.1598108 |
| attention_x_sin_delta_azimuth | 1.896381e-06 | 1.053181e-06 | 1.800623 |
| attention_x_source_elevation | 1.319476e-06 | 3.778611e-06 | 0.3491961 |
| attention_x_target_elevation | 1.127474e-06 | 2.716089e-06 | 0.4151094 |
| attention_x_touch | 5.093498e-06 | 9.003625e-06 | 0.5657164 |
| cos_delta_azimuth | 5.98883e-05 | 9.32471e-05 | 0.6422538 |
| depth_order_x_sin_delta_azimuth | 0.003638978 | 0.003875124 | 0.939061 |
| occlusion_order_x_sin_delta_azimuth | 0.0004027359 | 0.0004483157 | 0.898331 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0001494503 | 0.001149904 | 0.1299676 |
| target_elevation_rad | 0.0001494503 | 0.001149904 | 0.1299676 |
| touch_fraction | 0.001843511 | 0.001325335 | 1.390977 |

### Quartet 10, width 512, separation 293.83 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 6.358885e-05 | 9.453481e-05 | 0.6726501 |
| attention | 3.069772e-07 | 8.982905e-07 | 0.3417348 |
| attention_x_angular_separation | 9.181651e-09 | 1.350607e-06 | 0.006798166 |
| attention_x_cos_delta_azimuth | 1.841316e-07 | 1.696774e-07 | 1.085187 |
| attention_x_sin_delta_azimuth | 1.390673e-07 | 2.783737e-07 | 0.4995707 |
| attention_x_source_elevation | 1.230293e-06 | 4.916096e-07 | 2.50258 |
| attention_x_target_elevation | 8.659107e-07 | 3.319786e-07 | 2.608333 |
| attention_x_touch | 1.456663e-06 | 2.86682e-06 | 0.5081112 |
| cos_delta_azimuth | 6.318781e-05 | 7.00497e-05 | 0.9020426 |
| depth_order_x_sin_delta_azimuth | 0.00275674 | 0.003465659 | 0.7954446 |
| occlusion_order_x_sin_delta_azimuth | 0.0009007056 | 0.0005665508 | 1.589805 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0001368258 | 7.748097e-05 | 1.765928 |
| target_elevation_rad | 0.0001368258 | 7.748097e-05 | 1.765928 |
| touch_fraction | 0.0004085619 | 0.003976004 | 0.1027569 |

### Quartet 10, width 1024, separation 293.83 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 2.00925e-05 | 0.0001252688 | 0.1603951 |
| attention | 5.231308e-07 | 4.188397e-07 | 1.249 |
| attention_x_angular_separation | 3.614404e-07 | 4.443919e-07 | 0.8133371 |
| attention_x_cos_delta_azimuth | 2.077623e-07 | 8.822626e-07 | 0.235488 |
| attention_x_sin_delta_azimuth | 2.950139e-07 | 9.298656e-07 | 0.3172651 |
| attention_x_source_elevation | 4.802235e-08 | 3.739103e-06 | 0.01284328 |
| attention_x_target_elevation | 8.19159e-08 | 1.305391e-06 | 0.062752 |
| attention_x_touch | 3.405581e-07 | 4.303832e-06 | 0.07912904 |
| cos_delta_azimuth | 2.22288e-05 | 2.068978e-05 | 1.074386 |
| depth_order_x_sin_delta_azimuth | 0.001783135 | 0.003930244 | 0.4536957 |
| occlusion_order_x_sin_delta_azimuth | 0.001518778 | 0.00210695 | 0.720842 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 7.065305e-06 | 0.0007910422 | 0.008931641 |
| target_elevation_rad | 7.065305e-06 | 0.0007910422 | 0.008931641 |
| touch_fraction | 0.0002690529 | 0.003069196 | 0.08766234 |

### Quartet 11, width 512, separation 232.17 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 3.858227e-05 | 0.0001993914 | 0.1935001 |
| attention | 4.499999e-07 | 2.023764e-05 | 0.02223579 |
| attention_x_angular_separation | 7.688897e-07 | 9.256653e-06 | 0.08306347 |
| attention_x_cos_delta_azimuth | 1.864864e-07 | 1.653818e-05 | 0.01127611 |
| attention_x_sin_delta_azimuth | 5.280851e-07 | 1.626193e-07 | 3.247371 |
| attention_x_source_elevation | 4.425611e-06 | 9.70442e-06 | 0.4560407 |
| attention_x_target_elevation | 2.220261e-06 | 6.207608e-06 | 0.3576677 |
| attention_x_touch | 5.323689e-07 | 3.184466e-05 | 0.01671768 |
| cos_delta_azimuth | 8.570657e-06 | 3.671994e-05 | 0.2334061 |
| depth_order_x_sin_delta_azimuth | 0.0006053048 | 0.000558947 | 1.082938 |
| occlusion_order_x_sin_delta_azimuth | 0.00105255 | 0.0006889967 | 1.527656 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0004550544 | 0.001241205 | 0.3666231 |
| target_elevation_rad | 0.0004550544 | 0.001241205 | 0.3666231 |
| touch_fraction | 6.4772e-05 | 0.002805126 | 0.02309059 |

### Quartet 11, width 1024, separation 232.17 m

| Column | Phase mean squared | Same-layout between-place mean squared | Ratio |
|---|---:|---:|---:|
| angular_separation_rad | 2.8383e-05 | 0.0001564641 | 0.1814027 |
| attention | 5.021281e-07 | 1.032453e-05 | 0.04863447 |
| attention_x_angular_separation | 2.229648e-07 | 3.500499e-06 | 0.06369514 |
| attention_x_cos_delta_azimuth | 6.624478e-07 | 9.059264e-06 | 0.07312379 |
| attention_x_sin_delta_azimuth | 5.113183e-07 | 4.526065e-07 | 1.129719 |
| attention_x_source_elevation | 2.71343e-06 | 1.227281e-05 | 0.2210929 |
| attention_x_target_elevation | 1.393839e-06 | 6.33739e-06 | 0.219939 |
| attention_x_touch | 2.424226e-06 | 1.358626e-05 | 0.1784322 |
| cos_delta_azimuth | 1.234193e-06 | 7.229608e-05 | 0.01707137 |
| depth_order_x_sin_delta_azimuth | 0.0007583294 | 0.001533989 | 0.4943513 |
| occlusion_order_x_sin_delta_azimuth | 0.0006579618 | 0.0006735545 | 0.9768501 |
| sin_delta_azimuth | 0 | 0 | unavailable |
| source_elevation_rad | 0.0002709434 | 0.001907635 | 0.1420311 |
| target_elevation_rad | 0.0002709434 | 0.001907635 | 0.1420311 |
| touch_fraction | 0.0006975446 | 0.0008071588 | 0.8641975 |
