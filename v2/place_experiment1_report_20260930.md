# Experiment 1 reader output

## biel: variants (mean [min, max] over runs)

| variant | runs | arrangement share | arrangement ratio | content share | content ratio | invariance | position acc masked / prior (gap) | log-depth MAE masked / prior (gap) | retention band / logd / relational | recurrence relational / comp-only→rel / comp-512→rel | latent dict R² | mixture-only band / logd | cross-capture ratio | epochs | s/run | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention_reassigned | 2 | 0.00 [0.00, 0.00] n=2 | 0.42 | 0.00 [0.00, 0.00] n=2 | 0.42 | 0.0000004 | 0.997 / 0.880 (0.117 [0.095, 0.140] n=2) | 0.091 / 0.585 (-0.493 [-0.495, -0.492] n=2) | 0.963 / 0.822 / 0.802 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.185 | 0.169 / 0.438 | 1.395 [1.362, 1.426] caps 102 | 22.5 | 348 | 0.3 |
| composition_only | 6 | 0.00 [0.00, 0.00] n=6 | 0.00 | 0.00 [0.00, 0.00] n=6 | 0.00 | 0.0000033 | 0.978 / 0.978 (0.000 [0.000, 0.000] n=6) | 0.824 / 0.824 (0.000 [0.000, 0.000] n=6) | 0.858 / 0.776 / 0.683 | 0.933 [0.883, 0.960] n=6 / -0.001 / 0.243 | 0.384 | 0.079 / 0.451 | 1.389 [1.346, 1.435] caps 95 | 24.7 | 360 | 0.4 |
| full | 6 | 0.00 [0.00, 0.00] n=6 | 0.45 | 0.00 [0.00, 0.00] n=6 | 0.45 | 0.0000005 | 0.998 / 0.886 (0.112 [0.089, 0.134] n=6) | 0.092 / 0.492 (-0.400 [-0.482, -0.337] n=6) | 0.958 / 0.821 / 0.798 | 0.933 [0.883, 0.960] n=6 / -0.001 / 0.243 | 0.123 | 0.077 / 0.402 | 1.404 [1.369, 1.438] caps 95 | 25.0 | 324 | 0.3 |
| no_attention | 2 | 0.00 [0.00, 0.00] n=2 | 0.39 | 0.00 [0.00, 0.00] n=2 | 0.39 | 0.0000005 | 0.997 / 0.859 (0.138 [0.124, 0.152] n=2) | 0.092 / 0.598 (-0.506 [-0.551, -0.462] n=2) | 0.958 / 0.822 / 0.800 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.148 | 0.089 / 0.426 | 1.409 [1.376, 1.444] caps 102 | 24.0 | 243 | 0.3 |
| no_ranges | 2 | 0.00 [0.00, 0.00] n=2 | 0.45 | 0.00 [0.00, 0.00] n=2 | 0.45 | 0.0000004 | 0.998 / 0.895 (0.102 [0.096, 0.109] n=2) | 0.096 / 0.507 (-0.412 [-0.440, -0.383] n=2) | 0.952 / 0.824 / 0.788 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.140 | 0.080 / 0.411 | 1.388 [1.359, 1.417] caps 102 | 23.5 | 301 | 0.3 |
| ranges_1p5_20 | 2 | 0.00 [0.00, 0.00] n=2 | 0.42 | 0.00 [0.00, 0.00] n=2 | 0.42 | 0.0000004 | 0.997 / 0.920 (0.077 [0.056, 0.098] n=2) | 0.094 / 0.504 (-0.410 [-0.411, -0.409] n=2) | 0.959 / 0.823 / 0.796 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.109 | 0.073 / 0.377 | 1.389 [1.357, 1.419] caps 102 | 24.0 | 326 | 0.3 |
| ranges_3_45 | 2 | 0.00 [0.00, 0.00] n=2 | 0.43 | 0.00 [0.00, 0.00] n=2 | 0.43 | 0.0000005 | 0.997 / 0.892 (0.106 [0.077, 0.134] n=2) | 0.092 / 0.482 (-0.389 [-0.406, -0.373] n=2) | 0.955 / 0.829 / 0.791 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.134 | 0.114 / 0.428 | 1.391 [1.359, 1.421] caps 102 | 23.5 | 289 | 0.3 |
| relations_reassigned | 2 | 0.00 [0.00, 0.00] n=2 | 0.45 | 0.00 [0.00, 0.00] n=2 | 0.46 | 0.0000005 | 0.998 / 0.917 (0.081 [0.074, 0.088] n=2) | 0.096 / 0.606 (-0.509 [-0.531, -0.488] n=2) | 0.946 / 0.820 / 0.798 | 0.947 [0.934, 0.960] n=2 / -0.001 / 0.240 | 0.230 | 0.041 / 0.385 | 1.523 [1.486, 1.567] caps 102 | 23.5 | 319 | 0.3 |
| scrambled_train | 6 | 0.00 [0.00, 0.00] n=6 | 0.12 | 0.00 [0.00, 0.00] n=6 | 0.12 | 0.0000016 | 0.425 / 0.015 (0.409 [0.401, 0.416] n=6) | 0.132 / 1.145 (-1.013 [-1.371, -0.865] n=6) | 0.946 / 0.841 / 0.779 | 0.933 [0.883, 0.960] n=6 / -0.001 / 0.243 | 0.306 | 0.175 / 0.484 | 1.270 [1.242, 1.298] caps 95 | 25.0 | 332 | 0.4 |

compression (full): rank 8: variance 0.642, log-depth retention 0.715; rank 16: variance 0.828, log-depth retention 0.744; rank 32: variance 0.962, log-depth retention 0.787

validation rows per fold (full): 7520 after excluding 45 with a same-sequence training neighbour within 15 m (Amendment 1)

### biel: provider hold-out (full model trained without the provider, tested on it)

| provider | n train | n test | arrangement share | pos gap | log-depth gap | retention band / logd / relational |
|---|---|---|---|---|---|---|
| apple | 23041 | 14783 | 0.00 | 0.107 | -0.513 | 0.946 / 0.771 / 0.759 |
| google | 28404 | 9420 | 0.00 | 0.075 | -0.289 | 0.934 / 0.784 / 0.736 |
| mapillary_expansion | 29834 | 7990 | 0.00 | 0.102 | -0.481 | 0.950 / 0.798 / 0.785 |

## zurich: variants (mean [min, max] over runs)

| variant | runs | arrangement share | arrangement ratio | content share | content ratio | invariance | position acc masked / prior (gap) | log-depth MAE masked / prior (gap) | retention band / logd / relational | recurrence relational / comp-only→rel / comp-512→rel | latent dict R² | mixture-only band / logd | cross-capture ratio | epochs | s/run | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| composition_only | 2 | 0.00 [0.00, 0.00] n=2 | 0.00 | 0.00 [0.00, 0.00] n=2 | 0.00 | 0.0000023 | 0.733 / 0.733 (0.000 [0.000, 0.000] n=2) | 1.148 / 1.148 (0.000 [0.000, 0.000] n=2) | 0.828 / 0.794 / 0.678 | 0.954 [0.951, 0.958] n=2 / -0.002 / 0.318 | 0.405 | 0.048 / 0.438 | 1.349 [1.339, 1.360] caps 1187 | 20.0 | 1529 | 0.6 |
| full | 2 | 0.00 [0.00, 0.00] n=2 | 0.46 | 0.00 [0.00, 0.00] n=2 | 0.46 | 0.0000002 | 0.999 / 0.900 (0.098 [0.096, 0.100] n=2) | 0.083 / 0.379 (-0.297 [-0.300, -0.294] n=2) | 0.952 / 0.822 / 0.815 | 0.954 [0.951, 0.958] n=2 / -0.002 / 0.318 | -0.009 | -0.002 / 0.355 | 1.461 [1.449, 1.472] caps 1187 | 20.0 | 1381 | 0.5 |
| scrambled_train | 2 | 0.00 [0.00, 0.00] n=2 | 0.12 | 0.00 [0.00, 0.00] n=2 | 0.12 | 0.0000010 | 0.502 / 0.017 (0.485 [0.484, 0.486] n=2) | 0.125 / 0.801 (-0.676 [-0.745, -0.607] n=2) | 0.922 / 0.846 / 0.776 | 0.954 [0.951, 0.958] n=2 / -0.002 / 0.318 | 0.222 | 0.111 / 0.444 | 1.325 [1.315, 1.335] caps 1187 | 19.5 | 1376 | 0.6 |

compression (full): rank 8: variance 0.581, log-depth retention 0.743; rank 16: variance 0.770, log-depth retention 0.771; rank 32: variance 0.934, log-depth retention 0.796

validation rows per fold (full): 39848 after excluding 1288 with a same-sequence training neighbour within 15 m (Amendment 1)

## transfer zurich_from_biel: source-trained models applied unchanged (target folds)

| variant | runs | arrangement share | pos gap | log-depth gap | retention band / logd / relational | frozen relational dict R² | frozen latent dict R² |
|---|---|---|---|---|---|---|---|
| composition_only | 6 | 0.00 [0.00, 0.00] n=6 | 0.000 [0.000, 0.000] n=6 | 0.000 [0.000, 0.000] n=6 | 0.823 / 0.785 / 0.669 | 0.910 | 0.270 |
| full | 6 | 0.00 [0.00, 0.00] n=6 | 0.131 [0.107, 0.157] n=6 | -0.421 [-0.457, -0.391] n=6 | 0.950 / 0.830 / 0.795 | 0.910 | -0.220 |

## transfer biel_from_zurich: source-trained models applied unchanged (target folds)

| variant | runs | arrangement share | pos gap | log-depth gap | retention band / logd / relational | frozen relational dict R² | frozen latent dict R² |
|---|---|---|---|---|---|---|---|
| composition_only | 2 | 0.00 [0.00, 0.00] n=2 | 0.000 [0.000, 0.000] n=2 | 0.000 [0.000, 0.000] n=2 | 0.818 / 0.736 / 0.646 | 0.944 | 0.323 |
| full | 2 | 0.00 [0.00, 0.00] n=2 | 0.121 [0.100, 0.142] n=2 | -0.360 [-0.376, -0.344] n=2 | 0.960 / 0.804 / 0.799 | 0.944 | -0.180 |

## Registered reading rules applied

| test | rule | verdict | evidence |
|---|---|---|---|
| arrangement sensitivity | share of scenes whose code moves beyond the inter-scene median under the content–geometry swap > 0.5 for the full model, at both cities; composition-only control reported beside it | **not met** | `{"biel": {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 6}, "zurich": {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 2}}` |
| content sensitivity | same share under the content swap > 0.5 | **not met** | `{"biel": {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 6}, "zurich": {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 2}}` |
| invariance | max change under token-slot permutation < 1e-6 | **met** | `{"biel": 4.76837158203125e-07, "zurich": 2.384185791015625e-07}` |
| observed vs typical | masked minus prior: position accuracy gap > 0 and log-depth error gap < 0 across all runs | **met** | `{"biel": {"pos": {"mean": 0.11186544100443523, "min": 0.08931875228881836, "max": 0.13361912965774536, "n": 6}, "logd": {"mean": -0.3998515096803506, "min": -0.4818400889635086, "max": -0.33705923706293106, "n": 6}}, "zurich": {"pos": {"mean": 0.09832993149757385, "min": 0.09643840789794922, "max": 0.10022145509719849, "n": 2}, "logd": {"mean": -0.29686030372977257, "min": -0.2999119907617569, "max": -0.29380861669778824, "n": 2}}}` |
| local retention | curves; the pattern-mixture-only code must lose a stated share; the full code must not fall below the eight-part features where the instrument receipt is given | **reported** | `{"biel": {"full": {"band": {"mean": 0.9580605911711851, "min": 0.9570181146264076, "max": 0.9590756297111511, "n": 6}, "logd": {"mean": 0.8211168001095454, "min": 0.8144468665122986, "max": 0.8340632170438766, "n": 6}, "relational": {"mean": 0.7982245335976282, "min": 0.7928387820720673, "max": 0.8051937222480774, "n": 6}}, "mixture_only": {"band": {"mean": 0.07733546694119771, "min": 0.050368547439575195, "max": 0.10830056667327881, "n": 6}, "logd": {"mean": 0.4022114376227061, "min": 0.3742140531539917, "max": 0.4427277445793152, "n": 6}}, "residual_only": {"band": {"mean": 0.275803973277409` |
| recurrence | relational-dictionary held-out R² minus the composition-only code's reconstruction of the same relational summary > 0 across all runs | **met** | `{"biel": {"relational": {"mean": 0.9325585427383581, "min": 0.8830238953232765, "max": 0.960475143045187, "n": 6}, "composition_only_relational": {"mean": -0.0012830495834350586, "min": -0.004872560501098633, "max": -0.0002962350845336914, "n": 6}, "composition_512_relational": {"mean": 0.24303282300631204, "min": 0.22001993656158447, "max": 0.25985050201416016, "n": 6}}, "zurich": {"relational": {"mean": 0.9540888126939535, "min": 0.9505524560809135, "max": 0.9576251693069935, "n": 2}, "composition_only_relational": {"mean": -0.0020195841789245605, "min": -0.0028284788131713867, "max": -0.001` |
| cross-city transfer | frozen full model on the target city: position gap and retention above the target-trained composition-only baseline across the shared folds | **met** | `{"zurich_from_biel": {"pos_gap_frozen": {"mean": 0.1311741272608439, "min": 0.10656732320785522, "max": 0.1568816900253296, "n": 6}, "pos_gap_target_composition_only": {"mean": 0.0, "min": 0.0, "max": 0.0, "n": 2}, "retention_band_frozen": {"mean": 0.9497248015056053, "min": 0.9376473762094975, "max": 0.9558750987052917, "n": 6}, "retention_band_target_composition_only": {"mean": 0.8278426602482796, "min": 0.8206556886434555, "max": 0.8350296318531036, "n": 2}, "retention_relational_frozen": {"mean": 0.7945843537648519, "min": 0.7746968269348145, "max": 0.8081727623939514, "n": 6}, "retention_` |
| cross-capture persistence | ratio with interval where >= 20 sequences support it; no invariance requirement | **reported** | `{"biel": {"ratio": {"mean": 1.4035047662180726, "min": 1.3785895533079418, "max": 1.4269255617358425, "n": 6}, "ci_lo": {"mean": 1.3693644065472628, "min": 1.3465633722532666, "max": 1.3926679984745647, "n": 6}, "ci_hi": {"mean": 1.438169918334368, "min": 1.4037519889878556, "max": 1.4597548777962703, "n": 6}, "captures": {"mean": 95.0, "min": 75.0, "max": 118.0, "n": 6}}, "zurich": {"ratio": {"mean": 1.4609203756986155, "min": 1.4239545848048496, "max": 1.4978861665923813, "n": 2}, "ci_lo": {"mean": 1.4487589086622374, "min": 1.4122941149095372, "max": 1.4852237024149377, "n": 2}, "ci_hi": {"` |
| negative controls | scrambled-training and reassignment variants: arrangement share, position gap and relation losses collapse toward the null band | **reported** | `{"biel/composition_only": {"arr_share": 0.0, "gap_pos": 0.0, "gap_logd": 0.0, "best_val": 3.4829180915694464}, "biel/scrambled_train": {"arr_share": 0.0, "gap_pos": 0.40931991192822653, "gap_logd": -1.0125757331649463, "best_val": 3.1469593217630485}, "biel/relations_reassigned": {"arr_share": 0.0, "gap_pos": 0.08074390888214111, "gap_logd": -0.5093986354768276, "best_val": 2.4762922463653068}, "biel/attention_reassigned": {"arr_share": 0.0, "gap_pos": 0.11748132109642029, "gap_logd": -0.4934874400496483, "best_val": 1.4833876298447148}, "zurich/composition_only": {"arr_share": 0.0, "gap_pos":` |
| compression | retention at ranks 8 / 16 / 32 reported as curves | **reported** | `{"biel": {"8": {"var": 0.6419455806414286, "logd": 0.7151949455340704}, "16": {"var": 0.8280880252520243, "logd": 0.7441807314753532}, "32": {"var": 0.9616199632485708, "logd": 0.787090577185154}}, "zurich": {"8": {"var": 0.5806530714035034, "logd": 0.7430189400911331}, "16": {"var": 0.7696764767169952, "logd": 0.770955964922905}, "32": {"var": 0.9337138831615448, "logd": 0.7958809435367584}}}` |