# Experiment 2 reader output (exp2_biel_U8E8_20260930)

## main

partition: test 7425 rows scored (33 buffered), blocks {'train': 436, 'val': 107, 'test': 134}; test vs fit: shared identities 0, shared pixel hashes 0, sequences on both sides 80, frames within 15 m 33

invariance (32 test scenes): renumbering identical True, row reorder identical True; dictionary certification pass True (nmf_shares_scale1 1.000, nmf_shares_scale100 1.000, pca_signed 1.000, sparse_signed 0.999)
depth baselines: cell_mean: deviation R² 0.000 [0.000, 0.000], scale-free 0.442 [0.412, 0.473], ordering 0.798, MAE metric 0.536; image_median: deviation R² -0.033 [-0.100, 0.032], scale-free -0.033 [-0.100, 0.032], ordering 0.000, MAE metric 0.554
relation probes from features: content: depth 0.753 (majority 0.378, n 228444), occlusion 0.604 (majority 0.843, n 146384), touch 0.640 (majority 0.603, n 412044); geometry: depth 0.886 (majority 0.378, n 228444), occlusion 0.635 (majority 0.843, n 146384), touch 0.572 (majority 0.603, n 412044)
positional audit (cell index from the visual features, chance 0.016): aligned_linear 0.914, atoms_linear 0.713, aligned_after_linear_removal_linear 0.521, aligned_after_linear_removal_mlp 0.664, aligned_mlp 0.972

| condition | withheld position acc | depth deviation R² heads | depth deviation R² image code | scale-free R² code | ordering heads | MAE metric heads | relation probes (depth / occlusion / touch bal. acc) | arrangement / content / geometry replacement (over inter-scene median) | within-sequence ratio | epochs | best inner-val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| attention_reassigned | 0.998 | 0.968 [0.966, 0.970] | 0.742 [0.732, 0.755] | 0.704 [0.689, 0.721] | 0.934 [0.931, 0.936] | 0.093 [0.090, 0.096] | 0.885 / 0.746 / 0.872 | 0.41 / 0.81 / 0.53 | 1.473 | 25 | 1.532 |
| content_nuisance | 0.996 | 0.909 [0.902, 0.916] | 0.698 [0.685, 0.712] | 0.690 [0.673, 0.707] | 0.915 [0.912, 0.919] | 0.170 [0.165, 0.176] | 0.851 / 0.722 / 0.871 | 0.00 / 0.98 / 0.00 | 1.412 | None | — |
| content_only | 0.997 | 0.876 [0.864, 0.888] | 0.706 [0.694, 0.722] | 0.706 [0.693, 0.722] | 0.914 [0.910, 0.917] | 0.199 [0.191, 0.207] | 0.851 / 0.721 / 0.873 | 0.00 / 1.00 / 0.00 | 1.413 | None | — |
| full | 0.997 | 0.969 [0.967, 0.970] | 0.740 [0.731, 0.751] | 0.705 [0.693, 0.720] | 0.934 [0.931, 0.937] | 0.086 [0.083, 0.088] | 0.883 / 0.740 / 0.872 | 0.41 / 0.82 / 0.50 | 1.431 | None | — |
| geometry_only | 0.449 | 0.927 [0.923, 0.932] | 0.804 [0.796, 0.812] | 0.789 [0.779, 0.801] | 0.919 [0.916, 0.921] | 0.114 [0.110, 0.117] | 0.878 / 0.729 / 0.867 | 0.00 / 0.00 / 0.94 | 1.331 | None | — |
| nuisance_only | 0.046 | 0.362 [0.309, 0.420] | 0.590 [0.569, 0.614] | 0.641 [0.621, 0.662] | 0.283 [0.270, 0.298] | 0.558 [0.549, 0.566] | 0.593 / 0.516 / 0.723 | 0.00 / 0.00 / 0.80 | 1.559 | 25 | 7.583 |
| relations_reassigned | 0.998 | 0.963 [0.961, 0.965] | 0.743 [0.732, 0.756] | 0.713 [0.700, 0.728] | 0.930 [0.927, 0.933] | 0.109 [0.106, 0.111] | 0.863 / 0.707 / 0.842 | 0.44 / 0.83 / 0.47 | 1.612 | 25 | 2.509 |
| scrambled_train | 0.421 | 0.927 [0.923, 0.931] | 0.785 [0.775, 0.795] | 0.771 [0.760, 0.783] | 0.917 [0.914, 0.920] | 0.116 [0.112, 0.119] | 0.876 / 0.729 / 0.867 | 0.12 / 0.54 / 0.74 | 1.354 | 25 | 3.227 |
| untrained | 0.020 | -2.800 [-3.012, -2.586] | 0.638 [0.623, 0.655] | 0.615 [0.597, 0.635] | 0.478 [0.474, 0.481] | 1.154 [1.125, 1.185] | 0.775 / 0.632 / 0.765 | 0.02 / 0.08 / 0.32 | 1.133 | 0 | — |

matched-exposure head refit (frozen encoders, heads on every inner-train cell):

| condition | withheld position acc | depth deviation R² heads | ordering | MAE metric |
|---|---|---|---|---|
| attention_reassigned | 0.998 | 0.971 [0.969, 0.973] | 0.934 [0.931, 0.937] | 0.081 [0.079, 0.084] |
| content_nuisance | 0.997 | 0.915 [0.908, 0.922] | 0.916 [0.913, 0.919] | 0.159 [0.154, 0.164] |
| content_only | 0.997 | 0.906 [0.896, 0.914] | 0.915 [0.912, 0.919] | 0.167 [0.160, 0.174] |
| full | 0.998 | 0.973 [0.971, 0.974] | 0.935 [0.932, 0.937] | 0.080 [0.078, 0.082] |
| geometry_only | 0.462 | 0.934 [0.930, 0.938] | 0.921 [0.918, 0.924] | 0.105 [0.101, 0.108] |
| nuisance_only | 0.046 | 0.363 [0.310, 0.420] | 0.283 [0.270, 0.297] | 0.557 [0.548, 0.565] |
| relations_reassigned | 0.998 | 0.971 [0.969, 0.973] | 0.931 [0.928, 0.933] | 0.084 [0.081, 0.086] |
| scrambled_train | 0.451 | 0.932 [0.928, 0.936] | 0.917 [0.914, 0.920] | 0.110 [0.106, 0.113] |
| untrained | 0.126 | 0.008 [-0.023, 0.043] | 0.681 [0.676, 0.686] | 0.529 [0.520, 0.538] |

dictionaries on the full code (penalty chosen on inner validation): pca: K=8 R² 0.605 (mixture-only depth R² 0.596, residual-only 0.175), K=16 R² 0.810 (mixture-only depth R² 0.627, residual-only 0.133), K=32 R² 0.955 (mixture-only depth R² 0.689, residual-only 0.064); sparse: K=8 R² 0.600 (mixture-only depth R² 0.595, residual-only 0.555), K=16 R² 0.804 (mixture-only depth R² 0.624, residual-only 0.533), K=32 R² 0.950 (mixture-only depth R² 0.688, residual-only 0.511)

pair-latent pattern stability across training halves (matched cosine vs null): pca 0.844 vs null 0.118 (max 0.130), sparse 0.838 vs null 0.118 (max 0.130)

descriptor compression (experiment-1 relational summary, a property of the descriptor): K=8 R² 0.620, K=16 R² 0.777

| reading rule | verdict | evidence |
|---|---|---|
| Q1 observed arrangement beyond the trained prior (depth, heads; exposure-confounded, see refit) | **favourable** | `{"mae_full_minus_prior": {"estimate": -0.0842256939719897, "ci95": [-0.08899008625477835, -0.08024652410761982], "groups": 133, "n": 7398, "dropped_missing": 27}, "depth_r2_heads_full_minus_prior": {"estimate": 0.05962068480484117, "ci95": [0.0540307216529773, 0.06601097670626538], "groups": 134}}` |
| Q1 image-code depth deviation, full minus prior (exposure-neutral) | **favourable** | `{"estimate": 0.04186748175075894, "ci95": [0.03640533630473473, 0.047431477974724676], "groups": 134}` |
| Q4 arrangement reassignment, full minus prior | **above** | `{"estimate": 0.4124212574958801, "ci95": [0.4075973244165938, 0.41728308217446636], "groups": 134, "n": 7425, "dropped_missing": 0}` |
| Q4 content replacement, full minus prior | **not above** | `{"estimate": -0.1625556087574172, "ci95": [-0.1695009134944371, -0.15555914311845356], "groups": 134, "n": 7425, "dropped_missing": 0}` |
| Q4 geometry replacement, full minus prior | **above** | `{"estimate": 0.5310383626888898, "ci95": [0.5230222369489587, 0.5395325423838729], "groups": 134, "n": 7425, "dropped_missing": 0}` |
| untrained encoder, arrangement reassignment full minus untrained | **above** | `{"estimate": 0.39593214531774046, "ci95": [0.3915951489627218, 0.40048939793508065], "groups": 134, "n": 7425, "dropped_missing": 0}` |
| Q1 arrangement margin: full minus geometry-only (matched-exposure heads; the bound of the arrangement claim) | **favourable** | `{"estimate": 0.03833968900069451, "ci95": [0.03559384808557817, 0.041167921996371974], "groups": 134}` |
| Q1 arrangement margin: full minus content-scrambled training (matched-exposure heads) | **favourable** | `{"estimate": 0.04057513714163263, "ci95": [0.03789936804122495, 0.04317470773670314], "groups": 134}` |
| Q1 matched-exposure heads: depth deviation R², full minus prior | **favourable** | `{"estimate": 0.057424548948667, "ci95": [0.05195703886442188, 0.06352903283858823], "groups": 134}` |
| Q7 independent-capture persistence | **unsupported (within-sequence smoothness reported instead)** | `"unsupported: no independently verified corresponding views in this generation"` |

## holdout_apple

partition: test 14783 rows scored (0 buffered), blocks {'train': 532, 'val': 131, 'test': 463}; test vs fit: shared identities 0, shared pixel hashes 0, sequences on both sides 0, frames within 15 m 0

invariance (32 test scenes): renumbering identical True, row reorder identical True; dictionary certification pass True (nmf_shares_scale1 1.000, nmf_shares_scale100 1.000, pca_signed 1.000, sparse_signed 0.999)
depth baselines: cell_mean: deviation R² 0.000 [0.000, 0.000], scale-free 0.525 [0.511, 0.539], ordering 0.768, MAE metric 0.638; image_median: deviation R² 0.282 [0.266, 0.296], scale-free 0.282 [0.266, 0.296], ordering 0.000, MAE metric 0.490
relation probes from features: content: depth 0.721 (majority 0.342, n 464610), occlusion 0.585 (majority 0.871, n 295244), touch 0.636 (majority 0.599, n 823204); geometry: depth 0.872 (majority 0.342, n 464610), occlusion 0.594 (majority 0.871, n 295244), touch 0.563 (majority 0.599, n 823204)

| condition | withheld position acc | depth deviation R² heads | depth deviation R² image code | scale-free R² code | ordering heads | MAE metric heads | relation probes (depth / occlusion / touch bal. acc) | arrangement / content / geometry replacement (over inter-scene median) | within-sequence ratio | epochs | best inner-val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| content_nuisance | 0.958 | 0.829 [0.822, 0.837] | 0.685 [0.678, 0.693] | 0.733 [0.725, 0.741] | 0.898 [0.896, 0.900] | 0.274 [0.269, 0.280] | 0.828 / 0.687 / 0.867 | 0.00 / 0.99 / 0.00 | unsupported | 25 | 3.499 |
| full | 0.986 | 0.966 [0.965, 0.967] | 0.743 [0.738, 0.748] | 0.711 [0.704, 0.719] | 0.911 [0.909, 0.912] | 0.107 [0.106, 0.108] | 0.865 / 0.709 / 0.871 | 0.40 / 0.80 / 0.55 | unsupported | 25 | 1.346 |

matched-exposure head refit (frozen encoders, heads on every inner-train cell):

| condition | withheld position acc | depth deviation R² heads | ordering | MAE metric |
|---|---|---|---|---|
| content_nuisance | 0.973 | 0.896 [0.893, 0.900] | 0.898 [0.897, 0.900] | 0.206 [0.203, 0.210] |
| full | 0.993 | 0.967 [0.966, 0.968] | 0.917 [0.915, 0.918] | 0.111 [0.110, 0.112] |

dictionaries on the full code (penalty chosen on inner validation): pca: K=8 R² 0.469 (mixture-only depth R² 0.463, residual-only 0.292), K=16 R² 0.670 (mixture-only depth R² 0.582, residual-only 0.239), K=32 R² 0.940 (mixture-only depth R² 0.705, residual-only 0.068); sparse: K=8 R² 0.468 (mixture-only depth R² 0.461, residual-only 0.598), K=16 R² 0.665 (mixture-only depth R² 0.569, residual-only 0.594), K=32 R² 0.934 (mixture-only depth R² 0.703, residual-only 0.548)

pair-latent pattern stability across training halves (matched cosine vs null): pca 0.829 vs null 0.118 (max 0.130), sparse 0.828 vs null 0.118 (max 0.130)

descriptor compression (experiment-1 relational summary, a property of the descriptor): K=8 R² 0.613, K=16 R² 0.794

| reading rule | verdict | evidence |
|---|---|---|
| Q1 observed arrangement beyond the trained prior (depth, heads; exposure-confounded, see refit) | **favourable** | `{"mae_full_minus_prior": {"estimate": -0.1671775207945631, "ci95": [-0.1731192057817946, -0.1615057011917025], "groups": 463, "n": 14779, "dropped_missing": 4}, "depth_r2_heads_full_minus_prior": {"estimate": 0.13648958014529833, "ci95": [0.12920238812964127, 0.1439824252416236], "groups": 463}}` |
| Q1 image-code depth deviation, full minus prior (exposure-neutral) | **favourable** | `{"estimate": 0.05783927210845197, "ci95": [0.05328130664592526, 0.06270168152123347], "groups": 463}` |
| Q4 arrangement reassignment, full minus prior | **above** | `{"estimate": 0.39984252115999225, "ci95": [0.3975661646191107, 0.4017986919398779], "groups": 463, "n": 14783, "dropped_missing": 0}` |
| Q4 content replacement, full minus prior | **not above** | `{"estimate": -0.1906712906295147, "ci95": [-0.19473738172217528, -0.18673979619301542], "groups": 463, "n": 14783, "dropped_missing": 0}` |
| Q4 geometry replacement, full minus prior | **above** | `{"estimate": 0.5981750280102966, "ci95": [0.5924789593813891, 0.604947491444724], "groups": 463, "n": 14783, "dropped_missing": 0}` |
| Q1 matched-exposure heads: depth deviation R², full minus prior | **favourable** | `{"estimate": 0.07074215591671829, "ci95": [0.06789811947966916, 0.07374749807144505], "groups": 463}` |
| Q7 independent-capture persistence | **unsupported (within-sequence smoothness reported instead)** | `"unsupported"` |

## holdout_google

partition: test 9420 rows scored (0 buffered), blocks {'train': 493, 'val': 122, 'test': 557}; test vs fit: shared identities 0, shared pixel hashes 0, sequences on both sides 0, frames within 15 m 0

invariance (32 test scenes): renumbering identical True, row reorder identical True; dictionary certification pass True (nmf_shares_scale1 1.000, nmf_shares_scale100 1.000, pca_signed 1.000, sparse_signed 0.999)
depth baselines: cell_mean: deviation R² 0.000 [0.000, 0.000], scale-free 0.564 [0.544, 0.586], ordering 0.815, MAE metric 0.694; image_median: deviation R² 0.153 [0.116, 0.194], scale-free 0.153 [0.116, 0.194], ordering 0.000, MAE metric 0.550
relation probes from features: content: depth 0.761 (majority 0.379, n 297654), occlusion 0.574 (majority 0.850, n 189828), touch 0.626 (majority 0.594, n 520834); geometry: depth 0.883 (majority 0.379, n 297654), occlusion 0.617 (majority 0.850, n 189828), touch 0.582 (majority 0.594, n 520834)

| condition | withheld position acc | depth deviation R² heads | depth deviation R² image code | scale-free R² code | ordering heads | MAE metric heads | relation probes (depth / occlusion / touch bal. acc) | arrangement / content / geometry replacement (over inter-scene median) | within-sequence ratio | epochs | best inner-val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| content_nuisance | 0.984 | -0.459 [-0.525, -0.386] | 0.631 [0.621, 0.641] | 0.722 [0.710, 0.735] | 0.901 [0.899, 0.903] | 0.916 [0.899, 0.931] | 0.844 / 0.696 / 0.870 | 0.00 / 1.09 / 0.00 | unsupported | 25 | 3.504 |
| full | 0.996 | 0.973 [0.971, 0.974] | 0.797 [0.790, 0.804] | 0.766 [0.757, 0.776] | 0.925 [0.923, 0.926] | 0.094 [0.093, 0.094] | 0.884 / 0.727 / 0.868 | 0.43 / 0.85 / 0.49 | unsupported | 25 | 1.291 |

matched-exposure head refit (frozen encoders, heads on every inner-train cell):

| condition | withheld position acc | depth deviation R² heads | ordering | MAE metric |
|---|---|---|---|---|
| content_nuisance | 0.993 | 0.812 [0.806, 0.818] | 0.897 [0.895, 0.899] | 0.308 [0.303, 0.312] |
| full | 0.997 | 0.974 [0.973, 0.975] | 0.925 [0.924, 0.927] | 0.091 [0.090, 0.092] |

dictionaries on the full code (penalty chosen on inner validation): pca: K=8 R² 0.410 (mixture-only depth R² 0.630, residual-only 0.238), K=16 R² 0.680 (mixture-only depth R² 0.667, residual-only 0.156), K=32 R² 0.922 (mixture-only depth R² 0.762, residual-only -0.047); sparse: K=8 R² 0.417 (mixture-only depth R² 0.628, residual-only 0.647), K=16 R² 0.679 (mixture-only depth R² 0.663, residual-only 0.615), K=32 R² 0.918 (mixture-only depth R² 0.761, residual-only 0.543)

pair-latent pattern stability across training halves (matched cosine vs null): pca 0.839 vs null 0.118 (max 0.130), sparse 0.843 vs null 0.118 (max 0.130)

descriptor compression (experiment-1 relational summary, a property of the descriptor): K=8 R² 0.532, K=16 R² 0.737

| reading rule | verdict | evidence |
|---|---|---|
| Q1 observed arrangement beyond the trained prior (depth, heads; exposure-confounded, see refit) | **favourable** | `{"mae_full_minus_prior": {"estimate": -0.8223203819534204, "ci95": [-0.8374125811185582, -0.8050211302033944], "groups": 557, "n": 9420, "dropped_missing": 0}, "depth_r2_heads_full_minus_prior": {"estimate": 1.4311955124596842, "ci95": [1.3589632875768085, 1.497222776234495], "groups": 557}}` |
| Q1 image-code depth deviation, full minus prior (exposure-neutral) | **favourable** | `{"estimate": 0.16648861868705744, "ci95": [0.16000877582555575, 0.17418033581896034], "groups": 557}` |
| Q4 arrangement reassignment, full minus prior | **above** | `{"estimate": 0.43249872926535626, "ci95": [0.43047875563750676, 0.434600143642292], "groups": 557, "n": 9420, "dropped_missing": 0}` |
| Q4 content replacement, full minus prior | **not above** | `{"estimate": -0.24690393931103866, "ci95": [-0.2551355093937208, -0.23771588736708], "groups": 557, "n": 9420, "dropped_missing": 0}` |
| Q4 geometry replacement, full minus prior | **above** | `{"estimate": 0.5270781863227708, "ci95": [0.5208919579283061, 0.5335207029135525], "groups": 557, "n": 9420, "dropped_missing": 0}` |
| Q1 matched-exposure heads: depth deviation R², full minus prior | **favourable** | `{"estimate": 0.1618592607334146, "ci95": [0.15606875285388788, 0.1674945429873977], "groups": 557}` |
| Q7 independent-capture persistence | **unsupported (within-sequence smoothness reported instead)** | `"unsupported"` |

## holdout_mapillary_expansion

partition: test 6529 rows scored (1455 buffered), blocks {'train': 539, 'val': 133, 'test': 263}; test vs fit: shared identities 0, shared pixel hashes 0, sequences on both sides 138, frames within 15 m 1454

invariance (32 test scenes): renumbering identical True, row reorder identical True; dictionary certification pass True (nmf_shares_scale1 1.000, nmf_shares_scale100 1.000, pca_signed 1.000, sparse_signed 0.999)
depth baselines: cell_mean: deviation R² 0.000 [0.000, 0.000], scale-free 0.340 [0.297, 0.378], ordering 0.808, MAE metric 0.522; image_median: deviation R² -0.244 [-0.335, -0.169], scale-free -0.244 [-0.335, -0.169], ordering 0.000, MAE metric 0.598
relation probes from features: content: depth 0.730 (majority 0.418, n 185596), occlusion 0.598 (majority 0.788, n 121424), touch 0.636 (majority 0.610, n 361862); geometry: depth 0.879 (majority 0.418, n 185596), occlusion 0.640 (majority 0.788, n 121424), touch 0.575 (majority 0.610, n 361862)

| condition | withheld position acc | depth deviation R² heads | depth deviation R² image code | scale-free R² code | ordering heads | MAE metric heads | relation probes (depth / occlusion / touch bal. acc) | arrangement / content / geometry replacement (over inter-scene median) | within-sequence ratio | epochs | best inner-val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| content_nuisance | 0.971 | 0.881 [0.871, 0.891] | 0.655 [0.640, 0.671] | 0.655 [0.637, 0.671] | 0.930 [0.927, 0.933] | 0.192 [0.185, 0.199] | 0.832 / 0.707 / 0.867 | 0.00 / 0.97 / 0.00 | 1.210 | 25 | 3.540 |
| full | 0.993 | 0.964 [0.961, 0.966] | 0.681 [0.669, 0.693] | 0.656 [0.638, 0.674] | 0.945 [0.943, 0.947] | 0.105 [0.102, 0.108] | 0.866 / 0.734 / 0.865 | 0.48 / 0.80 / 0.52 | 1.288 | 25 | 1.279 |

matched-exposure head refit (frozen encoders, heads on every inner-train cell):

| condition | withheld position acc | depth deviation R² heads | ordering | MAE metric |
|---|---|---|---|---|
| content_nuisance | 0.987 | 0.898 [0.888, 0.908] | 0.929 [0.926, 0.932] | 0.172 [0.165, 0.177] |
| full | 0.995 | 0.970 [0.968, 0.972] | 0.947 [0.945, 0.950] | 0.088 [0.085, 0.091] |

dictionaries on the full code (penalty chosen on inner validation): pca: K=8 R² 0.403 (mixture-only depth R² 0.512, residual-only 0.258), K=16 R² 0.740 (mixture-only depth R² 0.553, residual-only 0.206), K=32 R² 0.935 (mixture-only depth R² 0.632, residual-only 0.091); sparse: K=8 R² 0.299 (mixture-only depth R² 0.457, residual-only 0.559), K=16 R² 0.598 (mixture-only depth R² 0.539, residual-only 0.534), K=32 R² 0.905 (mixture-only depth R² 0.630, residual-only 0.480)

pair-latent pattern stability across training halves (matched cosine vs null): pca 0.880 vs null 0.118 (max 0.130), sparse 0.882 vs null 0.118 (max 0.130)

descriptor compression (experiment-1 relational summary, a property of the descriptor): K=8 R² 0.569, K=16 R² 0.735

| reading rule | verdict | evidence |
|---|---|---|
| Q1 observed arrangement beyond the trained prior (depth, heads; exposure-confounded, see refit) | **favourable** | `{"mae_full_minus_prior": {"estimate": -0.08673149611805149, "ci95": [-0.09266875354525131, -0.08049686850909668], "groups": 260, "n": 6507, "dropped_missing": 22}, "depth_r2_heads_full_minus_prior": {"estimate": 0.08246129079519293, "ci95": [0.07377596876135771, 0.09263370277339035], "groups": 260}}` |
| Q1 image-code depth deviation, full minus prior (exposure-neutral) | **favourable** | `{"estimate": 0.02555464681432862, "ci95": [0.01470663351561351, 0.03624435302080132], "groups": 260}` |
| Q4 arrangement reassignment, full minus prior | **above** | `{"estimate": 0.48809891215901147, "ci95": [0.4850226310026708, 0.4918147761964949], "groups": 260, "n": 6529, "dropped_missing": 0}` |
| Q4 content replacement, full minus prior | **not above** | `{"estimate": -0.19489487467014438, "ci95": [-0.20465178347061982, -0.18743821223254706], "groups": 260, "n": 6529, "dropped_missing": 0}` |
| Q4 geometry replacement, full minus prior | **above** | `{"estimate": 0.5433296523902661, "ci95": [0.534877983333738, 0.5523240943384239], "groups": 260, "n": 6529, "dropped_missing": 0}` |
| Q1 matched-exposure heads: depth deviation R², full minus prior | **favourable** | `{"estimate": 0.07150058566194417, "ci95": [0.06202710451564879, 0.08124163252891285], "groups": 260}` |
| Q7 independent-capture persistence | **unsupported (within-sequence smoothness reported instead)** | `"unsupported: no independently verified corresponding views in this generation"` |
