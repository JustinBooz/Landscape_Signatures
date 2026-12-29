# Step 5: native geographic prediction, 29 December 2026

**Status: numerical comparison COMPLETE at conditional scope; supplementary geographic baseline only.** The [30 December construct review](task5_construct_relevance_20261230.md) identifies the mismatch with the visual-gradient objective and the type-conditioned target asymmetry. Numerical checks passed; they do not certify scientific relevance.

This comparison asks how well geography and official landscape categories predict a place's mean native visual description. It compares a training mean (M0), official landscape types (M1), hard geographic regions (M2), a smooth geographic field (M3), and that field plus official categories (M4). It is a finite comparison of external geographic predictors. None is the visual-gradient representation whose landscape interpretation is the project objective.

## Population and design

The population contains 5,883,367 canonical views from 3,593,078 distinct captures, grouped into 14,227 eligible 1 km cell × official-type units in 12,582 distinct cells and 31 types. Every unit has at least 20 captures. Each view receives equal weight within its capture, each capture receives equal weight within its unit, and each unit receives equal evaluation weight. Source FP16 vectors are accumulated in FP64; unit means are not renormalized. DINOv3, AIM and V-JEPA2 use exactly the same contributors and folds, with their original 4,096, 4,096 and 1,664 dimensions.

These are the mapped, sufficiently observed units within the original fit-track training territories. They are not a landscape-area probability sample. The retained mass is 5,883,367 of 6,668,286 candidate views and 3,593,078 of 3,865,750 candidate captures. Of those 3,865,750 candidate captures, 197,229 have no valid official-type match and 16 are ambiguous across types. The invalid-polygon bounding-box exclusion affects zero candidate captures. The 10,722 units with fewer than 20 captures are retained in metadata but excluded from model fitting and evaluation.

Three outer folds and two nested inner folds use fixed 20 km spatial blocks. Training exclusions use actual contributing capture coordinates, followed by whole-group and whole-unit exclusion. Both 2 km and 5 km separations are evaluated. The larger separation reduces each outer training set to 3,473–3,728 units, versus 5,688–6,161 at 2 km. Evaluation units are identical between the buffer settings. Every inner and outer training/evaluation side exceeds the frozen minimum of 100 distinct cells and 100 units.

M2 uses 64 training-only farthest-point centres and hard assignments; it is a spatial partition, not a learned visual typology. M3 uses normalized Gaussian functions at the same centres. M4 adds the official category columns. All non-intercept columns are standardized using training data and ridge-penalized. Total effective degrees of freedom (EDF), including the intercept, are matched across models. The frozen grid is 8, 16, 32. EDF 8 and 16 are supported by every model and fold; EDF 32 is outside the common comparison because M1's rank is too small. M2–M4 individually have sufficient rank at 32. Unsupported common-grid entries remain explicit nulls.

The report shows both fixed EDF comparisons and nested selections from the common supported set. Error is squared native-vector prediction error divided by the encoder's actual dimension. Skill is the reduction in pooled error relative to M0 on the identical evaluation units; raw error magnitudes are not compared between encoders. Provider × season diagnostics use retained capture moments and include unknown metadata. They describe stratified performance, not acquisition-adjusted fits.

## Scope and provenance

The [prospective protocol](task5_native_conditional_protocol_20261229.json) was frozen before feature outcomes. Actual Claude Fable reviewed the scientific scope. The analysis stays within original training territories and never selects reserved outcomes. A geographic protection radius for separate reserved-territory confirmation remains unresolved. This conditional interpolation analysis does not claim geographic independence, independent capture replication, territorial extrapolation, or national five-family completion. No p-values or confidence intervals are reported; per-unit and per-20 km-block paired losses are descriptive diagnostics.

The earlier identity manifest and its closed admission flags are unchanged. A separate explicit admission binds this analysis. Before outcomes, a provenance clarification replaced an unavailable historical whole-bank digest with hashes of the bank identity manifest and the selected source bytes read in this run. This avoids scanning unrelated reserved outcomes. It establishes this run's provenance, not independent historical whole-bank integrity.

Authoritative evidence directory:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/`.

The code preserves each encoder's FP64 unit targets and unit/stratum sufficient statistics before model fitting, with source/output bindings for resumption. Existing banks and unique source measurements are unchanged. The GPU is not needed for this comparison.


## Results

All three encoders give the same pooled ordering at both buffers, on average and in most 20 km blocks: **official types (M1), field plus types (M4), smooth field (M3), hard spatial regions (M2), training mean (M0)**. That ordering also holds at each of the two fixed matched capacities. The registered coordinate-field advantage is not supported at these settings. This operational hypothesis does not test the visual-gradient representation.

Percent reduction in held-out native mean-vector error versus M0; higher is better. Each row uses all 14,227 evaluation units across three outer folds. These are predictive skill values, not a within/between-type variance decomposition.

| Encoder | Buffer | Official types | Hard regions | Smooth field | Field + types |
|---|---:|---:|---:|---:|---:|
| DINOv3 | 2 km | 15.47% | 5.24% | 9.40% | 12.17% |
| DINOv3 | 5 km | 14.62% | 4.07% | 7.41% | 10.74% |
| AIM | 2 km | 9.59% | 2.41% | 3.99% | 6.78% |
| AIM | 5 km | 8.72% | 0.90% | 2.26% | 5.51% |
| V-JEPA2 | 2 km | 9.85% | 3.15% | 5.24% | 7.60% |
| V-JEPA2 | 5 km | 9.03% | 1.89% | 3.62% | 6.41% |

Nested selection chose EDF 16 in 71 of 72 model × encoder × buffer × outer-fold cells. The exception is AIM M3 at 5 km, outer fold 2, which selected EDF 8. This largely boundary-seeking selection limits claims about optimal model capacity; the grid was not expanded after seeing outcomes.

[Figure: paired buffer comparison](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/report/native_prediction.png). [Full machine-readable scores, fixed capacities, selections, paired blocks and provider–season diagnostics](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/report/summary.json).

### Fixed matched capacities

| Encoder | Buffer | EDF | Official types | Hard regions | Smooth field | Field + types |
|---|---:|---:|---:|---:|---:|---:|
| DINOv3 | 2 km | 8 | 8.85% | 2.81% | 6.12% | 7.12% |
| DINOv3 | 2 km | 16 | 15.47% | 5.24% | 9.40% | 12.17% |
| DINOv3 | 5 km | 8 | 8.66% | 2.32% | 5.00% | 6.33% |
| DINOv3 | 5 km | 16 | 14.62% | 4.07% | 7.41% | 10.74% |
| AIM | 2 km | 8 | 5.52% | 1.37% | 2.77% | 3.86% |
| AIM | 2 km | 16 | 9.59% | 2.41% | 3.99% | 6.78% |
| AIM | 5 km | 8 | 5.25% | 0.73% | 1.99% | 3.24% |
| AIM | 5 km | 16 | 8.72% | 0.90% | 2.43% | 5.51% |
| V-JEPA2 | 2 km | 8 | 5.73% | 1.78% | 3.63% | 4.47% |
| V-JEPA2 | 2 km | 16 | 9.85% | 3.15% | 5.24% | 7.60% |
| V-JEPA2 | 5 km | 8 | 5.56% | 1.25% | 2.78% | 3.86% |
| V-JEPA2 | 5 km | 16 | 9.03% | 1.89% | 3.62% | 6.41% |

EDF 32: unsupported for the common M1–M4 comparison at every encoder/buffer/fold. M1 ranks range 23–30 across required designs; M2/M3 rank 63 and M4 rank 86–93. This is a capacity-support exclusion, not a failed fit or evidence that M2–M4 themselves cannot fit EDF 32.

### Geographic and acquisition diagnostics

There are 85 evaluated 20 km blocks. M3 beats M1 in 33–39% of units and 7–18% of blocks; the average ordering is not universal. The pooled M3 improvement over M2 is a modest 1.4–4.4% of M2’s loss. In the saved paired table, relative loss reduction is normalized by the second model’s error. The following counts compare each block’s mean paired unit losses. They are descriptive; the blocks are not certified independent replicates.

| Encoder | Buffer | Blocks where M1 beats M3 | Blocks where M3 beats M2 | Blocks where M4 beats M3 |
|---|---:|---:|---:|---:|
| DINOv3 | 2 km | 78/85 | 74/85 | 78/85 |
| DINOv3 | 5 km | 79/85 | 72/85 | 81/85 |
| AIM | 2 km | 70/85 | 64/85 | 72/85 |
| AIM | 5 km | 73/85 | 57/85 | 77/85 |
| V-JEPA2 | 2 km | 73/85 | 65/85 | 79/85 |
| V-JEPA2 | 5 km | 73/85 | 65/85 | 83/85 |

Provider diagnostics evaluate the same globally fitted predictions against individual capture means, recovered from saved sufficient statistics. Unlike the primary unit-level table, these rows weight captures equally within a provider and pool recorded seasons. They are not provider-specific fitting or provider-held-out transfer.

At 2 km, M1 beats M3 for all eight recorded source categories in all three encoders. This does not make the M3-versus-M2 advantage provider-robust: several source strata reverse that pairwise ordering. M3 is not uniformly useful within every source: AIM on Mapillary-pano-CH has −0.24% skill, and V-JEPA2 on Apple is approximately 0.003%. At 5 km, both M2 and M3 have negative capture-level skill within Mapillary expansion for AIM and V-JEPA2. This variation must remain visible. The Mapillary-expansion category contributes 2,463,171 of 3,593,078 captures (68.55%); even equal-unit primary weighting does not establish an acquisition-balanced population.

| Provider | Captures | DINOv3 M1 / M3 | AIM M1 / M3 | V-JEPA2 M1 / M3 |
|---|---:|---:|---:|---:|
| apple | 181,034 | 7.83% / 3.58% | 2.22% / 0.61% | 2.99% / 0.00% |
| commons | 19,785 | 3.42% / 2.24% | 2.03% / 1.42% | 3.61% / 1.91% |
| flickr | 77,348 | 4.76% / 3.46% | 2.97% / 2.21% | 4.74% / 3.08% |
| google | 288,127 | 7.98% / 4.35% | 3.77% / 1.94% | 3.55% / 2.17% |
| mapillary_expansion | 2,463,171 | 3.28% / 1.22% | 4.87% / 2.17% | 2.80% / 1.52% |
| mapillary_pano | 6,945 | 6.96% / 5.47% | 1.90% / 0.82% | 3.13% / 1.69% |
| mapillary_pano_ch | 296,897 | 6.30% / 2.37% | 4.65% / -0.24% | 5.03% / 0.72% |
| mapillary_sequence | 259,771 | 4.39% / 2.48% | 3.03% / 0.37% | 2.50% / 0.77% |

[Both-buffer provider marginal table](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/report/provider_diagnostics.json). Complete provider × season support and errors, including unknown season, remain in each encoder’s `stratum_errors.parquet` and in the summary JSON. These strata do not remove camera, season, provider, route, image-density or viewing-support confounding.

The season marginals below use the same capture-weighted metric at 2 km. They retain unknown dates, whose 341-capture support is much smaller. The final Fable review did not inspect these season tables; they are arithmetic summaries of the saved moments.

| Recorded season | Captures | DINOv3 M1 / M3 | AIM M1 / M3 | V-JEPA2 M1 / M3 |
|---|---:|---:|---:|---:|
| winter | 479,575 | 5.66% / 2.68% | 5.85% / 1.87% | 4.49% / 1.61% |
| spring | 876,738 | 3.04% / 1.12% | 4.34% / 1.07% | 2.34% / 0.88% |
| summer | 1,354,884 | 3.83% / 1.64% | 4.38% / 2.53% | 3.03% / 2.03% |
| autumn | 881,540 | 3.71% / 1.53% | 4.16% / 1.60% | 2.79% / 1.11% |
| unknown | 341 | 2.89% / 1.45% | 1.59% / -0.18% | 1.62% / 0.77% |

[Both-buffer season marginals](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/report/season_diagnostics.json).

## What this establishes for Landscape Signatures

Official landscape types retain predictive information about the mean native visual descriptions of these mapped units, consistently across three frozen encoders and the two tested buffers. A smooth spatial field is a better geographic predictor than the tested hard coordinate regions, but official types outperform both at matched EDF 8 and 16. The field was not compared above EDF 16. This is evidence against claiming an advantage for this coordinate predictor at these settings; it does not assess visual gradients. Even the best tested predictor leaves about 85–91% of M0’s held-out unit-mean prediction error; there is no noise-ceiling estimate, so these residuals are not a fraction of landscape variation.

It is not evidence that visual landscape structure consists of discrete natural classes. A useful categorical map can coexist with substantial within-type variation and continuous embedding geometry. The v1 continuum result answers a different question. Nor does M1 outperforming M4 establish zero conditional spatial information: under matched total EDF and a common ridge penalty, adding columns redistributes a fixed amount of capacity. The comparison is restricted to the stated 64-centre field, its bandwidth rule, this ridge family and the fixed grid; no best-possible continuous model was tested.

This run closes the selected conditional Step 5 comparison. It does not complete independent reserved-territory confirmation, the heading-invariant configuration experiment, or national analysis of all five representation families at multiple scales. No new acquisition, encoder inference, precision reduction or unrelated successor was launched.

## Execution and checks

| Native bank | Wall time | CPU time | Selected FP16 reads | Physical aggregation reads |
|---|---:|---:|---:|---:|
| DINOv3 | 471.00 s | 348.29 s | 48.197 GB | 144.362 GB |
| AIM | 384.38 s | 254.24 s | 48.197 GB | 120.664 GB |
| V-JEPA2 | 127.01 s | 108.49 s | 19.580 GB | 46.168 GB |

The single actual run exited successfully: 985.09 seconds (16.42 minutes) including setup and the final monitor interval, 715.41 CPU seconds, 115.973 GB of selected native vectors. Physical aggregation reads totaled 311.194 GB because of page faults and read-ahead; the monitor’s last live process-I/O sample recorded 316.065 GB including other reads and is not an exact terminal I/O counter. Peak process RSS was 72.63 GiB and includes reclaimable memory-mapped file pages; available system memory never fell below 97.17 GiB. Source feature storage remained unchanged. The completed encoder artifacts occupy 5.187 GB; they preserve original precision through FP64 aggregation.

There were 216 ridge design fits and 18 M0 baselines. Evaluating each supported EDF produced 450 prediction evaluations including the baselines. The metadata adapter used one failed attempt due to a pandas keyword typo, followed by one corrected successful pass. Successful metadata child wall time was 54.01 s; gate-inclusive wall was 144.40 s, CPU 105.55 s and peak RSS 3.70 GiB. The earlier failed attempt cost 120.01 s gate-inclusive wall, 1.81 CPU s and 1.34 GiB peak RSS. Its exact total logical Parquet reads were not metered. No scientific outcomes were used to repair that metadata typo.

Five generated runner checks and a separate generated summary check passed. The independent source reviewer checked weighting, row identities, member-coordinate fold logic, common EDF selection and loss semantics. The final provenance clarification was reviewed before feature access.

Independent numerical checks passed for all three banks: first, middle and last eligible units (nine targets total) and their unit/provider-season moments match original-row recomputation exactly. The checks read 4,080 specifically listed rows, totaling 26.81 MB of native payload. [Independent receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/independent_result_check.json). Claude Fable’s [final interpretation review](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/fable_result_review/opinion.md) accepted the scoped headline and required the capacity, acquisition and geographic limits stated above. It was interpretation review, not numerical certification. The companion checkpoint records both. They do not certify every output through a second full run. The selected original-vector checks are exact; the separately solved DINOv3 M4 fold reproduces 4,940 errors within 5.42×10⁻²⁰ absolute MSE (1.43×10⁻¹⁵ relative).

No further experiment is automatically scheduled; the heartbeat remains paused.

The Fable scope review reported $0.713 and the final resumed interpretation review $1.596 at list price. The latter exceeded the CLI’s requested $1.50 ceiling by $0.096; the CLI did not enforce a precise per-response ceiling. These are reported model-usage estimates, not an assertion about actual subscription charges. No additional review was launched.
