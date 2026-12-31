# How existing content and configuration vary across geographic scales

31 December 2026 · Task 13, existing-bank H/Q component · complete at descriptive development-population scope

Among **2,829,796 admitted development captures**, with each capture weighted equally, differences between 500 m grid-cell means account for **40.08% of content-coefficient variation and 39.53% of positional-configuration variation**. At 5 km, the corresponding shares are **20.51% and 19.83%**. The remaining variation is within cells. These are empirical shares in the saved October representation, not prediction accuracy or fractions attributable solely to landscape.

The result quantifies what a single mean description per geographic cell omits from the photographed observations. It supports retaining local variation alongside spatial averages. The proportions depend strongly on sampling: equal weighting of occupied 500 m cells raises the 500 m between-cell shares to **61.27% and 55.70%**. Neither the capture-weighted result nor this alternative estimates the prevalence of qualities over Swiss land area.

![Between-cell variation across four geographic scales](assets/step13_scale_variation_20261231.png)

## Four-scale result

All rows use the identical admitted captures. H contains 2,048 content coefficients; Q contains 64 positional coefficients. Each family has its own total-variation denominator. Percentages must not be used to rank their perceptual importance.

| Cell width | H within | H between | Q within | Q between | Occupied cells | Singletons | Random-label reference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 m | 59.92% | 40.08% | 60.47% | 39.53% | 50,640 | 5,001 | 1.789% |
| 1,000 m | 66.49% | 33.51% | 66.45% | 33.55% | 17,377 | 1,075 | 0.614% |
| 2,000 m | 72.75% | 27.25% | 72.70% | 27.30% | 5,423 | 172 | 0.192% |
| 5,000 m | 79.49% | 20.51% | 80.17% | 19.83% | 1,119 | 12 | 0.040% |

For coefficient vector x, W is the sum of squared distances to its cell mean, B is the count-weighted sum of squared distances from cell means to the grand mean, and T = W + B. Ratios equal the corresponding empirical variance decomposition because the common denominator N cancels. No unbiased-sample correction or inferred noise subtraction is applied. Total H trace is 555,237.054458904; Q trace is 193,211.925454614, in their separate coefficient units.

The random-label reference is (K−1)/(N−1), with K occupied cells. The observed shares exceed this reference, so the number of cells alone does not explain the observed association. This is not a calibrated geography test: acquisition campaigns and sources also vary geographically. The decline under merging nested cells is mechanically expected; the magnitudes and sensitivity to support/weights are the substantive results. The 2 km and 5 km grids are not nested in each other.

## Population, acquisition and precision

The available cache has 9,570,939 captures. Admission retained 2,829,796 captures (29.57%) representing 5,047,131 views and excluded 6,741,143 unique captures. Required conditions were supported native fit captures, finite national EPSG:2056 coordinates, explicit train territory, and legacy-development status for every constituent native row. Nonfit, nontrain, held-out, buffered, unknown-role and Biel-protected identities/blocks remain excluded. This is a geographically distributed **admitted development territory**, not all Switzerland, the complete corpus or an independent validation population.

| Source | Admitted captures | Original views | Captures with 1 / 2 / 3 / 4 views |
|---|---:|---:|---|
| google | 259,460 | 1,036,249 | 63 / 640 / 122 / 258,635 |
| mapillary_pano | 8,605 | 34,308 | 23 / 19 / 5 / 8,558 |
| mapillary_pano_ch | 313,181 | 1,233,211 | 4,300 / 2,612 / 1,389 / 304,880 |
| apple | 165,953 | 660,766 | 195 / 1,021 / 419 / 164,318 |
| commons | 17,343 | 17,343 | 17,343 / 0 / 0 / 0 |
| flickr | 75,411 | 75,411 | 75,411 / 0 / 0 / 0 |
| mapillary_sequence | 225,880 | 225,880 | 225,880 / 0 / 0 / 0 |
| mapillary_expansion | 1,763,963 | 1,763,963 | 1,763,963 / 0 / 0 / 0 |

The 500 m cell-size quartiles are 4 / 11 / 28 captures (range 1–17,523); at 5 km they are 156.5 / 617 / 1,962.5 (range 1–185,126). Singletons have zero empirical within-cell variation. Captures differ in the number and directions of averaged views. Both within-cell and between-cell components can contain camera, provider, campaign, season, direction and processing effects. Grid cells are not independently revisited places.

The frozen October regional-atom model is `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`. The full saved affine inverse restores H/Q from 2,112 rotated scores using FP64 arithmetic; no truncation, whitening or refit was performed. Capture means were saved as FP32 after averaging FP16 view scores. That retained precision is preserved; the earlier rounding and individual-view variability cannot be recovered. These are neither native DINOv3-7B embeddings nor the newer panorama arrangement operator.

## Fixed support and density sensitivities

| Cell width | Common Google/Apple H between | Common Google/Apple Q between | Equal 500 m cell mass H between | Equal 500 m cell mass Q between |
|---:|---:|---:|---:|---:|
| 500 m | 42.93% | 41.32% | 61.27% | 55.70% |
| 1,000 m | 33.80% | 31.42% | 42.80% | 36.47% |
| 2,000 m | 25.50% | 22.27% | 29.58% | 23.20% |
| 5,000 m | 17.51% | 13.43% | 19.80% | 13.65% |

**Common provider support:** 23,327 base cells have at least two Google and two Apple captures. They contain 336,414 captures (11.89% of the primary; 186,109 Google and 150,305 Apple). Each cell retains its original combined mass, divided equally between providers; these same weights are used at all scales. At 5 km they occupy 819 cells. The comparison changes both geographic support and source weights, so its difference from the primary is not an isolated provider effect. The other 2,493,382 primary captures are outside this two-provider comparison.

**Density sensitivity:** every occupied 500 m cell receives mass one; every capture in that cell receives weight 1/N_cell, fixed across scales. All primary captures remain present. This gives sparsely sampled cells more influence, including their finite-sample centroid variation. The fixed-weight random-energy reference at 500 m is 21.36%, versus 1.79% in the primary; it does not quantify actual measurement noise. The observed changes cannot be attributed solely to sampling bias or noise. Under both sensitivities, Q has a smaller between-cell share at 5 km than H; the near-equality in the primary is not universal and establishes no relative importance or causal explanation.

Weighted references are ratios of expected between and total energies under exchangeable assignment to fixed weights, not expected ratios or subtracted corrections. Across 500 m / 1 km / 2 km / 5 km they are 7.591 / 3.109 / 1.124 / 0.266% for common Google/Apple and 21.357 / 9.220 / 3.153 / 0.646% for equal base-cell mass.

### Source-specific curves

Each source has its own geographic coverage, cell support and acquisition history. These curves are descriptive; comparisons do not isolate provider effects. Entries are between-cell percentages.

| Source | H: 500 m / 1 km / 2 km / 5 km | Q: 500 m / 1 km / 2 km / 5 km | 500 m cells / singletons | 500 m reference |
|---|---|---|---:|---:|
| google | 60.90 / 45.32 / 33.53 / 23.04 | 58.60 / 40.98 / 27.71 / 16.50 | 38,078 / 2,866 | 14.68% |
| mapillary_pano | 84.71 / 79.08 / 73.21 / 65.45 | 82.64 / 76.15 / 69.60 / 61.72 | 1,568 / 579 | 18.21% |
| mapillary_pano_ch | 72.50 / 66.61 / 60.35 / 53.42 | 71.97 / 66.26 / 60.10 / 53.06 | 3,069 / 315 | 0.98% |
| apple | 63.47 / 48.46 / 35.90 / 24.27 | 64.09 / 49.05 / 35.56 / 21.55 | 29,042 / 3,027 | 17.50% |
| commons | 68.44 / 58.21 / 44.88 / 27.14 | 59.82 / 48.37 / 33.91 / 15.87 | 6,609 / 3,547 | 38.10% |
| flickr | 54.23 / 41.87 / 29.48 / 17.85 | 43.06 / 29.33 / 16.85 / 7.36 | 19,573 / 8,811 | 25.95% |
| mapillary_sequence | 59.95 / 50.52 / 41.03 / 29.65 | 59.67 / 50.08 / 40.25 / 27.72 | 11,481 / 200 | 5.08% |
| mapillary_expansion | 33.50 / 28.25 / 22.89 / 16.84 | 36.22 / 31.07 / 25.38 / 18.38 | 13,842 / 602 | 0.78% |

### Variation across individual coordinates

Trace ratios weight coordinates in proportion to their total variation. They do not describe a typical coordinate: for example, H's median coordinate share is 15.58% at 500 m even though its trace share is 40.08%. All 2,112 coordinates have positive total variation. The following between-share quartiles retain this distinction; no axes are selected after seeing their outcomes.

| Scale | Block | Minimum / lower quartile / median / upper quartile / maximum (%) |
|---:|---|---|
| 500 m | H | 9.38 / 14.41 / 15.58 / 17.30 / 72.51 |
| 500 m | Q | 13.60 / 18.07 / 21.30 / 26.84 / 64.84 |
| 1,000 m | H | 5.51 / 9.24 / 10.23 / 11.72 / 65.31 |
| 1,000 m | Q | 10.14 / 13.47 / 16.73 / 21.62 / 58.35 |
| 2,000 m | H | 3.14 / 5.71 / 6.48 / 7.68 / 56.04 |
| 2,000 m | Q | 7.59 / 9.73 / 12.11 / 17.40 / 49.86 |
| 5,000 m | H | 1.49 / 2.78 / 3.32 / 4.13 / 44.41 |
| 5,000 m | Q | 4.38 / 6.34 / 8.41 / 11.69 / 37.90 |

## Conditional geographic-block ranges

The same 199 multinomial resamples of 1,094 occupied global 5 km blocks were used at all scales (seed 20261231). Listed ranges are the 2.5th–97.5th percentiles, with coarse tail resolution. They measure conditional sensitivity to reweighting existing blocks; they are not independent confidence intervals or evidence of independence beyond 5 km.

| Scale | H between range | Q between range |
|---:|---:|---:|
| 500 m | 37.59%–43.05% | 36.74%–41.99% |
| 1,000 m | 31.17%–36.14% | 30.71%–36.24% |
| 2,000 m | 25.29%–30.27% | 24.74%–30.37% |
| 5,000 m | 19.37%–24.64% | 18.60%–24.27% |

The analysis lattice starts at EPSG:2056 (2,483,000, 1,072,000); dependence blocks use global multiples of 5,000 m. These different origins explain 1,119 occupied analysis cells versus 1,094 dependence blocks. Cell × block moments preserve their intersections. The largest original block contains 6.82% of captures; inverse squared mass concentration is 83.03 blocks, a concentration descriptor, not a count of independent samples. Resampled largest-block shares span 3.63%–24.44%. Coarse-scale ranges are asymmetric: at 5 km the bootstrap medians are 21.60% H and 21.10% Q, above the observed shares. This is another reason not to present them as symmetric error bars.

## Verification, cost and retention

All 256 source mean files passed their bound historical SHA-256 checks. Only admitted score rows were interpreted; protected rows were traversed solely as opaque integrity-check bytes. The source/purpose admission joined all relevant native identities before feature access. The full pass accounts for exactly 2,829,796 captures in 123,262 base cell × source × block moment groups.

Sol Medium independently replayed 202 original selected cache rows and the full affine inverse, then checked a 138-row cross-shard group and the pilot's label-free global moments. A separate final sparse cell-mean/distance calculation, without importing the production aggregator, reproduced all four primary H/Q decompositions plus common-provider 5 km and equal-cell 500 m cases. Maximum primary trace discrepancy was 4.66×10⁻¹⁰ (ratios within 1.34×10⁻¹⁵). Fixed support, raw singleton counts, masses and references also matched. Eleven generated core/resampling checks passed; the resampling fixture explicitly reconstructs all 199 draws. This verifies arithmetic, not landscape interpretation.

Actual Claude Fable reviewed the design before outcome access and the final interpretation afterwards. The final review was accepted with the qualifications above. Fable's wording implying fit/train observations were excluded was corrected: they are required. Its suggestion that sparse-cell noise caused a particular share change was not adopted as an empirical conclusion. Fable's final call reviewed supplied evidence; it did not independently reread the national data.

| Phase | Measured wall time | Peak resident memory |
|---|---:|---:|
| Metadata admission / strengthening | 17.40 s / 4.73 s | Not measured; 20 GiB guard was not a measurement |
| First two source shards | 5.79 s | 3.36 GiB |
| Remaining 254 source shards | 526.05 s | 5.93 GiB |
| All-scale sensitivities, 199 resamples and report | 43.63 s (43.92 s external timer) | 9.18 GiB |
| Independent final moment check | 11.57 s | 3.93 GiB |

Gate waiting and implementation/review time are additional to these measured process times. Source mean files total 80.86 GB; the 254-shard invocation recorded about 81.12 GB filesystem input and 124.26 GB filesystem output (GNU time's 512-byte accounting units). Transactional checkpoint rewriting causes the output traffic; it is not retained-storage growth. Retained full-precision moments occupy **4.17 GB on DISK_1 NVMe**, with the 101.9 MB eligible roster and small receipts on EXTERNAL_2. No original measurements were deleted, recoded or overwritten, no new imagery/model was produced, and no GPU or paid compute was needed. Physical metadata I/O was not measured; its conservative logical read estimate is 8.08 GB.

Operational exceptions remain recorded separately from numerical acceptance: the initial source lookup followed 256 small sidecars beyond its eight-reference allowance (about 105 KiB, no feature reads); a fourth worker was briefly reactivated and promptly interrupted before substantive work; a generated large-offset resampling fixture required one diagnosed numeric-tolerance correction before execution. The final Fable response exceeded the requested 650-word length (706 words). These are not relabelled as fully compliant runs. The two Fable calls took 54.81 s and 41.21 s; their reported cumulative-session list-price differences total about $0.631. These are not verified charges or account-credit usage; no user monetary cap was invented.

## Programme position and evidence

This closes **Task 13's existing-bank H/Q scale component**, following Step 11's reuse-first decision. It contributes an observed geographic aggregation result to landscape signatures. It does not re-test the continuum claim, establish landscape classes, demonstrate repeat-place invariance, identify configuration information independent of content, or finish the other representation-family analyses. Existing Step 9 qualifications and the separate spatial-mapping ownership remain in force.

The next user-managed decision concerns the remaining family coverage and whether any specific missing fields justify Task 12 extraction. No successor is launched by this report. The heartbeat remains paused.

- [Frozen protocol](step13_scale_variation_protocol_20261231.md).
- [Bound completion checkpoint](qualification_step13_scale_checkpoint_20261231.json).
- [Complete numerical tables and resamples](assets/step13_scale_variation_20261231.json).
- [Step 11 reuse/storage decision](step11_national_scope_20261231.md).
- Evidence directory: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231`; authoritative full moments: `/media/jubooz/DISK_1/landscape_step13_work_20261231`.
- Key receipts: `population/admitted_population.json`, `full_admission.json`, `run/complete.json`, `independent/actual_review.json`, `independent/final_review.json`, `fable/disposition.json`, `fable_final/disposition.json` and `block_mass_summary.json`.
