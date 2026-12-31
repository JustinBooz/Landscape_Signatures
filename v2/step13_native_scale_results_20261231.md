# Native dense representations on the matched H/Q scale population

31 December 2026. **Complete at descriptive development-population scope.** This closes the selected Task 13 native companion. The three dense backbones use the identical captures and constituent views as the completed H/Q analysis. No successor, extraction or heartbeat is started.

## Finding

The three full-dimensional dense encoders broadly agree: with every capture weighted equally, roughly one-third of their observed variation lies between 500 m cells and about 15% between 5 km cells. Their coarse-to-fine between-energy ratios are 0.45–0.46, compared with approximately 0.50–0.51 for H/Q. The measured allocation is therefore not peculiar to the atom-coordinate model. Its magnitude depends on the instrument and especially on weighting and source composition.

Giving every occupied 500 m cell equal mass raises the native between-cell share to 55–58%, from 32–36% under equal-capture weights. The same observations therefore support different answers to different weighting questions. This is not a test of discrete classes, a ranking of encoders, or a decomposition of landscape effects separately from acquisition.

For the landscape-signatures account, this supports retaining local descriptions alongside regional summaries and stating whose observations each map or variance share weights. The source and density sensitivities are substantive parts of the result.

![Geographic scale comparison](assets/step13_native_scale_20261231.png)

## Matched primary comparison

Values below are **between-cell trace / total trace**, in percent. The complement is within-cell variation. H/Q results are reused unchanged.

| Representation | 500 m | 1 km | 2 km | 5 km |
|---|---:|---:|---:|---:|
| DINOv3-7B | 34.07% | 27.44% | 21.41% | 15.37% |
| AIM | 35.59% | 29.16% | 23.22% | 16.46% |
| V-JEPA2 | 31.81% | 25.74% | 20.30% | 14.32% |
| Atom-content H | 40.08% | 33.51% | 27.25% | 20.51% |
| Positional-configuration Q | 39.53% | 33.55% | 27.30% | 19.83% |

All rows use 2,829,796 captures and 5,047,131 admitted views. Occupied cells are 50,640 / 17,377 / 5,423 / 1,119; singleton cells are 5,001 / 1,075 / 172 / 12. The corresponding primary random-label references are 1.789% / 0.614% / 0.192% / 0.040%. These references describe finite-cell energy under exchangeability; they are not corrections, p-values or independent tests.

Conditional 2.5th–97.5th percentile **ranges** from the same 199 global-block draws:

| Representation | 500 m | 1 km | 2 km | 5 km |
|---|---:|---:|---:|---:|
| DINOv3-7B | 31.99–35.97% | 25.54–29.19% | 20.06–23.44% | 15.09–18.20% |
| AIM | 32.95–37.49% | 26.97–30.93% | 21.84–25.37% | 16.18–19.54% |
| V-JEPA2 | 29.41–34.08% | 23.77–27.64% | 18.97–22.41% | 13.72–17.17% |

These ranges are asymmetric; at 5 km the point estimates lie near their lower ends. They condition on the retained photographed blocks and do not supply independent national confidence intervals or establish an encoder ordering.

## Weighting, source and view support

| Representation | Common Google/Apple: 500 m → 5 km | Equal base-cell mass: 500 m → 5 km | Single view: 500 m → 5 km |
|---|---:|---:|---:|
| DINOv3-7B | 43.53% → 16.20% | 55.16% → 14.54% | 33.00% → 14.44% |
| AIM | 34.91% → 10.52% | 58.11% → 12.50% | 34.42% → 15.86% |
| V-JEPA2 | 28.35% → 9.56% | 55.31% → 12.90% | 31.04% → 13.40% |

The common Google/Apple panel retains 23,327 base cells and 336,414 captures, splitting each base cell’s mass equally between providers. Here the encoder differences are more pronounced than in the primary. The 500 m weighted random-energy reference is 7.591%. Equal-base-cell weighting retains every primary capture; its 500 m reference is **21.357%**, identical to H/Q because the weights and support are identical. Neither reference is subtracted from the reported shares. Full four-scale sensitivity traces and references are in the [machine-readable result](assets/step13_native_scale_20261231.json).

The native-only single-view subset contains 2,087,178 captures in 31,241 occupied base cells. Mapillary expansion supplies **84.5%** of it; only 63 Google and 195 Apple captures remain. Its proximity to the primary curves cannot identify the effect of multiview averaging. Averaging unit view vectors without renormalization also mixes capture norm regimes: the resulting norm depends on view count and agreement. Equal capture mass does not imply equal energy per capture.

Source-specific 500 m shares below use each source’s **own support**. Mapillary expansion supplies **62.3%** of primary captures and has relatively low between-cell shares. Count dominance is not itself a decomposition of variance contribution; source mixing within cells also contributes to the pooled within-cell quantity. Different source supports and finite-cell references prevent a causal provider comparison.

| Source | Captures | Occupied 500 m cells | Random reference | DINOv3-7B | AIM | V-JEPA2 |
|---|---:|---:|---:|---:|---:|---:|
| google | 259,460 | 38,078 | 14.68% | 53.95% | 54.03% | 58.63% |
| mapillary_pano | 8,605 | 1,568 | 18.21% | 77.06% | 81.45% | 82.54% |
| mapillary_pano_ch | 313,181 | 3,069 | 0.98% | 64.05% | 64.36% | 68.66% |
| apple | 165,953 | 29,042 | 17.50% | 54.29% | 60.15% | 60.11% |
| commons | 17,343 | 6,609 | 38.10% | 61.02% | 63.93% | 63.20% |
| flickr | 75,411 | 19,573 | 25.95% | 46.79% | 47.28% | 46.75% |
| mapillary_sequence | 225,880 | 11,481 | 5.08% | 51.94% | 62.08% | 59.22% |
| mapillary_expansion | 1,763,963 | 13,842 | 0.78% | 30.67% | 29.83% | 27.19% |

## Measurement and inference scope

The [registered protocol](step13_native_scale_protocol_20261231.md) fixes identities, population, metrics, scales, weights and stop criteria before feature access. The metadata join reconciles every admitted image UID with sample key, image type, source and spatial split in each bank. DINO rows match the ViT-L reference positionally; only 38.115% of admitted AIM/V-JEPA2 rows share that position, so exact keyed joins were essential. No common-subset substitution was used.

The existing FP16 normalized image vectors retain all 4,096 DINOv3-7B, 4,096 AIM and 1,664 V-JEPA2 coordinates. Exact admitted views are averaged in FP64 per capture without renormalization. Full-coordinate FP64 count, mean and diagonal centered M2 are retained. Existing fit/train, legacy-development, supported-view and Biel protections are unchanged. This is the admitted photographed development territory, not all Swiss land, the complete archive or an independent test population.

Capture descriptors summarize the existing one to four admitted views; they are not certified complete 360-degree panoramas or heading-aligned repeats. Native global-image embeddings and masked regional-atom H/Q differ in head, pooling, basis and normalization. DINOv3 and ViT-L share lineage; AIM and V-JEPA2 add different training/architecture comparisons but not independent observations of places. Within-cell variation includes direction, season, acquisition, support and view-count effects as well as photographed landscape differences.

The same 1,094 global 5 km blocks and 199 draws, seed 20261231, are verified against H/Q by exact draw digest. The 2 km and 5 km analysis grids are not nested. Decline under nested cell merging is mechanical; it is not new proof of a continuum. The B(5 km)/B(500 m) ratio is descriptive and does not cancel finite-cell or acquisition effects.

## Verification and measured resources

Independent Sol checks reconstructed 64 capture means per bank from retained raw FP16 views, verified exact view identities, and reread the complete two-capture group spanning the initial two batches. All pilot residuals were zero; the extra source read was 157,696 bytes. A separate implementation then reconstructed all four scale partitions from the retained full-coordinate moments for the primary, Google-only, common-provider, equal-cell and single-view populations, plus the first block draw. It did not import the report arithmetic. Coordinate-share quartiles and the bootstrap draw digest were also checked.

All final independent checks passed. Maximum absolute residual over the checked outputs was 9.63e-08; maximum relative residual was 1.31e-11. The report separately conserves all-coordinate variance against a label-free global accumulator. Actual Claude Fable reviewed design and interpretation; the source-composition, pooling-norm and conditional-range qualifications above incorporate that review. Fable did not perform this final numerical replay.

| Bank | Full continuation, excluding gate | Pilot | Peak producer RSS | Retained numeric outputs |
|---|---:|---:|---:|---:|
| DINOv3-7B | 30.55 min | 23.40 s | 27.11 GiB | 8.100 GB |
| AIM | 30.53 min | 24.94 s | 27.98 GiB | 8.100 GB |
| V-JEPA2 | 8.61 min | 9.28 s | 19.96 GiB | 3.292 GB |

The three continuations ran concurrently and finished in 32.21 minutes including their gate. They interpreted **99.489 GB** of selected FP16 data in total, including retained pilot batches, and retained **19.492 GB** of numeric outputs on the existing NVMe work disk. The mapping occupies 269.0 MB. Metadata admission took 96.3 seconds, peaked at 4.98 GB RSS and charged 8.66 GB of source reads conservatively.

The report took 239.2 seconds, peaked at 17.51 GiB RSS and wrote 1.52 MB. The independent full-moment check read 19.491 GB logically, used 46.0 seconds of summed variant time and peaked at 8.63 GiB RSS. Its wrapper took 390.0 seconds, including the gate’s default 300-second settling interval. Per-bank process and transactional I/O measurements are retained in `measured_costs.json`; write traffic is not retained storage. Source payload digests bind the exact interpreted rows, not a new historical checksum of the whole 326.76 GB bank collection.

One initial pilot launcher received empty standard input through the background gate and exited without running a payload; the diagnosed file-based launcher correction is recorded. No numerical pass was duplicated. Fable exceeded the requested response lengths (730/650 words for design, 606/550 for interpretation); those delivery exceptions are recorded separately from numerical acceptance. Cumulative session list-price estimates are not reported as verified task charges. Original data, precision and services were preserved; no paid compute, extra storage or source deletion was used.

## Handoff

This result extends Task 13 with one dense-family comparison across three backbones. It does not turn them into three different representation families or certify the complete five-family national programme. The bounded source inventory found no verified nationally extensive attention/relationship bank ready for this matched analysis in the reviewed receipts; broader coverage is unestablished, not asserted to be zero. Existing city/panorama panels and the [Step 9 claim/reuse contract](step9_final_claim_reuse_contract_20261231.md) remain available at their documented scope.

The next manual decision is the remaining-family coverage/release-synthesis package under the [Step 11 retention and scope plan](step11_national_scope_20261231.md). No new extraction, model search or successor is automatically selected. Spatial mapping retains its separate owner and the heartbeat remains paused.

Evidence: [bound checkpoint](qualification_step13_native_scale_checkpoint_20261231.json), [full result JSON](assets/step13_native_scale_20261231.json), [SVG figure](assets/step13_native_scale_20261231.svg). Local evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231`.
