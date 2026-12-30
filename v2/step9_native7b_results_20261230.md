# Step 9: native 7B panorama replication

30 December 2026. **Task 9T1 complete and independently checked.** The angular ordering of saved panorama sectors also recurs across visits in the native DINOv3-7B instrument. All four primary arm/selection summaries and every sampled area are positive.

This adds a second specified visual instrument on the same 414 Google panoramas. It does not add an independent population or provider. The old ViT-L fields use a DINO.txt alignment head and come from a distilled model; the new fields are native 7B normalized backbone outputs. Head, preprocessing and storage precision also differ. Agreement cannot isolate model size or eliminate shared capture artifacts.

## What the experiment measures

Each panorama retains eight existing 90° views at two crop phases. Their regional feature values stay attached to their actual within-view coordinates. The test compares the observed ordering of four paired sectors with the exact average over all 24 sector reassignments. The centered descriptor records how the observed ordering differs from that reference. We then ask whether differences between nearby places recur on another visit. No compass heading, model fitting, rematching or post-outcome selection is used.

Primary results use the mean of the two within-ring invariant features. The frozen [protocol](step9_native7b_protocol_20261230.md) retains the positioned-field and cross-ring sensitivities, original/permutation-mean/mixed contrasts, pooled content and both quartet selections. The comparison includes all 7,917 original overlapping quartets and 2,187 greedy quartets in 17 strata. These are reused comparisons, not independent sample counts.

## Primary result

The dimensionless recurrence score is cross-visit contrast divided by the identically weighted mean between-place squared distance across both visits. It ranges from −1 to +1 for these feature kernels. Positive values mean the direction of the place difference tends to persist. It is not an explained-variance percentage, confidence level or p-value.

| Acquisition arm | Selection | Earlier ViT-L/DINO.txt (derived) | Native 7B |
|---|---|---:|---:|
| Other months | all | 0.2481 | 0.3712 |
| Other months | greedy | 0.2956 | 0.4330 |
| Same calendar month | all | 0.2030 | 0.3696 |
| Same calendar month | greedy | 0.2517 | 0.4606 |

Both scores are descriptive instrument summaries; differences between their magnitudes are not a test of encoder superiority. Same-month evidence comes from one area; other-month evidence covers three. The arms overlap in captures. Greedy selection reduces reuse but does not make the experiment independent.

| Arm / selection | Area | Native 7B centered contrast | Dimensionless recurrence |
|---|---|---:|---:|
| other_month / all | FRESH-STL03-A1 | 0.24443405 | 0.2587 |
| other_month / all | FRESH-STL05-A3 | 0.318115465 | 0.2851 |
| other_month / all | FRESH-STL12-A1 | 0.829853257 | 0.4910 |
| other_month / greedy | FRESH-STL03-A1 | 0.325798295 | 0.3468 |
| other_month / greedy | FRESH-STL05-A3 | 0.384382712 | 0.3599 |
| other_month / greedy | FRESH-STL12-A1 | 0.893444475 | 0.5268 |
| primary_season_matched / all | FRESH-STL03-A1 | 0.335259573 | 0.3696 |
| primary_season_matched / greedy | FRESH-STL03-A1 | 0.423196943 | 0.4606 |

The all-quartet other-month area scores range from about 0.26 to 0.49. The aggregate is a ratio of equal-area mean contrasts and distances, not an equal-area mean of the ratios; the larger distance scale in STL12 consequently contributes more to that ratio. The same-month and other-month arms differ in support as well as acquisition dates, so their difference does not isolate season.

Pooled-content recurrence is also positive (approximately 0.67 in both all-quartet arms). The positioned-field and cross-ring arrangement sensitivities remain positive. These are different features: their scores are not subtracted to claim configuration information independent of content.

### Descriptor energy concentration

| Feature | Minimum energy | Median | Maximum | Largest capture share | Largest five share | Largest 10% share |
|---|---:|---:|---:|---:|---:|---:|
| content / raw | 27.9554 | 30.5232 | 33.6117 | 0.27% | 1.33% | 10.84% |
| cross / centered | 0.0385879 | 0.134411 | 0.516093 | 0.77% | 3.53% | 22.85% |
| field / centered | 0.142294 | 0.512864 | 1.90276 | 0.76% | 3.44% | 22.37% |
| within / centered | 0.159171 | 0.54922 | 1.87489 | 0.72% | 3.28% | 21.38% |

These are shares of descriptor energy, not estimates of influence on the repeat contrast. All 414 capture-level energies remain in the saved results.

## Verification and measured cost

All 3,312 native bf16 patch tensors and their float32 regional fields were checked for identity, shape and finite values. An independent implementation reconstructed pooling, spherical moments, every used comparison kernel through exhaustive 24×24 permutation pairs, quartet rows, the aggregation hierarchy and energy concentration. It uses the previously checked independent geometry/oracle and does not import the new producer’s numerical functions. The exact counts and maximum errors are in the [independent receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_native7b_replication_20261230/independent/review.json). This is full postprocessing verification, not a second inference pass over all images.

The first bound face was re-forwarded and compared with the saved canary at the start and end of extraction. The end comparison was bit-identical.

The maximum independent pooling difference was 1.43×10⁻⁶, within the frozen combined absolute/relative float32 tolerance. Subsequent moment differences were at most 4.44×10⁻¹⁵ and kernel differences at most 4.26×10⁻¹⁴. All empirical stages passed on their first attempt.

| Stage | Measured wall time | Peak process RAM |
|---|---:|---:|
| Extraction, pooling and writes (one RTX 5090) | 6.86 min | 25.91 GiB |
| Build 414 positioned blocks | 37.9 s | 2.57 GiB |
| Fixed comparison tables | 20.3 s | 2.57 GiB |
| Independent numerical replay | 2.09 min | 2.49 GiB |

Extraction wrote 33.06 GB of logically accounted native/derived outputs and used 12.72 GiB peak CUDA allocation. The first native patch file links to the already retained canary. Derived blocks and tables are additional; full byte accounting is in the evidence checkpoint. Original data, dictionaries, paused jobs and live services were preserved. No rented GPU compute or national extraction was used. Gate/model-loading time is separate from the stage timer.

Claude Fable reviewed both the design and the fixed result interpretation. Its initial assumption about learned exclusion masks was corrected against the source: both tests use the unmasked common band. The output-head and interpolation differences were disclosed before effects. Fable's suggested seasonal/campaign attributions were not adopted because these comparisons do not isolate those causes. Review dispositions and actual resource records are retained; Fable's opinions do not replace the numerical replay.

## What this changes, and what remains

The native national reference model can now supply position-bearing panorama fields, and the fixed experiment tests their arrangement recurrence directly. This is useful for extending the panorama instrument without replacing existing dictionaries or treating pooled global embeddings as though they retained patch positions. The full native patch tensors are retained for this finite panel; storing such tensors for the entire national corpus is not proposed by this result.

This task does not qualify physical crop-grid robustness for 7B. Algebraic common-yaw invariance does not undo the effect of changing rendered crops. Contextual encoding, shared provider/capture structure, limited areas and prior exposure remain. The earlier ViT-L crop-phase controls and October reconstruction findings retain their original scope. No absence of configuration information is inferred, and arrangement independent of all visual content is not claimed.

Two Step 9 handoffs remain: (1) qualify actual second-provider pixels/geometry and complete the fixed provider comparison; (2) consolidate the five-family claim/reuse contract, including unsupported claims, before Step 10 national costing. Neither is launched here. The separate chat retains spatial/network work; the heartbeat remains paused.

## Complete fixed output tables

All following rows are retained, including mixed contrasts. A dash denotes a ratio that is not defined for that endpoint.

| Arm | Selection | Feature | Component | C | Normalized recurrence |
|---|---|---|---|---:|---:|
| other_month | all | content | raw | 1.427903041 | 0.670061 |
| other_month | greedy | content | raw | 1.422059783 | 0.685382 |
| other_month | all | cross | centered | 0.1268780085 | 0.391006 |
| other_month | greedy | cross | centered | 0.1452540875 | 0.452926 |
| other_month | all | cross | mixed | 0.09708411269 | — |
| other_month | greedy | cross | mixed | 0.1071201141 | — |
| other_month | all | cross | permutation_mean | 0.04860209509 | 0.396348 |
| other_month | greedy | cross | permutation_mean | 0.05529227705 | 0.455167 |
| other_month | all | cross | raw | 0.2725642162 | 0.418612 |
| other_month | greedy | cross | raw | 0.3076664786 | 0.477817 |
| other_month | all | field | centered | 0.4678115878 | 0.386085 |
| other_month | greedy | field | centered | 0.5362925292 | 0.448121 |
| other_month | all | field | mixed | 0.3740007709 | — |
| other_month | greedy | field | mixed | 0.4177428339 | — |
| other_month | all | field | permutation_mean | 0.2429630746 | 0.446922 |
| other_month | greedy | field | permutation_mean | 0.2698834706 | 0.501740 |
| other_month | all | field | raw | 1.084775433 | 0.420723 |
| other_month | greedy | field | raw | 1.223918834 | 0.480107 |
| other_month | all | within | centered | 0.4641342574 | 0.371212 |
| other_month | greedy | within | centered | 0.5345418275 | 0.432984 |
| other_month | all | within | mixed | 0.3088768673 | — |
| other_month | greedy | within | mixed | 0.3474967227 | — |
| other_month | all | within | permutation_mean | 0.3234062602 | 0.460768 |
| other_month | greedy | within | permutation_mean | 0.3560415383 | 0.513184 |
| other_month | all | within | raw | 1.096417385 | 0.419018 |
| other_month | greedy | within | raw | 1.238080088 | 0.478502 |
| primary_season_matched | all | content | raw | 0.9311085602 | 0.676109 |
| primary_season_matched | greedy | content | raw | 0.9826874272 | 0.704440 |
| primary_season_matched | all | cross | centered | 0.08607826466 | 0.381169 |
| primary_season_matched | greedy | cross | centered | 0.1081488512 | 0.472340 |
| primary_season_matched | all | cross | mixed | 0.06149793025 | — |
| primary_season_matched | greedy | cross | mixed | 0.07064577082 | — |
| primary_season_matched | all | cross | permutation_mean | 0.0351743625 | 0.406868 |
| primary_season_matched | greedy | cross | permutation_mean | 0.04256653671 | 0.484108 |
| primary_season_matched | all | cross | raw | 0.1827505574 | 0.417209 |
| primary_season_matched | greedy | cross | raw | 0.2213611587 | 0.496436 |
| primary_season_matched | all | field | centered | 0.3256755797 | 0.380085 |
| primary_season_matched | greedy | field | centered | 0.4091366236 | 0.470903 |
| primary_season_matched | all | field | mixed | 0.2424060225 | — |
| primary_season_matched | greedy | field | mixed | 0.2848709551 | — |
| primary_season_matched | all | field | permutation_mean | 0.1587421722 | 0.449412 |
| primary_season_matched | greedy | field | permutation_mean | 0.1852985679 | 0.515240 |
| primary_season_matched | all | field | raw | 0.7268237744 | 0.419788 |
| primary_season_matched | greedy | field | raw | 0.8793061466 | 0.498756 |
| primary_season_matched | all | within | centered | 0.3352595727 | 0.369634 |
| primary_season_matched | greedy | within | centered | 0.4231969433 | 0.460594 |
| primary_season_matched | all | within | mixed | 0.2001296805 | — |
| primary_season_matched | greedy | within | mixed | 0.2354245694 | — |
| primary_season_matched | all | within | permutation_mean | 0.201022906 | 0.456044 |
| primary_season_matched | greedy | within | permutation_mean | 0.2323630676 | 0.518640 |
| primary_season_matched | all | within | raw | 0.7364121592 | 0.417806 |
| primary_season_matched | greedy | within | raw | 0.8909845803 | 0.496546 |

Full stratum results, all quartet rows, per-capture energies, immutable input bindings and measured costs are in the [evidence checkpoint](qualification_step9_native7b_checkpoint_20261230.json). The already accepted ViT-L measurements were reused, not rerun.
