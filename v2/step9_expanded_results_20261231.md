# Step 9: expanded panorama arrangement experiment

31 December 2026. **COMPLETE. The registered cross-provider measurement test passes.** Nearby-place arrangement differences recur across Apple and Google observations in 43 selected areas and survive the specified physical-grid, context and pixelation controls. New within-provider temporal repeats are positive but remain descriptive because independent geographic support is limited. Numerical replay passed; actual Claude Fable reviewed the results, with coordinator corrections to its causal claims. The [prospective protocol](step9_expansion_protocol_20261230.md) fixes selection, readouts and decision boundaries.

## What this experiment asks

Do differences in the angular arrangement of nearby landscapes recur in another observation, including another provider and a genuinely shifted panorama crop grid? The comparison retains what each view contains and isolates the specified ordering component using all 24 paired-sector reassignments. It tests repeatable arrangement under this instrument. It does not establish independence from every possible content description, national coverage or replication of all five representation families.

October's configuration-reconstruction evidence, the completed Google five-family work and the earlier small Apple comparison remain valid at their stated scope. This expansion uses native DINOv3-7B dense fields and positional summaries. It adds no new Apple sparse-atom, attention or relationship measurements and no independent encoder lineage.

## Population and observation checks

The pre-existing metadata frame contains 124 areas, 372 anchors and 31 mapped landscape types. All returned years were considered. Three previously inspected development areas were excluded from this expansion. The completed census included 3,569 additional exact Google IDs: 3,540 resolved and 29 were not found. Those responses contained no historical references; this does not establish that earlier imagery does not exist.

The final cohort contains **354 panoramas, 191 four-observation comparisons, 43 areas, 29 occupied 20 km geographic blocks and 21 mapped types**. There are 187 Apple and 167 Google captures. Each comparison uses two places in the same mapped type, 100–500 m apart, observed twice. Every direct same-place offset is at most 10 m; the observed maximum is 9.794 m. At each observation stage, both places share a calendar year-month. Temporal repeats have a conservative gap of at least 365 days.

| Arm | Quartets | Unique captures | Areas | 20 km blocks | Mapped types |
|---|---:|---:|---:|---:|---:|
| Apple different-date repeat | 21 | 50 | 10 | 8 | 5 |
| Google different-date repeat | 9 | 30 | 7 | 6 | 4 |
| Apple–Google correspondence | 161 | 274 | 43 | 29 | 21 |

![Geographic coverage](figures/step9_expansion_20261231/geographic_coverage_lv95.png)

Captures overlap across arms; counts must not be added as independent observations. Only five areas, in four geographic blocks, support all three arms. Median direct offsets differ materially: Apple repeats 6.526 m, Google repeats 7.875 m and cross-provider pairs 1.067 m. Differences between arm scores therefore cannot be attributed causally to provider or time.

The metadata proposal contained 192 quartets and 358 captures. Full photographic screening and coordinator adjudication identified four actual tunnel images belonging to one cross-provider quartet. Removing that quartet gives the final cohort above. Geometry produced no additional attrition. No selected captures have identical complete source-asset sequences or decoded whole-panorama pixels. This rules out exact duplicates, not correlated acquisition or near duplicates.

Ordinary blur and low resolution were retained. Two Apple captures have severe coarse pixelation already present in the original source faces; their purpose is unknown. They remain in the primary analysis. The prospectively fixed restriction removes their one affected cross-provider quartet, leaving 160 quartets in 42 areas and 28 blocks. It does not produce an artifact-free population.

All downloaded originals are retained. The image campaign fetched 501 captures, including alternatives and captures without eligible two-place comparisons; the frozen analysis uses 354, including 100 previously qualified Apple panoramas reused by reference. Source identity, capture metadata and all six Apple camera calibrations were checked against retained raw metadata. Across unique direct capture pairs, the median date gap is 1,400 days for Apple repeats; Google month-precision intervals give median lower/upper bounds of 3,745/3,804 days. Cross-provider pairs are also separated in time: median bounds 692/722 days, and 119 of 137 unique direct pairs are certainly more than a year apart. These are descriptive metadata summaries, not additional effect strata or evidence isolating a temporal mechanism. The original protected-geography screen is bound and reused, not independently replayed in this experiment.

## Measurement and estimand

Every panorama is compared at a common 1024 × 512 angular sampling. Each physical layout uses eight 90° perspective crops: layout A at phases 0° and 45°, layout B at 22.5° and 67.5°. All four A/A, A/B, B/A and B/B observation pairings are reported. This moves actual crop boundaries and encoder inputs; it does not trust heading metadata or merely relabel angular coordinates.

The second, explicitly synthetic input treatment replaces rays above or below 25° elevation with RGB (128,128,128) before encoding. It tests dependence on upper/lower context, including some polar/nadir processing. It also removes real landscape information and leaves horizon artifacts intact, so a changed result cannot identify an artifact's causal contribution.

The complete run has **11,328 views**: 354 panoramas × two physical layouts × two input treatments × eight views. Native patch values are retained in bfloat16, regional fields in float32 and positional moments in float64/complex128. Every source-supported rendered view has an independent analytic-ray/interpolation/mask check; the maximum pixel disagreement is zero. That verifies the renderer, not the truth of source camera calibration or landscape interpretation.

For two places p and q, observed at A and B, the repeat contrast is

\[
C=\langle z_p^A-z_q^A,\;z_p^B-z_q^B\rangle.
\]

The denominator D is the mean squared between-place distance across the two observation stages. C and D are first averaged over the four physical-layout pairings and the eligible quartets within an area. The reported score is the **uniform mean of those area-level C/D ratios**, separately for each arm. It is not variance explained, not a pooled ratio of means and not directly comparable to an older score computed on a different population or weighting scheme.

The registered primary readout is within-ring, sector-permutation-centered arrangement under authentic inputs. Mean content, raw/permutation/mixed decompositions, individual physical-layout pairings and masked inputs accompany it. Same-capture A/B descriptor distances expose residual crop-grid sensitivity directly.

Uncertainty uses 10,000 seeded geographic-cluster bootstrap draws, with fixed LV95 20 km blocks as primary and 10 km, shifted 20 km and 40 km schemes as sensitivities. Intervals are suppressed below ten occupied blocks. The intervals are approximate and conditional on selected areas; this is not a national probability sample. Every area estimate and leave-one-block-out range is retained. The 24 sector reassignments define the descriptor, not a randomization-test null.

## Results and measurement decision

The arrangement score is positive in all three arms. Only the cross-provider arm has the registered geographic support for an interval.

| Arm | Authentic score | Approximate 95% interval | Positive areas | Context-masked score | Mean raw C | Mean D |
|---|---:|---|---:|---:|---:|---:|
| Apple different-date repeat | 0.176410 | Suppressed: fewer than 10 blocks | 9/10 | 0.191817 | 0.161488 | 0.837340 |
| Google different-date repeat | 0.088126 | Suppressed: fewer than 10 blocks | 7/7 | 0.099889 | 0.060597 | 0.803355 |
| Apple–Google correspondence | 0.390011 | 0.326235–0.445016 | 41/43 | 0.420926 | 0.429791 | 1.023178 |

Mean C and mean D are shown separately; their quotient is not the reported mean of area C/D. None of these scores is a percentage of variance explained. Average-content recurrence is 0.588727 for Apple repeats, 0.507139 for Google repeats and 0.663043 across providers. Content and centered arrangement occupy different feature spaces; their score difference is not a variance partition.

![All area scores, authentic and context-masked inputs](figures/step9_expansion_20261231/primary_area_scores.png)

**The cross-provider result is geographically distributed.** Authentic recurrence is positive in 41 of 43 areas; the smallest area estimate is −0.011621. Dropping any one primary geographic block leaves 0.380002–0.405912. The primary interval is 0.326235–0.445016. All three alternative geographic-block schemes also exclude zero; their lower endpoints range from 0.320329 to 0.328290 and upper endpoints from 0.445189 to 0.448148. This supports the selected-area measurement claim, not national prevalence.

**It survives the tested input changes.** Authentic cross-provider scores across A/A, A/B, B/A and B/B are 0.396598, 0.383258, 0.386660 and 0.393636; every associated interval excludes zero. Under the horizon-context intervention the pooled score is 0.420926 (0.349388–0.482024), with all four grid pairings again positive. Mean raw C falls from 0.429791 to 0.257498 and mean D from 1.023178 to 0.560370. A higher normalized score therefore does not mean the mask improved the representation or preserved all arrangement information.

**The fixed restrictions retain the result.** Offsets within 5 m give 0.402710 (0.339874–0.455659; 42 areas/29 blocks). Removing the one pixelation-flagged quartet gives 0.398551 (0.336940–0.452337; 42 areas/28 blocks). Masked counterparts are 0.433916 and 0.430307. These restrictions change the sampled population and cannot isolate a causal effect of offset or image processing.

**Temporal and acquisition matching remain limited.** Apple same-calendar-month repeats give 0.113304 in three areas; Apple offsets within 5 m give 0.279278 in three areas. Google supports neither restriction. Cross-provider dates within 180 days give 0.494391 in one area. On the five common areas, Apple, Google and cross-provider scores are 0.226733, 0.095653 and 0.459582 respectively, but only four blocks are represented. None of these small strata receives an interval. These are all registered sensitivities; unsupported combinations are explicitly shown in the complete table.

**Physical crop sensitivity is still measurable.** For the same original panorama, the authentic A/B squared descriptor distance divided by mean squared descriptor norm has median 0.126014 for Apple arrangement (IQR 0.099844–0.158373; maximum 0.300837) and 0.113692 for Google arrangement (IQR 0.093590–0.140314; maximum 0.331386). Corresponding content medians are 0.001356 and 0.001278. Under masking, arrangement medians are 0.125079 and 0.121027. These are neither noise fractions nor between-place-normalized phase errors. The observed recurrence is robust to this particular physical grid shift; the descriptors are not exactly invariant under arbitrary heading/cropping changes.

**Earlier evidence is retained, with its different estimand visible.**

| Completed comparison | Reported authentic centered arrangement score | Population and estimand |
|---|---:|---|
| [Earlier Apple baseline](step9_second_provider_results_20261230.md) | 0.072703 | 15 captures, one locality, 26 overlapping quartets; pooled ratio of means |
| Expanded Apple repeat | 0.176410 | 50 captures, 10 new areas, 21 quartets; mean of area ratios |
| [Earlier Google native-7B panel](step9_native7b_results_20261230.md) | 0.371212 | Other-calendar-month all-quartet development comparison in three areas; pooled ratio of means |
| Expanded Google repeat | 0.088126 | 30 captures, seven new areas, nine quartets, conservative gap ≥365 days; mean of area ratios |

The new Google score is numerically much smaller than the earlier panel score. Different areas, gap requirements, offsets, reuse and estimators prevent an isolated causal comparison or formal transfer test of those magnitudes. The earlier magnitude must not be assumed in new populations. Positive within-provider recurrence is descriptive in both new arms; no precise universal across-years stability claim follows.

[Complete registered table](step9_expanded_tables_20261231.md): all 1,690 supported aggregate cells and 650 explicitly unsupported cells, covering 13 readouts, two input treatments, five layout summaries, six strata and three arms. Exact machine-readable effects, per-quartet rows and same-capture diagnostics remain in the bound evidence directory.

### Decision at this checkpoint

- **Admit:** native DINOv3-7B dense/positional arrangement recurrence across Apple and Google observations at the sampled nearby places, under the two tested physical crop grids and fixed controls. This is substantially stronger evidence that the specified arrangement measure tracks place differentiation than the earlier one-locality Apple comparison.
- **Narrow:** within-provider temporal recurrence to positive descriptive evidence; crop robustness to the two tested grids; cross-provider inference to the selected areas and acquisition support. Road geometry, viewing positions, campaign, season, source processing and pretrained-model exposure remain potential contributors. Cross-provider observations are also separated in time, so neither provider nor time has an isolated causal effect here.
- **Unrun here:** sparse atoms, attention and relationship families on this expanded population; an independent encoder lineage; arbitrary physical-heading invariance; independence from a sufficiently expressive content representation; national validity. The inherited protected-geography screen was not independently replayed.

This closes the user-selected expanded experiment. It supports carrying this specific instrument into the final Step 9 claim/reuse contract. It does not certify all five families or initiate another collection campaign.

## Verification, resources and provenance

The independent checker reconstructed all **1,416 moment blocks from 11,328 regional fields**, checked all **61,464 quartet metric rows**, all area/aggregate estimates, the seeded block intervals, leave-one-block-out results and same-capture crop diagnostics. Maximum aggregate discrepancy was 3.04 × 10⁻¹³. It independently checked 64 native-to-regional pools, balanced across providers and view conditions, with maximum float32 discrepancy 9.54 × 10⁻⁷. This is a selected native-pooling check, not a replay of every native tensor or model inference. All rendered pixels and source bindings were checked; the unchanged model canary matched exactly. The numerical pipeline passed on its first complete run.

Actual Claude Fable (`claude-fable-5-2`, medium; saved session `913e7248-0117-48d0-b9cd-e7b36395f459`) reviewed design, statistical implementation, pixelation handling and completed results. It agreed that the registered cross-provider gate passes. The coordinator rejected its categorical claims that provider seams/vehicles cannot contribute and that the mask rules out polar/vehicle artifacts. Shared acquisition geometry, place-dependent processing and horizon artifacts remain possible; the intervention also removes real landscape information. The original opinion and explicit disposition are retained, rather than silently treating the review as unanimous or causal validation.

| Measured stage | Wall time | Measured output/read cost |
|---|---:|---|
| Full remaining Google exact-ID metadata batch | 1,801.31 s | 3,569 requests, 29.72 MB response payload |
| Original Apple image batch | 740.77 s | 243 captures, 360.02 MB response payload |
| Missing Apple/Google image batch | 521.12 s | 258 captures, 160.52 MB response payload |
| Qualified rendering | 563.44 s | 11,328 views |
| Independent rendering check | 264.73 s | 2.885 GB read, zero uint8 disagreement |
| Native extraction | 1,377.19 s | 113.081 GB output; peak 27.899 GB RSS and 13.656 GB VRAM |
| Positional moments | 144.13 s | 4.329 GB new output; 11.893 GB regional/receipt reads |
| Fixed statistics | 31.54 s | 4.319 GB moment reads |
| Independent numerical check | 105.73 s | 19.522 GB reads |
| Final Fable opinion | 58.07 s | Reported list-price estimate $6.6302; actual account charge unknown |

All MB/GB here are decimal. The sequential render-through-check driver took **43.75 minutes**, including admission/launch overhead. Collection and preparation stages overlapped and must not be summed as end-to-end elapsed time. At the final measurement snapshot the expansion directory occupied **121.305 GB of logical file sizes**, excluding reused source/model archives outside it; EXTERNAL_2 had 622.687 GB free. No original data or precision was sacrificed, and no paid compute or new storage was used. Retained original and unused alternative imagery are included. Later report files add only a small amount.

The four Fable calls report list-price estimates totaling **$17.3883**; actual account charges, credit consumption and Codex-worker charges are unavailable. These are recorded estimates, not user-set spending limits. Bounded Sol/Luna workers performed implementation, photographic screening, metadata/support and cost extraction; the coordinator adjudicated exclusions and interpretation. Exact receipts and write scopes are retained.

Two operational repairs precede effects: the first acquisition launch had a SQL parenthesis error before any network requests, fixed once; the photographic finalizer needed one schema-key correction (`visual_reason` to `reason`) without changing decisions. Its first attempt read 732.547 MB; the next attempt had that same forecast because contact-sheet references are hashed repeatedly. The read overrun is recorded separately from numerical correctness. A descriptive support table initially paired the wrong endpoints for repeat-offset summaries; the coordinator caught it and the worker corrected it before reporting. No cohort selection, exclusions or effect arithmetic changed. The final measurement and numerical check needed no retries.

The [published checkpoint](qualification_step9_expanded_checkpoint_20261231.json) binds the protocol, frozen cohort, extraction, effects, independent checks, reports and Fable disposition. Full source and data receipts remain on the mounted data disk. The analysis plan was frozen before expanded feature outcomes, SHA-256 `3a5530f7f04b9fa1b564b96a0cb7a9c1995f0a8ac3ab62417d89eb84b8abe081`. The evidence directory is `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_decisive_expansion_20261230`.

The selected task ends with this experiment and its explicit interpretation. The final 9T3 five-family claim/reuse contract and Step 10 national extraction/storage pilot remain separate user-managed handoffs. Automation remains paused.
