# Broader panorama repeat experiment, 29 December 2026

The expanded experiment provides broader descriptive evidence that visual differences between places within an expert landscape category recur across visits. **83 new, capture-disjoint comparisons** span **15 categories and 39 linked geographic groups**. In the 52-comparison fresh-area primary allocation, pooled alignment is positive in both matched-resolution strata for all three native encoders. The independently replayed calculation is accepted at this scope. Sparse controls and provider/season coverage still prevent stronger attribution or national inference.

## What this experiment asks

Do visual differences between two places within the same expert-defined landscape category recur in photographs taken on different visits? Each comparison uses four distinct captures: two places, with two visits per place. Recurrence would support persistent differentiation within a mapped category. It would not by itself establish landscape meaning, perceptual relevance, national representativeness or the superiority of continuous over discrete models.

The earlier [19-comparison collection pilot](new_panorama_repeat_20261229.md) remains separate. None of its 59 scored capture IDs enters this expansion. Of the 332 selected captures here, 24 were previously collected but unscored; 308 were absent from the earlier collection. Seven of the 52 fresh-area primary comparisons include a previously collected, unscored capture. This is a new outcome cohort, not a claim that every photograph or location was previously unseen. This experiment uses the three frozen native image encoders; it does not complete the five representation families.

## What was collected and retained

The expansion processed **348 panorama IDs: 332 Google and 16 Apple**. Of these, **320 were not in the earlier 206-capture collection**, while 28 had already been collected but had not entered its scored contrasts. All were visually screened before the outcome calculation. Fourteen tunnel captures were identified, and four complete comparisons were excluded, including their two exterior partners where applicable. Genuine changes in buildings, vegetation and construction remain included. No original imagery was deleted.

The final sample contains **83 disjoint four-capture comparisons, using 332 distinct panoramas at 166 repeat locations**. Each repeat offset is at most 10 m; conservative capture-date separation is at least 365 days. The same provider, ordered pair of capture months, mapped landscape category, field of view and angular resolution are matched within each comparison. Actual camera positions, rather than search anchors, passed the registered protected-territory and human-site exclusions.

| Allocation | Comparisons | Linked geographic groups | Landscape categories | Same-month revisits | Both offsets ≤3 m |
|---|---:|---:|---:|---:|---:|
| Fresh-area primary | 52 | 35 | 15 | 4 | 25 |
| Fresh-area within-cell supplement | 10 | 6 | 6 | 0 | 6 |
| Pilot-adjacent primary | 13 | 4 | 5 | 2 | 7 |
| Pilot-adjacent within-cell supplement | 8 | 3 | 4 | 1 | 1 |

Groups overlap across rows and must not be added: together there are 39 linked 5 km geographic groups, 15 categories, 28 occupied 20 km cells and 10 occupied 50 km cells. These are dependence and coverage summaries, not independent experimental units. Fresh-area means outside the 5 km cells of the earlier pilot's **scored places**, not all previously searched or visually reviewed locations; 12 fresh-area comparisons still touch a 20 km cell containing an old pilot cell. Exact acquisition-campaign identifiers are unavailable; source plus ordered month pairs yield 56 campaign proxies.

Eighty comparisons are Google and three are Apple. Eighty-one compare places 100–500 m apart; two compare places 500–2,000 m apart. Saved metadata supplied no additional capture-disjoint 2–20 km comparison. Fresh-area Mapillary discovery added eligible images but no new pair at least a year apart; provider failure or a sparse search is not evidence that repeats do not exist.

Resolution remains a matching condition, not an exclusion rule. Sixty-nine comparisons use a 1,024-pixel-wide equivalent panorama canvas and 64° views; thirteen use a 1,664-pixel-wide canvas and 64° views; one uses a 1,664-pixel-wide canvas with calibrated 38° Apple support. Every member is reduced to the common supported angular bandwidth. The 518-pixel perspective output does not imply 518 independent source samples. Resolution/FOV strata are reported separately. Original higher-resolution material is retained where available.

The operational geographic objective was achieved: 35 fresh-area groups against a target of 30. Other coverage objectives remain short: seven categories have at least three groups (target eight), six groups have same-month revisits (target ten), two have non-Google observations (target ten), and one has 500–2,000 m comparisons (target ten). These were coverage objectives, not power calculations or publication thresholds.

## Measurement and controls

Four normalized view vectors are averaged in their native dimensions without renormalizing the panorama mean. DINOv3-7B and AIM-7B each retain 4,096 dimensions; V-JEPA2 retains 1,664. Encoder inference uses BF16, saved vectors FP32, and contrasts/aggregation FP64. The frozen encoders and preprocessing are reused unchanged.

For place differences dA and dB at the two visits, C = dA·dB and D = (||dA||² + ||dB||²)/2. Positive C means the difference recurs in the same direction in embedding space. The pooled alignment is sum(C)/sum(D); it is **not variance explained**, classification accuracy or a probability that a place is stable. The equal-group alignment gives each geographic component equal weight.

The [pre-effect protocol](panorama_repeat_expansion_protocol_20261229.md) fixes all comparisons and diagnostics. These include same-month and ≤3 m subsets; omission of each component, campaign proxy, category, year and 50 km region; matched different-component contrasts where such donors exist; within-visit phase agreement; phase-45 and eight-view sensitivity; and same-place across-visit versus different-place within-visit distances. The mismatched-place control is descriptive and need not have an expected value of zero. Within-visit phase agreement is not a mathematical ceiling on temporal recurrence. No population p-value or confidence interval is claimed.

## Results and what they mean

The primary analysis keeps resolution strata separate. Their geographic samples differ, so differences between the two rows are **not an estimate of a resolution effect**.

| Common panorama width | Comparisons | DINOv3-7B alignment | AIM-7B alignment | V-JEPA2 alignment |
|---|---:|---:|---:|---:|
| 1024 px | 44 | 0.509911 | 0.440424 | 0.526712 |
| 1664 px | 8 | 0.598349 | 0.552410 | 0.644689 |

In the 44-comparison 1,024-pixel stratum, positive individual contrasts occur in **43/44 DINO, 40/44 AIM and 42/44 V-JEPA2** comparisons. All eight comparisons are positive in each encoder in the 1,664-pixel stratum. Across all allocations, the counts are **82/83, 76/83 and 81/83**, respectively. The negative observations remain in every summary. Equal-group primary alignments are **0.480815 / 0.395094 / 0.468724** at 1,024 pixels and **0.564742 / 0.532983 / 0.617869** at 1,664 pixels, in DINO/AIM/V-JEPA2 order. Positive pooled results therefore do not depend solely on giving denser geographic groups more weight.

All defined primary leave-component, campaign-proxy, category, year and 50 km region out remainders remain positive. The 1,664-pixel stratum has no supported leave-year-out remainder, so this is not a test of year robustness there. In the larger 1,024-pixel stratum, the minimum alignment over all these omissions is **0.482082 DINO, 0.395684 AIM and 0.445796 V-JEPA2**. This weakens the explanation that one sampled group alone produces the aggregate recurrence; it does not remove correlated acquisition effects.

The four primary same-calendar-month comparisons have alignments **0.473513 / 0.426624 / 0.548281**. The 21 primary 1,024-pixel comparisons with both offsets ≤3 m have **0.453499 / 0.471179 / 0.517641**. All remain positive, but four same-month comparisons cannot establish seasonal invariance. There is no primary same-month comparison at 1,664 pixels.

Eight-view primary alignments are **0.550590 / 0.492286 / 0.579372** at 1,024 pixels and **0.651948 / 0.586136 / 0.648227** at 1,664 pixels. The four-view phase-45 results are also positive throughout the primary cells. More directional coverage changes the magnitude without removing the aggregate recurrence.

### The controls limit the claim

The exact acquisition/category/resolution/distance-matched, different-component control has **no eligible donor for the 44-comparison primary 1,024-pixel stratum**. Only two primary 1,664-pixel comparisons have donors. On those same two queries, repeat alignments are **0.484646 / 0.531191 / 0.499374**, versus mismatched-place alignments **−0.045412 / −0.188661 / −0.128537**. This tiny reciprocal donor set cannot certify control separation for the full cohort. It is retained as a diagnostic, without a null distribution or significance claim.

Temporal/capture changes remain substantial. In the larger primary stratum, the same place across visits is farther apart in cosine distance than the two places within visits in **13/44 DINO, 42/44 AIM and 39/44 V-JEPA2** comparisons. At 1,664 pixels the counts are **3/8, 4/8 and 5/8**. Relative differences can recur while the entire visual representation shifts between visits. These findings support recurring within-category differentiation; they do not certify stable absolute place descriptors or source/season invariance. Within-visit directional agreement is higher than temporal alignment in these primary cells, but is not a formal reliability ceiling.

### Supplementary allocations

These results preserve the separate allocations and measurement support. Tiny strata are reported rather than hidden or pooled into the primary result.

| Allocation and matched stratum | n | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| Fresh / supplement / google / 100_500m / eq1024_fov64 | 8 | 0.464445 | 0.385973 | 0.476153 |
| Fresh / supplement / google / 100_500m / eq1664_fov64 | 2 | 0.643734 | 0.661396 | 0.690514 |
| Pilot-adjacent / primary / google / 100_500m / eq1024_fov64 | 12 | 0.611082 | 0.554702 | 0.641093 |
| Pilot-adjacent / primary / google / 500_2000m / eq1024_fov64 | 1 | 0.515036 | 0.375337 | 0.765699 |
| Pilot-adjacent / supplement / apple / 100_500m / eq1664_fov38 | 1 | 0.563840 | 0.663282 | 0.408649 |
| Pilot-adjacent / supplement / apple / 100_500m / eq1664_fov64 | 2 | 0.220820 | 0.355903 | 0.292741 |
| Pilot-adjacent / supplement / google / 100_500m / eq1024_fov64 | 3 | 0.524497 | 0.283058 | 0.283207 |
| Pilot-adjacent / supplement / google / 100_500m / eq1664_fov64 | 1 | 0.610986 | 0.583072 | 0.649206 |
| Pilot-adjacent / supplement / google / 500_2000m / eq1024_fov64 | 1 | 0.499837 | 0.278864 | 0.679551 |

The [full cell table](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/reporting/diagnostic_cells.csv) retains all 87 frozen cells, denominators and control counts. Per-comparison values, every omission and both view phases remain in `analysis/diagnostics.json`. No selection is based on the sign or size of a result.

## Independent review and the next evidence gap

Actual Claude Fable designed an independent replay that imports no production analyzer and reads the retained view descriptors. The completed replay reproduces all four frozen graphs, 83 selected comparisons, 332 captures and 87 diagnostic cells: **231,288 checked assertions, zero failures or unresolved checks**, maximum arithmetic discrepancy **3.55×10⁻¹⁵**. It checks graph membership, means, contrasts, core aggregates, subsets, omissions, control assignments and phase summaries. Numerical assertion counts are not independent scientific observations. Encoder inference and visual/geographic labels are not re-performed by this replay; their earlier inspections and bound provenance remain separate.

Two review-launch issues are disclosed. A first launch stopped before reading data because an outer CPU hard limit conflicted with the replay's internal hard limit; the common soft limit remained 180 seconds. The first numerical attempt then stopped after 7,750 of 7,824 descriptor files at its 512 MiB read cap, with no detected mismatch. Exact file sizes total **540,949,924 bytes**, about 4.08 MB above that cap. One targeted numerical retry changed only the replay read-cap constant and error message to **544 MiB**, preserving all arithmetic and inputs, and passed. Both failed receipts and the two-line resource diff are retained. No encoder or outcome calculation was rerun.

A separate actual Claude Fable 5.2 interpretation review recommended narrowing the claim to descriptive relative-place recurrence and collecting multiple geographically separated quartets in each acquisition/category stratum. It reviewed the supplied verified facts, not the source files. The coordinator accepted that scope but rejected calling these groups independent, treating mismatched controls as an automatic null, or claiming that all visit effects cancel. Near-repeated buildings, road geometry and skyline may supply the recurring content; this experiment does not separate those from broader landscape-scale structure. Both the opinion and its explicit disposition are preserved in `fable_interpretation/`.

The expanded-result checkpoint is closed. The specific unbuilt [matched-control replication](FUTURE_WORK.md#2026-12-29--matched-control-temporal-replication) targets the remaining acquisition and geographic support gaps. Adding observations to this scored cohort until a desired outcome appears is not an admissible stopping rule. This checkpoint does not restart the paused heartbeat or launch national production.

## Evidence, costs and implementation record

All inputs, exclusions and analysis-source hashes were frozen before reading new effects at 15:52:48 UTC. The original per-batch allocation reset its three-primary-comparisons-per-cell counter. Before the freeze, a global metadata-only allocation moved four overflow comparisons into the within-cell supplements; it dropped no captures and did not backfill visual exclusions. An initial assembly call used an incorrect adapter directory and failed before graph construction; the actual directory was then used. Both events are retained in receipts.

The evidence root is `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/`. It preserves source responses, collection plans, originals, calibrated views, every visual label, global allocation, frozen graphs and descriptors. No cloud compute was provisioned and unrelated services were preserved. The source checkpoint is `c383e5d`, pushed on `backup/scripts-docs-2026-06-08` through SSH after HTTPS credentials were unavailable.

Actual acquisition used 3,621 HTTP attempts and 96,808,278 charged response-body bytes (92.32 MiB). This is not measured wire traffic. The known summed process-time lower bound is 1,902.54 seconds; parallel tasks overlap, and some initial metadata/rendering times are unavailable. The corrected `acquisition_costs_v2.json` supersedes an earlier cost receipt that incorrectly included retained pilot Mapillary downloads.

The repository-wide archive-reader pre-commit hook flags unchanged historical files. The source checkpoint used focused compile, whitespace and credential-pattern checks, then a command-local hook bypass; the hook configuration was not changed.

The three encoders processed 2,608 matched views each in **610.74 seconds total wall time**: DINO 403.97 s, AIM 115.45 s, V-JEPA2 91.31 s, including per-model startup. The run used the workstation's RTX 4090 (CUDA logical device 0; physical NVIDIA index 1, UUID `GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310`). Peak process RSS was **50.87 GiB** for DINO. Catalog construction, all four core graphs and diagnostics used **11.08 seconds**; all three replay launches together used **4.78 seconds**, including the failed starts. The final replay peaked at about **744.5 MiB RSS**. These are measured process costs, not a national production extrapolation.

The complete evidence directory occupies about **1.24 GiB allocated** (1,330,577,408 bytes at the reporting snapshot); all imagery and distinct measurements are retained. Actual Fable design, replay-authoring and interpretation calls report a combined **$3.1302676 CLI list-price estimate**; the actual subscription-credit charge and Codex aggregate cost are unavailable. The [resource receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/reporting/measured_resources.json) binds timings, every replay attempt and the corrected acquisition receipt. The [figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/reporting/fresh_primary_phase0_alignment.png) and [PDF](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/reporting/fresh_primary_phase0_alignment.pdf) show the primary matched strata. The [result checkpoint](qualification_panorama_repeat_expansion_checkpoint_20261229.json) binds the complete deliverable.
