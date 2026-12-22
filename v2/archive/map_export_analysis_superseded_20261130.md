# Superseded map-export analyses — 2026-11-30

**ARCHIVED / SUPERSEDED.** The user rejected the local pairwise AUROC comparison because it tests the wrong question for this deliverable. Its removal from accepted RESULTS records a rejected estimand, **not a discovered arithmetic failure**. The numerical verification receipts remain preserved. Do not present the 54.5% / 57.1% AUROC figures as the requested spatial concordance result, category-recovery percentages or the final graph.

The replacement instruction is to recover the previously established spatial-concordance analysis and its provenance, compare only the main national Atlas visual-character map with the adaptive 30-capture / 200-region map, and provide a minimal dark figure. At the time of this archive, that replacement is in progress; no replacement value is accepted here. The user's reference to the earlier roughly fourfold result is a retrieval target, not authorization to force a value or silently change the metric.

The earlier September multi-panel historical evidence and the six-setting region-classifier comparison are also superseded **as export deliverables**. Their methods, model generations and stored results remain distinct records; this change does not establish that their calculations are false. Keep those records out of the final two-map graph. Preserved artifact roots: `outputs/map_exports_20261130/quantitative_analysis/` and `outputs/map_exports_20261130/spatial_analysis/`.

The visual-character exports have separately been clipped to the Swiss boundary. That display correction does not retroactively change the original source-map AUROC cohort or scores.

## Exact section removed from v2/RESULTS.md

The following text is reproduced verbatim. Its relative links retain their original context in `v2/RESULTS.md`; use that original base when following them.

## 2026-11-30 — Two national maps: local spatial correspondence with STL

The fixed national Atlas visual-character display and the **adaptive 30-capture / 200-region** map both show **modest positive local correspondence** with STL. This is direct spatial agreement of mapped values, not a trained classifier or percentage of STL categories recovered.

| Requested map | Pairwise agreement (AUC) | Descriptive 95% spatial-block interval |
|---|---:|---:|
| National visual character, actual displayed Oklab colours | 0.5450276267 | 0.5369841389–0.5538296989 |
| National adaptive30, K200 membership | 0.5706826604 | 0.5574575339–0.5827812815 |
| Random ordering reference | 0.5 | — |

**Scope and fixed method.** The two maps share 16,476 supported centres from the original 23,991 observed 1 km STL-covered cells (≥20 historical image rows per cell), retaining all 39 reference categories: 38 STL types plus lake fill. The 7,515 transparent character-map pixels are excluded from both comparisons; regionalization adds no exclusions. All 367,043 unique location pairs at 1–5 km separation are enumerated (204,015 same-STL, 163,028 different-STL). Within each of 13 exact squared-distance strata, the AUC is the probability that a within-STL pair has greater map similarity than a between-STL pair, counting ties one half. Fixed geometric pair counts weight the strata. Visual similarity is negative Euclidean distance in the actual uncomposited displayed Oklab coordinates; regional similarity is same versus different saved region ID. No classifier or new model was fitted, and no parameter was selected from results. Before any outcomes, a source-alignment audit corrected colour lookup to the same northeast half-open convention used by STL and region grids; superseded protocol v1 remains preserved.

**Limits.** This is local pair structure, not 39-way label accuracy, complete polygon recovery or end-to-end generalization. Common categories/areas contribute more pairs. Matching geographic separation does not remove every spatial confound. The two scores have different granularity; identical scores receive half credit. The national character source is the actual lossy 50 m WebP display, including its existing Gaussian splat, rather than the full underlying model vectors. Alpha is a support mask, not a confidence weight. Intervals use 200 paired resamples of 460 midpoint-based 10 km blocks, all valid. They are conditional and descriptive: pairs sharing endpoints and adjacent blocks remain dependent, no maps are refitted, and there is no independent spatial-null significance test. K200 has no original stability diagnostics at that exact cut; this STL measurement does not replace them.

**Evidence.** Model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`; [frozen v2 protocol](../outputs/map_exports_20261130/spatial_analysis/spatial_recovery_protocol.json), [results](../outputs/map_exports_20261130/spatial_analysis/spatial_recovery_results.json), [independent verification](../outputs/map_exports_20261130/spatial_analysis/spatial_recovery_VERIFIED.json), [figure and full caption](../outputs/map_exports_20261130/index.html). Result SHA256 `34d17ab73a9e15d53aa8d3ce9d2e2c117a9dda576a1cf54fa8ccb44b4c89b31b`. Independent sklearn replay reproduces both scores exactly and all 200 bootstrap draws within 2.22e-16; source pixels, colour conversion, region membership, support and pair geometry were independently checked.

