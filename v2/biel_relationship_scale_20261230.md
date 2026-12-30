# Biel: relationships between places across walking scales

The bounded comparison is complete. It makes the added pedestrian relationships
measurable across the retained family descriptions, while preserving every local
description and network context. It does not choose one scale for Switzerland or
decide whether network information should be retained.

The clearest descriptive pattern occurs at 800 m: all 23 eligible observer
locations have a smaller dense-content distance to the network-near place than
to the matched detour place. Results at 100–400 m and across other measurements
are mixed. The 800 m result uses only nine distinct detour locations and is
acquisition-concentrated; it is not 23 independent replications.

[Visual result and mapped examples](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/relationship_scale/index.html)
· [Curve figure](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/relationship_scale/relationship_scales.png)
· [Existing five-family map](http://127.0.0.1:8771)
· [Frozen contract](biel_relationship_scale_contract_20261230.md)

## What was compared, and why

Each comparison starts at an observed panorama. Two other panoramas are nearly
the same straight-line distance away, come from the same recorded acquisition
month, and have comparable admitted angular coverage. One is reachable within
walking radius R; the other requires more than 2R on the saved pedestrian graph.
Both attachment offsets are used conservatively in defining these arms. Saved
network distances run between projected positions; the offsets are not verified
walking access paths. Visibility is not measured.

This distinguishes geographical relationships that a circular spatial average
would treat alike. For example, a metadata-selected 100 m comparison has members
64.7 and 62.2 m from the observer in a straight line, but 85.2 and 401.9 m away
on the network. A selected 800 m example has members 472.5 and 475.5 m away in a
straight line, versus 747.3 and 2,092.8 m on the network. These examples were
selected by identifiers, without looking at their feature outcomes.

The exercise answers a relationship question. It is not a neighbour-only
prediction test, an estimate of incremental predictive benefit, or evidence of
causal connectivity. Walking distance provides a pedestrian-relevant scale;
these Google camera positions and descriptions do not establish actual human
movement, eye height, perception, or a unique bodily resolution.

## Population and matching support

The fixed bank contains 2,600 Google panoramas, including 1,212 core targets, with
four 518-pixel, 90-degree faces each. The selected contrasts use the existing
full-precision positioned measurements. No imagery, model inference, training,
source precision change or national production was added. Protected test data
remain excluded.

Primary comparisons require the contributors' recorded month to differ from
the observer's. This reduces the obvious same-drive continuity problem, but a
recorded month is not a verified independent acquisition campaign. Same-month
comparisons remain a separate sensitivity. Within each stratum, Euclidean
distances differ by at most 5 m and angular-band coverage by at most 0.05.

| Walking radius R | Primary triplets | Observer locations | Occupied 500 m blocks | Distinct contributor locations | Maximum reuse of one contributor |
|---|---:|---:|---:|---:|---:|
| 50 m | 1 | 1 | 1 | 2 | 1 |
| 100 m | 11 | 9 | 6 | 19 | 2 |
| 200 m | 22 | 18 | 4 | 26 | 7 |
| 400 m | 30 | 18 | 5 | 40 | 6 |
| 800 m | 29 | 23 | 5 | 30 | 14 |

The 50 m primary cell is **unsupported**, under the frozen requirement of at least
two occupied 500 m blocks. The other cells are reportable descriptions, not
adequately powered independent validation populations. Across scales, the
primary arm has 59 distinct observers; counts cannot be added as independent N.

There are 342 main triplets across both month strata, plus 139 near-near and 119
far-far reference triplets. References are restricted to observer/radius/stratum
cells that have a main comparison. Their coverage is thinner still: the primary
far-far reference has multi-block support only at 400 m. All 600 triplets reduce
to 1,099 distinct target-contributor pairs and 478 participating panoramas.

Mean Euclidean mismatches at 100/200/400/800 m are 2.54/1.94/2.72/2.25 m. The
minimum realized far/near network-distance ratios are 2.34/2.32/2.15/2.17.
Censored or unresolved network relations in the original shells number
0/0/10/160/350 at 50/100/200/400/800 m. They were excluded and were never
classified as disconnected or assumed to be physical barriers.

## Separate family readouts

The reported contrast is distance to the detour place minus distance to the
near place. Positive values mean the near place resembles the observer more.
Triplets are first averaged within each observer, then observers are weighted
equally. Values from different rows have different units and must not be
compared as effect sizes or combined into a score.

| Readout | 100 m | 200 m | 400 m | 800 m |
|---|---:|---:|---:|---:|
| Dense content, squared distance | +0.018374 | −0.049223 | +0.015396 | +0.620762 |
| Sparse atom content, squared distance | −0.006059 | −0.004533 | +0.013296 | +0.009060 |
| Dense positional K2, unit-kernel distance | +0.048921 | −0.010130 | +0.021028 | +0.059970 |
| Sparse positional K2, unit-kernel distance | +0.028105 | −0.043125 | +0.017040 | +0.040175 |
| Layer-12 attention mass, squared distance | +0.011431 | +0.002191 | +0.003351 | −0.003393 |
| Layer-12 attention K2, unit-kernel distance | −0.046822 | +0.013933 | −0.084258 | −0.029666 |
| Within-face touch fraction, absolute difference | +0.007937 | +0.001240 | +0.010582 | −0.001165 |
| Within-face ordered-depth fraction, absolute difference | −0.018882 | −0.006403 | −0.010403 | −0.013362 |
| Within-face directed-occlusion fraction, absolute difference | +0.000227 | −0.002921 | −0.032733 | −0.005980 |

There is no uniform sign across families or scales. At 800 m, dense content
remains positive under unit normalization (+0.398394) and in all five 500 m
block means. The dense and sparse positional K2 means are positive there, but
their block signs are mixed. No scale or layer was selected for superiority.

The apparent strength at 800 m needs its denominators: 22 of its 23 observer
locations compare against August 2024 contributors; the remaining observer
compares against December 2022. Only nine distinct detour panoramas occur, with
one contributor reused 14 times. The result is localized and dependent even
though all 23 dense-content target means are positive.

The same-month curves differ from the primary curves, reinforcing the need to
retain acquisition sensitivities. Street-alignment sensitivity retains the
positive 800 m dense-content contrast (+0.690638 across 13 targets). This is a
street-bearing proxy only: absolute camera headings remain unbound, so actual
crop phase is not controlled. All selected triplets already exceed the fixed
0.90 coverage sensitivity threshold, so that sensitivity adds no new evidence.

Raw K2 magnitude is consequential. At 800 m, the dense raw K2 contrast is
0.036275, consisting of a contributor-self difference of 0.034906 minus a
twice-cross difference of −0.001369. Unit K2 is therefore reported alongside
raw self/cross terms. K2 and K3 are positional measurements conditional on the
four-view crop phase, not configuration independent of content.

Attention preserves raw measured CLS part mass, not unit mass per face. Heads
remain channels within each layer; part IDs are not cross-image coordinates.
Relation fractions retain separate denominators: participating panoramas have
112 known touch entries, 39–112 known ordered-depth entries and 27–78 known
occlusion entries. Unknown and absent entries are not counted as negatives;
indeterminate observed categories remain in the denominators. No selected
triplet was missing a required finite rate. There are no measured cross-face
relations. Parent-level historical photograph quality is unknown throughout,
so no tunnel-free claim or invented quality sensitivity is made.

## Verification, cost and stopping point

Actual Claude Fable supplied the bounded design opinion. Its accepted changes
include the >2R detour arm, different-month primary arm, K2 magnitude
decomposition and within-arm yardsticks. Its assertion of per-face normalized
attention mass was rejected against the source contract. Its opinion is
separate from numerical validation.

Sol independently checked fixture arithmetic using explicit tiny K2/K3 tensor
features, attention layer indexing, zero/missing handling, and the amended
metadata selection. Six actual scored pairs agreed within 2.3×10⁻¹⁶; all 600
triplet joins were exact. Independent reconstruction of 1,338 target means,
927 primary summary rows and 275 grid block means agreed within 1.2×10⁻¹⁶.
The receipts are linked in the
[checkpoint](qualification_biel_relationship_scale_checkpoint_20261230.json).
The old graph and source-bank validations were reused, not repeated.

The 32-pair timing pilot took 0.324 s and peaked at 0.585 GiB RSS. The single
full pass took **9.621 s**, peaked at **2.672 GiB RSS**, and accessed **10.716 GB**
of logical selected rows. The operating system reported zero physical read bytes
for that process because the bank pages were cached. Metadata preparation took
82.685 s and peaked at 0.722 GiB; two standard memory-gate admissions added their
normal waiting time. These are stage costs, not total agent work or total I/O.
Source-size receipts do not include every metadata hash reread. All new local
artifacts together are approximately 5 MB, before final receipts; no original
data were deleted. Fable ran for 47.99 s and reported a list-price estimate of
$11.1144; actual account credit charges are unknown.

Before any outcome reads, one metadata-only amendment restricted references to
main-comparison cells and corrected a theoretical logical-read ceiling from
1.1 TB to 2 TB. All 342 main triplets were unchanged; the amendment reduced
actual unique pairs from 11,923 to 1,099. Superseded metadata receipts are
retained. This was not an outcome-driven threshold change or a user monetary cap.

This task ends at the checked descriptive table, curves and spatial examples.
The local map and its network contexts remain available irrespective of these
results. Meaningful named landscape qualities, exact-instrument qualification
in the separate Step 9 lane, national coverage and nationally defensible
body-relevant maps remain unfinished. No new collection, fit, national run or
heartbeat has been launched as an automatic successor.

## Evidence and reproduction

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/relationship_scale/`.

- `selection.json`, `triplets.parquet`, `pairs.parquet`: frozen identities,
  metadata matching, source bindings and the pre-outcome amendment.
- `pair_values.npy`, `triplet_deltas.npy`, `score_binding.json`,
  `score_receipt.json`: all 93 separate raw/unit/self/cross/component columns.
- `summary.parquet`, `target_means.parquet`, `block_means.parquet`,
  `month_results.parquet`, `K2_decomposition.parquet`, `balance.json`:
  complete prespecified summaries, including secondary layers and moments.
- `independent_pair_check.json`, `independent_selection_check.json`,
  `independent_results_check.json`: independent changed-path verification.
- `fable/`, `review_disposition.json`: actual review and coordinator disposition.

Use the conda environment and
`scripts/landscape_qualification/national/biel_relationship_scale.py` stages.
`prepare` reuses a frozen selection; `score` verifies bindings and resumes done
pairs. `summarize` and `plot_biel_relationship_scale.py` consume the saved outputs.
Keep the immutable original banks and the selection receipts together.
