# V2 localizability: query-centred pilot, 2026-09-29

## Question and unit

For an observed place-cell profile, do its nearest visual analogues occur nearer
the photographed place than a place drawn from the same observed Swiss coverage?
This is geographic predictability of exterior visual character, not a measure of
intrinsic dimension, beauty, identity, or ecological importance. The pilot unit
is each of the 40,570 accepted adaptive place cells, represented by all 1,024
retained-atom direction scores. A cell profile aggregates eligible photographed
exterior parts; cells are not equal-area samples.

The v1 statistic, minus log of the geographic spread *among* an image's visual
neighbours, can be high when all neighbours cluster far from the query image.
The new statistic compares every visual neighbour to the query's actual location.

## Primary statistic

Let `N_k(i)` be the k closest other cells to query i in the complete 1,024-score
Euclidean profile metric. Donors at a short geographic distance from i are
excluded to prevent same-street repetition; that exclusion distance is varied.
Let `F_i(r)` be the geographic distance CDF from i to a spatially balanced draw
of observed donor cells, subject to the same exclusion. For every occupied
1-km spatial block, donor cells share one unit of prior mass. Sensitivities use
0.5- and 2-km blocks and a separate unbalanced cell prior.

The score at visual-neighbour extent k is

`A_i(k) = 0.5 - weighted_mean_{j in N_k(i)} F_i(distance(place_i,place_j))`.

Weights prevent a dense capture block from contributing k votes simply because
it contains k adaptive cells. This is a Mann-Whitney proximity advantage:
`A=0` under independence of visual profile and geography; `A=0.25` means a
visual analogue is geographically closer than a spatial-prior draw about 75%
of the time. Negative values mean appearance misleads. It uses no chosen
geographic target radius. A separate distance-enrichment curve at multiple
radii will show *which spatial scales* create any advantage.

The visual-neighbour extent is not silently selected. Compute a log-spaced
ladder from 32 to 1,024; show the curve and its spread, and only use a single
map colour if the empirical ladder supports a stable summary. Approximate
neighbour retrieval, if used, is evaluated against exact 1,024-score neighbours
on held-out queries before interpretation. The old v1 spread and a naive
unbalanced nearest-neighbour score are comparison diagnostics.

## Controls and limits

1. Use only the accepted exterior-cell generation and its LV95 coordinates;
   preserve input ids, counts and hashes.
2. Compare the equal-block prior against unbalanced cells and block-size
   sensitivities. Report Monte Carlo error of the prior draw.
3. Mask same/nearby locations at several short distances. Report how much
   support remains rather than filling unsupported cells.
4. Repeat neighbour scoring with donors from a different dominant capture
   source. Dominant source is only a proxy: it cannot replace source-split cell
   profiles. A later source-split test is required for a strong capture claim.
5. Permute the profile-to-location assignment within dominant source groups.
   This preserves the main source-geography imbalance while severing the
   visual-place association. Use geographic block resampling for uncertainty.
6. Do not name a cell "localizable" solely because it scores high. Inspect its
   source mix, geographic analogues, exterior photographs and the null gap.

The outputs are an exploratory per-cell table, a k/exclusion/prior/source
sensitivity and null report, and visual maps. Promotion to an accepted v2 field
requires measured retrieval quality, a stable interpretation over those choices,
and predictive advantage beyond the source-preserving null. Unsettled cells
remain uncertain rather than being coloured as a strong result.
