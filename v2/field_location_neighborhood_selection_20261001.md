# Neighborhood-driven field-location selection — executed exploratory method

This records the method executed on 2026-10-01 after the user clarified that neighborhood evidence must **change the selected locations and images**, and must identify cross-axis combinations. It is not a preregistered confirmatory experiment. The earlier photograph-based atlas is preserved as the baseline.

## Population and estimand

Search every parent panorama center in the existing Swiss-covered, scored panorama frame. Google, Apple and the two declared Mapillary panorama cohorts are included; Mapillary IDs are deduplicated across cohorts. Use the 16 existing review directions, variance-leading directions included, without claiming an exhaustive search of all 1,024 directions. The frozen masked-view axis scores are unchanged. A parent contributes its fraction of recorded views in each global score band, its mean score and its mean squared score. Missing/excluded directions are not inferred.

This targets spatially recurring **observed photographic qualities**, not an equal-area geographic population, all environmental qualities, independent capture replication or current field accessibility.

## Neighborhood evidence and selection

1. Evaluate exact circular neighborhoods at every parent camera center with a bounding-tree range sum. No spatial bins, neighbor caps, approximate search or dense all-pairs matrix determine these neighborhoods.
2. Exclude the nominated parent from corroboration. Give each neighboring parent weight equal to the reciprocal count of corpus parents within 25 m of that neighbor, including itself. A parent's recorded directions share its weight. This reduces local capture-density dominance but does not identify independent sequences, dates or sources.
3. Measure target-band occupancy at 100, 250 and 500 m. These represent a local-to-broader neighborhood sensitivity ladder; they are not inferred place boundaries or the visible extent of a panorama. Larger/rural views can extend beyond these camera-location neighborhoods.
4. Require at least five other parents and three distinct camera coordinates at each radius. Require at least half the weighted recorded-view mass in the target band at each radius. These are interpretable exploratory minimum-corroboration and majority rules, not power calculations or validated certification thresholds. Poorly sampled places can fail for lack of evidence.
5. Rank by the **minimum** target-band occupancy over the three radii. This conservative ranking deliberately prioritizes persistent contrasts over local heterogeneity; it does not imply that heterogeneous environments are unimportant.
6. Select up to 12 low, 6 middle and 12 high locations per direction, suppressing further nominees within 500 m of an already selected nominee in that panel. Quotas are inherited review allocations. Spacing reduces repetitive examples, not spatial dependence. Unsupported categories remain short. Cross-axis representatives can share locations.
7. Only after selecting a neighborhood, choose the qualifying view at its nominated parent closest to the 250 m neighborhood mean. Extract all available linked canonical sibling views. A qualifying anchor must actually occupy the requested band; no caption, place-name or aesthetic filtering enters selection.

Bands retain the earlier stored global image-score thresholds: low ≤ q10, middle q25–q75, high ≥ q90. Middle support counts actual middle-scoring views; opposite extremes cannot produce support merely by cancelling in their mean. Minority opposite views may remain and are reported.

For all selected locations, recompute exact support with equal-parent weights and reciprocal-density weights at 10, 25 and 50 m. These are sensitivity checks on selected locations, **not alternative corpus-wide reselections**. Report the worst support across these settings on the axis cards. No arbitrary weighted blend of support, source counts or photographic appeal is introduced.

## Cross-axis intersections

Screen all nine low/middle/high combinations for every pair of the 16 directions. A center qualifies when both marginal neighborhood-majority rules hold across all three scales. Select one highest-minimum-support representative per combination if the parent also contains a qualifying view for each axis. This one-example quota is a display choice; all qualifying-center counts are retained.

Then compute the fraction of **the same recorded views** occupying both requested bands, balanced within parent and by local density, at all three radii and all four weight settings. Distinguish shared view-level expression from different views or nearby captures expressing the two qualities. Representative photographs for the two axes may differ, and are shown separately.

For each pair, report density-weighted qualifying camera-center fractions, descriptive lift `P(A∩B)/(P(A)P(B))`, and Jaccard overlap `P(A∩B)/(P(A)+P(B)−P(A∩B))`. These quantities use the supported camera-center population, with overlapping neighborhoods. They are not independent region counts, land-area fractions, p-values, causal evidence or validation against external data. Axis signs are arbitrary. Compare shared-high and shared-low overlap, together with both opposing-pole overlaps, rather than interpreting signs as semantic agreement/disagreement.

## Deliverable and provenance

New generation: `graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/`. Drivers: `scripts/one_off/field_neighborhood_reselect_20261001.py` and `scripts/one_off/field_neighborhood_reselect_report_20261001.py`. Configuration and frozen selection precede retrieval. Missing images do not trigger substitution. Numerical stages are checkpointed. Exact image identity and reconstructed sparse-token scores are checked using the existing atlas instrument.

The internal atlas preserves three-column comparisons, adds all pairwise 3×3 comparisons, maps representative locations and observed local camera support, and links machine-readable selections, support sensitivities and joint-expression results. Maps show camera positions, not inferred landscape polygons. Field access, scene persistence, residual confounds, complete panoramic coverage and independent capture replication still require review. New field imagery/audio/LiDAR must be measured independently.
