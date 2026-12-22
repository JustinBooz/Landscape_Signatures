# Focused current region-to-scene correspondence

Registered 2026-09-23 before measurement, following the user's question whether the
region-to-scene link is cheap. Companion to `stl_visual_features_prereg.md`.

Scope: only the ViT-L region atoms nominated by the discovery-only STL table, linked
against all 32,768 cooled 7B scene atoms. Use the exact UID-aligned cached codes already
pinned by that instrument, current region e149 and scene e145. No dictionary refit.
This is a bounded descriptive co-activation screen, not an exhaustive certified atom match.

Aggregate each feature to scene-weighted adaptive-place means within each analysis split.
For this cross-feature correlation, each adaptive place contributes once, irrespective of
the number of STL types represented there (unlike the type-contrast table). Reuse the
spatial and strict capture/place-disjoint masks and their exclusions. Select the three
largest positive Pearson correlations per nominated region atom on spatial discovery only.
Require at least 10 firing discovery places for both atoms and nonzero variance. No test
data selects a partner. Report correlations on spatial validation and replication, strict
capture-disjoint discovery/validation/replication, and within-source later-place strata
with at least 10 places and variation in both features. Unknown/constant support stays
missing. Retain sign reversals. Do not collapse metrics into one badge.

Report computation wall time and dimensions. Pearson coefficients quantify association,
not causal decomposition, identical semantic meaning or region-to-object localization.
Native geometry and reconstruction coverage are unaffected. No p-values/significance
claims; a later exhaustive permutation matcher requires its own execution scope.

Before production, certify sparse correlation against an independently calculated dense
reference, scale/offset invariance, constant-feature handling, sparse planted partner
recovery with permuted atom IDs, and fixed partner selection when later data changes.
Use the conda environment and memory gate. Pin code, this registration, upstream receipts
and cached codes. Write atomic products and refuse stale receipts. Do not alter the main
STL instrument's frozen inputs or its completion receipts.
