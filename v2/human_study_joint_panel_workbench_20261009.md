# Human-study joint panel workbench, 9 October 2026

Exploratory implementation of the joint-set objective in DECISIONS. This is a finite-library workbench, not the nationally certified mixed-cost selector. It replaces arbitrary browsing groups in the existing review without changing the frozen model or the candidate inventory.

## Unit and outcomes

A panel contains twelve exact single photographs and three pairs, eighteen images at fifteen physical locations. Similarity judgments are the direct target of the distance diagnostics; qualitative judgments and physiology are outcomes, and familiarity must be measured per participant and location. No human responses are present in the tool. No participant precision, power, independent pairwise sample size, causal construction effect or attachment estimate is claimed.

## Evidence and diagnostics

The payload preserves all 904 verified image vectors, all 2,112 native coordinates as exact float32 bytes. Distances are Euclidean, without whitening or projection. Only requested within-panel comparisons are computed; there is no national all-pairs matrix. Temporal geographic predictions are never substituted for temporal image scores. Spatial interpolation cannot establish before/after change at effectively identical positions.

The initial editable explanatory set contains building cover, pre-1946 share, mean footprint, land-use entropy, NDVI, forest, water, road length, elevation and residential density. Absolute field differences use fixed national 1,024 m IQRs from `metadata_option_receipt.json`; period and footprint reference populations are conditional on higher building cover. Environmental distance is RMS across checked standardized differences, with equal field weights. Correlated fields may overweight related qualities; field selection and radius are exposed assumptions. All three radii use the same units. Missing values remain missing.

The workbench reports distance correlation and a descriptive unique-model fraction. For complete comparison rows, regress native model distance first on intercept, source mismatch, known-season mismatch, FOV difference and retained-cell fraction difference. Add the checked absolute environmental differences. Report the ratio of the second residual sum of squares to the first. Twice-reorthogonalized Gram–Schmidt drops dependent columns; no ridge conceals rank deficiency. Return unavailable with zero baseline variation or insufficient residual rows. Rank refers to environmental plus capture-control columns, excluding the model-distance response. This is a diagnostic of separability under a linear distance model, not human variance explained. Reused images make pairwise rows dependent; covariance and precision require a future participant-design model.

Additional displays: individual-field correlations and ranges, continuous model/environment scatter, comparison table, all-radius sensitivity, leave-one-single-location-out effects, and previewed substitution deltas. Spread is mean pairwise distance, not reference-population coverage.

## Alternatives and eligibility

Automatic proposals sample 240 deterministic trial cores (seed 61009), each with twelve distinct locations more than 10 m apart and more than 10 m from currently selected temporal locations. The pool contains exterior-reviewed scored photographs with complete checked metadata and capture controls. These complete-case restrictions are reported and may introduce availability bias. At the initial ten-field/1,024 m settings, 66 of 233 exterior-reviewed images qualify. The larger acquired library and national ledger remain available; exclusion from proposals is not exclusion from the national study population.

Report trial-panel non-dominance jointly on unique-model fraction, mean model distance and mean environmental distance. Display up to six alternatives, including the maximum of each criterion. This is bounded random exploration, not exchange optimization, guaranteed efficiency or a global Pareto frontier. Outliers can inflate spread; residual model variation can contain unmeasured capture effects. Exact qualitative interpretation belongs to user review. Existing temporal choices are retained and do not contribute to these scores.

One exact high-support photograph per non-tunnel-group library location was inspected on twelve contact sheets. 233 were exterior, one wall-dominated image remains uncertain. The 72 views in the user-reported tunnel group are withheld pending individual review, not classified by their model membership. Other images remain unreviewed. Explicit user exterior reviews can extend the pool; provenance is exported. Temporal pair selection also records review of both panoramas for enclosure; unrestricted scoring shortlisting remains available. Saved invalid choices remain visible for correction.

## Packaging and verification

Source: `study_sites/model_options_20261009/{index.html,app.js,style.css,panel-engine.js,panel-ui.js}`. Payload builder: `scripts/one_off/build_study_panel_payload_20261009.py`. No GPUs or national heavy jobs are used.

`test_study_joint_panel_20261009.cjs` exercises actual data without browser navigation: native vectors, missingness, rank deficiency, repeated IDs, enclosure gate, image budget, replacement, save/load, radius changes, proposal generation, temporal pending status and export. Existing UI tests retain synchronized panorama geometry and budget checks. `verify_study_panel_numerics_20261009.py` independently compares native distances and least-squares residuals against NumPy. Local HTML browser rendering was not performed in this session; verification is numerical and DOM-free.

Saved alternatives retain choices, radius and explanatory fields. Exports include model identity, exact image and endpoint identities, panorama inspection settings, selection counts, pair scoring shortlist, review provenance, analytical assumptions, diagnostics and trial-search settings. Existing local-storage choices and the acquired image library are preserved. Delivered receipt: `review/PANEL_BUILD.json` in the external study-output root.

## Current successor and remaining work, 11 October

The original finite-library workbench described above is retained as an earlier instrument. Claude completed temporal scoring and a restricted national search; the independent audit and accepted results now live in RESULTS, “2026-10-10 study-panel proposal; independently audited 2026-10-11”. The current review is `/tool/proposal.html`, packaged by `build_audited_study_review_20261011.py` through `webapp_v2/study_tool.py`. The earlier library now displays measured temporal differences and links to that review; its twelve-single diagnostics do not incorporate the temporal vectors.

Remaining work is full-candidate eligibility/search sensitivity, missing exact-ID panoramas, field-access and enclosure review, the user's final panel choice, and study-specific response/dependence, precision and allocation modeling. Current historical-image evidence selects locations; newly acquired stimuli require consistent scoring. The reviewed whole-set criterion is exploratory and its conditional alternative deltas do not automatically recompute when options are changed.
