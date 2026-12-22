# Paired photographic-overlap summary — 2026-09-24

Compare the original and closer-view panels at the rectangle level, preserving their shared 64 rectangle IDs. Verify each completed panel's product hashes. Expand all six pair comparisons into their three roles: same-place/cross-capture, same-capture/different-place, cross-capture/different-place. Require two pairs per role per rectangle and reject duplicated pairs.

For each role, average the two pair measurements only when both images of both comparisons are observed. Missing images remain missing, never zero matches. Metrics are reciprocal match count, homography inlier count, fundamental inlier count, and the minimum spatial hull coverage over each pair's two images for each fitted model. These are continuous diagnostics, not admission criteria.

For each role and metric, report original and closer-view medians, median paired difference, and numbers increasing/equal/decreasing among fully observed paired rectangles. Report missingness and all raw pair roles. Do not select a match threshold or claim a semantic probability, significance or proven physical independence. The repeated control roles are necessary to distinguish stronger general matching from stronger place-specific correspondence.

Known-answer fixtures cover minimum two-image support, balanced aggregation, propagation of missingness and duplicate refusal. This summary cannot complete until both photographic arms have verified completion products.
