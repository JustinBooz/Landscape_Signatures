# F3-L descriptive coverage from saved covariance

Registered before fitted F3-L coverage is observed, 2026-09-24.

For the iso and rec arms, use each arm's own explanatory-axis weighted
moments and its own fitted F3-L score directions. After the tunnel exclusion
amendment, iso moments must be freshly computed on the corrected
`vitl_tunnel_v2` vectors in a separate output generation; old iso moments are
incompatible. Rec remains the unfiltered reconstruction control and may use
its existing moments if source identity verifies. The old iso moments covered
9,445,430 registered-selector, nonzero images with valid place/coordinates;
report the corrected population count from its new receipt, which may differ.
It is not all 16,576,564 corpus rows. Scene weights are inverse counts at
identical XY coordinates within each selected population. No lo covariance
currently exists; do not substitute another arm's covariance.

Report every stored prefix, marking the reported numerical K separately. Obtain
an orthonormal basis Q for each prefix by numerical-rank SVD. Centered coverage is
trace(Q' C Q)/trace(C). Also report affine projection energy about the fitted
mean, adding the squared mean displacement inside the span to the numerator and
the full squared displacement to the denominator. This is orthogonal span
coverage, not the sum of correlated F3 score variances or a fitted score decoder.

Merge all four saved folds with the existing weighted-moment merge primitive;
also report each fold separately. These are retrospective descriptions: the F3
discovery population overlaps them, so fold labels do not imply independent F3
validation. These normalized regional reconstruction coordinates are not raw
DINO-7B geometry. Neither coverage nor numerical admission certifies meaning.

Verify the fit receipt, prepared-generation link, covariance and bundle hashes,
completed moment cursor/count, and current source identity before reporting.
Known-answer checks cover direct weighted projection, rotation/scaling
invariance, rank deficiency, and zero rank. Save input hashes and script/spec
hashes with results. Run through the memory gate; no full embedding reread.
