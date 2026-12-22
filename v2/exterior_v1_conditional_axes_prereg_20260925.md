# Exterior v1 within-region axes — registered 2026-09-25

Goal: measure visual variation that remains inside the geographic regions
recovered from the exterior-masked ViT-L vectors, rather than treating one
national linear frame as the entire explanation. These are conditional
coordinates of the same native 1024-dimensional vectors, not a new geometry
or a substitute for full-data clustering.

Inputs are the UID-audited compact ViT-L exterior-v1 geometry, its frozen
128-component national PCA span, the working rung of the native masked ViT-L
region discovery, the original-row-to-adaptive-cell array and the identical
mask generation. A row belongs to a geographic region through its recorded
partition cell; unassigned rows are counted, never forced into a region.
Location chooses a regional stratum and a held-out 5-km block. It does not
label visible image content or determine mask eligibility.

For every eligible original image in a mapped region, subtract the training
national mean and its projection onto the first 128 national PCA directions.
The resulting 1024-vector is the visual residual after the national span.
Use exact streaming float64 counts, sums and cross-products per region and
spatial fold, checkpointed by manifest row group. Train each local PCA on the
two existing training block folds; report 16 local directions per region,
uncentered total test residual energy, gain from the regional mean, gain from
the 16 directions, and contribution to whole selected-image reconstruction.
Unassigned and underpowered regions remain in the denominator with zero local
gain. Validate numerical orthogonality to the national span, covariance
positivity, exact UID/original-row alignment and train/test isolation.
No all-pairs matrix is used. Equal-frame weighting describes this selected
corpus; it does not correct source sampling or estimate national prevalence.

For interpretation, use only captions already admitted through the frozen
retained-content language snapshot. Join by original global index and exact
UID, never by compact row position. Within each region, calculate term-derived
orthogonal orientations on training captions and report measured words,
prevalence contrasts, exact photo UIDs and held-out pole support. Each region
has its own frame; axes are not directly interchangeable across regions.
These word rankings are candidate descriptions. Distinctive names require
held-out photographic review and residual capture/appearance checks. Axis
existence, explained variance and visual meaning are separate claims.

Software battery before real run: planted orthogonal national/local factors;
regional mean and local variance decomposition; a changed test fold must not
change the fit; original-row/cell mapping including unmapped rows; interrupted
moment resume equivalence. Full-input and output hashes/receipts refuse mixed
generations. Numeric and naming stages checkpoint independently.
