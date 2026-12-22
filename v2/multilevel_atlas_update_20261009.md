**Scope correction, user 2026-10-09:** produce and verify map data for the website-owning chat. No website edits or deployment in this task. The UI draft and environmental-correlation extension described below are unadopted; the queued environmental extension was cancelled before execution. The accepted work here is map data, source/model identity, map calculations, imagery evidence and verification.

# Multilevel atlas update, 9 October 2026

User authorization: “update everything that can be updated.” Claude owns word descriptions, using the earlier characterization method. This downstream update consumes those versioned results; it does not run competing word derivation.

## Input and scope

Read-only frozen release `/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007`; exact model, scores and place-manifest hashes recorded before processing. Outputs in `/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009`. No model refit, modification of release receipts or replacement of frozen v1 records.

All supported recorded captures contribute equally to observed 1 km EPSG:2056 display cells. The national display window is E 2,480,000–2,840,000, N 1,070,000–1,310,000; missing/outside coordinates are counted explicitly. This window and grid are delivery choices, not study eligibility or scientifically discovered scale. All 2,112 score coordinates are retained. Within-cell variance describes variation of capture means, not uncertainty or independence. Geographic values average released intact-reference predictions at the same capture coordinates. Observed and predicted footprints differ; differences are descriptive, not calibrated prediction errors.

## Derived exploratory products

- Numerical axis maps for every coordinate, observed/predicted values and support.
- Full-coordinate place profiles, browser-only 128-component PCA with variance and 10,000-pair distance-fidelity measurements (seed 20261009). PCA never replaces scientific distance.
- Distant resemblance uses Euclidean distance across all coordinates without eigenvalue reweighting, exact nearest available grid-cell profile beyond 20/50/100/150 km. A different-dominant-source comparison is sensitivity evidence, not independent replication. FAISS searches are bounded by 64 queries and never allocate an N×N matrix.
- Exploratory spatially constrained Ward hierarchies use 4/8/16 spatial nearest neighbors. Cuts 8/16/32/64 are display comparisons, not inferred type counts; adjusted Rand agreement records graph sensitivity. These do not claim the former generation's stability qualification.
- Additional neighborhood summaries use capture-weighted 1 km cells within 2/4/8 km of each cell centre. They are explicitly grid approximations and do not substitute for exact 512/1024/2048 m study-radius measurements at canonical coordinates.

## Checks and limits

Known-answer equal-capture means and variances must pass before production. Check exact capture IDs between observed and predicted shards, finite scores, conserved contributing capture count, identity hashes, array dimensions and browser payloads. Resumable aggregation checkpoints every 16 shards. Resource gate: 24 GiB, 8 CPU equivalents, nice 10; no GPU. Inputs remain unchanged.

Naming, contribution-map interpretation and human photographic validation remain separate. No 18-image panel is selected, no pair allocation or scientific weighting is silently adopted, and no historical change is inferred from present-day resemblance. Existing generations remain available with their original identities.

Photographic display examples cover every numerical axis: a deterministic SplitMix64 1/512 sample of scored captures (seed 20261009), nearest empirical 2nd/98th percentile profile per axis. This is a display sample, not a study shortlist or coverage result. All supported canonical views of each chosen capture appear together; the label is the capture-mean score, not an individual-view score. Retrieval uses the canonical tar resolver and records exact pixel hashes plus identical/equivalent status. The original source images remain unmodified. Missing photographs are explicit.

Disconnected regionalization graphs receive an explicit sparse bridge from each component to its closest cell in the largest component, found by KD-tree; lengths and rule are reported. This avoids the clustering library's implicit dense between-component distance calculation. Bridging introduces geographic links and remains part of the exploratory graph sensitivity, not evidence of a natural boundary.

Distant-resemblance candidate search is capped at the first 4,096 exact visual neighbors per cell. When an eligible distant match occurs in this ordered list it is the exact nearest eligible match. Otherwise it remains unresolved, not absent; per-radius completeness is reported. Percentile ranks refer to resolved cells only. This is an explicit computation cap, not a landscape boundary; it avoids exhaustive geographic pair distances.

Continuous environmental associations are recomputed as descriptive Pearson coefficients for all numerical axes, with separate within-20-km-block and within-dominant-source coefficients. Prepared metadata are averaged by the same drawing cells, with valid counts and missingness retained. Metadata capture populations can exceed scored-capture populations; these are contextual cell associations, not individual image outcomes. Categorical reference IDs are not treated as numbers. Core fields are explicitly admitted in the implementation; neighborhood continuous measurements retain all three prepared radii and bounds. No p-values, causal interpretation or urbanity labels are supplied. Categorical reference comparisons require their own treatment and are not relabeled as correlations.

The public package also retains every supported capture position in optional float32 delivery shards (up to 0.25 m easting precision for display). These inherit their cell's profile; they are not additional independent cell estimates. Local colour fitting uses at most 4,000 evenly spaced visible cell profiles in a browser worker, with camera and analytical-square controls separated. This is a display approximation only. The frozen scene-variance spectrum and cell-level axis correlation matrix retain their distinct populations and meanings.
