# Full sparse atom-token axes — execution contract, 2026-09-25

The authoritative axis population is every retained exterior-region token in
the frozen v1 mask. A token is its complete sparse 32,768-atom activation and
its original 8×8 cell address. Zero-code retained tokens remain counted in
coverage and are reported separately. No decoder, 127-dimensional regional
score projector, 2×2 bin or whole-image mean defines this axis fit.

The direct token-field image kernel in `direct_atom_token_geometry_20260925.md`
continues to define image neighbors, clusters and geographic regions. Axis
fitting treats each retained region as one observation. It L2-normalizes the
nonzero sparse code, matching the atom cosine in that kernel, then computes
the centered covariance in the full atom coordinate space. A complete pass
includes all retained tokens. Exact first and second atom moments establish
the full-data covariance trace. Matrix-vector products stream the complete
lossless code archive; numerical search rungs do not choose a scientific axis
count.

Report the full-data cumulative variance curve and numerical convergence.
Compare axes across disjoint source and spatial splits, using common atom
coordinates. Inspect pole photographs with the contributing 8×8 cell marked,
including source and mask-coverage balance. An axis name must describe visible
exterior content at both poles across sources and places; weather, apparatus
and interiors are counterexamples to document, not terms to conceal. Caption
terms and DINO.txt words are secondary suggestions, never primary evidence.
Select a characterized set only after coverage, stability and photo review;
keep unexplained residual and conditional axes within supported image/region
subsets explicit. Image-level means, variation and spatial moments are
descriptions of these fitted token axes, not a replacement geometry.

The former 76-of-127, 60-of-127, fixed 32 means/variances and first 16 pole
cells are diagnostic outputs in restricted spaces. They do not satisfy this
contract and carry no accepted atom-space dimensionality or axis names.

## Execution amendment, 2026-09-25 12:50 (Claude session; user rulings in DECISIONS 2026-09-25 12:50)

The numerical route changes; the population, representation and reporting rules above do not.

1. **One-pass exact Gram.** Instead of rank-64/128 subspace-iteration rungs that re-stream the
   archive per pass, one streaming pass accumulates the exact float64 Gram
   G = Σ x xᵀ of the L2-normalized retained tokens, separately for every capture-source cohort ×
   5-km spatial block fold (the project's `block_split`, seed 20260923, four folds), together with
   per-group atom sums and token counts (`scripts/one_off/sparse_atom_full_gram.py`; per-shard
   receipts; GPU scatter in float64, upper-triangle pair form, symmetrized at finalize). Known
   answers: `diag(G)/n` equals the certified per-atom second moments (rtol 1e-9), `trace(G)/n = 1`,
   the atom means equal the certified means, and `G · Q0` reproduces the ladder's own first-pass
   product `full_k64_iter0/accum.npy` at 1e-5 relative (the ladder computes per-shard products in
   float32). Token counts must equal `moments_complete.json`.
2. **Exact spectrum.** C = (G − n μμᵀ)/(n−1); all eigenvalues and the top-1,024 eigenvectors by
   LAPACK `evr` (`evd` is excluded: its workspace 1 + 6n + 2n² overflows the 32-bit LAPACK integer
   at n = 32,768 in this build). The cumulative variance curve is therefore exact at every rank;
   `residual_relative` is 0 by construction and the `rayleigh.npz` / `complete.json` layout stays
   the one the pole, transfer and photo consumers read.
3. **Stability and transfer by algebra.** Split halves are folds (0+2) versus (1+3). Reported at
   every rank: within-half curves, the held-out curves tr(V_Aᵀ C_B V_A)/tr(C_B) both ways, matched
   absolute cosines, principal angles of the top-k subspaces (k = 8 … 512), and the per-cohort
   eigenvariance / residual / mean-shift statistics computed from the stored cohort Grams
   (float32 storage, ~1e-7 relative). No cutoff is applied by any of these; they are columns.
4. **Reporting width.** Token scores, image-level descriptors (mean, variance, score-weighted
   spatial centroid per axis) and source-balanced pole candidates are produced for the top
   R = 256 exact directions in one pass; R is a reporting width, not an accepted axis count. The
   photo review covers every reported direction at once.
5. **Superseded ladder.** `full_k64_iter{0..}` outputs remain numerical forensics only. Their
   converged Rayleigh–Ritz values, where a pass converged, are reported beside the exact top
   eigenvalues as lower bounds. Nothing in RESULTS cites the rungs.

## Amendment, 2026-09-25 20:35 (user rulings 20:05–20:30): the review is the whole-corpus characterization

The user corrected the reading of §"Inspect pole photographs": the unit of analysis is the whole image
as its admitted parts, with patches and atoms at full resolution inside that aggregate, and the
analysis is over the whole dataset, not a pole panel. Source balance is not a goal (sources contribute
unequally); sources are reported as columns. Accordingly, per exact direction and over all 15,902,406
eligible images (`sparse_atom_direction_atlas.py`):

1. **Distribution** of the support-normalized image score (mean over retained cells of the token
   scores), with quantiles, by source and by retained-cell band.
2. **Geography:** mean score per 5-km block and per 1-km cell with counts, drawn as a map;
   Moran's I of the block means (rook adjacency).
3. **Landscape covariates:** correlation with the enriched place data carried by every image
   (elevation, slope, road/rail/water/forest/building distances and densities, land-cover class,
   settlement type, biogeoregion, canton) and with the 36 LABES indicators; per-class means with
   counts for categorical variables.
4. **Patch structure in aggregate:** corpus-wide mean within-image row/column score trend and the
   8×8 histograms of each image's highest- and lowest-scoring cell.
5. **Atom composition:** the direction's leading atoms by loading with activation mass; words attach
   only from a certified table for this dictionary (none exists yet for the converged ViT-L region
   dictionary), never as names.
6. **Illustrations across the distribution:** photographs sampled from every decile of the image
   score, each rendered with all retained cells shaded by token score (masked cells hatched) and its
   leading atom contributions, sources in their natural proportion.

The 2026-09-25 19:59 token-pole sheets (`photo_review_pole_candidates_full_exact/`) remain a QC
view of the extremes; they are not the analysis. R = 256 stays a reporting width.
