# Comparing partial exterior views with intact exterior photographs

25 September user amendment: **the primary rebuild operates on the observed
atom field**, not a repaired pooled scene vector. Every retained 8×8 cell
keeps its sparse 32,768-atom code and fixed position. The primary factor map
projects those sparse activations through the frozen SAE decoder into the
existing 127-dimensional ViT-L region-axis span, then fits an E-only covariance
rotation over *all* retained cells. The projection applies the same frozen
cell-position centering as the original region-axis instrument before fitting;
the cell's fixed position also remains explicit in spatial summaries. Saved raw-token region-axis scores are a
separate control, not the primary atom-field input. Aggregate observed-region
scores per image: global mean,
within-image variance, 2×2 bin means, bin supports, selected coactivations,
and exact 64-bit footprint. Every mean or variance divides by its observed
support, not 64. An intact photograph is exactly the all-64 special case.
The E-only rotation is newly fitted, but the preceding 127-dimensional span is
frozen. Variance outside that span and sparse-decoder reconstruction error need
separate audit; neither is silently counted as explained variation.

Landscape comparisons use only shared supported feature groups (global
statistics need >=8 cells; a bin needs >=4 observed cells in *both* images),
and report coverage-dependent uncertainty. The mask and its supports are
measurement metadata, not geographic or semantic labels and not landscape
dimensions to reward merely for matching. Build candidate neighbors from
the compact normalized features and rerank them with this pairwise support
rule. Retain uncovered-feature and low-overlap flags rather than treating a
missing bin as a zero observation. Cluster/axis/region consumers must name
their input generation and respect that rule.

The exterior-v1 vector is the normalized decoder of the mean retained
regional code. This uses the same coordinate system at every retention count,
but that fact does **not** certify distance, cluster or axis comparability:
removing cells changes the spatial composition of the mean and its sampling
variance. All national fits now running are a baseline generation until this
bridge is checked. The target is visible exterior content, not an imputation
of missing landscape or an assertion that an interior was present.

Paired self-masking experiment: draw fully retained exterior photographs from
all corpus sources, stratified over source and spatial blocks. Apply real
partial-image 8×8 mask footprints from the same source to their frozen region
codes, then decode with the exact registered mean/decoder/normalization used
in v1. This yields an intact and a partly observed vector of **the same
photograph**. Compare cosine displacement, national axis-score displacement,
and its rank against a fixed set of intact anchor photographs, by retained
cell count, mask footprint, source and place. Include no-mask replicas as an
exact identity control. Use original UIDs and code rows, never compact indices
as source rows. Keep source and photographic-content effects visible rather
than treating retention count as a nuisance to be regressed away blindly.

The paired diagnostic bridge: fit a zero-intercept, regularized linear offset from the 64
*missing-cell indicators* to the paired intact-minus-partial vector on spatial
training blocks. The offset is zero by construction for an intact image. It
corrects only an average positional measurement shift; it cannot reconstruct
what was never visible. Select regularization on separate spatial validation
blocks using paired cosine and axis drift; assess once on untouched spatial
test blocks and every source/retention tier. Prefer the correction only if it
reduces paired distortion without materially worsening a source or low-coverage
tier. Report the raw baseline and bridge, uncertainty and failure cases; do
not select a result by geographic resemblance or caption names.

The offset experiment is a diagnostic control, not the chosen primary
representation. Regardless of whether that offset passes, the atom-field
summary and support-aware comparisons form a new immutable generation.
Rerun geometry, co-equal clusters, regions and national/local axes on that
generation, with F3's DINO arm derived from the same regional factor
summaries if a compatible cross-family map can be certified. The current
pooled exterior-v1 fit and any names are baseline results until that gate.
