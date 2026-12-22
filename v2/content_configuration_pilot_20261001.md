# Content/configuration pilot execution, 2026-10-01

User authorized the pilot, prioritizing prompt results with defensible confidence.
This is stage B of `multilevel_axis_model_design_20261001.md`, conditional on the
completed retained-token qualification. It does not replace national axes.

## Frozen data and partitions

Reuse the 512-photo, eight-source qualification panel, all 28,900 retained cells
and production seed-0 codes. Full 32,768-dimensional normalized sparse vectors
remain the atom observation. Aligned inputs, normalized decoder reconstructions
and unnormalized reconstruction residuals are separate matched arms, never
independent votes in a concatenated feature matrix. Raw native 8×8 data are absent.

Partition historical 5km groups with seed 20261003 before any fit; coassign parsed
parent identities and remove training/validation photographs within 1km of more
reserved partitions. This yields 290 train, 100 validation, 119 test and three
buffer exclusions. The 1km buffer is a conservative pilot guard, not a natural
landscape scale or a learned spatial range. Complete sequence/duplicate metadata
are unavailable; this is conditional spatial holdout, not proven capture independence.

## Direct full-space model and controls

Fit `x_ic = mu_c + V_c q_i + error` on retained cells only. Each `V_c` is learned
in the full feature space at its original cell. No PCA projection, spatial binning,
or dense all-pairs matrix. Shared q means a factor can carry both content and
configuration; decompose V into its reference-grid mean and positional deviations
only for description, with cross terms retained. This is a bounded linear
specialization, not the entire multilevel/geographic model.

Compare global mean, position mean, shared scene loadings with a global mean,
shared scene loadings with position means, and cell-specific scene loadings.
All observed cells in a photograph sum to one fitting unit. This panel's equal-source
sampling is diagnostic and not a national estimand. Field models have many more
loading parameters; report these and latent scene degrees of freedom explicitly.

The initial numerical capacity curve is ranks 4, 8, 16, with loading ridge .01/.1,
coefficient ridge .01, alternating closed-form updates, maximum 30 iterations and
relative objective tolerance 1e-4. These are computational rungs, not landscape
dimension counts. Report nonconvergence and boundary selections; do not certify a
rank from a resource ceiling. Ridge shrinks cell-specific fields; this initial
model has no imposed neighboring-cell smoothing. Geography and CLS are absent.

## Selection and evaluation

Freeze one approximately 25% retained-cell query set per image. Validation selects
rank/ridge separately for each model and representation. Freeze selection receipts
before reading test errors. Infer test scene coefficients only from the remaining
retained cells. Score full-space error on withheld cells, averaging within image
then over images. Missing interiors never enter either target or denominator.

Report paired configuration minus content comparisons with 1,000 spatial-block
bootstrap replicates, source-specific errors, and support. No arbitrary practical
pass margin. Shuffle cell positions as a sensitivity; it is not by itself semantic
validation. These contextualized output tokens are not unseen pixels. Cross-seed
replication and further mask-support checks are follow-up confidence checks, not
licenses to tune on the test set. A separate future larger sample is needed for
national generalization and photographic naming.

Driver: `graph_pipeline/explanatory_axes/multilevel/pilot.py` (resumable per fit).
Artifacts: `field_location_neighborhood_atlas_20261001/multilevel_design/content_configuration_pilot/`
under `graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/`.
The machine-readable configuration includes split/driver/input hashes.

One small known-answer check verified exact sparse squared loss against dense
arithmetic and inference invariance to token-row ordering. Heavy execution enters
`_gated_run.sh` with an 8GB reservation and four BLAS threads; existing GPU jobs
continue untouched.

### Frozen-choice confidence follow-up

Before primary results are read, register the follow-up: hold selected sparse-arm
rank/ridge fixed and refit content-position and configuration models with a new
numerical initialization and dictionary seeds 1 and 2. Compare held-out gains
within each dictionary's coordinate system; atom numbers are never cross-matched.
Reduce admissible test context to 75%, 50%, and 25%, scoring the same held-out
query cells. This tests sensitivity to random support loss, not every realistic
mask footprint or latent posterior calibration. Driver: `pilot_confidence.py`.

Score-family stability: align the alternative configuration coefficients to the
seed-0 coefficient family using a linear map fitted on training scenes only;
report held-out coefficient R² with that frozen map. This is a common-family test,
not evidence that individual axes have unique or stable names.

Validation-boundary response, registered before reading primary test results:
all completed initial selections favored the largest numerical rank. Fit stronger
content-position controls at ranks 32 and 64 for sparse atoms and aligned input,
keeping each arm's validation-selected ridge fixed. Select among original/expanded
content controls on validation; then compare to the original configuration model
on test. This tests whether a richer simple baseline removes the arrangement gain.
It is not an exhaustive rank search or a final dimension choice. Replication fits
allow up to 100 iterations with the same convergence tolerance; this changes the
numerical ceiling only, not the test-based selection rule.
