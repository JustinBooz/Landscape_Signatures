# Graded clustering concordance profile

**Status:** REGISTERED 2026-09-22

**User objective:** retain the strict terminal count as its operating-point record, but answer the more
useful question: to what degree do the clusterings align, and what does that imply about the landscape?
The user authorized this milestone on 2026-09-22 (DECISIONS §6).

## Standing

This instrument is characterization, not a replacement candidate-signature gate. It does not alter s07h,
s14, `candidate_signature_flag`, or any pre-existing threshold. It emits continuous profiles and threshold
curves. It must not create a post-hoc scalar score, promote one clustering paradigm, or produce a new list
of landscape signatures.

The anchor remains the raw native Leiden reference partition at k = 100, SNN Jaccard, resolution 1.0,
seed 0. Communities below `CLUSTER_MIN_SIZE=100` remain outside the effective family. DINOv3-7B,
DINOv3-ViT-L, AIM-7B and V-JEPA2 remain comparison views of one corpus.

## Inputs

For each anchor variant:

- `cross_method_consensus.parquet` and `_methods.parquet` (s07e);
- `cross_paradigm_support.parquet` and `_sensitivity.json` (s07h);
- `cluster_signatures_summary.parquet` (s14);
- `cluster_nuisance_control.parquet` (s11b);
- the anchor and partner reference Leiden label arrays;
- the anchor's matched-K vMF and GMM pointwise soft-mixture labels;
- the verified four-variant `image_uid` alignment map;
- manifest nuisance columns `source`, `camera_type`, `crop_version`, and binned `fov`.

The analysis refuses a missing required input, a row-count mismatch, an unstamped/wrong-milestone
alignment map, or an effective-family mismatch between the summary and pointwise labels.

## Profile and curves

The per-community profile carries all component measurements separately:

- seed, graph/k and resolution stability;
- HDBSCAN best-match Jaccard and noise share;
- modal responsibility and assignment entropy at the recorded operating temperature;
- comparable-pool, cross-backbone, density and soft-mixture co-association;
- cross-method best-match Jaccard and bidirectional stability;
- spatial/geodata/STL effect sizes and q-values;
- every nuisance flag and its worst field;
- community size and row mass.

For every bounded continuous component, emit a threshold curve on 0.00, 0.05, ..., 1.00. Each point
reports both the share of effective communities and the share of effective rows meeting the threshold.
For lower-is-better quantities such as HDBSCAN noise, use `<=`; otherwise use `>=`. Missing values are
reported and excluded from that component's denominator, never silently failed or passed.

The existing s07h temperature and rho/tau/nu sensitivity data are copied into the report as operating-
point sensitivity. Modal responsibility remains an uncalibrated descriptor; this instrument does not
convert it into a new gate.

## Source-stratified replication

For an anchor community C, nuisance field S and comparison labeling L, calculate co-association without
forming any pair matrix. Let `choose2(n) = n(n-1)/2`.

```text
within numerator   = sum over source value s and comparison label l of choose2(n_s,l)
within denominator = sum over source value s of choose2(n_s)

cross numerator    = sum over comparison label l of choose2(n_l) - within numerator
cross denominator  = choose2(n_C) - within denominator
```

`within_coassociation = within numerator / within denominator` measures recovery among frames with the
same nuisance value. `cross_coassociation = cross numerator / cross denominator` measures recovery for
pairs with different nuisance values. Their difference (`within - cross`) is the capture-separation gap.
A high within score with a low cross score means the comparison labeling reproduces the community mainly
inside nuisance strata. A high cross score means members remain together across strata. Single-stratum
communities have no cross denominator and receive NaN, not zero.

Compute this separately for:

1. **peer Leiden:** every available non-one-directional cross-backbone reference Leiden labeling. The s07e
   methods sidecar supplies method metadata; reference arrays discovered after that sidecar was written are
   included directly so a later-added peer (notably ViT-L) is not omitted merely because an older anchor
   sidecar has not been rebuilt. One-directional AIM readings remain separate and never become positive
   confirmation.
2. **matched soft mixture:** the anchor variant's vMF-K and GMM-K labelings at K equal to the anchor's
   effective community count.

Compute each axis for `source`, `camera_type`, `crop_version`, and `fov_binned`; report per-method values
in a sidecar and per-axis means in the community profile. This is source-stratified recovery of the fixed
full-corpus partitions. It is not leave-one-source-out reclustering and must not be described as such.

## Aggregate reporting

Every aggregate is reported twice:

- community-weighted: each effective community has one vote;
- row-weighted: weighted by anchor community size.

The report gives quantiles and coverage, not a single blended score. Pairwise global AMI remains the
chance-corrected macro-partition measure. Per-community co-association and source-stratified cross-pair
co-association describe local survival. HDBSCAN recovery describes density coherence. These quantities
answer different questions and are not averaged into a signature score.

## Known-answer certification

Before production, exact small-array tests must pass:

1. a comparison labeling shared across two source strata gives within = cross = 1;
2. a comparison labeling equal to source gives within = 1 and cross = 0;
3. an independently alternating comparison labeling gives the same result as explicit pair enumeration;
4. one source stratum produces a finite within value and cross = NaN;
5. vectorized/contingency results equal explicit enumeration over randomized small cases;
6. threshold curves return exact community- and row-weighted counts on a planted profile table.

The certification marker pins the module and this registration by SHA-256. Production refuses a stale or
missing marker. No dense N×N array is allowed.

## Outputs

Per variant, in its existing output directory:

- `graded_concordance_profiles.parquet`;
- `graded_concordance_curves.parquet`;
- `graded_concordance_source_methods.parquet`;
- `graded_concordance_summary.json`;
- `graded_concordance_report.md`.

The accepted synthesis belongs in RESULTS §5. The strict s14 flags remain unchanged beside it.
