# Genuine national H/Q coordinates: interface qualification

Status: **actual frozen transform verified with synthetic probes; observation
and inference qualification remains open**. This module does not yet qualify real
score rows, model-state tensors, repeat support or complete production cost. No
empirical persistence comparison has run through it.

## What the stored coordinates mean

The selected release model is
`9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475` under
`/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007`.
Its `production/final.json` specifies H=2048, Q=64, fit stream `fit`, alpha=beta=0,
lambda_a=lambda_q=lambda_B=0.01, and no heads in the original visual fit. The
release's primary key agrees with that production key.

The authoritative definitions are:

| Source | Definition relevant to recovery |
|---|---|
| `graph_pipeline/explanatory_axes/multilevel/model.py::view_solve` (line 879) and `_solve_views` (824) | Returns FP64 `theta = [a, q]`; visual inference uses `f=None`. The input is the original ordered supported sparse cells, the cell means, W/B and mask-dependent ridge `kappa=64/n_cells`. |
| `model.py::rotate_patch`, `rotate_theta_patch` (1684, 1690) | Frozen patch rotation is `W -> W R`, `B_c -> R.T B_c`, `a -> a R` for row vectors; q stays unchanged. Recovery refers to this frozen patch basis, not the earlier trial basis. |
| `production.py::freeze_axes` (17) | Fits capture-weighted mean and full scene rotation from the fit stream only, saving all H+Q dimensions. No arbitrary dimension cap or whitening is applied. |
| `model.py::SceneMoments.finalize`, `scene_signs`, `scene_scores` (1728, 1745, 1778) | `z=(theta-mean) @ V`. Columns of V are covariance eigenvectors, signed using the largest absolute atom-field loading across the original cells. Use the recorded signs and orientation. |
| `score.py::score_batch`, `stream_scores`, `capture_scores` (11, 66, 101) | Per-view FP64 calculation is cast to FP16 in archived shards. Capture means average those rounded view scores in FP64 and are stored in FP32. Their variances are separate diagonal summaries. |
| `scripts/one_off/mlaxes_local2048_two_component_20261007.py::attach` (32) | A geographic head is added to a copy of the frozen visual state. W and B are unchanged. It rotates the geographic content coordinates consistently but does not combine visual and geographic predictions. |

Thus **invert the entire scene rotation, then split**:

```
theta_recovered = raw_scene_scores @ scene_V.T + scene_mean
H = theta_recovered[:, :2048]
Q = theta_recovered[:, 2048:]
```

`scene_scale` is saved separately and does not enter this formula. Slicing the
first 2048 and final 64 *scene scores* is incorrect. A projected or whitened bank
needs a different explicitly bound inverse; this interface refuses it. Using the
mean associated with a different model or patch basis is also incorrect.

The actual `axes.npz` arrays were verified: `scene_V` is FP64 (2112,2112),
`scene_mean`, `scene_variance`, `scene_scale` are FP64 (2112,), and
`patch_variance` is FP64 (2048,). The archive is 35,752,718 bytes. Only V and the
mean were loaded; remaining shapes/types were inspected through NPY headers.
The complete mounted-release archive and the distinct original local archive
both match the production receipt's full SHA-256
`48af656b81e4d8787be900145a847f69847b7abd48b9c8f0944783d48d2d8528`.
Neither file was modified. The mounted-release hash was checked again afterward.

For recovery, the full rotation must have rank 2112. A zero covariance eigenvalue
does not itself prevent inversion if its basis column was retained. Conversely,
no pseudoinverse of truncated scores restores discarded coordinates. The adapter
checks `||V.T V - I||_infinity <= 1e-10`; a value below one certifies full matrix
rank, while the tighter tolerance justifies transpose inversion numerically.
This is a fixed model-sized Gram matrix, never a corpus all-pairs matrix. The
actual frozen V passed with error **1.87549e-13**, establishing rank **2112**.
Sixteen fixed synthetic coefficient probes spanning content/configuration
coordinates recovered within **1.97065e-14** maximum absolute FP64 error. Their
FP16 cast/inverse errors fit the storage bounds; these are synthetic numerical
checks, not an empirical residual-Q precision assessment.

## Precision and data access

`FrozenHQTransform` takes explicit model, visual-state, axes-file and transform
array identities. It validates FP64 arrays, shapes, finite values and full
orthogonality, owns copies, and operates on at most 4096 rows per call. The NPZ
loader verifies the complete transform-file hash. A call must provide exactly
the same source binding as the transform. That comparison does not prove the
caller actually read the named producer or authorized rows; C0 and the external
score reader must enforce those responsibilities. No identity/protection bypass
or implicit bank discovery is included.

Three input kinds are explicit:

- `inference_float64`: fresh unscaled visual scene scores; zero additional
  storage error, but source inference and floating-point algebra still have
  their own precision. Model GEMMs default to FP32 even though solves and
  returned theta use FP64. Fresh inference reproduces the production definition,
  not an imaginary all-FP64 original computation.
- `view_float16`: one archived nearest-rounding cast. Recovery is approximate.
  The interface propagates a conservative componentwise FP16 error envelope
  through `abs(V.T)`, including subnormals. It cannot recover discarded bits.
- `capture_mean_float32`: requires a supplied bound covering the constituent
  rounded views, their averaging and the final FP32 cast. A final mean near zero
  can hide substantial opposing rounding errors, so the mean alone cannot supply
  this bound. The adapter refuses an absent bound.

The returned `storage_error_bound_*` names are deliberately limited to propagated
storage error; they do not include solve accuracy, matrix roundoff, model
identification, footprint ambiguity or sampling uncertainty. No quality claim
may be based solely on these bounds. An exact FP64 mean obeys the affine inverse,
but capture averaging cannot recreate individual views. Stored **diagonal**
scene variances cannot recover H/Q covariance or H/Q variance without the missing
cross-covariances. Do not silently use capture means for a per-view endpoint.

For precision-sensitive residual-Q analysis, prefer selected fresh visual solves
on approved original sparse cells, retaining FP64 H/Q only for the bounded
qualification/development population. Compare those with existing archived
scores and quantify storage effects before deciding whether any archived route
is adequate. There is no justification here for a new dense national H/Q bank.

## Frozen model exposure: established and unresolved

The current `model.py`, `fit.py`, `production.py`, `finalize_production.py`,
`geographic.py`, `geo_heads.py` match their hashes recorded in
`receipts/production_fit.done.json`; the two-component adapter also matches its
recorded identity. This is stronger than relying on current design prose, but
does not reverify the frozen tensor payloads or every upstream receipt.

The inspected visual objective is capture-weighted reconstruction with cell-field
constraints and ridges. It does not impose an explicit same-place similarity
loss. `fit.py` fits W by training-stream PCA when alpha=0 and fits Q conditionally;
the geographic head is a separate fit to visual coordinates at training
locations. `selection.py::pair` uses selection-track reconstruction losses and
dependence-group uncertainty. `freeze.py::run` applies predeclared fallback
decisions after historical capture-track confirmation, so the released primary
was not selected independently of every historical evaluation record.

`identity.py::run_partitions` assigns entire dependence groups by hash, with panel
groups forced to fit/development. `load_views` uses these tracks and equal capture
mass. That prevents the intended capture-component overlap; it does **not** mean
held-out captures are at unseen places. The provisional half split and diagnostic
5/10/20 km block metadata are not radius-buffered geographic holdouts. Original
`test`/`all` score generation permissions do not authorize new protected analyses.

Required metadata joins before a new claim:

1. Resolve approved native UID/global row to canonical view, capture, dependence
   group and all protection memberships, including expanded Biel's local/native
   namespaces and existing language/local-extension restrictions.
2. Join exact model fit/development/selection/calibration/test exposure, panel and
   prior-review exposure. Keep model fitting and later readout fitting distinct.
3. Audit candidate place/context neighborhoods against training and selection
   locations using the registered radius and dependence rules; include unknown
   coordinates/support. Non-exposure is a checked property, not a track label.
4. Qualify distinct acquisition, orientation and comparable observed footprints.
   Nearby coordinates or source/date badges do not prove independent repeats.
5. Bind pair/fold membership, content-distance and nuisance-difference matching
   before outcomes. A new training-only Q predictor cannot undo exposure in the
   already frozen representation.

Until those joins pass, describe any admitted result as conditional persistence
in an exposed frozen model on the specifically qualified population. Do not claim
unseen-place transfer, causal landscape dynamics or national representativeness.

## Verification and bounded next operation

Run `python -m unittest scripts.landscape_qualification.national.test_hq -v` in
the `baukultur_vpr` environment with one BLAS/OMP thread. Fourteen synthetic
tests cover a hand-calculated non-symmetric rotation and centering, mixed H/Q
coordinates, retained zero-variance axes, source drift, rejected rank truncation
and scaling, finite/dtype/row limits, FP16 normal/subnormal rounding, propagation
through a dense rotation, and cancellation in capture means. They do not measure
empirical signal or validate the current real instrument.

The bounded actual-transform operation used eight CPU threads, **0.200 seconds
wall / 1.184 CPU seconds**, and **633,839,616 bytes peak RSS**, below its 1 GiB
ceiling. Application reads were 143,243,301 bytes, with 36,569,088 bytes reported
as physical reads. Cache state was not cold-certified. This measures transform
binding/loading/verification and fixed synthetic probes only, not a complete
real inference operation or national forecast. The initial 450 MiB estimate
underestimated BLAS/setup memory; the measured 605 MiB peak governs future sizing.

Next, after independent source review and C0's approved IDs: verify the frozen
visual-state payload and source/model dimensions; run a finite, metadata-nominated set of
training/development views spanning source and footprint strata through the
existing visual solve with `f=None`. Compare recovered H/Q against direct theta
and archived rounding, including coefficient scales and absolute errors. Retain
identity-bound receipts, not a new nationwide bank. Measure complete cold/warm
read, state setup, solve, rotation, output/readback time, peak RAM and I/O before
extrapolating. A real job requires the shared resource gate and protection checks.

Machine-local source and test receipts are in
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C2/`.
`hq_source_audit.json` records the initial schema-only audit;
`hq_actual_transform_qualification.json` and its bound `qualify_transform.py`
record the subsequent complete actual-transform check. They do not certify the
referenced visual-state payload merely by carrying its recorded hash.
The source audit records an initial overly broad metadata read that displayed
historical aggregate confirmation fields. No new protected-row payload, teacher
tensor or empirical comparison was accessed; those historic summaries are not
treated as unseen outcomes. Subsequent metadata extraction uses named keys only.
