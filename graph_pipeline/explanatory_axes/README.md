# DINO explanatory axes

Registered contract: [`../../v2/dino_explanatory_axes_prereg.md`](../../v2/dino_explanatory_axes_prereg.md).
DINOv3 supplies the primary native visual geometry. This instrument describes its variance
with nested PCA spans and caption-informed orthogonal frames; AIM/V-JEPA2 characterize
those frames afterwards. Existing F3/FD/FDt products are not overwritten.

Use the conda-backed memory-gated wrapper from the repository root:

```bash
bash scripts/one_off/_run_dino_explanatory_axes.sh battery
bash scripts/one_off/_run_dino_explanatory_axes.sh prepare
bash scripts/one_off/_run_dino_explanatory_axes.sh benchmark
bash scripts/one_off/_run_dino_explanatory_axes.sh stats
bash scripts/one_off/_run_dino_explanatory_axes.sh fit
bash scripts/one_off/_run_dino_explanatory_axes.sh snapshot
bash scripts/one_off/_run_dino_explanatory_axes.sh semantic
bash scripts/one_off/_run_dino_explanatory_axes.sh scales --rank 64
bash scripts/one_off/_run_dino_explanatory_axes.sh peer --peer aim_v2 --rank 64
bash scripts/one_off/_run_dino_explanatory_axes.sh peer --peer vjepa2_v2 --rank 64
bash scripts/one_off/_run_dino_explanatory_axes.sh peer --peer vitl_v2 --rank 64
```

These are individual commands, not a background launch instruction. `prepare` and `snapshot`
can precede the fit. All selected rows enter streamed moments, with spatial train/validation/test
folds; there is no random sample standing in for the covariance. The predictor comparison alone
uses a declared bounded sample. The wrapper uses four CPU threads and no GPU.

Default output: `graph_pipeline/outputs_v2_7b/explanatory_axes_20260923/`.
Use a separate `--out` for each variant/weighting/caption generation. `prepare --variant vitl_v2`
joins the 7B selection and adaptive places by UID. `--weighting frame` and `--weighting place`
are sensitivity runs; primary `scene` weighting gives each selected exact-LV95 scene equal
weight while retaining its individual frame variation.

The full spectrum supplies K at 50/75/90/95/99% held-out coverage. `semantic --ranks 16,32,64,128`
fits separate orientations inside those spans; their axis identities and prefixes are not nested.
Requested ranks must stay outside the null eigenspace. `--min-count`, `--starts`, `--chunk` and
spatial `--supports` are recorded settings, not automatic tuning on test data.

## Outputs and standing

- `input/bundle.json`: immutable prepared selector, UID, coordinate, place, weight and fold identities.
- `moments.checkpoint.npz`, `moments.npz`: resumable FP64 fold covariance accumulators.
- `geometry.npz`, `geometry.json`: full native eigensystem, both held-out coverage curves,
  K targets, effective linear ranks and training-half subspace stability.
- `captions.npz`, `captions.json`: frozen exact term-presence snapshot and coverage.
- `axes_k*.npz/json/md`: native orthonormal bases, rotations, PCA baseline, measured pole terms,
  exemplar UIDs, train/validation/test support, score correlations and rotation-half stability.
- `scales_k*.checkpoint.npz`, `scales_k*.json`: resumable adaptive-place/support decomposition
  of total variance into between-group and within-group contributions in the same global frame.
- `peer_*_k*.json`: UID-joined held-out score prediction, chosen regularization and coverage.
- `*.done.json`: atomic completion receipts. Changed settings, source/spec/dependencies or
  products refuse reuse; select a new generation rather than deleting production receipts.

Covariance and scale scans resume mid-stage. Fits, snapshots and individual rotations rerun
an interrupted stage; completed stages/ranks are skipped after identity verification. Upstream
receipts are required. The large embedding file is identified by path, size and mtime, not a full
content hash; prepared arrays and smaller products are content-hashed. A nonblocking output lock
prevents concurrent writers. Production stages require the current all-pass certificate.

Certification lives in `graph_pipeline/outputs_synthetic/dino_explanatory_axes/` and pins Python,
NumPy, SciPy, pandas, PyArrow, module source and registration. The battery covers primitives,
native4096 arithmetic and production fit/snapshot/semantic/scales/peer stages on known-answer
fixtures, including interrupted resumes, leakage controls, UID permutation and stale-input refusal.
It certifies those software properties, not real photographic semantics.

The initial caption snapshot is incomplete and selected. Pole rankings are descriptive measured
terms, not validated names. Neither a low linear rank nor readable poles establishes discrete
landscape types. Source/capture sensitivity, local residual frames, patch localization and broader
language coverage remain follow-ons; the existing native topology/clustering findings keep their standing.

## Authorized first production chain (2026-09-23)

The user authorized continuation after certification. The `dino-axis-geometry-20260923` user service
runs stats then fit. `dino-axis-reading-20260923` waits for its atomic fit receipt, then runs caption
freeze/snapshot, all four registered semantic ranks, and the initial K64 scale/three-peer panel.
The drivers are `scripts/one_off/_run_dino_axis_geometry_20260923.sh` and
`scripts/one_off/_run_dino_axis_reading_20260923.sh`. Each heavy stage retains the common memory gate.

The caption handoff freezes the existing main cache, adding current completed Gemma captions when
available through `prepare_dino_axis_caption_cache.py` and the existing certified extractor. It uses
a private store and supersedes older same-UID/model rows before unioning terms. The frozen source
receipt records whether Gemma was added; later arrivals require another axis generation. The helper's
fixture checks cover both completion branches, supersession, idempotence and artifact drift refusal.
