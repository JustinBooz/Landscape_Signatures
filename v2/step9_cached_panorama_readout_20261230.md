# Step 9: reuse of cached panorama measurements

**Subsequent finite test:** the [48-panorama physical crop-phase/resolution experiment](step9_crop_phase_results_20261230.md) is now complete. Its new-renderer Google results qualify measurement sensitivity; they do not establish pixel equivalence to these four cached Mapillary panoramas.

30 December 2026. **Completed and independently checked at engineering-fixture scope.** This finite
package concerns the panorama instrument within Step 9; it does not complete the
broader landscape-signature experiment or national programme.

The purpose is to reuse the information already extracted from 90° perspective
crops. Their relative positions can be recovered without trusting a provider's
compass heading. The existing measurements remain unchanged; the new operation
is a positional readout over them.

## Fixed scope

The four capture IDs are `1616803`, `1727117`, `1857349`, and `1876312`: the first
four IDs in lexicographic order in the existing fit-track descriptor manifest,
selected before feature values were read. Each has four saved perspective
views. They are development examples exposed to representation fitting, not
independent validation places. No new image collection, encoder inference,
dictionary training or H/Q fit is part of this package.

The local evidence directory is
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_cache_adapter_20261230/`.
The pre-effect selection and readout specification are in `protocol.json`.

## Measured outcome

All **four panoramas / 16 views** now have outputs from the five family
interfaces, with 256 nominal regional cells per panorama and no new model
inference. All 1,024 regional dense channels and all 32,768 sparse dictionary
channels enter the positional moments; zero sparse activations remain implicit.

| Capture | Exterior-admitted regional cells / 256 | Observed fraction of the declared nominal elevation band |
|---|---:|---:|
| 1616803 | 247 | 98.44% |
| 1727117 | 245 | 96.74% |
| 1857349 | 253 | 99.88% |
| 1876312 | 252 | 99.53% |

These fractions concern the declared band, **not the full sphere**. The masks
still differ. Exact azimuth-origin invariance of each fixed masked field does
not remove those differences or establish physical heading robustness.

The result establishes that these existing measurements can supply the new
readout. It does not establish a place-repeat effect, landscape meaning,
configuration beyond content, national cache completeness or an optimal spatial
resolution. The two fixed between-fixture kernel comparisons are arithmetic
outputs, not scientific effect estimates.

## What position and content mean here

A cell inside a perspective crop receives a ray in the original panorama's
relative frame. A common azimuth offset is arbitrary. Elevation and relative
azimuth remain informative: changing the starting direction should not change a
description, while moving buildings from beside trees to opposite them should.
The existing cells are contextual neural measurements, not measurements of
physical material area.

The saved regional dense and sparse values are aggregated using polynomial
moments `P_l(z) (x - i y)^m`, with elevation and azimuth orders 0–2. These are
finite engineering choices, not an empirically selected scientific bandwidth or
a complete representation of a scene. The mean, vertical terms and horizontal
configuration blocks remain separate.

The horizontal comparisons retain all channel-to-channel couplings implicitly.
For moment vectors `a_m` and `b_m`, flattened across channel and elevation,

- `K2 = sum(m=1,2) |a_mᴴ b_m|²`, the inner product of full same-frequency outer products;
- `K3 = Re[(a_1ᴴ b_1)² conj(a_2ᴴ b_2)]`, the real inner product of full `(1,1,2)` tensors.

This avoids explicitly storing quadratic or cubic channel arrays. Unlike
per-channel power alone, it retains relative phases across different feature
channels; K3 also relates the first and second azimuth orders. Norms and the
separate blocks are retained. Their scales are not combined into an arbitrary
single score. Degenerate or weak moment blocks do not establish agreement.

## Reuse by family

| Family | Existing measurements entering this fixture | Remaining boundary |
|---|---|---|
| Dense | All 1,024 regional ViT-L channels and a four-view dense scene reference | Regional ViT-L is not the national three-backbone comparison |
| Sparse atoms | All 32,768 dictionary channels, with sparse zeros kept implicit | Native dictionary and saved feature domain remain fixed |
| Ordered patterns | Joint positional moments of that same regional atom field | New summary of existing measurements; original H/Q scores remain in their original domain |
| Attention | Saved native 33 × 33 support, part mass and directed relations at layers 12 and 18 | View-local normalization; no measured cross-face attention |
| Spatial relationships | Saved nodes and within-face relations at those layers | Local node identities, nullable depth/occlusion, no stitched metric world model |

## What has to remain qualified

The producer contract binds relative crop rotations, not absolute compass or
true gravity. Its raw vertical axis points down. The readout uses the explicit
right-handed transform `(x,-y,-z)`: top image rows have positive elevation, image
left is positive local Y, and slots 0–3 have azimuth 0°, 90°, 180°, 270°. The
center coordinates include the original half-pixel indexing offset. The saved 518-pixel images are resized to 528 pixels for
the ViT-L tower and pooled from 33 × 33 patches into 8 × 8 cells. A cell's ray and
footprint provide geometric indexing; they do not reconstruct its transformer
receptive field or undo raster pooling.

Four square 90° faces do not cover the entire sphere. An ideal level-camera
common band is ±atan(1/√2), about ±35.3°: 57.7% of the sphere before exterior masks. This restriction removes the four-fold upper/lower boundary of the nominal square faces from the cell-weighting geometry; it does not erase any stored measurements. Actual raster support, exterior masks,
cell integration approximations and family-specific edge support must remain
explicit. No missing zenith, nadir, depth or cross-face relationship is filled
with zeros and treated as observed content.

The attention support field and the CLS-mass field have separate readouts. Their
scales differ substantially; combining the constant support indicator with tiny
per-patch attention mass would make a mixed kernel mostly a mask measurement.
Neither field is a global attention probability over the sphere.

The ordered-pattern arm is a new positional readout of the existing regional
atom field. It is not an independent modality and does not relabel the original
Q64 scores as spherical configuration. Attention remains normalized within its
original view. Graph node IDs have no shared semantic identity across images;
relationship summaries must be invariant to renaming them.

## Verification

Direct comparison against the original projection formula covers all four faces
at grids 1, 8 and 33, with maximum Cartesian error **5.00 × 10⁻¹⁶**. The check
anchors signs to physical image positions and does not merely compare two
implementations of the same formula.

On the retained first-capture packet, the independent implementation reproduces
dense, sparse and face-reference moments within **9.72 × 10⁻¹⁷**, attention
moments within **1.11 × 10⁻¹⁶**, and the eight face/layer attention and graph
summaries exactly at the reported precision. It checks observed, neutral and
unknown relation categories separately. Explicit small tensor expansions also
check K2/K3, azimuth-origin relabelling, row permutation, per-channel phase,
relative-frequency phase, mirror and same-content rearrangement controls.

There were real implementation and review failures before this accepted
geometry. An initial arithmetic replay reproduced a vertically flipped field,
and its physical acceptance was wrongly granted. That acceptance is revoked;
prior artifacts remain preserved. Metadata and relation-enum errors also caused
two earlier source-reading attempts to stop. The [forensic record](../results_1_audit.md)
explains the errors and correction. They must not be hidden by the final pass.

## Execution cost and integrity

The final selective completion of the remaining three input packets took
**0.856 s** of process wall time and **816 MB** peak RSS, with **107.35 MB** of
process read characters and zero physical device reads reported from the warm
page cache. Final CPU replay of all four packets took **0.293 s** in total and
**137 MB** peak RSS. These are the successful completion/replay phases, **not
total package cost or a cold national-throughput estimate**. Queue/settling time,
agent work and failed attempts are outside those timings.

The two earlier failed full-reading attempts performed integrity scans whose
exact I/O and peak RSS were not captured. A later selective-extractor startup
also failed on a local variable typo before feature reads, then was corrected.
The completion route reused prior digests together with unchanged live file
identities (device, inode, size, modification time); it did not claim a fresh
full-file hash. Each raw packet is now persisted before its CPU readout, so
subsequent corrections need not reopen the source stores. Failed attempts remain
failed, with their incomplete resource accounting disclosed.

The pose audit scanned a 2.76 MB roster, exceeding its coordinator-selected
2 MiB source-read forecast; tar spot-check reads were metered at 9.16 MB. These
forecasts were operational estimates, not user monetary limits. No GPU,
additional storage, image downloads or model fitting was used. Claude's CLI
reported USD 1.7449608 at list price for this invocation; actual account-credit
charges and total agent cost are unknown.

## Review and next decision

Claude Fable reviewed the construct and invariant formulas in the existing
resumable session. It required the distinction between an azimuth-origin
relabelling and an actual change of crop orientation, and the explicit support
limits above. A separate Sol numerical implementation checks the changed
arithmetic once, using a retained selected-input slice rather than reopening
large feature stores.

The next empirical question is whether changing the physical crop phase changes
the saved-family description materially. Coordinate invariance cannot answer
that: a frozen encoder can change its features when the same scene moves within
a crop or its viewing context changes. A small retained-panorama crop-phase and
resolution experiment is the next decision before broader Step 9 inference.
Automation remains paused and no successor is launched by this report.

## Reproducible record

- [Bound checkpoint](qualification_step9_cached_panorama_checkpoint_20261230.json).
- [CPU adapter](../scripts/landscape_qualification/city/panorama_cache_readout.py) and [tests](../scripts/landscape_qualification/city/test_panorama_cache_readout.py).
- Evidence: `readout/four_capture_report.json`, `readout/completion_receipt.json`, `independent/review.json`, `root_projection_check.json`, and `fable/disposition.json` under the evidence directory above.
- The retained readout directory, including preserved pre-fix artifacts, occupies approximately **14.5 MB**. No original measurement was deleted or altered.
