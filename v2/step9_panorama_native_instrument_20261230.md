# Step 9: a panorama-native instrument for content and configuration

30 December 2026. **Geometry core and [four-capture cached integration](step9_cached_panorama_readout_20261230.md) implemented and independently checked; [physical crop-phase/resolution qualification](step9_crop_phase_results_20261230.md) subsequently completed at development measurement scope. Independent place validation remains unrun.** This is part of Step 9. It replaces the proposed use of the planar 8 × 8 layout as the position system for the broader panorama experiment. The earlier measurements remain diagnostics of their original instruments.

The question is: **does a place have a reproducible visual composition and arrangement, across captures, that can be described consistently by all five representation families?** Arbitrary camera heading must not change the answer. Different arrangements of the same visible elements must still be distinguishable.

## What was wrong with the previous geometry

The 8 × 8 cells were inherited from a square-image regional representation. Its fractional pooling operates in normalized raster coordinates, not solid angle. Applying it to a 33 × 66 token lattice is a defined numerical operation, but it does not give the resulting cells a justified spherical interpretation. The exact half-turn permutation checked in Package B established an implementation identity, not that this layout was an appropriate panorama instrument.

There are two distinct problems:

1. **The downstream position system.** Rectangular cell identities depend on the seam and distort physical angular support, particularly near the poles.
2. **The frozen image encoder.** Its attention already uses image-grid rotary position encoding, and its features depend on view context. Changing positions after encoding cannot undo those effects.

The source audit identifies these separately. See `extract_vitl_patch_stream.py:91–115`, `panorama_family_heading_panel.py:244–270`, and `corpus_pass.py:1287–1303`, with full paths and all five interfaces in the evidence receipt. No backbone position encoding is removed or replaced silently.

## Population: panoramas only

The acquisition unit is an original, verified 360° panorama. Ordinary perspective photographs, including ordinary Mapillary frames, are excluded from this new instrument. Mapillary panoramas remain eligible. A provider flag or 2:1 aspect ratio alone is insufficient: projection, actual azimuth coverage, decoded pixels and missing/stitch support must agree.

Complete azimuth coverage and known vertical support are separate requirements. A missing nadir is not ground; a cropped zenith is not an absence of sky. Preserve the full original, the supported angular window and a missing-data mask. Comparisons require the same declared angular window and explicit usable support. Nonuniform gaps can alter the descriptor even after area normalization; such comparisons cannot silently stand in for a complete panorama comparison. Eligibility and coverage checks must precede new family outcomes.

The earlier candidate totals and 24-area allocation are **not yet a qualified panorama-only population**. Refilter saved candidates against this contract before collection; do not replace missing panoramas with ordinary frames to preserve an allocation count. Keep all previous imagery for its existing uses. The new panorama population has its own geographic/provider coverage; it does not automatically represent every frame in the existing national corpus.

Repeat candidates remain within 10 m, preferring the closest. That limit does not eliminate parallax or changes in what is visible. Preserve distance, provider, date/campaign evidence, source resolution, stitch/blur masks and tunnel/exterior assessment. Resolution is a comparison condition: downsample to matched angular information, and retain higher-resolution tiers where supported. Low resolution by itself is not an exclusion rule.

## A spherical position system with an arbitrary heading

Represent a direction by the unit ray

\[
r=(x,y,z)=(\cos\theta\cos\phi,\cos\theta\sin\phi,\sin\theta),
\]

where \(\theta\) is elevation relative to gravity and \(\phi\) is an arbitrary azimuth origin. Keep the footprint and solid angle of every observation. For an equirectangular cell, its exact area is

\[
\Delta\Omega=\Delta\phi(\sin\theta_{upper}-\sin\theta_{lower}).
\]

This distinguishes raster sampling density from visible angular extent. It does not turn contextual neural activations into material area fractions.

**Orientation-agnostic means invariant to a common yaw about gravity.** We preserve vertical organization: sky above vegetation is different from the reverse. Camera pitch/roll should be corrected using qualified leveling, with uncertainty retained. Compass metadata is unnecessary; uncertain gravity is not. Synthetic tilt sensitivity must be measured. Full 3D rotation invariance would erase vertical structure and is not the selected interpretation. Absolute geographic aspect, where independently known, can remain an external explanatory variable; it is deliberately absent from this heading-invariant descriptor.

The local feature field should move consistently when the panorama turns; the final location descriptor should stay unchanged. This is the distinction between an equivariant field and an invariant readout. Position is retained through elevation and relative angles, not through a fixed north-facing cell label.

## Reuse the existing perspective-crop measurements first

**30 December clarification:** the user points out that the panoramas are already decomposed into 90° perspective crops. Those are the first measurement substrate to reuse. The previous description overstated the need for new extraction and a new H/Q fit. The primary next job is a **cached-measurement coordinate/readout adapter**, not wholesale re-extraction.

The accepted selected-cohort audit already found all five families on 1,152 views from 288 four-view Mapillary panorama captures. It retains face-level dense and sparse vectors, 64 regional dense tokens and ordered sparse rows per face, local attention summaries/support and local graph records. Thus there are up to **256 regional cells per four-view capture**, not 64 cells across the whole panorama. This establishes available measurements for this cohort, not national cache completeness or certified pose for every row.

An 8 × 8 grid **inside a perspective face** has a recoverable angular footprint when its projection and pose are known. This differs from applying one 8 × 8 grid across an equirectangular panorama. With face rotation R_j and calibrated image-plane coordinates (u,v), its ray is R_j(1,u,v)/sqrt(1+u²+v²). A common unknown compass rotation of all faces cancels in the invariant readout. Neither a north heading nor a new backbone run is needed for that coordinate change.

The source audit confirms stored view slots, panorama IDs, sample-key suffixes, image identities and recorded 90° horizontal FOV. Its direct metadata spot-check covered one four-face capture; it is not a pose census. The [subsequent pose binding](step9_cached_panorama_readout_20261230.md) verifies the original producer's **img1/img2 and suffix-to-ray mapping** at producer-contract scope, including rotation direction. It does not establish absolute leveling or a historical original-panorama pixel replay for every fixture view. Estimated MoGe gravity is retained as estimated, not certified leveling.

| Cached measurement | Reuse in the new readout | Information that is not recreated |
|---|---|---|
| Face-global dense, sparse and H/Q vectors | Keep as four ordered, positioned face measurements; use invariant ring summaries as coarse references | Internal positions lost in a global vector |
| Regional dense and sparse cells | Map each face-local cell footprint and value into the relative spherical frame; compute position-sensitive invariants | Finer structure or exact area-weighted averaging already lost inside a raster-pooled cell |
| Attention and graph records | Map saved node/patch supports and preserve observed within-face relations and missingness | Unmeasured cross-face attention, depth or graph edges |

Preserve all saved values and precision. Angular weights correct the new aggregation of cell measurements; they do not retroactively change how the old cell feature was encoded or pooled. The old Q coordinates remain valid crop-local measurements and can be reused that way. Only choosing a new globally fitted panorama-Q model would require a new fit; such a fit is **not a prerequisite for reuse**.

There are two separate invariance claims. Changing the azimuth origin while keeping the stored fields fixed has an exact geometric solution. Moving the original crop boundaries to another phase can change encoded features and must be measured. Test that residual on a small retained panorama subset with a few additional off-grid crops if required; do not re-extract the corpus in advance. Simply averaging the four face vectors removes ordering, so retain positions before forming the configuration readout.

Four level 90° square perspective faces cover a full horizontal turn but not the full sphere. Their continuous complete elevation band is ±atan(1/sqrt(2)), about ±35.3°, before masks; this is a geometric example conditional on the verified projection, not a coverage claim about every stored capture. Keep actual footprints and declared common support. Missing zenith/nadir measurements and cross-face relations remain missing.

The reuse audit and focused Claude critique are bound in the checkpoint. No feature values or new images were read for this clarification. The current family-presence result is reused, not replayed.

## One angular substrate, five distinct measurements

Start with the existing calibrated perspective crops and saved family outputs. Additional tangent views are reserved for a measured coverage gap or the small crop-phase qualification. Bind each retained token or cell to its spherical footprint and view context. Partition-of-unity area weights prevent overlap from counting the same angular support repeatedly, but averaging context-dependent feature values is itself a new operation requiring qualification. Encode sparse features in their frozen native domain before any new aggregation.

Tangent views reduce projection distortion; they do not automatically make a transformer yaw-equivariant. View-grid phase, within-view position, footprint size and interpolation remain measurement factors. Near the zenith/nadir, yaw becomes in-plane view rotation, so scalar feature transport there needs its own test. Unsupported polar configuration must remain explicitly unqualified rather than being silently dropped.

| Existing family | Panorama-native content and configuration route | What cannot be carried over as if unchanged |
|---|---|---|
| Dense visual representations | Area-aware summaries and spatial moments of frozen view/token features; preserve encoder identity and footprint | A whole-panorama CLS vector is not a local field; the local ViT-L teacher is not national DINOv3-7B, AIM or V-JEPA2 |
| Genuine sparse atoms | Atom activation/support and their angular distribution, using the appropriate frozen dictionary | Codes from a new blended feature domain are not automatically compatible with the old SAE |
| Ordered regional atom layout | Replace raster cell ordering with relative spherical arrangement of atom fields | The old Q64 spatial basis and joint H/Q fit cannot be relabelled as spherical; any new fitted readout needs separate registration and fit-only data |
| Attention | View-conditioned directed attention versus angular separation and elevation of both endpoints, with layer identity | View-local normalized token mass is not a sphere-wide probability or a material solid-angle distribution |
| Spatial relationships | Relative angular/elevation relations on spherical supports, with explicit observed edges and nullable depth | Independent monocular depths cannot be stitched into one metric world model; duplicate nodes and missing cross-view edges require treatment |

The same input panoramas, angular windows, resolution tiers and evaluation folds apply across families. Dimensions and meanings remain family-specific. Attention is not renamed geometry, and inferred depth is not ground truth. Angular configuration is the primary common notion; physical distances are an additional, separately qualified measurement.

## Concrete position-preserving, yaw-invariant readout

The implemented CPU prototype uses smooth polynomial spherical position functions

\[
\psi_{\ell m}(r)=P_\ell(z)(x-iy)^m,
\qquad
a_{c\ell m}=\frac{1}{A_{obs}}\sum_i w_i f_{ic}\psi_{\ell m}(r_i).
\]

Here \(f_{ic}\) is feature channel \(c\), \(w_i\) is its declared solid-angle weight and \(P_\ell\) a Legendre polynomial. This is a polynomial yaw basis, **not normalized spherical harmonics**, not an orthogonal decomposition on a masked domain, and not a complete representation at finite order. Its total polynomial degree is \(\ell+m\). The factor \((x-iy)^m\) vanishes at the poles for \(m>0\), avoiding an arbitrary longitude there.

Under a common yaw \(\delta\), \(a'_{c\ell m}=e^{-im\delta}a_{c\ell m}\). We can therefore retain:

- **Content baseline:** the area-weighted channel means, \(a_{c00}\). These are neural feature summaries, not exhaustive definitions of content.
- **Vertical configuration:** \(m=0,\ell>0\) terms, retaining where content lies relative to gravity.
- **Relative horizontal configuration:** complex products \(a_{p,m}\overline{a_{q,m}}\), including cross-channel/elevation terms.
- **Phase relationships across frequencies:** selected triple products \(a_{p,m}a_{q,n}\overline{a_{r,m+n}}\). Power alone discards these relationships.

The [cached-data fixture](step9_cached_panorama_readout_20261230.md) implements the full same-frequency cross-channel products and the full `(1,1,2)` triple products as implicit kernels. It retains moments for every existing channel without materializing channel-squared or channel-cubed arrays. This removes the need for arbitrary channel selection in this readout. Keep signed relative arrangement; mirror reflection is not merely a yaw. Avoid division by near-zero coefficients. Linear, quadratic and cubic blocks need separately declared scaling and reporting; they are not naturally commensurate. Any later learned scaling uses only the fit population.

A simple example is trees beside buildings versus the same amount of trees opposite the buildings. A heading change moves both together and leaves their relationship unchanged. Moving only the buildings changes configuration. Uniformly averaging all directions cannot express that distinction.

The primitive accepts any fixed ray/feature field. **Its algebraic invariance does not prove invariance of the panorama → renderer → encoder → descriptor chain.** Tokens can change with cropping, context and position encoding. That is the next empirical test, not something this formula assumes away.

For attention and graph edges, the corresponding invariant position features use endpoint elevations and signed relative azimuth, such as \(e^{im(\phi_j-\phi_i)}\). Only observed relations enter, with support denominators recorded. The cached fixture implements within-face endpoint readouts with explicit support limits. Cross-face relationships remain unmeasured.

## Avoid replacing one arbitrary grid with another arbitrary compression

The sphere and nuisance transformation are fixed by geometry. The finite resolution of its measurement still needs evidence:

1. Bind tangent field of view, sampling density, overlap, filtering, leveling and valid angular support before reading a new scientific outcome.
2. Tie the finest spatial order to the coarsest supported angular footprint. Use nested angular resolutions and moment orders; no rank is chosen for producing the desired landscape effect.
3. Check weighted reconstruction error of the retained feature field and descriptor convergence under finer sampling. A sum of squared nonorthogonal moment coefficients is **not** explained field energy.
4. Retain the field for the finite development audit; stream moments for larger admitted jobs. Full cross-channel products can be compared through the implicit kernels in the cached-data fixture without a dense tensor expansion. A later explicit projection, if needed for a fitted predictor, must have a declared fit-only rule. Do not create dense all-pairs panorama matrices.
5. Test identical-content rearrangements, including ambiguities missed by a power-only descriptor. More invariance is not useful if it also removes the arrangement under investigation.

Masked observations describe their declared support. Dividing by observed area does not recover unseen content, restore orthogonality or remove differences between masks. Mask/support moments and common-window sensitivities belong in the measurement record.

## Finite execution and stopping point

| Stage within Step 9 | Deliverable | Current state |
|---|---|---|
| Source and construct correction | Exact family interfaces, panorama-only eligibility, spherical position contract | Written; source audit and Claude Fable design opinion complete |
| Geometry primitive | Known-answer yaw, pole, seam, support and same-content rearrangement tests | Implemented and tested; independent check recorded in checkpoint |
| Cached-measurement integration | Verify original face poses, map existing five-family values into a relative spherical frame, and measure the CPU readout cost | Completed on four fixed captures; independent first-capture arithmetic and all-four bindings checked |
| End-to-end qualification | Off-grid yaw, view-grid phase, angular-resolution and leveling sensitivities, with configuration-retention controls | Unrun |
| Broader collection and inference | Panorama-only allocation, independent acquisition support and the Step 9 scientific comparison | Unrun under the new instrument |

The cached-data job is now complete on four fixed development captures. Its report records producer-contract pose binding, full regional channel reuse, within-face relationship summaries, physical sign checks, independent arithmetic and failed-attempt costs. It requires no reliable compass metadata. The next empirical question is crop-phase/resolution stability; no broader source census or production job is launched by this completion.

A separate small retained-panorama test can measure off-grid crop-phase effects if the necessary cached offsets are absent. Freeze its extra-view count, angular resolution and source identities before running encoders. Reuse unchanged original crops and cached outputs. No whole-sphere re-extraction, new SAE or new H/Q fit is automatically required. Preserve mask failures, actual view support and missing cross-face relations.

Only after this integration is measured can the complete 48-panorama development panel support a fixed, explicitly registered family comparison. It must report yaw residual, true configuration sensitivity, support/missingness, acquisition baselines and measured cost separately. No numerical pass cutoff or sample-size claim is invented here; numerical geometry tolerances test arithmetic, while a scientific tolerance needs an explicit effect-resolution rationale before held-out testing.

Fixed invariant vectors allow the existing cross-visit difference contrast to retain its vector interpretation. Independently optimizing a different alignment for each pair does not. A group-averaged kernel is a possible separate audit, but its positive-semidefinite conditions and finite-grid approximation require proof; it is not implemented or selected here.

This finite development package does not claim a new place effect or national five-family completion. It now includes the tested geometry core and a checked cached-data fixture. No automatic successor or heartbeat is enabled.

## Evidence and methodological references

- [Prototype](../scripts/landscape_qualification/national/panorama_geometry.py) and [known-answer tests](../scripts/landscape_qualification/national/test_panorama_geometry.py).
- [Checkpoint](qualification_step9_panorama_native_checkpoint_20261230.json). Local evidence: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_spherical_20261230/`.
- [Cohen et al., Spherical CNNs](https://arxiv.org/abs/1801.10130): equivariant processing on the sphere provides a principled alternative to treating projections as ordinary planar images. This does not certify our frozen transformers.
- [Eder et al., Tangent Images](https://arxiv.org/abs/1912.09390): supports investigating low-distortion perspective views as a bridge to existing encoders. Our particular weights, view layout and transfer remain unqualified.
- [Kakarala, phase-sensitive bispectrum invariants](https://arxiv.org/abs/0902.0196): motivates retaining phase-sensitive invariants beyond magnitudes. Completeness theorems are not claimed for our masked, truncated, selected polynomial features.

Claude's review was a design opinion on supplied facts, not a numerical replay. Its accepted recommendations and qualified alternatives are recorded separately. The source auditor inspected seven referenced files against a coordinator six-file allowance; the distinct source-size bound was below 1 MiB, repeated-read bytes were not measured. This operational deviation is separate from correctness and is not a user monetary limit.
