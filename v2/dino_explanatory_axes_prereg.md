# DINOv3 explanatory axes — registered 2026-09-23, version 1

User authority: “build and certify the axis instrument now”; DINOv3 is the primary
instrument, with AIM and V-JEPA2 validating and deepening characterizations.
Registered before any new real-data axis fit. Implementation is additive and CPU-first.

## Estimand and scope

Native L2 DINOv3-7B embeddings define the measured geometry. PCA is an explanatory
linear coordinate system for that geometry, never a replacement for native topology
or clusterability. ViT-L is the within-family comparison and semantic/patch bridge;
AIM and V-JEPA2 never select the DINO basis or veto an axis. No regions, unfinished
caption jobs, or attention/depth outputs are prerequisites for the global instrument.

The first implementation comprises preparation, exact streaming weighted covariance,
full eigenspectrum, spatially held-out reconstruction, orthogonal caption-informed
rotation, pole descriptions, geographic between/within decomposition, peer prediction,
and a synthetic certification battery. Patch/attention localization and independent
local residual frames remain follow-ons; their absence must not be called completion
of the whole multiscale programme.

## Inputs and weighting

Read all rows of the attested native memmap; fit on the existing dedup/content-gated
SAE selector, pinned by content hash. Record all exclusions. The primary weighting
is equal total weight per exact-LV95 scene among selected frames: 1/n_scene per frame.
This retains within-scene visual variation; it is NOT PCA of scene means. Equal-frame
and equal-adaptive-place are separate sensitivity runs. Equal-place is not equal-area
and none of these weights correct missing geographic coverage. No automatic change
of the registered selector or mean-removal/normalization recipe.

A portable prepared bundle explicitly declares memmap path, dtype, dimensions,
manifest identity, selected rows, weights, scene/place ids, LV95 and UID identity.
Rows are unique and ordered. Unknown/missing coordinates or place ids are excluded
and counted, never converted to zero. Selected vectors must be finite with positive
norm. Source files are read only; outputs live in a new generation.

## Split, covariance and dimension

Deterministic hash of 5-km LV95 blocks with seed 20260923 assigns 30%/30% to two
training halves, 20% validation and 20% test (block percentages in expectation).
All captions inherit the image's split. No test block influences centering, PCA,
vocabulary frequency eligibility, rotation, ridge fitting or method selection.
Nearby-block spatial leakage is a limitation; these are spatial-block holdouts,
not a distance-buffered or guaranteed drive-disjoint split.

FP64 weighted centred moments are combined by the parallel covariance identity,
with atomic checkpoints of the moments, cursor and input/code identities. No N×N
matrix is formed. Covariance is D×D. The training mean and basis are frozen for all
validation/test projections. Publish BOTH centred test-variance coverage and squared
reconstruction relative to the training-mean baseline; mean shift is included in the
latter. K(50/75/90/95/99%) is reported on the full spectrum; unreachable targets are
null rather than saturated counts. Also report participation ratio and entropy rank.
These are linear reconstruction dimensions, not intrinsic manifold dimension.

Do not whiten the reconstruction geometry. Retain the complete native eigensystem.
The default semantic ranks are 16/32/64/128 (user-configurable, recorded); ranks bound
interpretation compute, not geometric rank. Each rank is a separate rotated frame.
PCA spans are nested; independently rotated axis identities and prefixes are NOT.

## Semantic rotation and pole reading

Snapshot an existing completed caption-term cache into this generation; use measured
terms verbatim. Union terms per image across its available models, recording models,
cache identity and coverage. The initial main cache can be used immediately. Later
caption snapshots require a separate generation. No raw live JSONL is consumed.
The snapshot is descriptive of captioned images, not a probability sample of all scenes.

For each K, compute training-only weighted covariance between the unwhitened PCA
scores and binary term presence, dividing each term by its training Bernoulli SD.
Terms need at least 50 training images with the term and 50 without it. Varimax rotates
this term×K loading table by an orthogonal R, with four deterministic starts, choosing
the best TRAINING objective. The same R acts on the native orthonormal basis Q.
Thus QQᵀ = (QR)(QR)ᵀ and every image's total K-dimensional reconstruction is identical.
Signs are canonicalized by largest absolute native loading; sign has no intrinsic meaning.
No promise is made that a rotation exists with readable poles for all components.
Near-tied spectra and multistart/half-fit disagreement are reported, not hidden.

Report each pole's top five positive term-prevalence contrasts between top/bottom
10% score sets, alongside counts, prevalence, exact UID exemplars and independent
validation/test rankings. Score thresholds and vocabulary are fixed on training;
held-out pole sizes can differ. Empty/constant/underpowered poles are explicit.
Terms are descriptive rankings, never p-values, certified names or causal factors.
Report score correlations after rotation (axes orthogonal, scores generally correlated),
per-axis variance and top-five training/held-out term overlap. Language used to orient
a frame cannot also count as independent naming validation on those training images.
PCA baseline and semantic rotation both ship; a failed semantic reading retains numbers.

## Spatial scales and peers

For a frozen global frame, stream scores and weighted group moments at adaptive place
and LV95 support lengths supplied on the CLI (default 1/2/5/10/20 km, descriptive
measurement supports only, NOT revived fixed-size place/region definitions). Verify
Var(total) = Var(group means) + E Var(within group) with the SAME frame weights.
Report support, occupied units and effective n per axis and scale; this is an exact
descriptive variance decomposition, not proof of spatial significance or physical depth.
It does not require final discovered regions. Local residual axes/adequacy and native
patch-space frames need their own follow-on certification before claims about them.

Peer validation uses exact UID joins, never cross-variant positional rows. On a
seeded bounded sample (up to 100k rows), fit ridge from centred native peer embeddings
to frozen DINO scores on training blocks, choose alpha on validation blocks from
0.001/0.01/0.1/1/10/100 times mean training covariance diagonal, and report signed
correlation and training-mean-baseline R² on test blocks, per axis. Apply the frozen
DINO frame even to peer disagreement; no feedback to axis count or admission. Report
sample/coverage and predictor regularization. No missing-peer dependency blocks DINO.

## Certification before production

Required deterministic arms: weighted covariance vs direct reference and chunking;
resume identical to uninterrupted; PCA known spectrum and independent-test projection;
mean shift, constant/rank-deficient inputs and unattainable coverage; scene-duplication
invariance; spatial split/order invariance; exact orthogonal reconstruction and
non-nested rotation accounting; planted positive/negative term recovery and unrelated
held-out terms; held-out values cannot change fitted geometry/rotation/vocabulary;
spatial between/within conservation; correct UID peer join and shuffled-peer failure;
malformed inputs and changed input/code/certificate refusal. Native4096 smoke uses
bounded n and tests streaming/projection arithmetic without inventing a low-D physical
analogy. Full fit/snapshot/semantic/scales/peer CLI stages also run on a synthetic
portable bundle; receipts must support idempotence and detect stale artifacts.

A marker pins source, registration and dependency versions, records all assertions,
and is written only on all-pass. Production stages refuse a stale marker. Battery
passing certifies tested software properties, not semantic validity on Switzerland.

## References and limitations

PCA covariance solver and variance semantics: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
Varimax implementation criterion: https://scikit-learn.org/stable/modules/decomposition.html#factor-analysis
Rohe & Zeng, PCA plus varimax under factor-model assumptions: https://arxiv.org/abs/2004.05387
These references support the primitives; the caption-loading rotation and multiscale
pipeline here are project-specific instruments requiring the tests above. Explained
DINO variance is not a calibrated fraction of all human-perceived image variation.
