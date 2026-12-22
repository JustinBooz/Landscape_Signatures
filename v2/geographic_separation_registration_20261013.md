# Geographic separation of plausible locations

The user authorized completion and publication on 2026-10-13, and requires the
public website to contain finished results only. Failed affinity experiments and
unadopted photographic ablations remain in the local research archive, not the
public site. This is a new readout of the frozen conditional-geography model,
not a new model fit or an altered visual representation.

## Measurement

For the existing frozen distribution `q_D(s | z)`, conditioned on the official
Swiss polygon D, draw two independent plausible locations S and S'. Report

`C_z(r) = P(||S - S'|| > r | z, S in D, S' in D)`

and `E[||S-S'|| | z, S in D, S' in D]` in kilometres. Both must use the entire
mixture and all 2,112 original observed coordinates. No winning component,
geographic grid, visual-axis truncation, new caption/metadata input, covariance
retuning or visual Gaussian-affinity threshold enters this calculation.

The distance curve is evaluated at the already registered readable separations
1, 5, 20, 50 and 100 km. These are comparison scales, not natural landscape
boundaries. The public default is 50 km, retaining access to the other measured
scales and its complete curve. Do not interpolate unmeasured probabilities as
computed values. Mean separation provides a threshold-free companion.

A high C(r) means that the model assigns substantial probability to locations
far apart. A low C(r) means its plausible locations are geographically concentrated.
Unlike entropy alone, this distinguishes several narrow distant concentrations
from one compact concentration. It remains a model-based geographic proxy;
it does not establish human-perceived equivalence, historical homogenization,
or invariance to image source and capture conditions. Preserve the frozen fit's
held-out calibration qualifications (90% regions covered 84% of locations).

## Population, identities and conditioning

Use the same frozen model/checkpoint, temperature, official country polygon,
observed-score binding and 9,570,939 recorded capture IDs as the completed entropy
generation. Preserve exact float64 source coordinates and provider/support
metadata. National display includes finite estimates at captures inside the
country; outside-country rows remain explicitly accounted for. Reuse receipt-
bound score shards without re-encoding photographs or redefining capture identity.

For unconditional paired mixture samples, estimate conditional statistics by
`sum(1_D(S) 1_D(S') f(S,S')) / sum(1_D(S) 1_D(S'))`.
Condition both members; neither query truth nor the first sample alone defines
eligibility. Use independent six-dimensional randomized Sobol integrations with
capture-ID-specific shifts. Do not reuse the same three uniforms for both draws.
Independent scrambles supply a numerical error estimate for the ratio. This
error describes integration precision, not uncertainty in the learned model.

## Computation and release checks

Use bounded batches, resumable parts and an immutable generation manifest. No
national all-pairs matrix. A small numerical pilot determines practical integration
budgets before production. An independent higher-budget reference measures error;
no semantic result, model tuning or attractive map selects a budget. Preserve
finite estimates with numerical-quality flags; precision targets are not image
eligibility rules. Nonfinite results remain missing and counted.

Required focused checks: a single concentrated location; separated narrow mixture
modes with analytically known crossing probability; conditioning near a boundary;
symmetry/monotonicity/range; invariance to batch/order; the existing exact gallery
and independent higher-budget comparisons. Verify production IDs/counts and
receipt hashes for every completed part, plus independent direct recomputation
of a small fixed sample. No new human-validation claim follows from these checks.

## Display and public release

The Atlas draws each recorded capture at its actual location. Subpixel overviews
may combine scores only for rendering. Clicked-area summaries average individual
capture statistics and identify their support; they do not multiply correlated
posteriors or claim to estimate a new area's distribution. The existing 3D display
footprints may summarize these same scores with equal weight per capture.

Use the raw C(r) probability scale consistently across the country and zoom levels,
not a per-view percentile. The complementary concentration score is `1-C(r)`;
neither is a percentage of visually identical or historically homogenized land.
Show the selected separation, mean pair distance, complete evaluated curve,
numerical precision and available exact-ID photographs in the floating inspector.
Keep missing scores missing. Existing imagery, axes, regions and v1 archive remain.

Publish only after the national generation, focused checks, packaging and browser
verification are complete. Public methods explain the adopted computation and
its material limits. Failed experiments, development comparisons and their links
are removed from the public deployment and preserved privately.

## Fixed numerical budget adopted before production

The 256-query numerical pilot (23 existing in-country gallery plus 233
capture-ID-hash-selected confirmation queries) supports four independent
scrambles of 256 paired draws, 1,024 total pairs per capture. Against an independent
8 × 1,024 paired-draw reference, the 50 km absolute error has median 0.00288,
95th percentile 0.01689 and maximum 0.02848. The independent review uses a separate
262,144-pair IID NumPy calculation for the original gallery, plus analytic known
answers and boundary conditioning. These are integration checks, not renewed
model selection or semantic validation. Four-scramble errors are descriptive
numerical variation and are not presented as calibrated confidence intervals.

Production is frozen at producer SHA256
`4d65ed7b948958aba59dcb48d5983a68343c64a0a02e2133143af071519444f0`.
Six two-thread CPU workers run through the shared gate; no GPU/model refit.
Zero/one endpoint estimates retain resolution flags and finite-draw limitations.
The precision flag requires 64 accepted pairs, maximum curve SE ≤0.02,
mean-distance SE ≤2 km and no unresolved endpoint in the curve. It is a
numerical diagnostic only; all finite in-country scores stay available. Explain
which curve point is unresolved rather than treating the whole curve as absent.
