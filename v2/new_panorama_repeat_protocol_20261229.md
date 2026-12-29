# New panorama repeats: finite experiment

29 December 2026. The user explicitly selected completion of design and execution
with delegated workers and Claude. This extends the accepted repeat experiment;
it does not replace its population or results. The latest quantity priority means
broader acquisition at matched resolution, not weaker place identity.

## Question and endpoint

Do differences between places within the same expert landscape category recur
in newly collected visits, and across frozen image encoders? Measure the
recurrence and its acquisition, viewpoint and sampling sensitivities. Official
STL categories are reference strata, not assumed natural types.

The finite deliverable is a frozen eligible-place/contrast manifest, matched
images, local frozen-encoder measurements, per-contrast and aggregate results,
an independent numerical review and a report that distinguishes positive,
negative and unsupported tests. DINOv3-7B is the native reference; AIM-7B and
V-JEPA2 are reported replications. A missing model remains missing rather than
being replaced according to its results. Existing configuration measurements
may be extended only through an identified, qualified frozen producer; the
failed positional-ablation replay tolerance remains unchanged.

## Collection and observation qualification

The original frozen collection has 196 captures, 200 overlapping pair-group
memberships and 44 discovery seeds. These are not independent sample sizes.
An additional metadata-only search is limited to 12 second-place locations,
300 requests, 64 MiB response bytes and eight minutes. Its purpose is identical
ordered capture-month pairs at additional places 100–500 m from the original
eight strict Google seeds. Selection depends on metadata, never new embeddings.
Any useful additional images receive a separately recorded finite download
budget. Original data, unsupported candidates and failures remain retained.

Before any feature-effect calculation, the completed five-source metadata
search additionally nominated two disjoint Mapillary contrasts (eight captures)
in STL33, sharing the same September 2017 and February 2026 acquisition sequences.
The exact eight IDs were admitted under an initial 3,328 × 1,664 input floor;
all eight originals were obtained above that floor. The user subsequently
clarified that resolution is a matching condition, not capture eligibility.
That clarification supersedes the floor for future acquisition. Retrieval was
capped at 24 requests, 128 MiB and eight minutes.
Use the identical equirectangular projection, phase control and pixel-corruption
rule. Shared sequences remain one acquisition group. This extension is selected
from metadata before any effects, not from encoder agreement. The finite cohort
ceiling is therefore 206 captures; the separately nominated Bing contrast is not
admitted to image collection in this package.

Same-place repeat offsets must be at most 10 m in LV95. Capture identities must
be distinct, dates retain their precision, and primary temporal pairs have a
conservative minimum 365-day gap. Exact requested STL membership and existing
training/protected/human-site rules apply to both observations. Discovery
distance from a query anchor is not repeat displacement.

The pre-feature camera check found 21 Apple pair memberships spanning bridge
deck and road below, separated vertically by about six metres despite close XY.
They are retained as a known road-level/viewpoint sensitivity, separate from
same-road repeats. The remaining 15 Apple memberships have visually supported
same-road-level observations. Labels, exact elevations and contact sheets are
bound in `matched_views_r1/viewpoint_qc.json`. This qualification used photographs
and camera metadata before feature outcomes; it is not a rule that landscape
content must remain unchanged. Real crop, vegetation, building and weather
changes remain eligible. Unknown viewpoint status stays explicit.

Before inspecting any new feature effects, the user additionally required an
audit of tunnel interiors and other applicable exclusions. Audit all 206
captures visually, retain the evidence and uncertainty, and exclude confirmed
tunnel interiors from the primary landscape-repeat graph. Ambiguous enclosed
locations require review before inclusion. Preserve the pre-clarification r2
graph and all photographs; freeze a new graph incorporating this audit. Native
feature extraction may continue unread because its inputs remain unchanged.

Apply the existing `reproject_fix.py::crop_qc_flags` magenta-corruption rule to
all rendered captures before reading encoder effects. Exclude affected capture
memberships from the measurement graph while retaining original bytes, flags
and images. Darkness, uniformity and black-border flags remain descriptive;
those pixel flags alone must not exclude forest, shade or other dark scenes.
Confirmed tunnel interiors are excluded by the separate visual eligibility
rule above. This is the existing source-corruption rule, not a new ranking of
photographic quality.

## Image measurement

Use the existing calibrated projection and common 518 × 518 RGB model inputs.
The already acquired cohort uses a common 3,328 × 1,664 angular canvas. For
future comparisons, lower source resolution does not exclude a capture: reduce
all members of a comparison to the common supported angular resolution before
projection. Keep that resolution fixed within each reported comparison stratum
and record it. Equal output dimensions alone do not establish equal effective
resolution. Do not unnecessarily rerender the current already-matched cohort.
The standard FOV is 64°. Three Apple cameras
support only narrower views; their 38° comparisons and identically rendered
partners form a separate sensitivity. Preserve native source bytes. The same
JPEG output settings and resampling apply throughout; equal output pixels do
not remove differences in sensor, exposure or provider compression.

Each encoder retains its production preprocessing. The common rendered views
are the input contract; native input sizes and the V-JEPA centre crop differ
between encoders. Each within-encoder comparison uses identical preprocessing,
but cross-encoder differences do not isolate architecture from preprocessing.

The primary capture vector is the FP64 mean of four native L2-normalized view
descriptors, without re-normalizing the mean. This retains the previous repeat
measurement. Keep full per-view output precision. A normalized mean may be used
only for a separately labelled cosine-distance summary.

Four camera-relative views summarize sampled directions, not an entire sphere
or certified common world bearings. They are invariant to view permutation,
not arbitrary camera rotation. Google has an additional fixed +45° four-view
phase, rendered without new downloads. Report phase-zero, phase-45 and eight-view
means separately. The same-capture phase difference measures sensitivity; it
does not prove or disprove heading confounding. Do not extrapolate Apple faces
to unsupported directions to manufacture a matching control.

## Fixed graph and calculation

Freeze the exact catalog, qualification labels and graph before calculating any
feature effect. A resource canary may produce unread vectors before the final
catalog closes; only dimensions, finite values, normalization and resource use
are inspected. Freeze the selection algorithm now:

1. Separate provider, FOV, strict same-calendar-month repeats, other-month
   repeats, known road-level differences and cross-provider observations.
2. For temporal contrasts, both places must share STL and the exact ordered
   capture `YYYY-MM` pair. For cross-provider contrasts, require the same ordered
   provider/date-month tuple at both places. Month matching is a campaign proxy,
   not proof of identical camera hardware or independent campaigns.
3. Within each stratum, consider distinct places at 100–500 m, 500–2,000 m and
   2–20 km in separate graphs. Use a spatial index, never a dense distance matrix.
   Sort candidates by separation and then stable capture IDs. Greedily retain
   contrasts with no shared capture IDs; require selected place centres within
   a graph to be at least 20 m apart to avoid counting alternate visits at one
   position as additional places. Retain unpaired observations in the roster.
4. Report every eligible and retained count, endpoint identity, separation,
   source/date group and dependency component. Discovery seeds do not define
   independent experimental units. Overlap across arms/scales is reported.

For places i and j, let deltaA = z(i,A) − z(j,A), with deltaB analogous. Compute
`C = deltaA dot deltaB`, `D = (||deltaA||² + ||deltaB||²)/2`, and aggregate
`sum(C)/sum(D)` using FP64. Report C, D, individual alignments and denominators;
unsupported denominators stay empty. Also report the exact identity
`D − C = ||deltaA − deltaB||²/2`. Do not call alignment variance explained.

Describe same-place and matched different-place cosine distances, with equal
contrast weight. They are companion summaries, not additional independent
tests. Use no fitted nuisance regression with this small cohort.

There are no population p-values, confidence intervals or five-seed rule for
confirmation. Where a stratum has at least four distinct eligible places,
199 fixed-seed B-place permutations may provide a conditional descriptive
reference. Otherwise show individual contrasts without a fictitious null.
Report removal of each represented geographic/source component only where
the remainder has support; a sparse or empty arm is a result about feasibility.

## Interpretation and stopping

Positive within-provider repeat contrast supports persistent visual
differentiation at the sampled places, under measured changes. Cross-provider
comparisons mix provider and visit differences and cannot identify a pure
provider effect. The bridge-level group measures a known viewpoint change,
not a causal altitude effect. No result establishes national coverage,
continuum superiority over discrete prediction or human landscape perception.

Claude Fable's design opinion is saved under `fable_experiment_design/`.
The coordinator adopts its finite matching and phase-sensitivity recommendations,
but does not adopt its proposed seed sign-flip p-values, small-cluster bootstrap,
five-seed confirmation threshold or re-normalization of the primary mean.
Independence and exchangeability are not established merely by seed count.

Every GPU model enters the existing memory gate with explicit input/source
bindings and a 20-minute wall ceiling; models run sequentially on the available
5090 and preserve the 4090 live service. A failed launch gets at most one
diagnosed repair. No model training, paid compute, protected-population change,
data deletion or resumption of paused local extensions. Each local pass is
resumable. All available workers receive distinct bounded packages; Claude
reviews scientific decisions and independently replays final numbers. The
heartbeat remains paused. Finish this finite experiment rather than launching
an automatic research campaign.
