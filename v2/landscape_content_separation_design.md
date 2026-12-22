# Landscape content, acquisition and appearance: identification design

2026-09-23. **Design, not a validated filter.** This document fixes the scientific target
and the first estimators before inspecting their results on image activations. The first
implementation milestone is an observed-crossing feasibility audit and certified contrast
calculator. Pixel-localization, appearance attribution, transfer and corpus filtering have
separate requirements below. Their completion must not be inferred from a calculator pass.

## 1. Target and reporting contract

Distinguish visual information describing the physical landscape from information introduced
by acquisition equipment, transient appearance or obstruction. Natural and built landscapes
are eligible, including generic features, within-STL variation and source-specific coverage.
STL association is neither necessary nor sufficient. Preserve original embeddings and codes.

Return separate evidence for (i) physical content supported across acquisitions, (ii)
equipment/acquisition dependence, (iii) appearance dependence, (iv) exterior visibility or
obstruction, and (v) unsupported/mixed behavior. These are not mutually exclusive classes.
They are not semantic probabilities until a separate accuracy reference supports that claim.
Do not subtract one uncalibrated score from another to create a landscape-quality probability.

An atom can mix mechanisms, and occurrences of one atom can depict different things. A
dictionary is a representation, not a catalogue of already-identified physical objects.
Photographic review interprets evidence; assistant-authored labels are not training inputs.
Caption terms name demonstrated associations in measured words; they do not define membership.

## 2. Inputs and identity

Use the converged ViT-L m32768 region dictionary and its full 64-region sparse activations,
with native patch missingness and positive finite norms enforced. Use 7B/ViT-L scene atoms,
native scene embeddings and existing F3 structure as complementary representations. AIM and
V-JEPA2 scene embeddings are available without waiting for their dictionary refits. Align
all families by image UID; their physical row orders differ. Decoder identities and source
hashes are mandatory. Neither frame-max top64 truncation nor binary frame presence replaces
the stored regional response.

Join physical Mapillary image IDs to actual sequence, creator, acquisition time and heading
from the local census/worklist. Group panorama crops by physical panorama. Source/day/camera
proxies, adjacent frames and different collection names do not establish independent visits.
Unknown identifiers remain unknown. Exact time is not inferred from a date-only string.
Recover the actual crop orientation/FOV for panorama view matching; parent heading alone is
insufficient. A reported zero heading is badged and tested, not silently treated as missing.

The physical geodata table provides terrain, distances and densities beside STL. Verify its
UID join and missingness before use. Nearest landcover and forest proximity are geographic
context, not pixel labels. Existing dedup groups/pHash are checked for reuse and coverage;
distinct UIDs are not proof of independent photographs.

## 3. Observed crossings, not provider residualization

The primary comparison uses two acquisitions c,d that each observe two places p,q:

| | Acquisition c | Acquisition d |
|---|---|---|
| Place p | x_pc | x_pd |
| Place q | x_qc | x_qd |

Every corner must be observed; missing corners are never filled using a landscape model.
Matching uses metadata and independently checked view overlap, without selecting pairs on
the atom under test. Adaptive cells remain reporting units. Actual distance, view and
trajectory evidence determine comparability. Different creators form a stronger sensitivity
arm; different sequence IDs alone need not mean different rigs or independent weather.

The initial metadata feasibility audit uses the existing atom-independent 170,264 reference
selector. Native Mapillary observations only: primary radius 25 m and heading difference
20 degrees; sensitivities 10/50 m and 45 degrees, with zero-heading sensitivity. These are
candidate views, not verified correspondences. Use bounded spatial-index queries, record
truncation, and select deterministically. Rectangles require distinct physical frames,
repeated sequence-pair overlap and separation of p,q by at least 250 m; 1 km is a sensitivity.
This pilot selector is not the whole-corpus support estimate. Before production, repeat the
metadata design on all eligible corpus images, using a separately frozen selector/receipt.

Publish overlap graphs, counts by sequence/creator/geography, component sizes, distances,
heading differences, repeat multiplicity and selection loss. Perfectly coupled place and
capture assignments are unidentified. More observations within one drive do not repair a
missing crossing. Do not extrapolate across disconnected support without testing transfer.

## 4. Exact first estimators

For atom a, the primary scalar x is its mean positive coefficient across valid regions of
the frame. Retain regional responses separately. Extent and frame maximum are secondary
descriptors, reported separately rather than blended into a score. Scale comparisons use
training-only second moments; unsupported/constant columns have no standardized effect.

For each observed rectangle define:

    L = (x_pc - x_qc) * (x_pd - x_qd) / 2
    C = (x_pc - x_pd) * (x_qc - x_qd) / 2
    I = (x_pc - x_pd - x_qc + x_qd)^2 / 4

L measures transport of a between-place contrast across acquisitions. C measures transport
of an acquisition contrast across places. I measures non-additivity; it includes interactions,
view mismatch and measurement error. Retain signed L and C; negative values can be evidence
against transport. These quantities do not partition total variance and are not causal
fractions. Do not clamp them to zero or divide by a near-zero baseline.

Under the restricted model x_pc = mu + landscape_p + acquisition_c + independent zero-mean
error, expected L and C recover half the corresponding squared contrasts. This is an
interpretation conditional on assumptions, not proof that every real response follows the
model. Within-visit replicates, where available, characterize error; they are not independent
landscape replications. Effects that change with both place and acquisition remain mixed.

Compute coordinatewise products of sparse responses in bounded batches. No frame-by-frame
or atom-by-atom dense matrix is needed. The primary acquisition-pair set is a deterministic
matching of the overlap graph: each acquisition has at most one partner. Within each pair,
give each eligible spatial block equal weight, and each selected rectangle within that block
equal weight. Then give pairs equal weight. The complete overlap graph is a sensitivity.
Report sequence/creator concentration: equal pair weights do not make shared creators
independent. Also report contrast energies E[(u²+v²)/4] and the weighted correlation
E[uv]/sqrt(E[u²]E[v²]), where u=x_pc-x_qc and v=x_pd-x_qd; use the analogous acquisition
contrasts. Correlation for a constant response is undefined. Geographic and acquisition
support are reported alongside every effect, including all 32,768 atoms with missing scores
when insufficiently supported. A ubiquitous unvarying response cannot be identified by a
between-place contrast; it remains eligible for the local evidence arms.

The calculator certification precedes any empirical fit: sparse/dense oracle, signed
interaction counterexample, pure landscape, pure acquisition, mixed atom, constant atom,
global offset invariance, exchange of acquisition/place labels, physical duplicate rejection,
missing-corner abstention, and sensitivity to correlated errors. Calculator correctness does
not certify the additive interpretation or establish a semantic label.

## 5. Local evidence and interventions

Camera-fixed evidence requires persistent local appearance in screen coordinates while
independently verified scenery changes. A low-image position or recurring semantic response
alone cannot distinguish dashboards from roads, sky or distant mountains. Compare geometric
world correspondences with screen-fixed correspondences and include those false-positive
controls. Stopped vehicles and negligible camera motion do not supply the required contrast.

World evidence requires physically plausible correspondence across acquisitions/views.
Contextual ViT tokens may respond to distant pixels: coordinates alone do not establish
local attribution. On a frozen evaluation set, re-encode crops and controlled region changes
using at least two perturbation types and matched-area/location controls. Measure whether
the proposed support carries the contrast, and whether changes elsewhere also drive it.
Distribution shifts caused by masks are reported. Do not claim causal pixel segmentation
or export a validated mask from response transport alone.

Reflections and glare may be transient and will not necessarily form a fixed rig template.
Their proposed support must also be challenged across viewpoint/illumination changes. Stable
reflections of world content may carry place information while obscuring the direct view;
that is mixed evidence, requiring visibility characterization rather than automatic retention.
Reflections from lakes or building glass can be landscape content. The confound is not the
word "reflection"; the instrument must establish an acquisition-related or obscuring mechanism.

A later regional scorer may learn from reproducibly generated relations: world-corresponding
patches, verified camera-fixed support and occasion-dependent visibility loss. Freeze those
relations independently of the atom being evaluated, keep ambiguous support out of hard
targets, and evaluate on new acquisitions/places. Do not use position, source or caption
agreement as surrogate ground truth. Such a scorer estimates supported relations before it
can claim semantic landscape probabilities. This is the proposed route for occurrence-specific
scores and whole-corpus transfer; global per-atom weights alone do not solve polysemy.

## 6. Appearance and visibility are distinct arms

Acquisition C includes camera response, exposure, weather and other differences; it does not
identify equipment by itself. Exact epoch time and location permit independent solar geometry;
date-only inputs support season/year comparisons, not time-of-day claims. Heading-relative
sun position supplies glare opportunity, not proof of visible glare. Any solar implementation
must be benchmarked against an independent astronomical reference before scientific use.

Analyze verified same-view repetitions for global photometric changes and localized changing
obstructions. Brightness, contrast, saturation and blur are measurements, not automatic
weather labels: forests can be dark and snow naturally bright. A transient residual is not
automatically nuisance; vegetation, construction, traffic and genuine landscape change also
vary. Snow cover and phenology remain separately characterized useful appearance components.

Existing prompt-free captions can nominate weather/glare/reflection challenge sets and supply
measured terms. Freeze extraction, caption-store snapshots and boilerplate filtering before
evaluation; retain agreement/disagreement across families. Caption agreement is not independent
ground truth, and no language evidence alone determines a mask. An association must recur on
untouched acquisitions/places and survive the physical/local controls appropriate to its claim.
No full-corpus meteorology or visibility labels are assumed to exist.

Tunnel road geometry supplies a separate enclosed-view challenge: use compatible route
trajectories, entrance distance, positional uncertainty and image evidence. Nearest-tunnel
proximity is insufficient, including near overpasses or portals. Stable tunnel interiors
may have high L; this is an intended test of the difference between persistent world content
and eligible exterior landscape. Preserve outdoor infrastructure and visible portal openings.

## 7. Evaluation and progression

Development, validation and final-test sets must separate entire acquisitions and buffered
geographic areas, with all reused corners/duplicates purged. Fix splits before atom responses
are inspected. Geographic blocks used for independence are not replacements for adaptive
reporting units. Report losses caused by the joint split. No final-test choice of score,
rank, thresholds, signs, support floors, masks or caption vocabulary is permitted.

Dependence-aware uncertainty must account for both reused acquisitions and geography.
Simple frame/rectangle bootstrap is invalid. For the acquisition-disjoint primary arm,
the proposed procedure resamples acquisition-pair units and spatial-block units independently,
applies their product multiplicities to the pair×block aggregates and recomputes the same
normalized hierarchy. Test empirical interval coverage under spatial autocorrelation,
unequal group sizes and shared creator effects before use; if creator dependence is not
handled, restrict to independent creators or withhold the interval claim. The all-pairs
sensitivity requires acquisition-vertex resampling, not independent edge resampling.
Until that uncertainty procedure is certified, L/C/I are descriptive estimates without
p-values or confidence badges.
Any atom-wide admission rule must account for searching all atoms and representations.

Required falsifications: dashboard correlated with STL; genuine landscape confined to one
provider; mixed atoms; ubiquitous landscape; camera equipment shared across providers;
interactions; perfectly inseparable assignments; noise/duplicate-driven replication; weather
correlated with terrain; and stable tunnel interiors. Correctly unidentified cases must remain
unidentified. These checks certify statistical behavior, not real-world semantic accuracy.

A proposed filter succeeds only if it improves independent-acquisition scene agreement while
preserving between-landscape distinctions and independently supported environmental content.
Reduced provider prediction or increased STL prediction alone is insufficient. Withhold
geographic target families from fitting and test scene embeddings/atoms across backbones;
agreement corroborates, while DINO-specific content is not automatically rejected.

Whole-corpus application follows demonstrated transfer, retaining unsupported strata and a
stratified reference population. Outputs need coverage/selection-shift accounting by source,
geography and context. At attention time, use only region weights with verified local standing.
For axes, compare a separate landscape-focused generation with raw native DINO. Nonorthogonal
atom coefficients are not additive explained variance; reconstruction requires the decoder
and cross-terms. Weighted patch features are a new representation, not cleaned CLS vectors.

## 8. Delivery status

Prior source/STL presence measurements: complete descriptive evidence, RESULTS §3k.
Actual-reference acquisition/distance and physical-anchor inventories: complete.
Crossing feasibility audit and exact contrast calculator: implementation in progress.
Appearance/localization/visibility instruments and statistical uncertainty: designed here,
not certified or run. No validated image/region selector is produced by this document.

The complete objective requires all relevant mechanisms to be addressed with their evidential
standing. A successful dashboard experiment alone does not complete landscape separation.
