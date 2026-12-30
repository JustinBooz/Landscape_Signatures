# Spatial context architecture and reuse of the October models

30 December 2026. **Architecture with a subsequently authorized pedestrian implementation.** This implements
the user's request to design spatial organization of the existing computational families
and explain its relationship to the October training. It refines G1 in the
[spatial-context design](panorama_spatial_context_design_20261230.md); it does not start
training, national production or unattended successors. The user subsequently selected
the finest practical pedestrian-network experiment and deferred visibility/viewsheds.
The local implementation and its measured support are recorded separately in
[the pedestrian pilot](pedestrian_context_pilot_20261230.md); feature effects remain
distinct from network-support measurements.

## 1. Decision

**Keep the existing feature extractors and SAE vocabulary. Add a sparse geographic
context layer around their panorama measurements. A new SAE is not required.**

The first product is a contextual representation of observed landscapes, which can be
computed without training a network. Prediction at unobserved locations is a separate,
optional product. If needed, reuse the existing Biel field's prediction-head implementation and objective,
refitting on frozen panorama targets with matched baselines. Its old head weights are not
assumed compatible with a new target space. Do not begin with a new
end-to-end encoder, graph neural network or SAE.

The spatial layer determines which observations provide context for one another and
how that context changes with scale. It does not add a catalogue of perceptual
attributes. It should preserve distinctions already present in the computational
families, including discontinuities between adjacent places.

## National backbone: reuse an existing graph and published movement results

**User clarification, 30 December:** the national design should reuse a circulation/
movement graph or model already built for Switzerland, avoiding expensive reconstruction
at every panorama position. The initial general-purpose choice was **swissTNE Base**, an
existing connected national edge–node graph. The subsequent pedestrian-detail priority
selects **the existing Swiss OpenStreetMap network as the primary pedestrian substrate**:
retain mapped footways, sidewalks, crossings, steps, access restrictions and original
shared-node topology. Importing and filtering these existing connections does not build
a new national movement simulation. OSM completeness and tagging remain uncertain; an
unmapped sidewalk is not invented. swissTNE remains a separate topology reference.
[OSM country extract](https://download.geofabrik.de/europe/switzerland/index.html),
[swissTNE product](https://www.swisstopo.admin.ch/en/landscape-model-swisstne-base)
and [topology checks](https://www.swisstopo.admin.ch/en/transportation-network-ch-faq).

The verified 2026 swissTNE GeoPackage archive is 1,056,394,105 bytes; the implementation
acquired and extracted it on the existing EXTERNAL_2 disk. Import the versioned graph, associate each distinct panorama location
with supported edges, and reuse sparse graph neighborhoods across the five families.
TNE's public matching tools are not assumed ready: the official Matcher remains a
selected-user beta. Local association/uncertainty checks remain our work, but national
topology construction does not. Mode connectivity and network quality still need checks
appropriate to the chosen context; the national product is under continuing development.

For broader circulation weights, **ARE's completed NPVM 2023** supplies published
road/rail link loads and zone-to-zone demand, travel-time and distance products. Use the
[versioned September 2026 release](https://zenodo.org/records/23009199), not a new simulation.
Road-load GeoPackage ZIP: 144,820,525 bytes; rail-load ZIP: 6,317,911 bytes; Swiss zone
polygons: 14,662,500 bytes, verified against Zenodo metadata. These are modeled movements
calibrated with counts, not observed individual trajectories. Network IDs/geometries must
be reconciled before transferring loads to TNE; alignment is not assumed automatic.
The approximately 8,000 Swiss zones provide regional circulation structure, not a
street-scale pedestrian model. Walking/cycling OD data do not establish pedestrian
edge flows. Start with link/zone products rather than loading dense national pair matrices.

Thus the first national route is **existing pedestrian network + our panorama
representations**, with existing movement outputs optional at broader scales.
Network-distance contexts and optional modeled-flow contexts
remain separate estimands. They do not require national DSM/LiDAR processing, a new
agent simulation or new visual training. **Visibility and viewsheds are deferred for
this selected experiment**; connectivity is never relabeled as line of sight.
This narrows the earlier data-acquisition explanation, not the five-family objective.

The ETH eqasim/MATSim pipeline is a secondary access option: the bounded source check
found no verified public ready-to-use Swiss trajectory bundle. Do not start a simulation
to satisfy this package. Evidence notes and the asset receipt are in the spatial-design
evidence root: `network_sources_20261230.md`, `npvm_reuse_20261230.md`,
`agent_model_reuse_20261230.md`, and `swisstne_asset_20261230.json`.

## 2. What October already provides

There are several related October models, rather than one interchangeable checkpoint.

| Existing component | Established role | Reuse here | Boundary |
|---|---|---|---|
| National content/configuration instrument, frozen 8 October | H=2,048 content and Q=64 configuration coefficients from the existing 32,768-atom field; separate 2,048 m / rank-8 geographic head | Frozen atom vocabulary, compatible per-view scores, reconstruction and configuration controls; geographic head as a historical baseline | Original 8×8 perspective coordinates, no circular cross-face topology; capture-track tests do not establish independent geographic/source transfer |
| Biel v3, fitted 14 October | Trained visual content/arrangement encoder and 256-dimensional scene decoder state | Existing visual baseline and reusable encoder/decoder implementation on its original input domain | A trained visual encoder is not already a panorama-invariant geographic representation |
| Biel shared/campaign field, completed 20 October | Predicts distributions of fixed visual measurements from geographic location while modelling campaign/provider differences | Strongest clearly documented October predictive-field baseline; reuse distributional objective, acquisition controls and evaluation machinery | Teacher measurements were perspective-image means, 2×2 band configurations and relation profiles; campaign separation remains model-dependent |
| Joint visual/geographic comparison, completed 22 October | Compared frozen versus jointly trained visual adapters | Requires a frozen-adapter control for any proposed new training | The 25 October brief reports no established incremental benefit from joint training; this design task did not revalidate those numerical comparisons |
| Predictive encounter proposal, 25–26 October | Proposed predicting another independent observation from context | Useful future objective if a learned context code becomes necessary | The cited handoff/spec establish engineering, not a completed scientific fit |

The national instrument was not merely a new SAE: it fitted a content basis and
position-specific configuration loadings over the existing atom codes. The later
capture-track release supersedes the earlier 3 October provisional selection status.
Its accepted tests support configuration information in that instrument's original
measurement setting. They do not certify the new panorama or geographic instrument.

The shared/campaign field already had a multiscale geographic backbone: grids from
3,750 m to 29.3 m, with a small MLP, predicted weights over 4,096 real training
configurations. These **exemplar configurations are not the SAE dictionary atoms**.
The proposed change concerns the spatial context and, when admitted, the prediction
inputs. It need not relearn the visual vocabulary.

Evidence: [8 October release](RESULTS.md#2026-10-08-1505--local-2048-release-the-two-component-visual-geographic-instrument-is-frozen-capture-track-tested),
[20 October production](RESULTS.md#2026-10-20--biel-sharedcampaign-extension-production-run-complete-and-verified-frozen-rule-accepted),
[shared/campaign recipe](biel_field_shared_campaign_recipe_20261020.md),
[25 October synthesis, §2](predictive_landscape_representation_design_brief_20261025.md).
The shared/campaign result uses previously inspected development folds; it is not an
untouched confirmation. Numerical claims remain in RESULTS rather than being duplicated
here. The October joint-comparison summary has no RESULTS anchor located in this bounded
review; completion is supported by its saved production receipt and campaign record.

## 3. The representation

```text
Existing frozen computational measurements
                 │
Qualified panorama readouts, retaining positional relationships and capture identity
                 │
Sparse relations between locations: distance, network connection, visibility
                 │
Family-specific context profiles across spatial supports
  original measurement + contextual distribution + variation + transitions
                 │
Comparisons and maps across Switzerland, with measured coverage
                 │ optional, only after an admitted comparison
Small context/prediction head, compared on matched targets/splits; October field as precedent
```

### A. Observations stay separate from geographic locations

Keep repeated panoramas as separate observations linked to candidate locations. Do not
merge a chain of captures merely because successive offsets are below 10 m. Each family
retains its feature identity, angular support, mask and precision. Capture support,
family coverage and acquisition metadata travel with the representation.

The first geographic attachment can use an azimuth-invariant panorama descriptor
without knowing north. Directional statements such as which depicted facade lies
along a road require separately qualified image-to-map geometry. Unreliable heading
tags do not supply it. Invariant configuration comparisons retain relative arrangement;
raw orientation-dependent coefficients cannot simply be averaged between panoramas.

The [completed physical crop-phase experiment](step9_crop_phase_results_20261230.md)
now shows stronger crop-context sensitivity in positional configuration than average
content on the retained development panel. Reuse that result rather than replaying it.
The spatial layer cannot repair this by averaging. Retain configuration as a conditional
measurement, carry its resolution/crop protocol, and qualify any stronger claim of
repeat-place stability separately. This does not require discarding the configuration
family or retraining its SAE.

### B. Spatial relations define context

Use separate sparse operators, initially:

1. **Geographic distance:** the reproducible baseline.
2. **Network continuity:** distance along correctly connected road/path segments,
   respecting bridge/tunnel levels and declared access/mode. This indexes spatial
   continuity, not measured human traffic.
3. **Visibility:** supported intervisibility between locations. Unknown visibility stays
   unknown. Shared visible surfaces are a later, distinct relation where geometry permits.

Do not combine these into a single learned edge score at the outset. Their disagreement
is informative: opposite riverbanks, roads around corners and views of the same distant
mountain can relate differently. Edges are built from independent geographic/geometry
information, not chosen because the evaluated embeddings already look alike.

The first graph is over qualified observed locations, with transport geometry supplying
routes between them. Unsampled transport vertices have no visual measurements. Do not
propagate zero vectors through them. Observed-node graph paths and physical travel paths
are explicitly different: repeated message-passing steps on an imagery graph are not
minutes of movement.

### C. A context profile, rather than one averaged landscape vector

For an explicit family descriptor `x_j`, let `w_ij(s,r)` be the nonnegative context
weight for location `j`, relation `r` and support `s`; `m_j` records eligibility, and
`b_j` implements the declared sampling balance. The first comparison gives each
eligible contributor location equal base mass; network-length weighting is a different
estimand, outside this package. Then

`p_ij = w_ij m_j b_j / sum_l(w_il m_l b_l)` and `mu_i = sum_j p_ij x_j`.

A zero denominator produces an unsupported context, not a zero feature. This is a
conditional summary of observed support, not a correction for unknown unsampled land.
Retain a coverage record alongside it. Several independent visits at one location
must not multiply that location's landscape weight; visits can instead estimate
within-location variation.

For every admitted scale, retain:

- the original panorama descriptor;
- the contextual mean where meaningful, plus dispersion or a weighted empirical distribution;
- the difference between the local descriptor and its context;
- differences between adjacent context scales, and supported edge contrasts;
- location count, campaign/provider composition, observed spatial support and uncertainty.

Thus two places can share the same average but differ in heterogeneity or in how
rapidly their surroundings change. The contextual coordinates supplement the original
space; they do not replace native geometry or its full-data topology tests.

For sparse atoms, operate on sparse channels or bounded channel batches. For implicit
configuration kernels, a weighted distribution has a kernel mean evaluated through
bounded pair samples; it is not an average of unaligned moment coefficients. Use edge
comparisons and bounded representative sets first;
any landmark embedding needs a development-only fit and an independent approximation
check against the exact kernel. Do not materialize atom-square/cube tensors, dense
panorama-pair matrices or graph powers. Attention and relationship families keep their
own supported statistics. A common graph does not require a common learned adapter
or identical feature dimensions across the five families.

### D. Scale has physical support and can vary with place

Use distance along the admitted network and supported visible context, in addition to
Euclidean distance. Use 25, 50, 100, 200, 400, 800, 1,600 and 3,200 m as a declared
comparison ladder, not a set of natural landscape boundaries. The October shared/campaign
recipe used these neighborhood rungs (§4); they are distinct from its 3,750–29.3 m
parameter grids. Reusing the numerical ladder does not make the new contexts equivalent
to those earlier neighborhoods. At each context report
actual geographic extent, network distance, connected components, observed support and
weight concentration. Do not label a graph-hop count or diffusion parameter as metres
or human time.

Very small contexts may be dominated by position uncertainty or contain too few
independent locations; flag them before reading descriptor outcomes.

Estimate curves of variation/contrast against these supports. A narrow street, a river
crossing and an open hillside can then have different context structure at the same
straight-line distance. Choose any later retained scale set using development data and
stability across independent observations; preserve the full registered comparison
curve and test the choices geographically. There need not be one best scale for all
families or all of Switzerland.

The first package uses explicit physical supports, not graph wavelets or learned
diffusion scales. The existing literature design supplies the empirical motivation
for the relations.

## 4. What would justify training?

| Need | First method | Training decision |
|---|---|---|
| Organize observed representations by geographic context | Fixed sparse operators and context distributions | No new network |
| Display/retrieve contexts compactly | Existing explicit coordinates; bounded kernel landmarks if needed | Numerical approximation qualified against the original space, not automatically another SAE |
| Predict an independent panorama or an unsampled location | Frozen targets; simple context predictor and adapted October field | Small head only if needed, with comparable information and capacity across controls |
| Learn a more expressive context code | Registered relational encoder compared with fixed operators and the frozen October adapter | Only if an identified prediction/representation deficit remains |

A new SAE trained only to reconstruct existing descriptors would not automatically
supply geographic relations, heading invariance or meaningful spatial scales. A GNN
would not automatically do so either. Its loss could simply reward the smoothing that
we should be testing. Preserve the measured visual targets and compare both prediction
and contrast retention; do not optimize neighbors to agree and then report that agreement
as evidence for the hypothesis.

Weights are reusable only on compatible inputs. The October geographic heads cannot
be fed new panorama configuration kernels or another backbone's vectors without an
explicit input/output redesign and refit. Reuse the old models on their original domain
as references; reuse code, objectives and controls more broadly. Retain old checkpoints.

## 5. Finite first comparison and stopping rule

The next implementation package is **one local operator comparison**, starting in Biel
where compatible measurements and October field evidence are available. Final eligibility
comes from Step 9 qualification; a design is not permission to assume that every panorama
family or geometry source has adequate support.

**Inputs:** a frozen eligible panorama list, all available families on common support,
capture/campaign groups, compatible October score references, and local transport/geometry
sources. Geometry is inspected only where needed for the selected edges. No national
image re-extraction or new SAE is part of this package.

**Outcome-blind support stage:** per target, rung and operator, record effective
contributor count, Euclidean distance distribution, campaign composition, operator-weight
overlap and unknown-visibility share. Define the primary discordant-context subset from
these weights alone, before reading descriptors; retain the all-target result as a
secondary description. Freeze eligibility and discordance thresholds in this support
manifest. An unsupported visibility relation does not block the distance/network test.

**Comparators:** unchanged local descriptors; density-balanced Euclidean context;
network context; visibility-qualified context where supported. Compare context sizes
both at fixed physical support and with matched effective sample size **and contributor
Euclidean-distance distribution**, so contributor proximity and dense imagery cannot
masquerade as a different relation. Report matching failures and residual imbalance. Use a distance-matched,
acquisition-matched relation reassignment control, with its matching limitations reported.

**Evaluation:** hold out entire target captures and campaigns; context contributors come
from other campaigns. Remove sibling crops and any target-derived aggregates from
predictor inputs. For the primary between-location operator test, exclude all observations
assigned to the target location and those inside its declared position-uncertainty guard.
That guard is not automatically the 10 m maximum repeat-candidate offset. Direct repeat
visits are used as independent target measurements, not leaked context. Record training
exposure of the frozen visual basis/backbones where traceable; geographic holdout does
not automatically imply a previously unseen feature-training image. Distinguish campaign transfer
among known locations from transfer to withheld geographic areas. Known map geometry
may be available in either setting; withheld image features are not. Use spatially
blocked uncertainty and independent geographic units, not edge count as sample size.
Do not reuse a previously opened test as untouched confirmation.

**Primary statistic:** paired difference in held-out distributional prediction score
between each spatial operator and its doubly matched Euclidean comparator, computed
per family and scale on the prespecified discordant-context subset. For explicit
Euclidean feature spaces use the energy score
`sum_j p_j d(x_j,y) - 0.5 sum_jk p_j p_k d(x_j,x_k)`;
for a valid family kernel use the corresponding kernel score. Bound pair sampling,
freeze its seed and approximation tolerance, and report Monte Carlo error. Do not
substitute an arbitrary similarity as a proper score. Unsupported scoring geometry is
reported rather than silently changed. Normalize comparisons within a family on
training/development information, never treating raw scores across families as commensurate.

Secondary diagnostics include between-location variance of each context summary relative
to the raw descriptor, edge contrasts, uncommon-configuration errors, the reassignment
control, and the all-target curve. A converged area mean has little local differentiation;
label that scale as regional context rather than claiming new local structure. Reduced
variance alone is neither improvement nor proof that the context contains no information.
Report every eligible rung; no outcome-driven scale selection in this first package.

These comparisons assess whether each context (a) supports repeatable within-type differentiation,
(b) describes/predicts independently observed family distributions better than distance
alone, and (c) retains supported local transitions and uncommon configurations. These
connect to the publication questions about place persistence and configuration beyond
content. Use the existing kernel/distribution machinery where compatible; the primary score implementation,
uncertainty rule, independent block count and eligible sample size are frozen in the package manifest
before any outcome is inspected. A source/geometry limitation can leave visibility
unrun while the other comparisons finish.

**Decision:** retain an operator/family/scale only with an advantage over the matched
distance baseline supported by the frozen spatial-block interval/control comparison,
without an admitted contrast-retention failure. Report effect sizes, uncertainty and
block consistency. Insufficient independent support or imprecise effects are
**inconclusive**; failed support is **unrun**; localized support is **narrow**.
Freeze the multiplicity rule and any meaningful-effect/contrast margin before outcomes.
Do not promote every favorable cell from a five-family/eight-scale search as confirmation.

**Deliverable:** one map panel, relation/support table, family-by-context result table,
measured runtime/storage receipt, and an explicit retain/narrow/unrun decision. A
single-area development result does not certify nationwide transfer. The following
package would test transfer or a minimal prediction head, only after this handoff.

**Done for this design:** architecture and October reuse boundaries specified, supplied
facts checked, and a bounded second opinion resolved. No training is necessary to begin
the local implementation. Its concrete size and expected wall time require the eligible
panel and geometry support; the older October runtime is not a new forecast.

## 6. Provenance and review

Evidence directory:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/october_model/`.
Sol Medium inspected the named early-October architecture and source; Luna High extracted
later training evidence. The coordinator reconciled both against the later accepted
release, correcting stale initial recipe status and distinguishing completed fits from
proposals. No model weights, feature arrays or new inference were used for this design.
The joint production receipt was read for completion provenance, not result recomputation.

Claude Fable review and coordinator disposition are recorded alongside this document's
publication receipt. This is a design critique, not independent numerical validation. The review sharpened
outcome-blind discordant-context selection, contributor-distance matching, smoothing
diagnostics and capture isolation. Its claim that the 25–3,200 m values were only grid
resolutions was checked against the October recipe and rejected: they were also explicit
neighborhood rungs. Its categorical claim about feature-training exposure was narrowed
to an exposure audit because overlap has not been established for every new panorama.
The prior observed-model result remains a historical reference unless comparators are
refitted/scored on identical target definitions and partitions.
