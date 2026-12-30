**Current execution, 30 December:** the user selected fine pedestrian-network contexts and deferred visibility/viewsheds. The [local implementation and population correction](pedestrian_context_pilot_20261230.md) use existing OSM topology and dedicated Biel metadata. The initial national-manifest subset did not describe the dense Biel acquisition. The literature/design below is broader than this finite package; network effects on the five representation families remain unrun.

# Spatial structure and geographic scales for the existing panorama representations

30 December 2026. **Parallel research design; not an implemented graph or a new empirical result.**
This track extends Step 9's panorama instrument. The completed physical
[crop-phase/resolution experiment](step9_crop_phase_results_20261230.md) constrains its
measurement interpretation; it does not yet certify repeat-place stability. The user requested a literature-grounded way to
organize, embed and aggregate panoramic descriptions from streets to Switzerland,
anchored in how people encounter and move through landscapes. Automation remains paused.

**Controlling user clarification, 30 December:** the purpose is to map Switzerland
using the computational representation families already built. Spatial relationships
inflect, structure and give geographic scale to those measurements. The body-related
motivation informs how spatial contexts are defined; it does not require a new inventory
of human-perception attributes at every location. Navigation prediction is also not the
target. The coordinator's proposed mandatory enclosure, ground, affordance and bodily
feature outputs are withdrawn from this track.

**Architecture now specified:** [spatial operators and reuse of the October models](panorama_spatial_architecture_20261230.md). Start with frozen family measurements and fixed sparse context profiles, without a new SAE or network. The next executable unit is a local support/operator comparison; its population and scoring manifest remain to be frozen.

## 1. The scientific question

How can meaningful spatial relations organize the **existing five representation
families** into geographic contexts and comparisons at several scales, while preserving
the visual distinctions they already encode?

Keep two roles explicit:

- **Measurements:** existing dense features, sparse atoms, ordered configuration,
  attention and image relationships, including the separately qualified panorama readout.
- **Spatial organization:** proximity, visibility, continuity and connectivity specify
  which observations relate, with what support/weight, and over what contextual scale.

A spatial graph acts on the existing measurements. It may define context-conditioned
similarity, multiscale relational coordinates or weighted distributions for mapping.
It does not require a separate enclosure/openness score, ground taxonomy or affordance
classifier. Geometry needed to establish an edge is supporting information, not an
additional scientific description target for every panorama.

For family `f`, denote the existing measurements by `X_f` and a declared spatial
relation/context operator by `W_s`. The new object is `A(W_s, X_f)`: a relational
embedding or summary of that family at context scale `s`. `A` is a method to choose and
validate, not a commitment to simple averaging. Retain variation, contrasts and original
measurements; do not force connected locations to agree or smooth away transitions.
Families share the spatial framework without having to share one feature space.

The role of bodily encounter is to motivate spatial relations among situated viewpoints:
which observations share visual context, which connect through continuous local space,
and how these relations extend. It is not a claim to reconstruct perception, gaze,
posture or navigation. Scales should have a declared relation to this spatial structure,
with sensitivity checks, rather than acquire meaning solely from a chosen raster cell
size. Literature and independent evidence must justify those choices; no unique or
parameter-free human scale is assumed.

The existing heading-agnostic positional instrument remains a separate prerequisite.
Its internal angular relationships are retained. This geographic track does not demand
new body-frame features, metric depth or gravity estimates unless a particular admitted
spatial relation actually requires them. It must not restart completed family analyses
or replace the raw embedding geometry used in the national programme.

Three relations can disagree:

- Opposite riverbanks can be close and mutually visible but require a long walking detour.
- A tunnel can shorten a journey while linking exterior scenes without visual continuity.
- Two viewpoints can see the same mountain without seeing one another or being easily connected.

Those disagreements are useful observations. Mutual visibility of observer positions,
overlap of visible surfaces, and continuity along a route are separate measurements.
All are uncertain when source geometry is inadequate. Neither visual similarity nor
straight-line distance certifies any of them.

The contribution to Landscape Signatures is a geographically structured account of
where the existing representations vary, persist and relate across scales. Outputs
would be family-specific context embeddings, distributions and maps, with explicit
coverage and transitions. Human-perception descriptions and navigation models are not
required outputs.

## 2. Literature that determines the design

This is a targeted primary-source review, not a systematic or exhaustive review. The
evidence classes below distinguish observed human behavior from conceptual and
mathematical tools. Sources were checked on 30 December 2026; no effect size is imported
as a Swiss parameter. Ecological/body-scaling sources provide conceptual background;
they do not establish a list of perceptual variables we must extract. Visibility,
spatial-context and multiscale-graph sources are the direct operational foundations.

| Source | Evidence and implication | Boundary |
|---|---|---|
| [Gibson, 1979, *The ecological approach to visual perception*](https://www.routledge.com/The-Ecological-Approach-to-Visual-Perception-Classic-Edition-1st-Edition/Gibson/p/book/9781315740218) | Conceptual foundation: surrounding optical structure, surfaces and opportunities for action are specified relative to an observer in an environment. | Informs the design; neither validates our embeddings nor makes a static car panorama equivalent to embodied vision. |
| [Warren, 1984, stair-climbing affordances](https://pubmed.ncbi.nlm.nih.gov/6238127/) and [Warren & Whang, 1987, aperture passage](https://pubmed.ncbi.nlm.nih.gov/2958586/) | Experiments relate environmental dimensions to bodily dimensions and action transitions. Motivate body-relative relations instead of arbitrary map bins. | Task/population-specific evidence; not universal human thresholds or a license to infer actual affordances from uncalibrated photographs. |
| [Sinai, Ooi & He, 1998, *Terrain influences the accurate judgement of distance*](https://doi.org/10.1038/26747) | Manipulated ground continuity affected distance judgments. Ground and occlusion structure matter to a body's spatial relation to scenes. | A specific psychophysical result, not proof of our proposed landscape metric. |
| [Cutting & Vishton, 1995, *Perceiving layout and knowing distances*](https://wmit-pages-prod.s3.amazonaws.com/wp-content/uploads/sites/316/2025/05/13123210/CuttingVishton1995.pdf) | Original theoretical synthesis distinguishes observer-relative distance regimes through availability of perceptual information. | A framework rather than a new experiment; its categories are not fixed universal radii to import into the graph. |
| [Turner, Doxa, O'Sullivan & Penn, 2001, *From isovists to visibility graphs*](https://doi.org/10.1068/b2684), [UCL text](https://discovery.ucl.ac.uk/id/eprint/160/1/turner-doxa-osullivan-penn-2001.pdf) | Defines graphs of mutually visible positions; includes a building-use comparison. Gives the visibility relation its own geometric meaning. | Architectural case evidence, not a universal outdoor movement law; visibility and permeability differ. |
| [Llobera, 2003, *Extending GIS-based visual analysis: the concept of visualscapes*](https://dusk.geo.orst.edu/prosem/PDFs/visualscapes.pdf) | A spatial representation of visual structure and exposure extends the approach into terrain and landscapes. | A method/concept, not direct validation of people's routes or of image embeddings. |
| [Shatu, Yigitcanlar & Bunker, 2019, *Shortest path distance vs. least directional change*](https://www.sciencedirect.com/science/article/pii/S0966692318303867) | Brisbane walking-route comparison supports testing distance and directional change separately. | Local reported routes do not establish universal angular weights. |
| [Weinstein Agrawal, Schlossberg & Irvin, 2008, *How far, by which route and why?*](https://pages.uoregon.edu/schlossb/articles/weinstein_howfar.pdf) | Rail-station walkers emphasized distance; destination and trip purpose matter. | Selected commuting settings; not a general recreational-walking population. |
| [Bongiorno et al., 2021, *Vector-based pedestrian navigation in cities*](https://doi.org/10.1038/s43588-021-00130-y), [MIT text](https://cbmm.mit.edu/sites/default/files/publications/s43588-021-00130-y.pdf) | Boston/San Francisco GPS paths support destination-direction effects and asymmetric outward/return routing. | Direction toward a destination differs from simply minimizing turns. Urban walking evidence does not establish Swiss driving or hiking behavior. |
| [Borofsky, Briers & Günther, 2024, *An empirical test of pedestrian activity theories within informal settlements*](https://doi.org/10.17645/up.6932) | Sensor observations in Cape Town show weak route-optimization prediction and poorer space-syntax performance, varying by time and boundary. | A useful counterexample to universal topology-to-flow claims, not an estimate for Switzerland. |
| [Warren et al., 2017, *Wormholes in virtual space: from cognitive maps to cognitive graphs*](https://doi.org/10.1016/j.cognition.2017.05.020) | Virtual navigation experiments support locally labelled graph knowledge under the tested conditions. | Supports considering local routes/angles; it does not identify a national cognitive map or validate our graph. |
| [Alessandretti, Aslak & Lehmann, 2020, *The scales of human mobility*](https://doi.org/10.1038/s41586-020-2909-1) | Large trajectory datasets support nested, person-dependent mobility scales. | No universal street/neighborhood/region radius follows; individual mobility hierarchy is not automatically a landscape partition. |
| [Molloy et al., 2022, *The MOBIS dataset*](https://doi.org/10.1007/s11116-022-10299-4) | Swiss GPS travel data provide a relevant potential source for route/mode validation. | Access must be established. Recruitment and tracking biases matter; the original study selected regular car users. |
| [Coifman & Lafon, 2006, *Diffusion maps*](https://doi.org/10.1016/j.acha.2006.04.006) | Provides multiscale coordinates from transitions on a graph. | Mathematical organization, not evidence that a random walk models people. |
| [Stachenfeld, Botvinick & Gershman, 2017, *The hippocampus as a predictive map*](https://doi.org/10.1038/nn.4650), [corrected UCL text](https://www.ucl.ac.uk/brain-sciences/sites/brain_sciences/files/2025-11/stachenfeld-hippocampus-predictive-map.pdf) | Successor representations summarize expected future states under a policy. A useful formulation of encountered landscape. | Computational neuroscience model, not new empirical Swiss movement evidence. |
| [Singer & Wu, 2012, *Vector diffusion maps and the connection Laplacian*](https://doi.org/10.1002/cpa.21395); [Cohen et al., 2019, *Gauge equivariant convolutional networks*](https://proceedings.mlr.press/v97/cohen19d.html) | Motivate frame-consistent operations when measurements use arbitrary local orientations. | Neither supplies missing registration nor makes translation between cameras a pure rotation. |

The supplementary agent note contains further urban studies with land-use, transit,
barrier and mode comparisons. Their main contribution is caution about equating
network centrality with observed flow. A street-image study using modeled movement
potential must not be cited as measured pedestrian or driver exposure.

## 3. Representation contract

### Units and separate relations

Use EPSG:2056. Retain capture/visit identity, coordinates and uncertainty, timestamp,
provider/campaign/sequence, camera support, panorama eligibility, resolution treatment,
mask, family coverage and original artifact references. Multiple visits are observations
of a candidate location, not independent locations. The existing 10 m repeat limit is
a maximum candidate offset, not a merging radius: no transitive chains that collapse a
street into one place. A graph can contain network positions with no imagery; they are
unobserved, not zero-valued scenes.

| Object/relation | Minimum stored information | Interpretation |
|---|---|---|
| Capture → location | Exact coordinates/uncertainty, candidate association and epoch | Repeated observation, with unresolved matches retained |
| Location → transport segment | Segment ID, along-edge offset, level, mode/access compatibility, matching confidence | Anchoring to a network; nearest line alone is insufficient |
| Geographic proximity | Separation, elevation difference, candidate-generation rule | Distance baseline |
| Intervisibility | Observer/target heights, source geometry/epoch, visible/blocked/unknown, uncertainty distribution or bounds | Can one observer position be seen from the other? |
| Shared visible surfaces | Surface IDs or reproducible sampled support, directional solid-angle fractions, range bands | Do they encounter overlapping external scene support? |
| Movement | Directed edge, length/time, slope, turn, legal access, bridge/tunnel level, mode and epoch | Possible travel; not observed usage |
| Behavioral transitions | Origin/destination or purpose, mode, time, source, policy and calibration status | Observed flow or an explicitly labelled prediction |

Keep the existing **within-image** attention/relationship graphs distinct from this
**between-location** graph. A MoGe depth relation between image regions is not a
surveyed metric road or visibility edge. A tunnel may remain a movement connection even
when its images are excluded from exterior-landscape analysis.

The basic schema is five linked, versioned tables: `captures`, `locations`,
`network_segments`, `typed_edges`, and `context_summaries`. Edges carry source version,
units, uncertainty/status and temporal compatibility. Summaries carry family, graph
layer, scale/horizon, weighting estimand, feature support and exclusion provenance.
Missing access, uncertain matching and unknown visibility are explicit statuses.

Perturb positions and observer heights under documented error assumptions. A calibrated
uncertainty distribution permits a visibility probability; arbitrary perturbations give
a sensitivity interval, not a calibrated probability. Validate this geometry on a separate
visible/occluded panel. Shared-surface overlap is directed: the same facade may occupy very
different solid angles in the two views. Count only overlap inside both instruments'
supported angular regions after qualified registration; otherwise label the geographic
viewshed overlap as a proxy with support uncertainty. Near/middle/far range bands can
separate local facades from regional skyline context, but require surveyed geometry and
predeclared thresholds, not monocular depth. Sharing actual objects is a direct mechanism
for content agreement, not by itself discovery of a larger landscape pattern. There is
no requirement for configuration kernels to respond like content: viewpoint translation
can alter arrangement even when visible surfaces overlap.

### How existing heading-agnostic measurements attach

The current invariant is an arbitrary azimuth-origin change over a declared partial
elevation band. It is not full 3-D rotation invariance, verified leveling to gravity,
or proof that changing the physical crop boundaries leaves a frozen encoder unchanged.

The first capability is sufficient for this geographic track. The second is optional
and is not a prerequisite for spatially organizing the existing families:

1. **A place has a description.** Attach each invariant family readout to its geographic
   node. Compare and aggregate the supported invariant descriptions without knowing north.
   The present cached instrument supplies an engineering starting point; physical
   crop-phase robustness still precedes scientific interpretation.
2. **A depicted feature has a direction relative to a journey or another place.** This
   requires validated image-to-map or image-to-image geometry. Keep original local rays
   and covariant moments so this is possible later. Do not infer the correspondence from
   an unreliable heading tag, driving direction, or the fact that two nodes are adjacent.

In particular, nonzero-azimuth moment coefficients from arbitrary local frames cannot
be averaged directly. An admitted transport transform must change consistently when
either local frame is relabelled. Image registration must distinguish overlapping
surface geometry, parallax, occlusion and capture changes. Uniformly unknown orientation
cannot support a claim about what lies ahead, behind, or to the left of a route.

| Family | First graph attachment and summary | Preserve |
|---|---|---|
| Dense | Frozen descriptors and qualified positional comparisons | Backbone/native geometry; regional ViT-L is not national three-encoder coverage |
| Sparse atoms | Full-dictionary occurrence/strength and variation across locations | Sparse zeros versus unobserved support; no vocabulary chosen after effects |
| Ordered configuration | Invariant K2/K3 comparisons of the positional atom field | Relative feature arrangement, separate kernel blocks and norms; no averaging unaligned moments |
| Attention | Separate support and mass summaries, with local relation statistics | View-local normalization, layer identity, no invented cross-face attention |
| Spatial relationships | Supported within-image relation distributions and their change along routes | Node-label invariance, unknown/neutral distinctions, no fabricated metric reconstruction |

These are related descriptions of shared imagery, not five independent modalities.
Use the same graph and identical observations for family comparisons; also report each
family's available coverage. Never fill absent national attention/relationships with zeros.

## 4. Relate situated embeddings across scales

### Geographic contexts over the existing family measurements

- **Location character:** a balanced description of sampled places or sampled network
  length. Repeated driving passes must not increase a location's landscape weight.
- **Accessible context:** what lies within a specified geographic radius, network travel
  budget, or visibility neighborhood, including heterogeneity and missing support.
- **Encountered context:** what a specified population/mode/purpose is expected to encounter
  along journeys, weighted by visits, traveled distance or person-time as explicitly chosen.

They should be published separately. Road imagery does not provide an unbiased sample
of Swiss land area, pedestrians' experience, head direction or gaze. Equal frame weight
is neither equal place weight nor population exposure.

For a supported explicit invariant descriptor `x_j^f`, a context summary can start with

`mean_i^f(h) = sum_j w_ij(h) o_j^f x_j^f / sum_j w_ij(h) o_j^f`,

where `o` records observed support and weights combine the declared context rule with
the sampling/visit balance. Always report observed weight relative to intended weight,
place/sequence counts, dispersion and representative photographs. Missing regions are
not silently imputed by this normalization. Second moments and transitions retain
heterogeneity that a mean hides.

For implicit configuration kernels, do not materialize channel-square/cube tensors or
all-pairs panorama matrices. Begin with fixed edge comparisons, bounded representative
sets and distribution summaries. If landmark kernel features are needed for embedding,
fit/select them on development data, measure approximation error against the original
kernel on a bounded independent panel and retain the native comparisons. Such a summary
does not replace native geometry for the programme's full-data topology claims.

### Optional movement-conditioned extension

For a specified policy `pi`, let `P_pi` be transitions between movement states. Turning
costs require the incoming edge; destination-directed navigation needs a destination or
purpose. Mode, timing and restrictions also belong in the state when they affect options.
A position-only random walk is a baseline, not an empirical human agent.

`context_pi,gamma = (1-gamma) sum_{k>=0} gamma^k P_pi^k X`

is a possible discounted summary of future observed features, accompanied by the same
operator on observation-support indicators. Compute sparse successive products or bounded
trajectory samples; never form a dense successor matrix or inverse. Graph steps are not
minutes: physical-time exposure requires time-aware transitions, dwell times, or a
semi-Markov treatment. An uncalibrated policy yields a scenario, not measured human exposure.

Graph-only diffusion coordinates can organize nodes by connectivity without importing
image similarity into the graph. Keep these coordinates separate from family appearance
coordinates. This design does not require a new national model or a full transport
simulation. Unbuilt extensions beyond this design are recorded in [FUTURE_WORK](FUTURE_WORK.md).

| Scale | Organizing relation | Useful landscape summary | Qualification |
|---|---|---|---|
| Viewpoint / street segment | Local visibility, shared surfaces, short connected routes | Local configuration; change around corners and barriers | Geometry, mask and observer height |
| Neighborhood / town | Walking time, turn/destination alternatives, junctions | Reachable mixture, diversity and transitions | Access and empirically tested walking assumptions |
| Valley / metropolitan region | Multimodal corridors, terrain barriers, origin/destination patterns | Continuity within corridors and changes between them | Mode-specific costs and geographic transfer |
| Switzerland | Linked regional graphs and observed/specified flows | Distribution of local signatures, mixtures, corridor contrasts and coverage | Sampling population; no claim to observe every landscape or every resident |

Use a small preregistered set of distance/time horizons plus sensitivities. Numerical
radii are not fixed by the literature reviewed here. Coarse nodes must retain constituent
membership, between-node connections and within-node variation. A valley, commune or
mobility-derived region is an organizing context, not an asserted natural landscape class.

## 5. Tests before adopting the representation

Test whether the spatial operators organize the existing family measurements in a
useful and reproducible way: compare relation-conditioned representations with raw-family
and ordinary geographic aggregation baselines on common observations. Assess retained
variation, transitions, repeat/provider stability and geographic transfer. There is no
required new content/geometry/body-feature model, perceptual label set or human navigation
endpoint. The tests below evaluate the support for spatial relations and their use in
mapping; they must not validate continuity merely imposed by smoothing.

### A. Does visibility explain similarity beyond proximity?

This supporting geographic comparison uses **unsmoothed** panorama measurements. Within geographic
distance bands, deliberately seek a two-by-two table: visible/occluded × short/long
network route for one declared mode. The most informative cells are **visible but far
along the network** and **occluded but near along the network**. A same-street comparison
alone cannot separate visibility, route continuity and acquisition sequence. Use continuous
distance/visibility sensitivity as well as the preregistered table, with thresholds frozen
before features. Count eligible independent geographic/acquisition components in every
cell. If discordant cells have inadequate common support, report the corresponding
contrast as unidentified there rather than extrapolating a regression.

Prioritize known distinct acquisition sequences and replicate across visits/campaigns.
Missing sequence metadata is not evidence of independence. Requiring different calendar
dates for every pair is not the same as establishing independent acquisition; dates and
season enter the matching and sensitivity design, with a separate cross-date replication
where supported. Shared-view range strata are a subsequent mechanism analysis if measured;
they do not become a prerequisite for the first three-predicate comparison.

Separately compare shared-view support and network connection/cost. Estimate family-specific
dissimilarity curves and additional held-out predictive value over a distance baseline.
Assess turn/route continuity as a separate predictor, including interactions where support
permits. Do not require every family or every landscape context to agree.

Match or adjust acquisition/provider/campaign, observation date/season, mask and common
angular resolution. Keep true landscape-change analyses distinct from acquisition
controls. Primary conditioning on distance/acquisition asks a different question from
additional adjustment for land cover, building form and terrain: those may explain the
landscape mechanism itself. Report both deliberately, not a single opaque residual.

Repeat effects on independent observations where available. Split and resample geographic
blocks and acquisition components, not individual edges; edges sharing nodes are dependent.
Hold all observations of a candidate location and linked capture sequence out together
when testing spatial generalization. Use matched distance/degree graph rewiring only as
a specified null, and report where exchanges lack adequate common support.

The matched contrast is an observational association, not proof that visibility causes
similar landscapes. Report positive, null and contrary effects with uncertainty. The four
cached engineering panoramas alone cannot support this test. Freeze the actual eligible
population, horizons, controls, effect scale and precision target before reading outcomes.
Display effects beside the admitted crop-phase and repeat-observation sensitivities.
Effects unresolved at those measurement sensitivities are not evidence of no relationship.

### B. Does a context summary predict independent observations better?

Compare single-place/no-context, geographic-neighborhood, network, visibility/shared-view,
and calibrated-behavior summaries on identical supported targets with comparable capacity.
Tune only inside training regions. Exclude the target capture, its same-location visits
and linked acquisition observations from the explanatory neighborhood for a nontrivial
context test. Preserve independent target visits as replication.

Report a mechanism comparison with matched effective contributor count and geographic
distance distribution, so a method cannot win merely by having more/closer photos. Also
report the operational comparison at the same declared spatial/time budget, where support
may legitimately differ. Record `n_eff = (sum w)^2 / sum(w^2)` as weight concentration,
not as a count of independent places. Distinguish these estimands rather than silently
constraining away the network property being tested.

Declare the task: **spatial completion with other local photographs available** differs
from **transfer into an unobserved region**. The first may use explicitly admitted test-area
context images, never the hidden target/component; the second cannot borrow their features.
Known geography may be used under either declared setting. Report empty support rather
than silently relaxing a buffer. Test-only graph smoothing cannot validate similarity that
the smoothing imposed. Target geometry/visibility can be available independently of images.
Audit information reach over the union of admitted edge layers and the actual aggregation
horizon, including long LOS/transit connections. Exclude forbidden image/capture information
across that reach; do not disconnect the entire physical graph simply because a geometry
edge crosses a fold. For Test A, split model fitting/outcomes by location and acquisition
components, while retaining known geometric covariates. For strict regional transfer, a
context unavailable without held-out image features remains unavailable.

### C. Do the relationships transfer across scales and populations?

Use withheld localities, providers, urban/rural/alpine contexts and modes where support
exists. Compare spatial sampling weights with externally calibrated exposure weights.
Show per-family/common-support analyses, graph-boundary/spacing sensitivities, seasonal
vegetation, geometry epoch and observer-height uncertainty. A city-only success admits a
city result; it does not authorize a national pedestrian claim. Mobility validation uses
held-out observed routes/counts, separately from visual prediction. Gaze or subjective
experience requires additional human evidence and is outside this initial landscape test.

## 6. Swiss implementation inputs and resource strategy

**National-scale reuse correction, 30 December:** use the already-connected swissTNE
Base national graph as the primary backbone and consider ARE's published NPVM 2023
movement outputs for a separate flow-weighted context. The [architecture supplement](panorama_spatial_architecture_20261230.md#national-backbone-reuse-an-existing-graph-and-published-movement-results)
records verified access, download sizes and limits. No national per-panorama terrain/
visibility reconstruction or new mobility simulation is a prerequisite. The geometry
sources below support bounded visibility tests only; topology is imported, not rebuilt.


Verified locally by the bounded inventory: the national manifest and city representation
catalog exist; the Montreux spatial pilot has documented terrain/point-cloud inputs,
horizon rendering and retained output records. The inventory did **not** establish a
reusable routable road/footpath graph, national LOS cache, local movement traces or full
national DSM mosaic. Existing image-plane graphs are not substitutes. Inventory source
paths and exact checks are in the evidence directory listed below.

Primary upstream sources:

- [swissTLM3D](https://www.swisstopo.admin.ch/en/landscape-model-swisstlm3d) supplies road/path and other vector geography.
  [Transportation Network CH](https://www.swisstopo.admin.ch/en/how-does-transportation-network-ch-work)
  supplies a common reference and matching approach. Specialist access/routing attributes
  must be added and checked; base topology alone does not establish permitted walking.
- [swissALTI3D](https://www.swisstopo.admin.ch/en/height-model-swissalti3d) is terrain without
  vegetation/buildings. [swissSURFACE3D](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d)
  and its [raster surface model](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster)
  include above-ground objects. Terrain-only LOS is inadequate on streets. A height-field
  DSM cannot reliably model under-canopy/under-bridge visibility: use appropriate local
  point/mesh geometry or retain unknown. Dates and vegetation state matter.
- [FSO/ARE mobility microcensus](https://www.mobilitaetsverhalten.bfs.admin.ch/en/) can anchor
  mode, purpose and population weighting; the 2021 results are pandemic-affected. Survey
  georouting is not necessarily an observed chosen GPS route. [ETH MOBIS](https://www.ivt.ethz.ch/en/vpl/projects/mobis.html)
  is a potential route source subject to access and sample qualification. Neither is
  already joined to this project.
- [ARE's National Passenger Transport Model](https://www.are.admin.ch/de/npvm) is a candidate
  regional/national movement context. Its flows are model outputs, not independent
  pedestrian or gaze observations; record version and calibration dependencies.

Use spatial indexes and real transport adjacency to generate sparse candidate edges.
Retrieve only the tiles crossed by admitted LOS queries; retain compact edge receipts
and reference authoritative raw measurements. Use a documented local radius plus a
bounded stratified longer-range comparison sample, not a national pair matrix. Candidate
thinning must preserve sampling probabilities and cannot be interpreted as complete
national visibility. Avoid graph powers that densify; stream feature channels and local
subgraphs. Place reusable metadata/scratch on the suitable existing fast disk and raw
tiles on existing capacity after a measured preflight. No duplicate raw corpus, precision
reduction, paid compute or national download is part of this design.

## 7. Finite sequence and stopping decisions

These are coordinator planning forecasts, not user-set monetary or permanent resource
caps. Each is a separate reviewable work item, not an unattended schedule.

| Task | Concrete deliverable / acceptance | Dependency and indicative effort |
|---|---|---|
| G0, this task | Literature-to-design synthesis, local resource inventory and critical second opinion; empirical claims separated from proposals | Completed at design scope in this turn |
| G1, specify the spatial operators | Architecture contract specified in the supplement; local support panel not built. A finite contract and local support panel for connecting existing panorama measurements: relation definitions, weights, scale interpretation, uncertainty and raw-family references; no new perceptual descriptors | Existing panorama metadata and only the geometry required for selected relations; cost sized at handoff |
| G2, qualify spatial structure | Test which relation/scale choices explain reproducible organization of existing family measurements beyond proximity alone; preserve contrasts and report unsupported cases | G1 and existing Step 9 measurement qualification; no new perception targets |
| G3, construct context embeddings and maps | Apply admitted operators to each family; compare with ordinary spatial aggregation, retaining within-context variation and transitions on common support | G2; effort measured at handoff |
| G4, geographic scale transfer | Transfer the framework across supported city/rural/regional contexts and assess national coverage/storage; family disagreements remain findings | G2/G3 and actual source coverage |

The [architecture supplement](panorama_spatial_architecture_20261230.md) now specifies the
operator representation, October reuse boundaries and finite first comparison. G1's
local support panel is not built or run. It should exploit existing Biel/Zürich caches where support permits and inspect rural/
alpine feasibility without assuming all five families exist there. Its dataset size is
set from eligible independent locations and measured costs, not the number of pairwise
edges. G2's geographic replication and precision requirements are frozen at the G1
handoff; a single-area development contrast is not a publication-level national test.
G1/G2 require neither navigation simulation nor a new body-indexed measurement model.
Sparse proximity/network/visibility predicates support operator design and qualification.
The discordant-pair test is one way to distinguish spatial relations; it does not define
a new family or exhaust the mapping objective.
If a family has no reliable signal or a geometry source cannot resolve LOS, report that
specific limitation and continue other supported comparisons. Do not build an elaborate
agent simulator before the local hypothesis has been tested.

The immediate next implementation unit is an outcome-blind local support panel followed
by the registered operator comparison described in the architecture supplement. No G1 execution, new inference, collection or heartbeat restart is
launched by this document. The main programme remains Step 9, with the cached panorama
readout completed at its [documented scope](step9_cached_panorama_readout_20261230.md).

## Evidence and review record

Local evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/`.

- `movement_literature.md`: Sol Medium's bounded primary-source note.
- `../spatial_panorama_graph_20261230_local_inventory.md`: Luna High's bounded read-only inventory
  (worker used this sibling filename; no data edits).
- `fable/`: actual resumed Claude Fable session's supplied-design critique, status and receipt.
- `review_disposition.json`: coordinator decisions on the critique.
- `checkpoint.json`: final artifact hashes, scope and publication state.
- `embodiment_revision.json`: historical framing revision, superseded in scope by
  `spatial_operator_revision.json`, which binds the latest user correction and artifact.

Claude Fable reviewed the supplied design in the existing resumable session, with tools
disabled; this was methodological critique, not independent literature verification or
numerical validation. It led to the discordant-pair first test, uncertainty-aware visibility,
directed/range-aware overlap and matched-context baselines. Its blanket suggestion to
remove every cross-fold graph edge was narrowed to blocking prohibited image information:
known geography is allowed under the declared prediction setting. Mandatory cross-date
pairs and shared-surface strata were also separated from the minimal first comparison.

Literature/source review and schema design are completed work. New spatial relationships,
human movement correspondence and added landscape predictive value remain unmeasured.

**Latest scope correction:** the user clarified that bodily indexing is a principle
for spatially structuring existing computational representations, not a requirement to
exhaustively describe human perception at each location. The coordinator removed the
unrequested measurement targets and revised G1–G4. A bounded Luna High scan identified
contradictory requirements in the earlier draft; those passages were changed. The prior
Sol/Fable reviews retain their stated historical scopes and are not claimed as empirical
validation of the current design. No new measurements ran.
