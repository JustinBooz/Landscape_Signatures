# Panoramas, visibility and movement: a multiscale landscape representation

30 December 2026. **Parallel research design; not an implemented graph or a new empirical result.**
This track extends Step 9's panorama instrument without replacing its pending physical
crop-phase/resolution qualification. The user requested a literature-grounded way to
organize, embed and aggregate panoramic descriptions from streets to Switzerland,
anchored in how people encounter and move through landscapes. Automation remains paused.

The proposed object is a **geographic graph with separate visibility and movement
relations**, carrying the five panorama representation families as distinct attributes.
It should describe a place, the landscape accessible around it, and the changes a
person encounters along a route. The graph does not presume that connected places look
similar. That is a hypothesis to test on the original measurements.

## 1. The scientific question

At a fixed geographic separation, do places with uninterrupted sightlines or overlapping
views share more visual structure? Does connection along a traversable route explain
additional continuity? How do these relationships change with distance, travel time,
movement mode, terrain, urban form and representation family?

Three relations can disagree:

- Opposite riverbanks can be close and mutually visible but require a long walking detour.
- A tunnel can shorten a journey while linking exterior scenes without visual continuity.
- Two viewpoints can see the same mountain without seeing one another or being easily connected.

Those disagreements are useful observations. Mutual visibility of observer positions,
overlap of visible surfaces, and continuity along a route are separate measurements.
All are uncertain when source geometry is inadequate. Neither visual similarity nor
straight-line distance certifies any of them.

The contribution to Landscape Signatures would be an account of **where visual patterns
persist, where they change, and over which spatial relationships they form coherent
contexts**. This need not yield discrete regions. Useful outputs include route-specific
correlation lengths, persistent transitions, heterogeneous neighborhoods and differences
between the geographically present landscape and the landscape encountered during travel.

## 2. Literature that determines the design

This is a targeted primary-source review, not a systematic or exhaustive review. The
evidence classes below distinguish observed human behavior from conceptual and
mathematical tools. Sources were checked on 30 December 2026; no effect size is imported
as a Swiss parameter.

| Source | Evidence and implication | Boundary |
|---|---|---|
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

### How heading-agnostic panoramas attach

The current invariant is an arbitrary azimuth-origin change over a declared partial
elevation band. It is not full 3-D rotation invariance, verified leveling to gravity,
or proof that changing the physical crop boundaries leaves a frozen encoder unchanged.

There are two capabilities, with different prerequisites:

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

## 4. Organize, embed and aggregate at several scales

### First, three distinct estimands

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

### Then, a movement-conditioned extension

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

### A. Does visibility explain similarity beyond proximity?

The first result should use **unsmoothed** panorama measurements. Within geographic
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
| G1, bind local pair predicates | One selected area; sparse candidate list with Euclidean distance, one-mode network distance and uncertain visibility, independently checked geometry examples, dates and measured cost; outcome-blind discordant-cell/dependency table | Network/geometry availability; approximately 0.5–1 working day once inputs are accessible |
| G2, first scientific contrast | Distance-matched visibility/network contrasts for every supported family, uncertainty and repeat/provider sensitivities; one concise figure showing agreement/disagreement and unsupported cells | G1 and Step 9 physical crop qualification; roughly 1–2 working days after input/support admission |
| G3, context representation | Same-population comparison of geographic, network and visual context summaries; approximation/coverage report and held-out prediction | G2, frozen training/validation split; roughly 1–2 working days |
| G4, behavioral and scale transfer | Calibrated route-policy comparison if observed movement is accessible; otherwise labelled scenarios; city-to-rural/regional transfer and national sparse-storage forecast | Data access and G2/G3; separately sized after the local measurements |

G1 should exploit existing Biel/Zürich caches where support permits and inspect rural/
alpine feasibility without assuming all five families exist there. Its dataset size is
set from eligible independent locations and measured costs, not the number of pairwise
edges. G2's geographic replication and precision requirements are frozen at the G1
handoff; a single-area development contrast is not a publication-level national test.
G1/G2 do not require agent simulation, a complete multiplex graph, graph embeddings or
a measured shared-surface field. Their endpoint is one eligibility table and one effect
figure. The broader schema exists to make later aggregation compatible with this test.
If a family has no reliable signal or a geometry source cannot resolve LOS, report that
specific limitation and continue other supported comparisons. Do not build an elaborate
agent simulator before the local hypothesis has been tested.

The immediate next decision is which supported local area and geometry/network source
to bind for G1. No G1 execution, new inference, collection or heartbeat restart is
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

Claude Fable reviewed the supplied design in the existing resumable session, with tools
disabled; this was methodological critique, not independent literature verification or
numerical validation. It led to the discordant-pair first test, uncertainty-aware visibility,
directed/range-aware overlap and matched-context baselines. Its blanket suggestion to
remove every cross-fold graph edge was narrowed to blocking prohibited image information:
known geography is allowed under the declared prediction setting. Mandatory cross-date
pairs and shared-surface strata were also separated from the minimal first comparison.

Literature/source review and schema design are completed work. New spatial relationships,
human movement correspondence and added landscape predictive value remain unmeasured.
