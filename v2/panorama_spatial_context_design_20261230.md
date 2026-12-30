# Body-indexed panorama embeddings and their spatial relationships

30 December 2026. **Parallel research design; not an implemented graph or a new empirical result.**
This track extends Step 9's panorama instrument without replacing its pending physical
crop-phase/resolution qualification. The user requested a literature-grounded way to
organize, embed and aggregate panoramic descriptions from streets to Switzerland,
anchored in how people encounter and move through landscapes. Automation remains paused.

**User clarification, 30 December:** the target is an embedding space indexed to the
human body's relation to its surroundings. Navigation prediction is not the target.
The primary unit is a situated visual field; visibility and movement graphs connect
such fields and their transformations. They do not supply the embedding's meaning
through route centrality or arbitrary geographic aggregation.

## 1. The scientific question

Can each family describe **how landscape content is arranged around an observer**,
and how that arrangement persists or changes as the observer turns, changes posture
or moves? Can these descriptions be related across places and across scales of bodily
encounter, without prescribing a grid size as the definition of a meaningful place?
The earlier emphasis on route-conditioned neighborhood summaries is subordinate to
this objective. Proximity/visibility contrasts remain useful tests of continuity, not
the organizing scientific aim.

The representation should preserve continuous relations: angular extent and separation,
elevation relative to a qualified upright frame, surrounding enclosure/openings,
ground/horizon structure, occlusion, and depth or body-relative distance only where
geometry supports it. Ground continuity and perceptual transitions can distinguish two
places with similar content. A panorama contains available visual structure over its
supported band; it is not one instantaneous human gaze or a complete bodily experience.

**Heading agnosticism removes an arbitrary compass/start direction, not spatial
organization.** Keep a cyclic directional field and its internal relationships. A
comparison summary may be invariant to jointly rotating that field. Front/left/right
relative to a body require a declared bodily orientation; they must not be invented
from crop indices. Actual gravity, camera height and ground registration remain
qualification requirements for claims that depend on them.

**Scales should index perceptual or action relationships.** Use continuous visual angle,
supported occlusion/range and the change produced by specified observer displacements;
where metric geometry and a stated body model exist, dimensionless ratios such as
clearance/body width or surface height/eye height are meaningful candidates. Do not
impose universal personal/action/vista metre bins or infer action capability from
appearance alone. Numerical resolution still exists as an approximation and needs
convergence/sensitivity checks; it must not define the scientific scale by itself.
Bodies differ in height, posture and mobility. A reference body is an explicit modeling
choice, not a claim about every person.

A concrete family readout would take **frozen regional measurements + observer-relative
geometry + their relations**, rather than only average neighboring image vectors. Keep
content and geometry identifiable; compare content-only, geometry-only and their joint
relational representation on matched observations. Preserve all original family spaces.
Any learned auxiliary embedding is a new readout with its own held-out validation, not a
replacement for the programme's native-geometry results. First instantiate what the
existing cached rays, masks and relations support; do not assume unavailable metric
geometry or gravity to make the description appear embodied.

Higher-scale structure would express the **persistence and transformation of these
situated fields**: what stays present over successive viewpoints, what is revealed or
occluded, and where enclosure, visual organization or common horizons change. A graph
records supported transitions and common visible structure. Regional/national summaries
then describe distributions and connections of such fields. The graph's organization
can be useful without predicting destinations, optimal routes or traffic flows.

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
contexts**. This need not yield discrete regions. Useful outputs include observer-displacement response profiles, persistent visual
contexts, changes of enclosure and occlusion, and distributions of bodily indexed
landscape structure across Switzerland. Movement exposure is an optional context, not
the primary embedding target.

## 2. Literature that determines the design

This is a targeted primary-source review, not a systematic or exhaustive review. The
evidence classes below distinguish observed human behavior from conceptual and
mathematical tools. Sources were checked on 30 December 2026; no effect size is imported
as a Swiss parameter.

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

## 4. Relate situated embeddings across scales

### Secondary summaries, after the body-indexed readout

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

The primary representation comparison follows the user correction: does explicit
observer-relative structure capture repeatable organization and changes under observer
displacement beyond content-only and geometry-only baselines? Include controlled
same-content rearrangements, arbitrary-yaw relabelling, physical crop changes, and
independent nearby observations with occlusion/ground geometry where available.
Numerical invariance is engineering evidence; human perceptual relevance remains a
separate empirical claim. Neural attention is never substituted for human attention.
The geographic/network contrasts below are supporting tests of how these fields relate.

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
| G1, specify and instantiate observer-relative structure | Exact five-family feature/geometry contract, supported and unavailable bodily relations, declared reference frame/body assumptions, and a small comparison panel preserving original measurements; no arbitrary radius defines its units | Existing cached geometry plus qualification of any added ground/depth; approximately 0.5–1 working day after scope admission |
| G2, first representation contrast | Content-only, geometry-only and joint observer-relative readouts on identical observations; repeatability, rearrangement and displacement response with uncertainty. Visibility/network discordance is a supporting contrast where identifiable | G1 and Step 9 physical crop qualification; roughly 1–2 working days after input/support admission |
| G3, connect situated fields | Preserve common visible structure, changes of occlusion/enclosure and transition distributions across observer positions; compare against ordinary spatial aggregation on common support | G2 and qualified inter-view geometry; effort measured at handoff |
| G4, scale transfer | City-to-rural/regional transfer of observer-relative descriptions and their connections; national sparse-storage forecast. Movement weighting only if useful to the declared landscape question | Data access and G2/G3; separately sized after the local measurements |

G1 should exploit existing Biel/Zürich caches where support permits and inspect rural/
alpine feasibility without assuming all five families exist there. Its dataset size is
set from eligible independent locations and measured costs, not the number of pairwise
edges. G2's geographic replication and precision requirements are frozen at the G1
handoff; a single-area development contrast is not a publication-level national test.
G1/G2 do not require navigation simulation or a complete multiplex graph. Sparse
proximity/network/visibility predicates can support their comparison panel; they no
longer constitute the primary representation deliverable. The earlier discordant-pair
support design remains available as a subordinate geographic test.
If a family has no reliable signal or a geometry source cannot resolve LOS, report that
specific limitation and continue other supported comparisons. Do not build an elaborate
agent simulator before the local hypothesis has been tested.

The immediate next design decision is which observer-relative relations can be
instantiated faithfully from the existing measurements, and which require qualified
ground/depth/body geometry. Network source selection is secondary. No G1 execution, new inference, collection or heartbeat restart is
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
- `embodiment_revision.json`: user-corrected body-indexed objective and revised artifact
  binding; the original checkpoint above remains the earlier design's historical record.

Claude Fable reviewed the supplied design in the existing resumable session, with tools
disabled; this was methodological critique, not independent literature verification or
numerical validation. It led to the discordant-pair first test, uncertainty-aware visibility,
directed/range-aware overlap and matched-context baselines. Its blanket suggestion to
remove every cross-fold graph edge was narrowed to blocking prohibited image information:
known geography is allowed under the declared prediction setting. Mandatory cross-date
pairs and shared-surface strata were also separated from the minimal first comparison.

Literature/source review and schema design are completed work. New spatial relationships,
human movement correspondence and added landscape predictive value remain unmeasured.

**Framing correction review:** the user clarified the objective after the original
Fable review. A bounded Sol Medium critique independently distinguished a situated
visual field from a navigation node, coordinate-origin invariance from loss of
direction, and supported body-relative cues from unmeasured human affordances. The
coordinator checked the ecological/body-scaling sources above and updated the design.
The earlier Fable critique applies to the supporting geographic tests; it has not
independently validated this revised body-indexed embedding. No new measurements ran.
