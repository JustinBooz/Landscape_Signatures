> **Superseded scope/access policy, 1 January 2027:** the user replaced the regional admission gate with construction of the national bodily-navigation field, including non-pedestrian roads and all image locations. Follow [the current execution contract](national_bodily_field_execution_20270101.md). The mathematical discussion below is retained design history; its public/strict access gates and G1/G2 selection boundaries no longer govern the new field. No regional landscape fit was run.

# A geographic field of visual qualities shaped by pedestrian access

**1 January 2027 · spatial mapping lane · design v0.4 · G1 selected; input binding; no landscape fits yet.**

This design replaces the architectural recommendations in the [earlier relational design](pedestrian_graph_model_objective_validation_20270101.md). The user now explicitly permits fine-tuning or retraining the geographic component. The target is the national geographic field itself: learn how existing visual qualities extend, change and connect through pedestrian-accessible space. Route descriptions, analogues and regionalization are consumers of that field, not substitutes for it. The user has now selected G1 execution. Its [protocol](pedestrian_field_g1_protocol_20270101.md) governs the bounded regional experiment; G2 national fitting remains unselected.

## Constitutive pedestrian domain — user amendment

Pedestrian topology is the spatial structure on which a landscape signature is defined. The learned object is the organization of the frozen visual qualities along paths, across branches and through transitions. It is not merely an extra neighbourhood row or a planar prediction displayed on a road.

Keep three levels separate: **definition** (the field lives on accessible pedestrian space), **estimator adequacy** (it reconstructs withheld observations within registered tolerances), and **learned structure** (its persistence, changes and arm relations are supported by observations rather than imposed by graph geometry or smoothing). Topology itself is measured input; the visual field and its relations are learned. The total field on edges is the signature; broad coordinate terms are context and have no unique causal attribution to access.

Agreement with a planar control can be a valid empirical finding and does not disqualify the domain. Improvement over P*/J0 is required for predictive/access-specific advantage claims, not for this constitutive definition. A failed estimator ends in one diagnosed development-only revision or an unresolved result; it does not authorize restarting the catalogue. Freeze a final evaluation set before development and keep it unseen through any revision.

## Recommendation

Keep the visual model fixed and **refit the geographic head jointly using coordinates and pedestrian geometry**. The finite first comparison has three fitted models: a fresh coordinate head, a coordinate-plus-proximity-graph control and a coordinate-plus-pedestrian-graph candidate. This tests what access contributes beyond extra smoothing capacity. Residual fine-tuning remains a cheaper deployment option, but is not a mandatory fourth fit: a frozen coordinate field may already contain the cross-barrier interpolation we want to reconsider. The joint head is a candidate, not an established improvement.

The first candidate is a statistical field on a **metric graph**: positions exist continuously along pedestrian edges, with lengths and junctions, rather than only at arbitrary graph vertices. A broad coordinate field carries national context. A graph field learns supported local variation along paths and across branches. Both predict the same visual coefficients as the existing model.

No new visual backbone or SAE is needed. A graph neural network is a possible later geographic head, not a prerequisite. Existing photographs, scores, learned axes and other family measurements remain available unchanged. This lane does not inherit responsibility for qualifying their heading invariance or completing the separate five-family extraction programme.

## What the October model does, and what changes

The relevant implementation is the multilevel explanatory-axis model, not the separate photo-geolocation or v1 bidirectional model. Its current geographic head uses local Nyström features of Euclidean LV95 coordinates, with Matérn covariance functions at multiple spatial lengths. Thus coordinate distance controls coupling without pedestrian connectivity. The local windows are numerical supports, not landscape regions or output raster cells. The exact production head state and selected lengths still need binding; the code alone does not establish those saved values.

| Component | Treatment |
|---|---|
| Frozen image encoders, original scores and exclusions | Preserve |
| Scene basis `W`, original cell fields `B`, rotation/centering `V,m` | Preserve |
| Geographic field coefficients and regularization | Refit in the comparison |
| Spatial input | LV95 position plus continuous pedestrian edge position, topology and access policy |
| Output | Existing 2,048 content and 64 configuration coefficient space, with existing place/view transforms |
| Additional map products | Predicted field, support/uncertainty, pathwise changes, candidate transition bands and connected cores |

The prototype must reuse the geographic-head interface in `graph_pipeline/explanatory_axes/multilevel/geo_heads.py`, `model.py` and `place.py`, with a new typed state/loader. The frozen state currently cited by the national conditioning release has hash `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`; this design does not independently reopen its weight payload.

### Preserve the original observation objective

At fixed visual state, a view contributes the quadratic loss

\[
L_i(v)=t_i-2h_i^\top v+v^\top M_i v,
\qquad M_i=|E_i|^{-1}\sum_{c\in E_i}A_c^\top A_c.
\]

The new head fits

\[
\sum_i\omega_i\delta_i L_i\{f(s_i,q_i)\}+\mathcal P(f),
\qquad f(s,q)=f_P(s)+f_G(q),
\]

where `s` is LV95 position, `q` is verified position on the pedestrian graph, and `δ` records usable coordinates. Within the registered fitting population, captures have equal mass across their canonical views: `ω_i=1/(P |V_p|)`. Selecting eligible, unambiguously attached panoramas changes the population relative to a historical all-view fit; disclose and use the same new population for every fair comparator. The initial three-model comparison uses their common attachment support; unattached observations do not secretly train only one component. Do not add cell-count or source weights silently. Separately reported source-balanced sensitivities may change the estimand explicitly.

Normalize the fitting loss as a capture-average risk and normalize each spatial penalty against the same declared geometry/basis measure. Pool size then does not accidentally rescale a summed loss against a fixed penalty. The average-risk convention is not a calibrated noise likelihood: if using a probabilistic likelihood or posterior intervals, derive its noise/precision scaling explicitly from the unnormalized likelihood and validate coverage. Do not silently discard the original capture weighting to satisfy a reviewer. Transfer across different territory sizes still requires fixed basis/penalty normalization and a sensitivity check.

`h`, the observed-cell distribution defining `M`, weights and coordinates are sufficient inputs to the frozen-visual head objective. Existing `HeadCache` code supports them. Weighted capture reduction is algebraically valid for this quadratic objective, subject to retained storage precision. **A mean of exported scene scores is not generally a sufficient statistic.** If the required cache is missing, quantify reconstruction from retained inputs before choosing an approximation; do not quietly replace the target with score-mean regression.

Predict in the original coefficient space. Publish a comparable place field using the original common-footprint transform; score actual views with their actual footprint. The existing shrinkage/projection and `V,m` remain fixed. Field predictions, optional image-plus-field fusion and original measured scores are different products and must be labelled separately.

## The spatial geometry

### Continuous paths and learned scales

Use the retained national graph and capture attachments. A valid graph field can couple positions through routes, junctions and loops while respecting absent pedestrian connections. Fitted field coefficients determine visual values; estimated correlation lengths and regularization determine how much observations inform one another. Connectivity permits statistical coupling, not an assertion of visual sameness. A connected street can contain a strong transition; an inaccessible boundary can have similar scenery on both sides.

The initial graph-field family should use a valid metric-graph Whittle–Matérn/SPDE construction with smoothness exponent `alpha=2`, or a numerically certified reduced-basis approximation. On a straight edge this gives Matérn-3/2 smoothness, a useful starting match to the existing head; it is not a claim that landscapes must have that smoothness. Such fields are defined along continuous edges and can be invariant to insertion of degree-two vertices. Some Markov cases admit sparse precision representations. These are mathematical advantages, not evidence that the full Swiss problem already fits the workstation. [Metric-graph construction](https://arxiv.org/abs/2205.06163), [inference methods](https://arxiv.org/abs/2304.10372).

Do not substitute shortest-path distance directly into the existing Euclidean Matérn kernel and assume a valid covariance. Validity on a general graph requires a suitable construction. [Anderes, Møller and Rasmussen](https://arxiv.org/abs/1710.01295).

Numerical basis spacing and solver domains are approximation choices, checked by convergence. They are not universal bodily scales. Learn correlation lengths over a registered continuous parameter range or a small registered multiscale expansion. Report the fitted scale response and its uncertainty, rather than interpreting 100/250/500/1,000 m circles as intrinsic landscape units. A finite expansion still approximates scale continuously; it does not remove all modelling choices.

### Access, direction and coverage

Start with physical path length as the cost. Retain the graph's original topology, bridges, tunnels, layers and barriers; a geometric crossing is not automatically a junction. A walkable tunnel may be a legitimate access connection even when photographs inside it are excluded. Camera exclusions and network access are different decisions. No inferred visibility, walking probability, preferred route or energy cost is claimed. Slope/effort weighting requires its own data and justification.

The primary policy is the **bidirectionally accessible core of the existing public-walking graph**; this preserves coverage while explicitly acknowledging inferred road walking. Count and flag genuinely one-way pedestrian links. Retain their metadata, but do not silently symmetrize or introduce an advection-like directed field in this pilot. Compare strict explicit-foot access on common support. A possible treatment of one-way access belongs to a later, specifically selected extension. The graph is an imperfect map of potential access, not a complete model of human affordances.

Keep the existing 10 m attachment rule and ambiguity states. Unsupported or ambiguous positions keep their measured scores and an explicit separately labelled coordinate-only fallback from the fair planar head, or no field value where even that is unsupported. They do not receive a fabricated graph correction. The learned hybrid field is published on supported graph positions; a future national joint fit including unattached views would need its own declared observation model. Ambiguous or vertically ambiguous snaps are ineligible for primary barrier/branch contrasts. Coverage and fallback layers accompany every map. National scope means all supported national geography, not claiming every square metre of Switzerland is pedestrian-observed.

### Transitions without forcing boundaries

A stationary smooth field may blur real transitions. The first fit must test both missed changes and invented boundaries. If its registered diagnostics show systematic blurring despite adequate support, a single prespecified adaptive/robust graph-regularization candidate can be admitted in a later package. Learned conductance or boundary weights are fitted parameters and may use fitting outcomes only. Do not remove graph edges merely because held-out images differ.

Graph junction conditions can alter marginal variance and derivative behavior; subdivision invariance alone does not remove junction effects. The implementation qualification must compare prior behavior at junctions/dead ends versus mid-edge, and test false-transition rates on held-out stable intervals. Use the selected operator's variance normalization explicitly. Geometry-created contrast is not evidence of observed landscape change. The [authors' implementation reference](https://davidbolin.github.io/MetricGraph/articles/random_fields.html) supplies a small-case oracle; adopting it nationally is not assumed.

Centre components and normalize their penalties. For the initial hybrid, constrain the planar background to broader learned lengths than the graph term, using an ordered parameterization rather than an arbitrary map-radius boundary. The coordinate-only comparator must still have access to the same fine-scale flexibility. Coordinate and network fields overlap statistically; individual terms do not have a unique causal interpretation. Assess the total field and controlled ablations. In particular, a planar component can still bridge a river or railway: the graph-only comparison and barrier diagnostics reveal whether joint fitting reduces or preserves that error.

## A small, fair model comparison

| Model | Role |
|---|---|
| H: historical October field | Preserved historical reference; excluded from fresh inferential comparison where prior exposure is possible |
| P*: fresh coordinate-only geographic head | Planar baseline with fine-scale capacity and tuning opportunity comparable to the hybrid |
| J0: coordinate plus access-blind proximity graph | Same graph-field machinery, basis budget and penalties, but edges do not encode pedestrian barriers/access |
| J: coordinate plus actual pedestrian graph | Main geographic-retraining candidate |

The three fitted models are P*, J0 and J. Construct J0 from geometry alone, before outcomes, over the same evaluation positions. Match edge-length/degree distributions and basis capacity as practicable and disclose residual differences; do not confound the placebo with a vastly denser graph. Its artificial links are a control, never a public access map. This tests a prespecified access geometry against a particular proximity control, not a causal proof of human experience.

Use identical qualified panorama observations, fitting pools, supports, coefficient/output transforms, uncertainty targets and limited tuning opportunity. Report parameter/effective-complexity and resource differences; an arbitrary equal parameter count is insufficient to equalize flexibility. Freeze the operator family and a small tuning schedule before outcomes. Simple fixed interpolation and a zero-change predictor are inexpensive diagnostic references; graph-only and residual-head fits are conditional follow-ups, not required rungs.

H may have seen proposed evaluation data and cannot safely be reused as a frozen component in this comparison. The shared frozen visual representation also has a training history; this is conditional validation of the new geographic component. Only independent observations outside that history support a stronger whole-pipeline novelty claim.

## Validation matched to the intended map

### Primary deployment regime

The primary question is: given a declared set of local observations, does pedestrian geometry improve the reconstructed geographic organization of visual qualities at other, withheld local observations?

Choose geography and hyperparameters in development territories. In evaluation territories, allow a predeclared fitting subset and score hidden acquisition/duplicate groups. This is **local reconstruction with withheld outcomes**, not zero-shot prediction of an unseen country. Test true cold-territory transfer separately if support permits; topology alone cannot identify the visual content of a wholly unsampled disconnected area.

Do not open the existing protected test score bank for pilot development. Use the allowed development/selection roles, respecting original dependence groups; reserve final sealed evaluation for its explicit registered release. Define acquisition runs/campaigns, panorama view bundles and near duplicates before assigning roles. Hold out contiguous observation intervals with a metadata-frozen spectrum of gap lengths, not only isolated views surrounded by fitting neighbours. Both endpoints of a scored change pair must be hidden from the fitted heads; group overlap with nearby fitting observations is explicitly controlled. Gap lengths are validation conditions, not model radii. Independent visits/providers are a stronger tier where available, with their own uncertainty and coverage; ordinary within-run withholding cannot be renamed independent repeat validation.

National graph geometry may be visible. Withheld visual values may not enter training statistics, conductance, feature normalization, tuning, interval selection or boundary discovery. A global covariance has no fictional finite receptive radius: define allowed outcome pools explicitly. Computational domain boundaries/halos require convergence checks, not unexplained edge deletion.

### Endpoints

**Primary spatial endpoint:** the acquisition-blocked paired difference in change-vector prediction error **J versus J0 on geometry-discordant intervals/pairs**: barriers, branches, vertically separated ways and large access detours at comparable planar separation. Freeze these strata from geometry and acquisition metadata before seeing outcomes. Along ordinary straight paths, planar and graph geometry can agree; those cases are important safeguards but a poor sole test of access information. Apply a non-inferiority guard against P* on the broader concordant/stable population.

For a pair, compare predicted change with the change in the existing independently withheld visual measurements. Use a common supported-footprint metric inherited from the original quadratic objective: squared error `e^T M_ref e`, with the reference operator and eligible coefficient subspace fixed from fitting data/support. Retain the original per-view weighted loss as the reconstruction companion. Explicitly bind the score-to-coefficient transform and common-footprint eligibility in G1; do not use raw Euclidean distance on arbitrarily rotated or differently supported published scores. Content and configuration remain separate endpoints until qualification permits a joint metric. Direction/magnitude summaries are diagnostics, with near-zero directions marked undefined rather than assigned perfect agreement.

Visual differences include acquisition noise and real change. Report skill against zero-change and the available independent-repeat contrast distribution; do not treat repeat differences as pure sensor noise or assume independent errors across a run. Barrier-separated runs need same-campaign or campaign-matched controls. Where unavailable, the spatial result is conditional on acquisition, with explicit unsupported strata; a graph that fits provider offsets has not demonstrated landscape structure.

Select intervals independently of their held-out outcomes. Use the supported range of continuous separations, stable/gradual/sharp cases, and predeclared change thresholds learned in development data. Evaluate missed and false changes. Report population counts, independent groups and represented network length; do not let a pooled score hide contradictory strata.

Also report:

- **Point reconstruction and calibration:** original weighted observed-field loss and uncertainty coverage; better transition scores must not come from simply amplifying noisy local differences.
- **Topology-specific contribution:** network-versus-planar contrasts where access differs despite similar Euclidean distance; public/strict common-support sensitivity; a registered geometry perturbation/control where meaningful. Coordinate distance, support density and source composition must not explain the claimed gain.
- **Acquisition and density robustness:** withheld groups, available independent visits/provider comparisons and controlled thinning. Label within-acquisition evidence as such.
- **Map support:** error versus nearest permitted observation distance, attachment quality, graph gaps and supported network length. Fine output spacing is not fine empirical resolution.
- **Transition localization:** bands bounded by actual observation spacing and positional uncertainty. No metre-precision boundaries from sparse captures.

The execution protocol separates estimator adequacy from claims of access-specific advantage. Keep non-inferiority to P* on concordant/stable intervals, original reconstruction quality, calibrated uncertainty and topology-null safeguards. Set numerical margins and population rules before fitting. Require an advantage over both J0 and P* on geometry-discordant strata before claiming an access-specific predictive benefit; equal outcomes do not reject pedestrian space as the domain.

Learned structural claims additionally need planted-structure recovery, a group-preserving spatial null, withheld contiguous intervals/arms and independent acquisition corroboration where available. Produce transition/persistent/unresolved interval states only with calibrated uncertainty and observation support. Lack of evidence or prior smoothness is unresolved, not persistence. Prior/posterior variance reduction alone is a support diagnostic, not evidence that visual structure was learned; the capture-average objective is not automatically a probabilistic likelihood.

The finite decisions are: **admit this estimator with an explicit claim level**, **one diagnosed correction on development data with a still-sealed final check**, or **report the field/structure as unresolved**. Unavailable acquisition replication limits a structural claim; it is not silently replaced by within-run withholding. National deployment requires a later explicit G2 choice.

Visibility remains deferred: two riverbanks can be visually similar despite a long walking detour. Failure of access-based prediction would not invalidate the user's interest in access-indexed geography, nor would it justify pretending the proposed learned geometry succeeded.

### What qualifies as a signature region

After admitting a field, derive connected candidate cores and transition bands along accessible geography. Freeze candidate definitions before looking at validation outcomes. Check their interiors and boundaries against independent unsmoothed observations and matched noncandidate segments. Shared donors or a shared smooth prior cannot certify a region. Gradients, overlapping membership and uncertain boundaries remain valid outputs; no forced partition is required.

Two distant places can occupy similar positions in the learned visual field or show similar pathwise change profiles. That supports a recurring computational landscape pattern, distinct from contiguous region membership or demonstrated shared human experience. This links the new model to agenda A (analogues), B (persistence and branches), C (candidate regions) and D (national mapping).

## Workstation implementation and finite execution sequence

The retained graph has 17,907,903 segments and 17,136,631 nodes. A free `nodes × 2,112` float32 field alone would occupy about 135 GiB, before gradients, solvers or data. It is not an appropriate default representation for this workstation.

At the design-time snapshot the host had 24 logical CPUs, about 125 GiB physical RAM with 94 GiB available, a 32 GiB RTX 5090 and a 24 GiB RTX 4090. EXTERNAL_2 had about 342 GiB free. These are transient measurements, not promised job allocations. Preserve live services and practical memory/disk headroom; remeasure before execution. No arbitrary dollar cap is introduced.

Use a compact graph operator and a controlled spatial basis, streamed sufficient statistics and matrix-free solves. Degree-two compression must preserve length, attribute changes, observation offsets and the chosen operator. Do not create dense all-pairs distances, a full national eigendecomposition or an assumed-cheap sparse Cholesky factorization. Output blocking must preserve H/Q coupling in the footprint objective; solving every axis independently is not generally equivalent. Check any approximate solver/basis against a small exact reference and convergence settings once, then reuse the certified implementation. GPUs may help coefficient blocks; routing and sparse solves need measured scheduling rather than assuming both GPUs accelerate everything.

| Package | Deliverable and stopping condition | Contribution |
|---|---|---|
| **G1: regional field experiment** (selected) | Bind saved state, retained sufficient statistics, allowed groups and graph support; freeze one finite regional protocol; implement P*/J0/J plus inexpensive zero-change/interpolation references; run it once with independent numerical review and Fable interpretation. Deliver comparative maps, change/reconstruction/calibration tables, support, measured costs and admit/reject/inconclusive decision. If exact inputs are missing or cost requires new extraction, stop with the quantified choice before that work. | Direct test of B and the field required for C; determines whether national D is justified. |
| **G2: national head fit and supported maps** (unselected) | Apply an admitted method to the full allowed panorama population with resumable streaming; produce support/uncertainty and transitions; report coverage and reserved evaluation under its registered access rules. | National B/D; no catalogue restart. |
| **G3: candidate regions and analogues** (unselected) | Independently corroborate candidate contiguous cores/bands and distant recurring profiles; publish qualified map products. | A/C from the admitted field. |

G1's census is an input-binding step within the experiment, not another open-ended review campaign. Use all eligible observations within metadata-selected territories spanning dense settlement, barriers/branches and contrasting network settings, subject to retained-cache support. Choose independent geographic/acquisition units before visual outcomes; this is not a hand-picked gallery of a few comparisons. It must choose enough independent geographic/acquisition units from available data to evaluate the defined effects; no claim that 16 examples suffice. Give the user a measured cost/ETA after that bounded binding/benchmark, not an unsupported multi-day forecast now. A retained-cache gap is a real decision, not permission to switch the scientific target.

No new empirical outcome is established by this design. The implementation route is supported by source inspection and published mathematics; national feasibility, spatial improvement and new regions remain untested. The stopped catalogue, original data, protected partitions, separate panorama/family lane and paused heartbeat remain unchanged.

## Review and provenance

Two bounded Sol Medium reviews inspected the geographic interface and validation design. The interface review read 84,000 bytes of named sources and identified the sufficient-statistic requirement. The validation report's missing-file comment referred to an incorrectly named file; the existing `national_model_conditioning_20261230.md` was read by the coordinator and remains valid evidence. The reviews are design assistance, not numerical validation.

Actual Claude Fable review of the focused geographic-field proposal, its exact input binding and coordinator dispositions are retained in the [review record](pedestrian_geographic_field_review_20270101.md). The [checkpoint](qualification_pedestrian_geographic_field_design_checkpoint_20270101.json) binds the final documents, sources and measured review costs. The v0.3 checkpoint remains its historical binding. The v0.4 constitutive-domain amendment and actual follow-up review are bound separately in the G1 record; neither is retroactively covered by an earlier review.
