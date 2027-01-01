# Learning visual relationships on the pedestrian graph

**1 January 2027 · spatial mapping lane · reviewed design v0.1, not an execution registration.**

The user stopped exhaustive fixed-radius catalogue production and selected objective and validation design for a graph-based model. No training, new extraction, protected-score access, new backbone/SAE, national graph inference or automated successor is authorized by this design. Existing visual measurements, graph attachments, completed context fields and catalogue shards remain retained. The separate panorama/family lane is unchanged.

## Scientific question and deliverable

Can a learned representation describe how the existing visual qualities of a place persist, change and recur through connected pedestrian geography, beyond its local panorama, its unordered surroundings and ordinary geographic distance decay?

The output should preserve the original panorama vector and add a relational description indexed by continuous walking distance and path/branch structure. It should support fine-scale maps of persistence and transitions, distant places with comparable visual-spatial organization, and eventually connected candidate signature regions. Mapped access is an opportunity for movement, not observed walking behavior or demonstrated experience. No architectural category, scenic preference, navigation destination or official landscape class supplies the target label.

A useful discriminating example is three settings with similar centres and the same surrounding visual distribution: a long consistent corridor followed by a transition, rapid alternation along a corridor, and different qualities on separate junction arms. A valid relational model must retain these differences. An unordered weighted mean, including one with learned weights, is not sufficient evidence.

## What stays fixed and what can be learned

Use the October model's full 2,112-dimensional visual description, with its checked 2,048 content/64 configuration conversion where needed. Keep original scores and weights immutable and separately accessible. Model training may learn a compact relational encoder and decoder over those inputs; it does not replace the native measurements. No existing panorama representation acquires new yaw-invariance or family-qualification claims through this graph layer.

Use the existing metric pedestrian graph and verified attachments, retaining barriers, directed access and attachment uncertainty. Preserve original segment geometry. Do not add an edge because panoramas are visually similar or geographically nearby, and do not infer an edge across a missing photograph. Supported chains/junctions can be processed in batches; a full graph in accelerator memory or a dense national all-pairs matrix is unnecessary.

Input geometry uses network distance, order along an observed path, and relative junction/branch relationships. Absolute capture IDs, geographic coordinates and provider labels are excluded from the principal learned representation; they remain available for assembly, blocking, support and diagnostics. Relative graph angles, if used, are separate from unavailable/unreliable camera heading. All absolute rotations/translations and arbitrary node/branch names must leave the representation unchanged. Relabelling branches permutes branch outputs; it must not change a pooled comparison. Reversing a route reverses the ordered output, while a direction-agnostic place comparison treats reversal as equivalent. Changing actual visual order or allocating qualities to different connections must remain detectable.

## Preferred learning objective: masked joint relational modelling

Train on observed, rooted path/junction subgraphs from permitted fit data. Hide a contiguous segment or branch and every observation/alias in the target dependence group. The encoder sees only allowed visible visual vectors, the graph, continuous distances and support masks. It produces a compact relational state, with the original anchor vector retained separately. A decoder conditioned on target positions predicts the **joint distribution of visual changes across the masked segment or branches**, not only the mean vector at the next panorama.

For a visible anchor i and masked positions M, the target is the ordered/branch-indexed collection

`R_M = {x_v - x_i : v in M}`.

The graph and distances define the relations between target positions. A forecast must accommodate both gradual change and a sharp transition; adjacent targets are never forced to agree. Joint targets are necessary: separately correct endpoint marginals could still miss sequence, co-occurrence and branch dependence. Masked reconstruction is a learning device; its training loss is not the scientific acceptance test.

Candidate loss: a multivariate energy score on the joint target plus a fixed, nonnegative, dependence-sensitive variogram-score term over registered within-path and cross-branch target pairs. Evaluate content and configuration blocks separately and use fit-only fixed block scaling so dimensionality does not silently determine scientific importance. The final scoring approximation, weights, model output family and checkpoint rule must be frozen before fitting. High-dimensional energy scores alone can be insensitive to dependence; the dependence term does not by itself identify the full joint distribution. The pilot must compare calibration, transition preservation and useful relational information, not assume a probabilistic decoder solves them.

A simpler deterministic model of continuous path-change/branch profiles is the required alternative. If it performs as well, prefer it. Do not create a new direct-analogue threshold/classification objective or a long-distance walking-route prediction problem to train distant likeness. Distant analogues compare two locally supported relational profiles, even when their centres are hundreds of kilometres apart.

The learned latent's raw Euclidean distance has no automatic landscape meaning. Initially compare decoded profiles in the original measured feature spaces, with a registered comparison across distance and branch structure. Admit a cheaper latent-space retrieval metric only if it reproduces independent relational similarity on validation data. No claim that any arbitrary trained bottleneck is already a usable signature space.

Before fitting, freeze a finite canonical profile-query family: root convention, path/arm choices, physical target distances, route reversal, branch relabelling, loops, missing-arm treatment and the comparison functional. These are numerical evaluation rules, not four natural landscape scales. Use the same supported observations and query geometry for the learned decoder and the strongest continuous interpolation/profile baseline. Include an ablation of the learned relational state while retaining target geometry, and test joint transition/co-occurrence structure. If these comparisons explain away the gain, do not attribute it to learned spatial organization. This resolves the integrated review at design scope; the concrete query and scoring parameters remain a prerequisite for an execution registration.

## Continuous scale and sampling

Represent both movement along a path and responses across walking distance. Use continuous metric-distance encodings/kernels; estimate supported persistence lengths and rates of change rather than assign four neighbourhood identities. The previous 100/250/500/1,000 m values are baseline/reporting samples only. Branch profiles remain available before any summarization. Gradients may coexist with abrupt transitions; smoothness is not imposed as landscape truth.

Continuous does not mean assumption-free or infinitely resolved. A finite input reach, kernel bandwidth, sequence budget and distance comparison measure are implementation/model assumptions, to be selected on development evidence and sensitivity checked. Graph hops and diffusion time are not metres. Finite observation spacing limits resolution: a gap locates change within an interval, not at an invented exact boundary. Unobserved footpaths remain unknown even if present in the graph. No arbitrary shortest-path tree assigns all loops and reconverging routes to one branch; the representation and route sampler must preserve, or explicitly exclude/report, these cases.

The primary population is observed visual structure on supported pedestrian segments. Balance observations by represented supported network length and acquisition dependence groups, reporting the chosen estimand. This is not imputation over unobserved network length and not a claim of uniform human walking probability. Junction arms remain separate; any pooled arm weighting is explicit. Acquisition density and source composition receive matched sensitivities. Source/date/support features may inform observation uncertainty, but a provenance-only baseline must show that they do not explain the substantive gain.

## Validation that can reject the model

Use separate development, model-selection and evaluation territories, with acquisition groups assigned before constructing contexts or targets. All original protected observations remain sealed. The first feasibility census uses metadata only; it must establish what independent inputs/outcomes are actually available before a sample size or success threshold is frozen. No scientific result is selected from the already completed catalogue's capture-ID prefix.

Two evidence tiers avoid conflating algorithmic generalization with place replication:

- **Territory-transfer tier:** fit only on development territories and test masked segment/branch relationships in unseen territories under explicit group exclusions. This tests generalization of visual-graph structure. It does not establish persistence across independent visits.
- **Independent-capture tier:** where available, build context from one set of campaigns/providers and assess relational profiles using distinct captures of the same supported routes/junctions. This tests whether the structure survives acquisition changes. If such support is insufficient, report this tier as unrun/inconclusive; do not reopen a national harvest automatically or claim place invariance from the first tier.

A target must be absent from every input path: direct features, aliases, overlapping crops, precomputed means, retrieval lists, normalization, fitting and donor caches. Existing descriptive fields include non-fit observations and are not split-safe inputs or labels; rebuild only the small comparison contexts under the new split rules. Bound every model's receptive field before split assignment. Cut cross-partition message paths and remove boundary anchors lacking the required support; use the same restricted geometry for all comparators and disclose artificial boundary loss. For continuous kernels, register finite truncation and its approximation error. Separate evaluation-region visible context from hidden outcomes. Do not turn an acquisition split into a test with zero inputs without reporting that limitation.

| Question | Endpoint and comparison | Evidence against the model |
|---|---|---|
| Does it retain order and persistence? | Withheld route-profile fidelity and transition-location/rate error, conditional on similar centre vectors and unordered donor distributions. Include observed gradual and abrupt changes. | Marginals improve but order is lost, or transitions are flattened/displaced. |
| Does it retain branch relationships? | Withheld differences and dependencies between junction arms, at matched geometry, source mix, observation spacing and support. | Graph-only or pooled-distribution models explain the result. |
| Does it support distant relational likeness? | Rank a finite fixed pool of remote profiles against independently observed profile similarity, controlling local likeness and unordered visual composition. | Rankings add nothing beyond local/distribution baselines or fail under independent captures. |
| Is scale continuous and supported? | Held-out distance ranges, adaptive reporting curves with block uncertainty, stability to observation thinning and modest discretization changes. | Apparent characteristic scales track crop/capture spacing, fixed bins, kernel settings or provider routes. |

Choose a primary structural score and its direction/aggregation before the pilot; retain the other endpoints as explicit scope tests rather than require an omnibus pass to report a useful narrower result. Territory/acquisition blocks, not millions of pairs, are replication units. Freeze a minimal meaningful gain and adequate block count from development-only variability and decision utility before evaluation. Do not invent a numerical pass cutoff or claim power before that feasibility step. Report paired block intervals, effect sizes, support and source/setting heterogeneity. Evaluation outcomes cannot tune the model, profile metric or thresholds.

Baselines on the same observable inputs and split: local-only; current mean/dispersion; unordered empirical visual distributions; continuous nonlearned path/branch profiles; ordinary spatial distance/interpolation; graph diffusion; and graph/geometry/provenance-only prediction. Match tuning opportunity and report cost. Structure-preserving controls should retain distance decay, sampling and acquisition composition while disrupting only relevant order/branch relations where feasible. Simple permutations are diagnostic counterexamples, not a claim that the randomized route is a real landscape. Branch relabelling is an invariance test, while moving visual observations among physical arms is a structural perturbation: these must not be confused.

No regional-coherence score computed from the model's own smoothed output counts as independent regional evidence. Candidate connected cores/transition bands are a later product, supported by withheld unsmoothed observations. Distant recurrence and connected regions remain separate claims.

## Finite implementation sequence and stopping point

1. **This deliverable:** objective, output semantics, independent critique, falsification tests and reuse inventory. No fitting. Stop at the design handoff.
2. **Next selectable package:** metadata-only support/split census, concrete path/junction sampler, fixed baseline definitions and a synthetic structure/invariance battery. Freeze population, evaluation metric, effect threshold, run limits and split/receptive-field manifest. Deliver an execution-ready protocol and measured pilot resource estimate; do not extrapolate an unmeasured national training schedule.
3. **Then a bounded fitting comparison:** one selected relational objective, simple baselines and a predeclared small architecture/seed comparison on the frozen territories. One targeted retry per diagnosed execution failure; no open-ended search. Runtime/RAM/GPU/disk limits come from current physical availability and the measured first batch, not an invented user monetary cap.
4. **Decision:** retain, narrow or reject the learned layer based on independent relational evidence and cost. Only an admitted model proceeds to national application and mapped examples. The stopped exhaustive 500 m catalogue is not a prerequisite and does not restart automatically.

## Review, provenance and sources

Two independent Sol Medium workers produced objective and validation drafts; a Luna High worker inventoried existing artifacts. Coordinator dispositions: prefer joint masked segments over endpoint-only prediction; retain a simpler nonlearned challenger; exclude provider/absolute-ID shortcuts from the principal representation; make repeat-capture validation a separate evidence tier; test branch relabelling as invariance; validate the eventual similarity metric rather than assume latent distances are meaningful. A final integrated Sol review found no blocking v0.1 contradiction and required the geometry-matched interpolator challenge, a frozen profile-query operator and explicit separation of territory transfer from repeat-capture evidence; these are incorporated above. Their retained reports are design evidence, not empirical validation.

The Claude Fable session previously used for this lane is `b0b0ced5-3b12-4bcd-9717-09847026c6dc`. A fresh `claude auth status` check on 1 January returned `loggedIn:false`; no duplicate worker or failed resume was launched, and this design has no new Claude endorsement.

- [MoNet, Monti et al. (2017)](https://openaccess.thecvf.com/content_cvpr_2017/papers/Monti_Geometric_Deep_Learning_CVPR_2017_paper.pdf): learnable filters on geometric graphs; does not select this project's learning target.
- [GraphMAE, Hou et al. (2022)](https://arxiv.org/abs/2205.10803): masked feature reconstruction is a graph-learning precedent; its node/graph benchmarks do not validate Swiss landscape relationships.
- [Gneiting and Raftery (2007)](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf): proper probabilistic scoring and energy score.
- [Scheuerer and Hamill (2015)](https://repository.library.noaa.gov/view/noaa/22327): dependence-sensitive variogram scoring and limitations of energy scoring for correlations. Application here is a proposal.
- Existing facts: [national model/context interface](national_model_conditioning_20261230.md), [descriptive population/support](package_a_descriptive_context_results_20261231.md), [stopped catalogue execution](package_a_catalogue_execution_20270101.md).
