# Review of the pedestrian geographic-field design

**1 January 2027 · actual Claude Fable review plus coordinator dispositions · design assistance, not empirical validation.**

The reviewed input was a focused 8,045-byte proposal describing the geographic-head interface, original loss, graph construction, comparator ladder, validation and resource constraints. It was not the earlier route-profile objective. The final [v0.3 design](pedestrian_geographic_field_design_20270101.md) incorporates the responses below; Claude did not subsequently review this final edited document. The [checkpoint](qualification_pedestrian_geographic_field_design_checkpoint_20270101.json) binds both versions and the exact input/output hashes.

The coordinator checked the saved earlier session and actual agent status: it was inactive, with no running Claude worker. A dedicated session avoided replaying its large catalogue history. Model reported: `claude-fable-5-2`, effort medium, Standard service, one turn, no tools/delegation, no retry. Session: `69e5ffa9-bb14-4db9-89ac-98e13e635bc1`. Wall time: 78.77 s; peak subprocess RSS: 234,496 KiB. Reported input including cache: 6,282 tokens; output: 6,882 tokens, of which 4,118 were reported as thinking-token usage. No private reasoning is reproduced. List-price estimate: USD0.3655218; actual charge/account credits are unknown. The 600 s timeout was a coordinator operational safeguard, not a user monetary cap. The response was 1,207 words against a coordinator limit of 1,100: this output-length overrun is recorded as a deviation, not a fully compliant run; no repeat was requested.

## Dispositions

| Review issue | Decision in the final design |
|---|---|
| Extra fine-scale capacity can mimic an access benefit | Accept. Add J0, the same field machinery on an access-blind proximity graph, and a capacity-aware planar P*. Disclose imperfect matching of placebo graph geometry. |
| Ordinary straight streets weakly distinguish geometry | Accept. Primary J-versus-J0 comparison uses metadata-defined discordant configurations; ordinary/stable intervals guard against degradation. The coordinator additionally requires an advantage over P* in the primary strata, since beating a poor placebo alone would not justify replacing the coordinate model. |
| Barrier effects may be acquisition offsets | Accept. Same-campaign/matched controls; conditional wording when independent support is absent. |
| Access may not improve visual prediction | Accept. Explicit improve/equivalent-or-inconclusive/degrade branches. A graph-indexed planar map is a narrower fallback, not fulfilment of the learned-access claim. |
| Junction-dependent prior behavior | Accept as a qualification requirement. Check junction/dead-end null behavior and stable observed intervals; variance patterns imposed by a prior are not observed transitions. |
| Dense node-by-coefficient state is infeasible | Accept; already excluded in the packet. Require explicit basis unknown counts, coupled solver memory and a small exact reference. |
| Attachment, direction and off-network semantics | Accept. Public mutual-access core is primary; strict common-support sensitivity; ambiguous snaps excluded from primary contrasts; unattached observations excluded from all three pilot fits and retain labelled planar/local fallback. No directed operator in the first pilot. |
| Weight normalization necessarily breaks transfer | Qualify. The original loss is already a capture-average risk; changing P does not itself increase its scale. Retain the required equal-capture weights, normalize penalties consistently and distinguish average-risk regularization from an actual likelihood/noise model. Changing to per-observation noise weights without this derivation would alter the original estimand. |
| No noise floor or gap definition | Accept with qualification. Both change endpoints hidden; contiguous gaps, zero-change reference and available independent-repeat distributions. Repeat differences include real/temporal changes and are not pure sensor noise. Use a common supported-footprint metric plus original observed-field loss. |
| Remove residual-head fit from minimal experiment | Accept for the first pilot. Keep fine-tuning as an option; compare only P*, J0 and J as fitted candidates. Graph-only/fixed-graph diagnostics do not become a mandatory model sweep. |
| Split broad planar and fine graph scales | Adopt an ordered-length initial parameterization, with capacity-aware planar baseline. This is a modelling constraint to assess, not an identified causal decomposition or fixed natural radius. |

Two Sol Medium inputs are retained separately: [interface review](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/pedestrian_graph_model_20270101/geometry_design/interface_review.md) and [validation review](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/pedestrian_graph_model_20270101/geometry_design/validation_review.md). The former inspected 84,000 bytes of named source excerpts within its 85,000-byte allowance and exposed the sufficient-statistic issue. The latter supplied validation suggestions, including stronger controls adopted here; its missing-file statement concerned an incorrect filename and was corrected by checking the actual retained national-model document. No reviewer inspected source weights or ran a fit. None of these opinions is a scientific result.

## Verbatim Claude response

# Review: pedestrian-access geographic head

**Verdict.** The architecture family is right, and rejecting shortest-path distance in a Matérn kernel is correct. But as written, the design cannot show that access geometry contributes anything beyond extra short-scale capacity, and its primary endpoint is dominated by cases where the models agree. Fix the control, the endpoint and the unknown-count before a pilot.

## Important flaws

**1. Most of the data cannot discriminate.** Along a single street, graph and Euclidean distance nearly coincide, so P and J make almost the same predictions. Information sits only in geometry-discordant configurations: barriers, branches, stacked layers, large detour ratios. A pooled change-error endpoint will report "no difference" or reward generic smoothing. The matched-planar-distance branch/barrier contrast should be primary, not secondary.

**2. No control separates structure from smoothing.** J has more fine-scale flexibility than P, so J beating P proves nothing about access. The missing comparator is a placebo geometry: the same operator, penalties and tuning budget on an access-blind proximity graph over the same nodes, ignoring barriers and layers. Only true graph beating placebo on discordant strata, with non-inferiority elsewhere, is evidence of structure.

**3. Barrier contrasts are confounded with acquisition.** Opposite sides of a railway or river are typically captured in different runs, dates and conditions. Cross-barrier "change" then includes campaign offsets, and a decoupling prior is rewarded for fitting them. Discordant pairs need same-campaign or campaign-matched controls, or the result is reported as conditional.

**4. The access hypothesis may be false, and the design has no branch for that.** Visual similarity follows sightlines, and visibility is deferred. Two banks of a river share a landscape, so decoupling them can hurt. Two questions need separating:
- **Predictive:** does an access-structured prior improve withheld prediction?
- **Representational:** should maps be indexed and regionalised in access geometry?

If the predictive claim fails, the honest product is a planar-fitted field with gradients and regions computed on the graph, labelled as such.

**5. Kirchhoff vertex artefacts.** Whittle–Matérn fields on metric graphs are not isotropic; marginal variance depends on vertex degree (junctions versus dead ends). Degree-2 subdivision invariance holds, but junction effects can create spurious transitions exactly where you look for them. This needs a null check: transition rate at junctions versus mid-edge on simulated prior draws and on stable withheld intervals.

**6. The unknown count is not stated, and the objective does not decouple.** M_i couples the coefficients within each view, so this is not 2112 independent scalar solves. One float64 vector over 17M nodes × 2112 coefficients is roughly 290 GB. "Matrix-free" does not rescue that without new disk. The graph term needs a reduced basis, as the current Nyström head has, or a solve in observation space restricted to the observation-supporting subgraph, with prediction elsewhere by streamed kriging.

**7. Support mismatch.** Panoramas lie mostly on drivable carriageways; much of the pedestrian graph (paths, trails) has no observations, and some panoramas sit where no pedestrian edge exists.
- The observation model for unattached views is undefined. If they inform only the planar term, that term means different things on and off the network.
- A ≤10 m snap is ambiguous between carriageway, parallel footway and stacked layers. Ambiguous attachments must be excluded from discordant strata.
- The two access policies yield different graphs and attachment sets. One must be primary before the pilot.
- The off-network map value is undefined: planar background only, or nothing.

**8. Weight normalisation breaks hyperparameter transfer.** ω_i = 1/(P·views_in_capture) changes when groups are withheld and between territories. The ratio of penalty to data term then moves with population size, so lengths and scales learned in development territories will not mean the same thing in evaluation territories. Use a per-observation noise-scale parameterisation that is invariant to pool size.

**9. The change endpoint has an undeclared noise floor and hold-out geometry.**
- A difference of two noisy observations doubles noise variance, so a zero-change predictor wins at short separations. Score skill relative to zero-change and to a repeat-acquisition floor.
- Withholding scattered views lets same-run neighbours a few metres away interpolate everything. Withhold contiguous intervals with a declared gap-length spectrum. This is evaluation design, not a model cutoff.
- Declare whether one or both pair endpoints are hidden.
- Measure error in the objective's own metric (the M-weighted form), not Euclidean distance on published scores.

**10. Directed operator.** A covariance is symmetric. A non-symmetric operator L gives a valid precision LᵀL, but it encodes advection-like structure with no interpretation for a static visual field. Drop it from scope.

## Preferred architecture

- **Field:** f(s) = broad planar background + metric-graph Whittle–Matérn term with α = 2, in the same H+Q coefficient space and original objective. On a one-dimensional edge, α = 2 corresponds to ν = 3/2, matching the existing head's smoothness. Use a small mixture of graph length scales with learned weights.
- **Identifiability:** the planar term keeps only the broad scales; the graph term owns the fine ones. Fix that split by reparameterisation (an ordering constraint on learned lengths), not a fixed radius. Interpret the total field only.
- **Access:** symmetric mutual-access core. One-way links are counted, flagged and handled as an include/exclude sensitivity.
- **Computation:** reduced local graph basis or observation-space solve, checked against small exact references.

**Minimal comparator ladder:**

| Rung | Definition | Role |
|---|---|---|
| H | Historical October field | Descriptive only, never scored on exposed data |
| P* | Fresh planar head, capacity matched to J (same finest scale freedom, same tuning budget) | Baseline |
| J₀ | Broad planar + placebo proximity graph | Smoothing control |
| J | Broad planar + access graph | Candidate |

Drop R from the pilot. It answers a deployment-convenience question, and a frozen P with short scales will already have absorbed what the graph term could explain. Graph-only and fixed interpolation are optional diagnostics, not rungs.

**Acceptance:** acquisition-blocked paired difference J − J₀ on predeclared discordant strata, defined from geometry alone before outcomes are seen. Add non-inferiority to P* on concordant pairs and stable intervals, and the junction-artefact null. Report effective degrees of freedom for each rung. Predeclare the outcome if J ≈ J₀: the representational fallback in flaw 4.

## Corrections necessary before a pilot

1. Bind the sufficient-statistic cache, production state, splits and sealed holdouts. Confirm M_i is reconstructible. The pilot uses development territories only.
2. Choose the primary access policy. Tabulate attachment coverage, ambiguity and unattached views under both policies.
3. Define the observation model for unattached views and the off-network map value.
4. Add J₀ and capacity-matched P*; remove R and the directed operator.
5. Predeclare discordant strata, interval hold-out gap spectrum, endpoint-hidden rule, noise floor and objective-metric scoring.
6. Specify campaign-matched controls for barrier contrasts, or the conditional-evidence wording.
7. Fix weight and penalty normalisation so hyperparameters transfer across pools.
8. State the unknown count and peak memory for the chosen basis. Benchmark it against an exact small reference, with halo convergence.
9. Run the junction-variance null on prior draws.
10. Write the decision rule for all three outcomes: J > J₀, J ≈ J₀, J < P*.

This is one further package, not a programme. Items 1–3 and 8 are bindings and arithmetic; the rest are declarations.
