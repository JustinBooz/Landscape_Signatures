# Review of Claude's multilevel-axis execution plan

**2026-10-02 · REVIEW COMPLETE; CORRECTIONS RECOMMENDED BEFORE SCIENTIFIC MODEL SELECTION.**

Reviewed `/home/jubooz/.claude/plans/pasted-content-id-2e6e-copy-this-virtual-pelican.md`, 297 lines, SHA256 `11ea9fe28e10e0034661a90de292edab95210e037a741fab3b3af79f61185262`, against the [scientific specification](multilevel_axis_model_design_20261001.md) and [handoff](multilevel_axis_build_handoff_20261001.md). This review changes neither Claude's plan nor the registered model. Its recommended amendments are not new user rulings. No fitting, queue changes or hardware reassignment were performed.

**Verdict:** the implementation structure is strong, and Claude has correctly identified substantive defects and ambiguities in Codex's specification. Literal implementation plus diagnostics will not resolve all of them. Proceed with identities, verified sparse readers, exact algebra, resource benchmarking and resumable infrastructure; resolve the scientific items below before locking production selection. Several important corrections belong to the specification I wrote, rather than being errors introduced by Claude.

Evidence scope: I read the complete plan and relevant specification; checked the established national spectrum against RESULTS; and ran a tiny CPU calculation of the kernel, profiled ridge weight and nested-projection identities. I have not independently reproduced Claude's new national inventory, coordinate-correction counts, landmark measurements or runtime estimates. Their production receipts remain necessary. The proposed implementation-contract file did not yet exist at review time.

## 1. Local geographic structure cannot be supplied by an unrepresented kernel

**Priority: high. Origin: specification defect, correctly identified by Claude.** Plan lines 44–51, 271–273; specification §4.3/§12.

The reported candidate lengths jump from 35 m to 17 km, while 256 landmarks leave a reported median nearest-landmark distance of 4.3 km. The Matérn-3/2 kernel at 4.3 km with length 35 m is approximately `8.21e-91`. This verifies the numerical mechanism, not the national distance inventory. Centering does not recover missing localized functions. Some landmark-near observations can have nonzero features, so “identically zero” is not literally true everywhere; widespread loss of local support is the substantive issue.

Comparing two undersupported approximations can return the same near-zero predictions. That cannot certify their accuracy. Reporting neighbor distributions is useful but does not implement local geographic evidence in joint axis discovery.

**Correction:** fill the missing intermediate length range on a logarithmic numerical ladder; measure kernel representability on capture-weighted training and validation locations before allowing a head into the comparison. Short lengths need a local or multiresolution sparse approximation with demonstrated support. Preserve the national head as the coarse component. If that local implementation is deferred, explicitly release a coarse-geography model with the neighborhood component unfinished; do not mark the full geographic objective complete or interpret its failure as absent local structure.

The support diagnostic should include omitted kernel energy, for example `k(s,s)-k(s,Z)(K_ZZ+jitter I)^(-1)k(Z,s)`, with centering handled consistently. Doubling landmarks is a second check after representation is adequate, not its substitute.

## 2. The T gate can protect PCA by rejecting every meaningful tradeoff

**Priority: high. Origin: specification defect, correctly identified by Claude.** Plan lines 57–61; specification §7 rule 1.

The paired-standard-error envelope is an uncertainty tolerance, not a scientific allowance for reconstruction loss. As estimation becomes precise, a small real T cost can fail even when the joint model improves scene prediction or geographic transfer. “Effectively unpromotable” is not established for every dataset/model, but the structural bias of this rule is real. Zero/two-SE sensitivities do not remove it.

**Correction:** use a fixed representation-fidelity constraint tied to the already declared 95% coverage target where attainable, and publish the measured T/S/G tradeoff frontier. Within that constraint, select using the registered predictive comparisons. If numerical capacity prevents reaching the target, report an incomplete fidelity target and provisional tradeoffs, rather than interpret rejection by a shrinking SE envelope as evidence against joint structure. Define the coverage denominator first (item 6). The existing predictive one-SE simplicity rule is a separate question; it need not be confused with this fidelity constraint.

## 3. Low-support views receive amplified geographic influence

**Priority: high. Origin: specification defect; Claude's diagnosis is substantive, not merely a frozen-coefficient artifact.** Plan lines 68–71; specification §4.2.

For Q=0, let m be a view's mean projected token vector and γ=κλ. Profiling out its content coefficient gives:

```text
min_a ||m-a||² + γ||a-f||² = γ/(1+γ) ||m-f||².
```

At λ=.01, the effective geographic weights are .009901 for 64 cells and .390244 for one cell: a **39.41× ratio**, before the capture/view mass. Therefore alternating the head with the view coefficients does not make this concern disappear. This does not prove an observed national bias; it demonstrates the objective's unequal influence on the geographic estimate. Claude's reported 33% share still requires its inventory receipt.

**Correction:** separate support-dependent shrinkage of an uncertain view from the data-fidelity weighting of the geographic function. Retain equal capture population mass and use an explicitly justified reliability rule for geographic evidence; fewer observed cells must not automatically amplify it. A κ=1 sensitivity is valuable, but comparing it after treating the current fit as primary does not resolve the design issue. Record the amended joint objective and its coefficient/head equations before implementing that part.

## 4. Calibrate the final axes before the final test

**Priority: high. Origin: plan sequencing plus an ambiguity in the specification.** Plan lines 108–110 and 189–193.

The plan places per-axis calibration before the §8 rotations at `freeze`. Marginal quantile error envelopes do not in general transform into calibrated envelopes for linear combinations of coordinates. A later rotation can invalidate the reported axis-specific uncertainty.

**Correction:** derive and freeze the training-only patch/scene rotations, score scales and sign conventions before calibration. Calibrate and test those exact outputs. After testing, `freeze` seals their provenance and claim status; it does not construct a new coordinate system. Prepare any fallback model with its own rotations/calibration before opening the test. “Failed increments removed” must select a predefined evaluated fallback, not create an untested recombination of fitted components.

## 5. The verified-sequence subset must not replace the visual population target

**Priority: high. Origin: specification ambiguity made concrete by plan reading R8.** Plan lines 25–28 and 100–104; specification §3/§6.

The plan states that the weaker-identity stratum “decides nothing.” It also reports verified sequences only for Mapillary. That would give a Mapillary-defined subset control over all scientific promotions, despite the adopted equal-capture objective covering the whole recorded corpus. Verified capture identity, known sequence dependence and demonstrated independence are different metadata properties.

**Correction:** retain all eligible captures in primary T/S point estimates and their coverage/model tradeoff accounting. Use verified dependence information for the strongest independent-capture G claims, clearly limited to that stratum. Report weaker-identity and source-overlap sensitivities separately; do not claim their precision is verified. Avoid replacing equal-capture weighting with equal-source weights. The plan's creator concentration is an important dependence/transfer diagnostic, not a reason to silently change population mass.

## 6. Resolve capacity, stability and arrangement definitions without making new hidden conventions

**Priority: medium/high. Origin: specification defects and explicit but unapproved plan interpretations.** Plan lines 62–67 and R3/R4/R11.

- Positive reconstruction gain from adding orthogonal directions is not a replication test. For any new unit direction v orthogonal to the current span, the gain for each observation is `(x·v)^2 ≥ 0`, including a random direction. The tiny CPU check reproduced this identity. Claude is right to add matched-rank random references and principal angles. The clause must be renamed a compression measurement; stable subspaces and held-out score correspondence supply reproducibility evidence.
- “Strictest cell-centred denominator” is a scientific/compute choice, not automatically the meaning of “full atom variance.” Use the registered capture-weighted globally centred full-atom denominator for the primary descriptive coverage target, with positional-mean contribution separately disclosed. Report cell-centred and token-weighted curves as companion measures. Do not silently raise the rank target by choosing whichever denominator demands most capacity.
- R4's incremental Q comparison against the incumbent is the correct stopping interpretation; comparison against Q=0 alone can keep every later rung passing. Keep Q=0, matched-parameter and higher-H controls as the broader architecture comparisons.
- Define “arrangement effect” as an incremental predictive effect of actual cell assignments against the same-capacity position-reassigned control, repeated on the registered refits. S improvement alone does not isolate arrangement. Stored contextualized tokens and explicit image positions do not establish physical 3D layout.
- Squared cosine >.5 and non-overlapping eigenvalue intervals are new proposed reporting conventions. Store continuous alignment measures and distinguish stable families from stable individual axes. These conditions alone do not validate a named concept.

## 7. Geographic validation needs a workable, frozen dependence design

**Priority: medium/high. Origin: specification defect, with a reasonable but incomplete workaround in R6.** Plan lines 52–56 and 95–99.

Randomly scattering held-out tiles across Switzerland and buffering every one can remove most fit observations. The plan's sensitivity calculation identifies the risk; actual buffer lengths have not yet been established. National gradients do not automatically imply long residual dependence if the residual is correctly defined and evaluated out of fold.

**Correction:** estimate dependence using training-only cross-fitted residuals and freeze the primary block scheme before competitive model selection. Prefer contiguous held-out territories with buffer bands to a national checkerboard when testing genuine geographic transfer. Report the training/evaluation mass retained by each split. The capture-transfer track can proceed independently; a geographically unsupported track stays labelled incomplete.

The R6 re-entry uses selection outcomes rather than test outcomes, so it is not automatically final-test leakage, but it is an additional selection step and must be registered. “Fewer than two effective blocks” is not an adequate assurance of 95% interval calibration: two or three effective blocks can already be insufficient. Publish effective counts, dependence assumptions and block-size sensitivity; sparse-block results remain descriptive unless an appropriate small-sample procedure has demonstrated support.

## 8. Missing-support calibration needs predictors that can see the missingness

**Priority: medium/high. Origin: specification defect, correctly diagnosed by Claude.** Plan lines 72–75 and 108–110; specification §5.

For Q=0, the solve's condition number is one, content loading energy is position-invariant, and leverage follows retained count. The proposed predictors therefore cannot distinguish equal-size masks in different parts of the image. Dropping constants and reporting score-quantile coverage diagnoses the omission but cannot repair the prediction model.

**Correction:** include the actual 64-cell footprint (regularized original-cell indicators, not coarse bins) and the magnitude of the score being calibrated, using only information available on the partial query. Fit on selection data and calibrate on the separate capture calibration set. Report errors by score magnitude and footprint as well as count. Continue to state that masking intact images does not prove recovery of naturally excluded content.

## Engineering choices I support

- Exact sparse sufficient statistics, profiling content coefficients, and the Q-dimensional Schur solve. These are speed improvements with a direct-reference equivalence check, not pooled replacement geometry.
- Closed-form content controls and a monotone constrained solver, subject to the planned sparse/direct-J checks. A proposed polar update is not certified solely by being called monotone; keep the full-objective acceptance check.
- A single compact invariant suite, production-bound resource benchmark, staged checkpoints and input/split hashes.
- Capture/duplicate/sequence inventory, inclusion of 1–7-cell views, and a versioned own-coordinate repair where independently verified. Preserve raw coordinates and correction provenance.
- Preserving existing masks, corpus identities and Biel outputs; allocating hardware according to the actual user ruling recorded by the executing session.
- Storage planning and empirical ETAs rather than treating idle GPUs as proof of sufficient memory or disk.
- Leaving CLS unavailable when its qualifying population is unavailable, and leaving names at caption-supported status without two-reviewer evidence.
- Releasing measured visual outputs while clearly marking geographic/source-transfer work as pending. A later robustness result must update claim status; pending tests cannot be advertised as passed.

## Immediate disposition

1. Continue inventory, input bindings, sparse algebra/reference checks, storage planning and the benchmark.
2. Amend the geographic representation, fidelity gate, geographic support weighting, population-selection rule, axis/calibration ordering and uncertainty inputs before their affected fits/gates run.
3. Record the Q stopping rule, coverage denominator and dependence protocol explicitly. Preserve continuous evidence and limits rather than inventing scientific meaning for a numerical threshold.
4. Then execute the registered sequence. The appropriate response is a targeted correction, not another broad atom/mask audit or a restart of the research programme.

The plan is a strong foundation. Its diagnostics exposed weaknesses I should have resolved before calling the earlier design complete; those weaknesses should now be corrected rather than implemented literally and documented after the fact.
