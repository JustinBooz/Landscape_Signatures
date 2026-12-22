# Multilevel axes: final scientific amendments and implementation contract

**2026-10-02 · Codex design, requested by the user: “finish your part”. Designed; not implemented or fitted.**

This document resolves all four scientific items left open in the approved execution contract. It governs over `multilevel_axis_implementation_20261002.md`, the October 1 specification, the plan review, and module interface notes wherever they conflict. Unchanged requirements continue to apply. The numerical conventions below are assistant-authored design choices with stated purposes, not empirical landscape boundaries or additional user rulings.

The primary population remains **equal mass per recorded capture**. Preserve the full 32,768 atom coordinates, every retained token's original cell, accepted masks and identities. Do not replace the native token-field geometry. Captions and external classifications remain downstream evidence. This amendment does not launch training or certify a scientific result.

## 1. Separate scene regularization from geographic evidence

### 1.1 Replacement for specification §4.2

Keep the observation equations, orthonormal W, original-cell fields B, their constraints and capture operator C. Write `ω_i=1/(P |V_p|)`, `n_i=|E_i|`, `κ_i=64/n_i`, `Λ=diag(λ_a I, λ_q I)`, `δ_i=1` for a usable recorded coordinate and zero otherwise. Define:

```text
t_i       = mean_E ||y_ic||²
h_i       = mean_E A_cᵀ y_ic
M_i       = mean_E A_cᵀ A_c
L_i(v)    = t_i - 2 h_iᵀ v + vᵀ M_i v
T         = A[||x_ic - μ_c - W Wᵀ(x_ic-μ_c)||²]
F_visual  = C[L_i(θ_i) + κ_i θ_iᵀ Λ θ_i] + λ_B R(B)
F_geo     = C[δ_i L_i(f(s_i))] + λ_f Σ_b ||U_b||²_F
F         = F_visual + β F_geo
J         = T + α F
```

**Geography predicts the observed token field directly.** It does not learn from its own predictions fed back as pseudo-observations, or from a κ-weighted table of heavily regularized scene coefficients. All terms are averages of observed cells within views, then views within captures. Missing-coordinate captures retain their full visual contribution; the geographic term is zero for them, without reassigning that mass to other captures. Its eligible population and mass are disclosed.

The geographic data weight is exactly `ω_i δ_i`. There is **no κ, inverse estimated error, source weight or retained-cell count multiplier** in it. Reliability enters the known footprint M_i and empirical uncertainty, not additional population mass. With Q=0, M_i=I irrespective of retained count: reducing an otherwise identical observation from 64 cells to one cannot amplify its geographic weight. With configuration, directions unsupported by that footprint contribute no direct prediction evidence in those directions.

β=0 is no geography. For the α=0 control, fit W by the matched weighted PCA, minimize F_visual with W frozen, then freeze **both W and B** before fitting geographic heads. The post-hoc control cannot update B from geographic loss and still be called frozen-visual. For α>0, geography can alter W and B through F_geo, while scene coefficients always follow the visual solve below. This is a deliberate correction to the original coupling. At α=1, T plus the unpenalized visual scene loss is still full-atom scene error; the geographic prediction task is an additional, explicitly weighted loss. Neither α nor β is a percentage of independent evidence.

### 1.2 Exact coefficient and head equations

The scene update and primary query score are identical and use **no query GPS**:

```text
θ_i = (M_i + κ_i Λ)^(-1) h_i
d = 1 + κ_i λ_a
q_i = (C_B,i + κ_i λ_q I - Bbar_iᵀ Bbar_i/d)^(-1)
      (h_q,i - Bbar_iᵀ h_a,i/d)
a_i = (h_a,i - Bbar_i q_i)/d
```

Use the existing exact Schur solver with f=0. For stacked centered geographic features `φ_i` and `f_i=Uᵀφ_i`, the unrestricted head normal equation is:

```text
Σ_i ω_i δ_i φ_i φ_iᵀ U M_i + λ_f U
    = Σ_i ω_i δ_i φ_i h_iᵀ.
```

Solve this linear operator with matrix-free conjugate gradients, or an equivalent small dense solve. No N×N or large feature×feature Gram is required. In Q=0 it reduces to ordinary weighted multioutput ridge with weights ωδ, independently of κ and λ_a. With several heads concatenate features and U; do not fit overlapping heads independently and add their predictions without a joint refit. β cancels from the fixed-head solve when β>0.

Update W and B against **this J**. The old κ-profiled geographic sufficient statistics, old geographic head solve, and geographic Q=0 eigenproblem no longer apply. Preserve their visual-only special cases and existing sparse identities. Evaluate the direct new objective at each accepted step; use equivalent streamed gradients/operators and the existing constraints. Derivatives needed for geographic updates are `∂L/∂f=2(M_i f-h_i)`, `∂L/∂y_ic=2(y_ic-A_c f)/n_i`, and `∂L/∂B_c=-2(y_ic-A_c f) f_qᵀ/n_i` on retained cells, multiplied by ωδ and αβ in J. The dependence of y on W must be included. Do not reuse an old solver merely because its own objective decreases.

### 1.3 Geographic products and their score scale

Keep three distinguishable products:

1. Visual-only `θ_i`, then frozen scene rotation `z_i=Vᵀ(θ_i-m)`.
2. Geographic field coefficient f(s), predicting `μ_c+W A_c f(s)`; G tests that field on observed cells with no target tokens.
3. An optional geographically conditioned view coefficient `(M_i+κ_iΛ)^(-1)(h_i+κ_iΛ f(s_i))`. This is a regularized fusion product, not the primary visual score or a datum for training the head.

**Do not compare unshrunk f to shrunk visual scores as though they have identical expectation.** Let `R_E=(M_E+κ_EΛ)^(-1)M_E`, applied by solves. The head's prediction of the visual-only score for a known footprint is `Vᵀ(R_E f-m)`. Validate/calibrate against that view's visual-only score, using no target atom values to form the prediction. At capture level average these predictions across its canonical views before comparison.

For place-to-place comparison publish `Vᵀ(R_64 f-m)` for the same all-64-cell reference footprint at every location, with reference-support extrapolation flagged if training lacked a cell. Show observed neighboring visual-score distributions and their footprints separately. Place uncertainty uses the footprint-conditioned predictions on all eligible captures; the intact-reference envelope is calibrated on intact captures only and labelled as such. These two envelopes are not interchangeable. The latent field f may also be shown, with its distinct units stated. No inverse ridge matrix is labelled a calibrated posterior.

## 2. Geographic resolution without a national landmark bottleneck

### 2.1 Continuous length schedule

Using only supported fit captures with known coordinates, obtain positive nearest-other-dependence-group distances by an exact spatial index, expanding neighbor searches until another group is found. Do not equate nearby coordinates with independent captures. Use the existing deterministic 100,000 random fit-capture pair sample for broad distances.

Set the initial endpoints to powers of two bracketing the 10th percentile of positive other-group distance and the 90th percentile of positive random-pair distance, in metres. Include **every octave between them**. This fills the former metre-to-tens-of-kilometres gap. If no positive distance exists, mark the corresponding endpoint unavailable. Record coordinate provenance, rounding and the pair-anchor uncertainty diagnostic; sub-uncertainty lengths are recorded-coordinate associations, not certified physical resolution.

Fit at octave lengths first; inspect half-octave lengths around the selected length(s) once. A supported endpoint prompts one octave extension, with a still-improving endpoint labelled an open search boundary. No fixed 100 m resolution and no fixed number of geographic regions are introduced.

**Geographic ridge range must also reach local scales.** Because the objective is a population mean, a localized feature can have data curvature of order 1/P. The old λ_f floor of 10^-4 can suppress a well-represented short-length head before it is compared. For each fitting population let P_known be its number of supported known-coordinate captures; use the powers of ten from `10^(floor(log10(1/P_known))-1)` through 10, plus the old grid values, deduplicated. This is a search range, not a prior assertion that such fine structure exists. Search λ_f on frozen sufficient statistics, and extend a winning edge by one decade as before; report any remaining open edge. Keep the identical **raw λ_f** when doubling landmarks for the numerical comparison. Do not rescale a penalty by the number of landmarks, windows or output rank and thereby change the objective during an approximation check.

### 2.2 Required local implementation: smoothly overlapping local Nyström features

Retain the Matérn-3/2 function `k_l`. A global Nyström head is allowed only if it passes the same numerical checks below. Short lengths use the following explicit sparse alternative; the choice between certified equivalent approximations is computational, not a model-selection contest.

For a length l, place a lattice with spacing `L=16l`, anchored at `(0,0)` in EPSG:2056. Let

```text
h_b(s) = Π_(j=1,2) max(1 - |s_j/L - b_j|, 0)
v_b(s) = h_b(s) / sqrt(Σ_a h_a(s)^2).
```

There are at most four nonzero windows at a coordinate, with `Σ_b v_b²=1`. This lattice indexes **overlapping numerical functions**, not image bins, map regions or observed-support aggregation. Coordinates and token positions remain exact. Fit each window's landmark hierarchy from the unique fit coordinates where h_b>0. Start with 32 farthest-point landmarks, or all unique coordinates if fewer; start traversal at the smallest coordinate hash, resolve ties lexicographically. Candidate pools begin at 8,192 coordinate hashes per window and grow by doubling when needed. Capture weights still determine fitting and diagnostics; deduplicating landmarks does not deduplicate captures.

```text
R_b R_bᵀ = k_l(Z_b,Z_b) + 10^-6 I
φ_b,raw(s) = v_b(s) k_l(s,Z_b) R_b^(-T)
φ_raw(s) = concatenation over active windows
```

The exact localized kernel before landmark approximation is `k_l(s,t) Σ_b v_b(s)v_b(t)`, a positive-semidefinite smoothly blended kernel with unit diagonal. It is an approximation to the original Matérn, not a claim that windows are independent landscape units. Window overlaps have separate coefficient sets and all are fitted jointly. Record empty windows and support outside training.

Center the concatenated features by their known-coordinate training capture/view mean, retaining the sparse part plus an implicit centering vector. Missing-coordinate rows are zero after centering. A far-from-data centered prediction is not evidence of a neutral landscape; publish support diagnostics and predictive errors. Never filter difficult evaluation captures out of G on the basis of approximation support.

### 2.3 Numerical admission and refinement

Freeze hash-drawn coordinate audit panels of up to 65,536 fit captures and 65,536 selection captures. Audit all their canonical coordinate weights. These are bounded numerical audits, not the population used for final losses. Also report diagnostics by source, support band and occupied 10-km metadata tiles; sparse strata stay visible.

Before centering, compute the omitted local-kernel variance

```text
d_l(s) = 1 - Σ_b ||φ_b,raw(s)||².
```

Record tiny negative roundoff separately; materially negative values fail the algebra check. A fitted approximation must attain **fit-weighted mean d≤.01 and at least 99% of fit mass with d≤.05**. Double landmarks in deficient windows, then pools if exhausted. If training coordinates are all included and jitter is the limiting error, report it; never fill a rank deficiency with noise. Publish the selection distribution of d separately: large selection d can indicate lack of nearby training evidence, not necessarily a defective fit approximation. All selection losses still include those captures.

Check localization separately on deterministic probes: 4,096 uniform phases in a lattice cell, displacement lengths `.125,.25,.5,1,2,4,8` times l and 16 equally spaced directions. Compare the exact localized kernel with k_l; maximum absolute error in unit-kernel-variance units must be ≤.01. Include a half-cell lattice-origin shift when checking the decisive geographic model. If the localization check fails, double L and repeat. Its limit is numerical accuracy, not a geographic boundary.

For the decisive lengths, double landmark counts with W/B fixed and refit heads. Require both `|ΔG|/D_G≤.001` and mean observed-field prediction-change energy `/D_G≤.001` on selection, with unchanged promotion decisions. Here `D_G=C_eligible[mean_E||x-μ_c,train||²]`; evaluate both models on the identical population. If not met, keep the larger approximation and continue subject to the recorded resource budget. An unresolved numerical boundary is labelled **geographic approximation incomplete**, not no local structure. Doubling two almost-zero representations can never substitute for the omitted-energy check.

These tolerances are explicit engineering accuracy allowances. They are not significance levels, semantic fidelity claims or proofs of adequate sampling. Report achieved values; the winner's refinement is the sensitivity check rather than another broad battery.

### 2.4 Bounded output rank for large local systems

Do not allocate `number_of_local_features × (H+Q)` densely when it does not fit. Each head may use `U_b=L_b D_bᵀ`, `D_bᵀD_b=I_r`, with D_b of size `(H+Q)×r`. This is an explicit **geographic output-rank model**, not a truncation of W, atoms, scene axes or eligible geographic output directions. D is learned across every scene coordinate; it is not the first r PCA axes. Under this constraint `||U_b||²=||L_b||²`.

Begin at r=min(8,H+Q), append ranks 16,32,... up to H+Q. For fixed D, solve L with the same head normal equation using `DᵀM_iD` and `Dᵀh_i`; include residual contributions of other heads. For fixed L, update D on its Stiefel constraint using gradient `2Σωδ (M_i f_i-h_i)(L_bᵀφ_b,i)ᵀ` and direct-objective acceptance. Initialize D from the leading right singular vectors of the streamed cross-moment `Σωδ φ_b,i h_iᵀ` (a matrix-free randomized SVD with recorded seed and residual error); grow using its residual outside the incumbent D. Repeat the decisive model from a second recorded initialization.

A rank increment uses the same paired G improvement rule as adding a length, with T/S protection. Stop after two unsupported increments or a measured resource boundary; retain continuous gains and the unsearched ranks. At r=H+Q it must reproduce the unrestricted head's optimum to solver tolerance. Output-rank error is not hidden inside the kernel approximation diagnostic. Store L in window shards, D densely, and use operator products; the current dense `SparseRows.gram()` and D-atoms × total-local-features statistics are forbidden for this path.

**Local evidence must not disappear because development captures are geographically sparse.** After initial visual W/B selection on the existing development panel, fit and screen geographic heads on the **full capture-track fit population** using cached h_i, support bits and streamed sufficient statistics. Reuse these caches for all lengths/ranks at that W/B; regenerate only when W/B changes. The final joint-versus-frozen-basis comparison uses the same full training population. A development-panel fit may debug a local head but cannot reject a length scientifically. The first 12 GPU-hours remain a scheduling tranche; checkpoint unfinished head searches, do not silently drop short lengths to meet it.

If only broad heads complete, the release is called **visual model with coarse geographic support** and lists the completed lengths, support distributions and uncompleted local work. It cannot be labelled the completed neighborhood instrument or used to certify 18 field locations. Visual fitting and interpretation can proceed meanwhile.

## 3. A fixed fidelity requirement, not a sample-size-dependent veto

This replaces specification §7 rule 1 and resolves the R12 denominator ambiguity.

For each evaluated population use its own capture-weighted global mean only to calculate the **descriptive denominator** `D_eval=A_eval||x-μ_eval||²`. Predictions and their errors always use training μ_c/W; an evaluation mean is never a scoring input. Selection means are aggregate diagnostics, not fitted model parameters; do not read final-test token means until test access opens.

Define `R_T=1-T_eval/D_eval`. The primary numerical fidelity target is **R_T≥.95**. If D_eval is zero within the documented accumulation tolerance, the ratio is undefined: report the absolute losses and zero variation, not a fabricated retention percentage. A model's framing baseline contribution is `1-A_eval||x-μ_c,train||²/D_eval`; disclose it separately from the extra projection gain due to W. Also report cell-centered retention and token-weighted retention with their own denominators. Never call baseline plus projection retention the fraction explained by named scene axes.

The initial decisive H is the smallest measured full-fit PCA rung reaching .95 on selection. A joint candidate is fidelity-compatible if it itself reaches .95, regardless of whether its tiny difference from PCA is statistically detectable. If it fails, increase H using residual directions and refit/retest; doubling is a search schedule and can continue past the present configuration lists, up to the full observed rank. Compare at matched H and against the adequate larger content control. Store the actual fidelity cost and T/S/G frontier.

The .95 target allocates at most 5% of globally centered full-atom variation to this compression residual; it does not demand that 95% be named, nor impose a number of axes. Preserve the .90 crossing as a separately labelled cheaper sensitivity. Among fidelity-compatible candidates retain the existing S selection, complexity ties, configuration controls and G promotion tests, subject to §4's inferential eligibility.

**If the budget cannot reach .95, still deliver a partial instrument.** At the largest completed comparable capacity, let T_best be the smallest selection T among completed eligible controls/candidates. A provisional partial winner must satisfy `(T-T_best)/D_eval≤.01` and the existing S/G comparisons. This is an explicit maximum additional **one percentage point** coverage cost when the target itself is unmet; report the saved-results sensitivities at 0 and .005 as well. Mark `fidelity_target_met=false`, record best attained retention and remaining/unsearched capacity, and do not promote the partial release to a completed coverage claim. A rank ceiling or budget exhaustion is never evidence that further dimensions do not exist. No one-SE T envelope remains.

## 4. Geographic holdouts and dependence: freeze the procedure before comparisons

### 4.1 Capture track, population and already completed preparation

Keep the production capture/duplicate/sequence inventory and the existing 70/10/10/10 group partition unchanged. All supported captures are primary for T/S and descriptive coverage. Strong independent-sequence G claims are restricted to the verified stratum; all-source G is also reported with its weaker-identity limitation. Same-source overlap is not proof of independence; source/season/creator diagnostics remain required.

Keep the existing 10-km group-median hash halves for **two deterministic training refits** so current moments are reusable. They are group-disjoint replication splits, not geographically independent samples. Never pool their two estimates as two independent trials or use them to manufacture a confidence interval. Spatial uncertainty and geographic transfer are determined separately below. Long routes keep their whole group in one half.

### 4.2 Training-only dependence pilot and primary block size

This is a bounded diagnostic on cached scores/losses, run after the baseline PCA moments and before competitive model selection. It does not require fitted local heads or additional dictionary/mask work.

Use the existing uniform 65,536 fit-capture development panel, including all canonical views. Score each panel capture with the Q=0 PCA model trained on the **opposite existing half**, using the smallest rank reaching .95 on that half's training spectrum (largest completed rank if not reached), λ_a=.01 and the frozen 25% S query mask. Record that rank and completeness. Compute capture T and S losses and signed full-atom pooled query residuals. Express signed residuals in a common full-fit PCA coordinate system for diagnostics only; keep the residual norm outside it as a separate scalar. This common coordinate transform is not used to make held-out predictions. One-cell captures contribute T and the available residual diagnostics, not fabricated S.

Also form a cheap training-only geographic residual: within each opposite-half donor panel predict a capture's **fixed common-basis Q=0 visual score** by the inverse-distance mean of its nearest 128 donor captures, excluding its entire dependence group. Use weights `1/max(distance,1 metre)`, normalized over donors, and preserve coincident distinct captures. This is a registered nuisance forecaster used only to diagnose spatial dependence; it is neither the production geographic model nor a changed population weight. Repeat at 64 and 256 donors using the same neighbor query and take the largest resulting range. The common visual score basis is conditioned on the frozen fit representation, not claimed to be an unseen-pixel test. Donor insufficiency is reported, never filled with query information.

For each scalar loss, the trace-normalized signed-residual vector and the trace-normalized geographic-residual vector, calculate training correlograms on pairs from **different dependence groups**. Pair panel: 100,000 deterministic uniform ordered panel-capture pairs plus at most 100,000 hash-selected directed nearest-neighbor edges (up to 64 neighbors per anchor, expanded only to exclude own group). Keep the random and near-pair estimates separate; they target different pair designs. Use octave distance annuli from the positive nearest-group-distance endpoint through the domain diameter, merging adjacent annuli until they contain 200 distinct groups at each endpoint or labelling them unresolved. Compute Pearson correlation for scalars and centered cross-dot-product correlation divided by the geometric mean endpoint residual energy for vectors. Do not standardize away source/season or mask effects. Zero-variance diagnostics are reported as such.

Define each diagnostic's range as the upper edge of the last resolved annulus with `|correlation|>.1`, provided at least three subsequent resolved annuli remain ≤.1. If all resolved annuli are below .1, use the first resolved annulus's upper edge, not zero. If the sequence does not close within observed distances, range is unresolved. Use the largest closed range over the diagnostics, neighbor counts and two pair designs; publish all curves. Half/double range sensitivity handles this descriptive, noisy range estimate; it is not a confidence-bound estimator. The .1, 200-group and three-annulus conventions protect against calling a noisy single crossing a correlation length; they are not natural landscape scales.

Freeze `b` as that largest range, and `B=max(10 km,2b)` before architecture/ridge/head selection. If any nonconstant diagnostic lacks a closed, adequately supported range, retain B=10 km **only as a descriptive scaffold**, mark dependence unresolved, and withhold independence-based promotion. This does not stop fitting, scoring or reporting continuous effects. Never revisit b to make a candidate pass. Post-selection residuals may invalidate a dependence claim but cannot shrink B or rescue a failed claim.

### 4.3 Intervals, long routes and sparse information

At side lengths B/2, B and 2B (lower bound 5 km), use four LV95 grid origins: `(0,0)`, `(B'/2,0)`, `(0,B'/2)`, `(B'/2,B'/2)` for each B'. Assign each **whole dependence group** by its median coordinate. Report route extents and cross-block mass; keep whole-group outcomes together. Missing-coordinate groups remain separate group-only units and are disclosed; they do not acquire geographic independence from an invented coordinate.

Primary paired uncertainty is the envelope (minimum lower, maximum upper) of the four B-origin **capture-weighted ratio block-bootstrap** intervals using 1,000 shared resample vectors for both models. For block j store paired loss-difference sum S_j and eligible capture mass N_j. Each replicate is `Σ_j c_j S_j / Σ_j c_j N_j`, not the unweighted mean of block means. B/2 and 2B are saved-results sensitivities; report effect sign, SE and intervals at all three scales. Bootstrap SE for the selection one-SE S rule is the largest across B origins. No claim that these observations are IID or that bootstrap coverage is exact follows.

The primary confidence rule may be invoked only with a resolved range, at least 30 occupied blocks and `K_eff=(ΣN_j)^2/ΣN_j²≥30` at each primary origin, no block above 10% of eligible mass, and a nondegenerate resampling distribution. These are conservative reporting safeguards, not sufficient mathematical guarantees of 95% coverage. At B/2 and 2B, an eligible interval crossing zero prevents a scale-robust promotion. If a sensitivity lacks enough blocks, retain the primary-scale result with status **supported only at the registered block scale; broader-scale inference unresolved**; do not treat the sparse sensitivity as either affirmative evidence or an empirical failure. This distinction prevents doubling a block size from automatically erasing an otherwise eligible primary comparison. Recompute after omitting the largest block and largest recorded creator as descriptive leverage diagnostics; a sign reversal prevents an unqualified national claim. Do not redefine the capture-weighted primary estimand through these sensitivities.

When conditions fail, publish the effects, block/group counts and descriptive intervals, and mark `inference_status=unresolved`. Do not repeatedly increase sample counts, tune blocks after looking at outcomes, fabricate p-values, or call a lack of support a negative finding. A numerical provisional winner may still be chosen by point losses and fidelity; unsupported increments remain exploratory, and the simpler predefined comparator remains the confirmed primary product. For confirmatory p-values use the centered paired bootstrap as previously specified, conservatively taking the largest across admissible primary origins. Local/FDR naming procedures cannot turn an ineligible interval into a valid test.

### 4.4 Contiguous geographic challenge

Replace the randomly scattered validation/test tiles with **five contiguous coordinate territories**. Construct them from fit-capture coordinates and capture mass only, before inspecting outcomes. Recursively partition the LV95 bounding rectangle: a node needing k leaves splits along its longest populated coordinate extent at the weighted quantile `floor(k/2)/k`; recurse to that many left leaves and the remaining right leaves. Keep tied coordinates on one side; choose the nearest positive-gap cut and record any mass imbalance. Stop and report infeasibility if no separating coordinate exists. Break axis/coordinate ties lexicographically. This gives five rectangular territories with approximately equal fit-capture mass, not discovered landscape regions.

Hash the five path IDs with purpose `geo-territory-role`; the smallest hash is validation, the next is final challenge, the other three are geographic training territory. Save all bounds/IDs before selection, without using external landscape labels. The five territories set approximately 60/20/20 geographic coverage and reduce the perimeter that must be buffered; they do not define five Swiss landscape types. The final result supports transfer into the specified held-out territory, not a universal all-Switzerland extrapolation claim.

For geographic refits, use only capture-track fit groups whose **every known member coordinate** lies in the three training territories and farther than b from the closed validation/challenge rectangles. Remove entire groups touching or crossing reserved territories/buffers. Unknown-location members prevent certification of that group's spatial separation, so exclude such a group only from this geographic experiment; it stays in the primary capture track. Use actual member coordinates, not group centroids, for exclusions. Report retained mass, source/support composition and coordinate-quality strata before running any refit.

Validation/calibration/test targets use their respective capture-track partitions within the corresponding geographic territories. Geographic selection uses selection-in-validation; calibration uses calibration-in-validation; final transfer uses test-in-challenge. Exclude all their groups from donors. No final-test tokens/losses enter landmark placement, means, PCA, rotations, calibration, feature/rank selection or buffer choice.

Geographic-transfer confirmation is a **separate fitting and selection experiment**, not just the national winner evaluated again. Apply the same frozen search procedure on geographic-training captures and selection-in-validation; recompute its means, PCA/fidelity capacity, local landmarks, centering and dependence pilot using only that geographic-training population. Its own pilot starts with territory/group exclusions and zero additional buffer, then supplies b_geo by §4.2; it does not import a data-selected range estimated using photographs inside its reserved territories. Refilter by b_geo and recompute affected training products; check the pilot range once on this retained population. If that requires a larger buffer, use the larger value and mark any further unverified range boundary unresolved, rather than repeatedly redesigning the split. Freeze this metadata before geographic model comparisons. An unresolved range leaves spatial independence unresolved. The algorithm and numerical settings are fixed here; they are not chosen from challenge outcomes.

The geographic winner and its immediate registered comparator are **refit entirely on geographic-training data**, including μ/μ_c/W/B and all heads, then calibrated on calibration-in-validation. Do not import the national winner's fitted W/B or its data-selected hyperparameters as though the challenge territory had never influenced them. A cheaper refit using national-selected hyperparameters is allowed only as an explicitly **architecture-conditioned diagnostic**, not the geographic confirmation. Frozen pretrained backbone/dictionary exposure is still disclosed. Align geography-refit axes to primary axes using only common training captures; a rotated family stays a family. Run b/2 and 2b refit sensitivities only for the decisive models if the main geographic comparison is supported and feasible; otherwise report retained-mass bounds and the unmet comparison without more searches. Any geographic fit with no eligible training/evaluation mass is unavailable. Missing/unresolved b permits a zero-buffer descriptive challenge only, explicitly without independent spatial-transfer certification. This separate geographic experiment follows the first capture-track instrument; it is not a prerequisite for starting visual or joint capture-track training.

Do not shrink the buffer or redraw territories because too little data remains or a result is unattractive. Incomplete geographic transfer limits that claim; it does not block the capture-track instrument. Source-transfer fits likewise exclude the held-out source from all fitted means/bases/heads, with overlap and creator concentration disclosed.

## 5. Selection and calibration order after these amendments

1. Reuse verified inventory, capture partitions, subset archives and unpenalized moments. Compute baseline spectra and the bounded training-only dependence receipt. Freeze the new block and territory metadata separately; retain the old halves.
2. Implement/benchmark the amended visual core. Run the existing content/configuration search and full-fit PCA fidelity ladder. β=0 fits can start as soon as this path and its evaluation/driver are ready; they need not wait for completed local-head implementation.
3. Screen all octave lengths on the full-fit cached visual sufficient statistics, using β=0 visual W/B frozen. Select head length/rank/ridge by selection G. Use the same population and frozen dependence protocol for the simpler and larger heads. No visual or geographic semantics are chosen from maps.
4. Fit joint candidates with `α∈{.25,.5,1}` and `β∈{.1,1,10}`, with β=0 controls and the α=0 post-hoc control. Initialize β=1, visit the other two values at the selected head family, and permit one decade extension if the winner is on a β edge; report an open edge. Keep the existing visual ridge schedules and coordinate descent; use the geographic ridge range in §2.1. This is a sequential comparison, not the Cartesian product of every length/rank/penalty. Require positive G improvement over the adequate frozen-basis head and μ_c, the fidelity rule in §3, and no S loss beyond one paired block SE relative to the selected adequate visual model. If inference is unresolved, report a provisional joint candidate without confirmed promotion.
5. Test Q increments against the incumbent and against adequate Q=0/matched-parameter/higher-H controls; use position reassignment to support an arrangement claim. Positive extra compression alone is not replication. Show continuous subspace/score stability and all unsearched capacities.
6. Finalize axes, signs, scales and separately fitted fallbacks **before calibration**. Calibrate missing-support errors with the full 64-cell footprint and |score| inputs. Calibrate geographic score errors with the matched-footprint prediction in §1.3. Open final tests only after the claim/comparator/axis/calibration bundle is frozen. Failed claims select already evaluated fallbacks; they do not trigger new search on test data.
7. Score the corpus, characterize axes, calculate place/neighborhood contrasts and local extensions, and prepare the field-location shortlist. Those product modules may be built while training runs. Eighteen useful locations remain a downstream selection objective, not a guaranteed property of a trained checkpoint.

## 6. Small acceptance check, bounded to the changed mathematics

Add these to the existing tiny synthetic suite; do not repeat the full historical qualification campaign:

- Dense versus sparse/operator new F/J, coefficient solve and head normal equation, including finite-difference W/B/head derivatives; accepted updates decrease the same objective.
- Q=0 geographic weights do not increase when retained count falls with identical pooled content; whole-capture mass remains one before population normalization; missing coordinates retain visual loss.
- Visual inference is invariant to supplied GPS/head predictions; `R_E f` equals scoring synthetic observations with y=A f under the same footprint; rotations preserve that identity.
- Local feature PSD/whitening, unit-diagonal omitted-energy identity, overlapping-window continuity and matrix-free operator agreement; r=H+Q agrees with unrestricted ridge on a tiny example.
- Tiny synthetic long-route/group examples never leak across geographic buffers; confirm zero eligible targets are reported rather than silently reassigned. Fidelity .95 and partial .01 rules do not change when identical evaluation observations are replicated.

One CPU pass and one GPU pass of these small additions plus an amended-path resource timing are sufficient before launch. Use measured solver residuals and achieved approximation tolerances, not exhaustive retesting. The already queued GPU moments/benchmark are useful, but their old-objective geographic timings cannot certify the new local-head implementation or its ETA.

**Design algebra check performed 2026-10-02:** the bounded NumPy check at `v2_data/logs/check_multilevel_amendment_design_20261002.py`, seed 261002, verifies the Schur equation, geographic normal operator, W tangent/B gradients and footprint-matched score identity. Its receipt is `v2_data/logs/multilevel_amendment_algebra_20261002.json`. It also checks the registered localization probes at L=16l. This is a check of the new equations and numerical construction, not certification of Claude's implementation, GPU path or scientific validity.

## 7. Engineering handoff and what is reusable

The four `config.PENDING` keys map respectively to §2, §3, §1 and §4 of this file. Claude must implement those definitions, then set the resolved values and amendment SHA in config and receipts. **Do not clear a pending flag merely because this document exists.** Store design-recorded and implementation-certified statuses separately.

Affected modules: `model.py` (new criterion and visual/geographic separation), `geo.py` (local features, reduced-output-rank/operator heads), new `fit.py`/`evaluate.py`/`search.py` (driver, frozen blocks, frontier and selection), later production/calibration/score/place modules (frozen coordinate transformations and footprint-matched place predictions). Existing code is not an implementation of this amendment yet.

Preserve completed input/identity/split products and unpenalized moments. Add geographic-territory/dependence receipts; do not rewrite the existing capture partitions or halves. Bind the descriptive denominator change when creating new fidelity tables, not by invalidating the original raw Grams. Preserve old receipts as evidence of their actual contract; never change their hashes or labels to pretend they certify amended code. Reverify only genuinely affected stages.

Do not edit hash-bound core modules in place while the current moments/benchmark process is using them. Prepare amended code in a separate checkout/package copy, or apply it after that segment finishes and before an amended-path benchmark. This is an engineering sequencing constraint, not an unresolved scientific decision. Existing hardware ownership rules remain in force. There is no new request for a GPU reservation or model fit in this design turn.

Reconcile misleading “built/certified” language in later-stage interfaces against actual files/receipts. The stage implementations were absent at the implementation review; their documented interfaces are requirements, not completed work. First runnable path: baseline/visual fit → evaluation → selection, with local heads and downstream reporting built alongside it. No further scientific choices are delegated to the coding agent by this contract.

## 8. Basis for the choices and limits

Local kernel approximations at multiple resolutions have established precedents, including [Katzfuss and Gong, multi-resolution approximations](https://arxiv.org/abs/1710.08976). The overlapping-window construction here is explicitly defined above; it is **not** represented as their exact implementation or as a validated probabilistic model.

Separate interpolation and geographic-extrapolation questions follow the structured-validation concerns in [Roberts et al.](https://nsojournals.onlinelibrary.wiley.com/doi/10.1111/ecog.02881). Spatial dependence can remain consequential even when fitted residuals look weakly correlated; the diagnostic range alone does not certify independence.

[Lahiri and Zhu](https://arxiv.org/abs/math/0611261) show why irregular, nonuniform spatial sampling complicates naive block-bootstrap claims. Our conditional, capture-weighted comparisons therefore report block-size/origin sensitivity, dominance and unresolved inference rather than claiming exact frequentist or conformal guarantees. These precedents motivate safeguards; they do not certify this corpus, its new axes or the numerical conventions selected here.
