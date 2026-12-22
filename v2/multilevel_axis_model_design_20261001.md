# Joint patch, scene and geographic axes: implementation specification

**AMENDED 2026-10-02:** Read [the final scientific amendment](multilevel_axis_amendment_20261002.md) first. It replaces the objective/geographic coupling, geographic approximation, fidelity gate and spatial validation rules below, and clarifies score comparability. It takes precedence over this October 1 text and the later execution contract wherever they conflict. The four scientific decisions are now specified; their implementation and production certification remain work for Claude. Current execution state is in [CAMPAIGN_STATUS](CAMPAIGN_STATUS.md).

The user has assigned scientific design to Codex and implementation to Claude. This document resolves the earlier proposals. It supersedes their alternative architectures and open-ended selection instructions. Its methodological choices are the assistant's design decisions; the user's adopted population target is **equal weight per recorded capture**. Finishing this document launches no analysis and changes no accepted national result.

The [Claude handoff](multilevel_axis_build_handoff_20261001.md) implements this contract. The [completed pilot](content_configuration_pilot_20261001.md), [atom review](atom_readiness_review_20261001.md) and [pilot results](../graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/content_configuration_pilot/index.html) remain evidence, not a production implementation of the model below.

## 1. The settled design

Fit a **capture-weighted, shared-subspace model of observed atom fields**, with separately sized content and configuration components and a continuous geographic predictor. Train its common atom basis using patch reconstruction and scene structure together. Geography enters scene estimation during training and can consequently change the basis; a frozen-basis geographic fit is its required control.

Use regularized squared-error estimation, **not an approximate Bayesian likelihood presented as calibrated probability**. Population weights determine whose visual variation counts. Validation determines regularization and whether each added level helps. Empirical held-out errors determine uncertainty. These three quantities are not interchangeable.

The final connected instrument has:

- full-atom patch directions, retaining observed within-scene differences;
- scene axes that can combine content and arrangement across all original positions;
- visual-only scores available without query GPS or neighboring photographs;
- geographically informed estimates of the same scene axes, with capture disagreements and predictive uncertainty;
- local residual directions, measured against the global instrument;
- observed linguistic associations and photographic evidence, including unresolved or unnamed directions.

The original token field remains the native comparison substrate. This explanatory model does not silently replace its kernel, graph, clusters or maps. An explanatory rank is a measured approximation, not a new definition of native geometry.

**Scope choices:** use existing accepted masks and seed-0 production atoms; do not repeat qualification. Use the stronger rank-64 content checkpoint only as a warm start. Do not introduce a neural encoder, a new dictionary, pixel reconstruction, compulsory CLS fusion, a parent random effect without identifiability, or an independent GP for every token. The original Gaussian variance-component proposal is replaced by the explicit risk formulation below: repeated views and population weighting did not justify its implied probability/precision claims.

## 2. Evidence carried forward

The bounded pilot's matched-rank configuration model improved withheld stored-token prediction, and that effect repeated across dictionaries and initializations. A stronger content control nevertheless predicted better: atom-space test error **0.501153 for content rank 64 versus 0.521013 for cell-specific configuration rank 16**, with 2,097,152 versus 33,554,432 loading parameters. This supports a shared atom basis with separately sized configuration, not 64 scientific axes or abandoning location.

The primary representation is normalized sparse activations in **all 32,768 coordinates**, produced from aligned ViT-L 8×8 features. It is not raw native ViT-L space. Actual production-code fidelity and seed comparisons have been checked. Code geometry and decoder/input geometry differ; neither reconstruction fidelity nor seed agreement establishes semantics. The old 512-image panel and all its inspected splits are development data from now on.

The full-atom national PCA and direct token kernel remain comparators. Their existing token-frequency weights differ from the new capture target. Refit a matched weighted PCA control; do not attribute a change caused by weighting to multilevel architecture.

Methodological precedents are [MEFISTO](https://www.nature.com/articles/s41592-021-01343-9) for continuous covariates in factor models, [MOFA+](https://genomebiology.biomedcentral.com/articles/10.1186/s13059-020-02015-1) for shared/private variation, and [MLSCA](https://link.springer.com/article/10.3758/s13428-015-0626-8) for within/between-group structure. This specification borrows their questions, not their likelihoods or software. Continuous kernel regression and its finite feature approximation provide the geographic component; [large-scale kernel learning](https://jmlr.org/papers/v17/14-148.html) is an implementation precedent. Structured evaluation follows [Roberts et al.](https://nsojournals.onlinelibrary.wiley.com/doi/10.1111/ecog.02881). These references do not validate this new instrument.

## 3. Observation, identity and equal-capture weighting

A token is `(original_row, cell, sparse_atom_vector)`, with `cell = 8*row + column`. Its original two-dimensional position remains attached through every operation. Inactive atoms in an observed token are measured zeros. Masked cells are absent, not zero-valued observations.

A recorded capture is one original acquisition. Canonical views of one panorama share its mass; an original ordinary photo or video frame is one capture. A sequence is a dependence group, not one capture. Separate acquisitions at identical coordinates remain distinct. Duplicate exports, extra caption crops and alternate renderings supply no extra population mass. Unknown parent identities use a separately labelled image-level fallback. Do not infer identity from geographic proximity.

Let `P` be supported captures, `V_p` canonical views with usable support, and `E_i` retained usable cells. Define the operator used throughout:

```text
A[h] = (1/P) Σ_p (1/|V_p|) Σ_(i∈V_p) (1/|E_i|) Σ_(c∈E_i) h_ic
w_ic = 1 / (P |V_p| |E_i|)
C[g] = (1/P) Σ_p (1/|V_p|) Σ_(i∈V_p) g_i
```

Each supported capture has mass `1/P`. Use these weights for fitting, centering, coverage, selection and reported losses. Query-cell tasks renormalize within the evaluated query cells, views and captures, and disclose the task's eligible denominator. Sampling must use uniform captures or exact inclusion-probability corrections. Source balance and geographic-density balance are diagnostic sensitivities, not the primary target.

Keep zero-support views/captures in the ledger without fabricating scores. Retained zero-code vectors are recorded separately: their normalized direction is undefined, so they provide no directional atom observation. Record their support fraction and original magnitude; do not call them masked or quietly erase them from accounting. Nonzero usable codes are divided by their L2 norm; no atom-wise whitening or inverse-prevalence weighting. All losses cover all atom coordinates.

Each capture retains equal mass even when its estimate is uncertain. Support affects the coefficient regularization and diagnostics below; it never supplies a new population exclusion threshold. Report token-weighted coverage separately with its own mean and denominator.

## 4. Exact representation and objective

### 4.1 Fixed means and common full-atom basis

From training observations, compute capture-weighted global mean `μ` and each cell's mean `μ_c`. Let `π_c = Σ_i w_ic`; `Σ_c π_c = 1`. These are the observed training support measure, not an assertion that masked cells contain exterior scenery. Save `μ_c-μ` as a separately reported framing baseline. A cell never observed in training has no learned positional effect; use `μ` there and mark extrapolation.

`W` is a trainable `32768 × H` matrix with `WᵀW=I`. For every observed token:

```text
y_ic       = Wᵀ(x_ic - μ_c)                         # patch coordinates
xhat_token = μ_c + W y_ic                          # observed-token compression
A_c        = [ I_H , B_c ]                         # H × (H+Q)
θ_i        = [ a_i ; q_i ]                         # content and configuration
xhat_scene = μ_c + W A_c θ_i                       # scene-predicted token
r_ic       = y_ic - A_c θ_i                        # observed within-scene departure
x_ic       = μ_c + W(A_c θ_i + r_ic) + e_ic
```

`B_c` is `H × Q` at **every original cell**, not a spatial bin. `H` and `Q` are separate capacities. `r` is the uniquely defined observed residual above, not another freely fitted per-token latent variable. It is unavailable at a withheld cell and is set to its prediction, zero, there. This prevents reconstructed observed residuals being passed off as predictive scene structure. `e` is the full-atom residual outside W.

Use these parameter conventions:

```text
Σ_c π_c B_c = 0
Σ_c π_c B_cᵀ B_c = I_Q
```

They remove a duplicate constant field and set the scale of configuration. Content and configuration may still use the same atoms and have correlated coefficients. This is a decomposition of functions into a constant and a varying part, not a claim that semantic concepts are independent. QR/whitening must transform coefficients and geographic heads consistently; rank-deficient proposed columns are dropped with a receipt, not padded with numerical noise.

Unlike the earlier draft, do not force `r` to have zero observed-mask mean: doing that while shrinking the scene coefficient would redefine the intercept separately for every footprint. Here its nonzero mean is a measured scene-prediction residual. The fixed basis and observation equations define comparability.

### 4.2 The fitting criterion

Define `κ_i=64/|E_i|` and `Λ=diag(λ_a I_H, λ_q I_Q)`. The 64 is the actual maximum number of cells, not an assertion of 64 independent measurements. `κ` is an explicit support-dependent ridge convention; empirical masking tests assess its bias and uncertainty. Full mask geometry also enters `A_c` in the normal equations, so equal cell counts do not imply equal information.

The scene fitting criterion and full joint criterion are:

```text
F = A[ ||y_ic - A_c θ_i||² ]
    + C[ κ_i (θ_i - f(s_i))ᵀ Λ (θ_i - f(s_i)) ]
    + λ_B R(B) + λ_f Σ_b ||U_b||²_F

J = A[ ||x_ic - μ_c - W Wᵀ(x_ic - μ_c)||² ] + α F
R(B) = (1/|edges|) Σ_(c,d adjacent) ||B_c-B_d||²_F
```

Edges are the 112 undirected horizontal/vertical grid adjacencies; there is no left-right panorama wrap. Use only supported positions when normalizing constraints and fitting, and omit grid edges incident to unsupported positions. On a fully supported grid there are 112 edges; otherwise divide R by the number of remaining edges. `f=0` and an empty geographic head is the non-geographic model. `λ_B=0` preserves the unsmoothed option. Geographic predictions are centered to zero under training capture/view mass; save this centering.

For `α=1`, projection error plus the scene residual is exactly full-atom scene reconstruction error, before penalties. For `0<α<1`, both token preservation and recurrent scene structure influence W. For `α=0`, W is capture-weighted token PCA; fit F conditionally afterwards. This is the exact frozen-basis/post-hoc control, not a numerical division by zero. Nonzero α is the joint alternative.

`α`, the ridge coefficients and geographic scales are selected by the procedure in §7. They are regularization choices, **not percentages of independent patch/image/geographic evidence or estimated biological variance components**. Do not estimate arbitrary noise variances to lower this loss. No nominal posterior confidence follows from J.

Alternately solve view coefficients, geographic coefficients, B and W. At fixed W/B/f, the view update is exact:

```text
M_i = mean_(c∈E_i) A_cᵀ A_c
h_i = mean_(c∈E_i) A_cᵀ y_ic
θ_i = (M_i + κ_i Λ)^(-1) (h_i + κ_i Λ f(s_i))
```

Use Cholesky solves, not explicit inverses. Exploit the exact block structure: set `d=1+κ λ_a`, `Bbar=mean_E B_c`, `C_B=mean_E B_cᵀB_c`, and split `h+κΛf` into `v_a,v_q`. Then solve

```text
q = (C_B + κ λ_q I - BbarᵀBbar/d)^(-1) (v_q - Bbarᵀv_a/d)
a = (v_a - Bbar q)/d
```

Only the Q-dimensional Schur complement requires a Cholesky factorization; Q=0 is scalar ridge per content coefficient. Cache mask-specific matrices by the complete support bitset. This is the required fast path, with a dense small-case check for equivalence. W and B update against the stated J, followed by their constrained retractions; reject a line-search step that increases J. Refit coefficients after a retraction. Use matrix-free/sparse sufficient statistics and float64 accumulations for reported losses. Persist the trace of each objective term. Configuration initialization is residual position-field PCA inside the current W coordinates, not an unrelated full decoder per cell. Extend W using leading directions of its full-atom residual operator; all 32,768 coordinates remain eligible.

### 4.3 Geographic function and its numerical approximation

Use additive Matérn-3/2 kernel ridge heads at capture coordinates in EPSG:2056:

```text
k_l(s,t) = (1 + sqrt(3)*||s-t||/l) exp(-sqrt(3)*||s-t||/l)
f(s) = Σ_b k_lb(s,Z_b) R_b^(-T) U_b
R_b R_bᵀ = k_lb(Z_b,Z_b) + 10^-6 I
```

Center each kernel row by its capture/view-weighted training mean over known-coordinate observations before applying the head; this fixes f's centering without a free intercept. Store that mean and the chosen Cholesky convention, and verify the whitening algebra. This is a finite Nyström feature approximation; `U_b`'s Frobenius penalty is the RKHS ridge in that approximation. Evaluate `R_b^(-T) U_b` once per head update, not a dense inverse per observation. The number of landmarks is numerical accuracy, never a map-cell resolution or geographic class count. There is no corpus N×N kernel.

Construct a fixed training-only landmark hierarchy by farthest-point traversal of 8,192 unique training coordinates selected by deterministic uniform coordinate hash; start with 256 landmarks and double for the approximation check. If the candidate pool becomes limiting, double it too. Landmark placement is numerical coverage; capture weighting in F remains unchanged.

Construct candidate lengths from the 10th/50th/90th percentiles of positive distances to the nearest *other known dependence group*, plus those percentiles from 100,000 hashed random training-capture pairs. Deduplicate lengths. These six data-dependent length candidates span local through national recurrence without declaring regions. Fit each single head on frozen visual coefficients first. Select its length/ridge by independent-capture validation, then allow a second additive head only if it improves that task under §7. Continue adding a remaining length only under the same rule; do not add a fixed equal weight per length. If the winning end of the length range improves under a factor-of-two extension, extend once and flag any still-open boundary. Store per-axis recurrence curves, not a claim that these candidate lengths are natural scales.

Jointly update the selected heads with W/B/θ. Captures with missing coordinates keep their visual loss and use f=0; do not impute a locality. If no geographic head beats its registered baseline, the model-based place estimate is unavailable; display observed capture distributions instead of presenting f=0 as evidence of a neutral place. Distinct co-located observations are never equated. Their differing θ and residuals remain. Duplicate-parent and sequence relations define excluded evidence during held-out prediction. Pooling is allowed to fail or shrink to zero. A good-looking smooth map is not a model-selection criterion.

## 5. Scores, masks and uncertainty

**Visual-only inference:** use the exact coefficient equation above with `f=0`, frozen W/B/means/Λ, and the query's retained tokens only. Query GPS, source, caption, neighbor scores and external categories are forbidden inputs. Loadings may have used geography during discovery; disclose that distinction.

**Geographically informed view inference:** use f(s) in the coefficient equation. Publish it as a separate estimate, not an improved measurement of what is visible. **Place estimate:** f(s), transformed into the same axis coordinates, together with the empirical distribution of neighboring *visual-only* captures. Show the distribution, including conflicting seasons/viewpoints, rather than silently substituting its mean for every photograph.

**Capture aggregation:** first score individual canonical views; the recorded-capture mean is their equal-weight average. Preserve its within-capture distribution. A panorama's mean is not the score of every viewing direction, and the number of faces does not multiply evidence. No oriented stitching of face grids is implied. A future panorama must use the same canonical perspective extraction to apply this model, or obtain a separately tested panoramic instrument.

Save at least: observed support bits/count, `M_i` conditioning/rank diagnostics, ridge leverage `trace((M_i+κ_iΛ)^(-1) M_i)`, and observed-axis field energy. Low information is continuous; a ridge point estimate is not proof that every coordinate was identified. On-demand exact uncertainty/diagnostics are acceptable instead of storing an N×d×d covariance tensor.

Uncertainty has three separately labelled products:

1. **Missing-support error against the intact-image reference.** On wholly retained held-out views, apply real partial-mask footprints from the training mask inventory and random thinning, infer without coordinates, and compare with the intact view's score. Fit linear quantile regression at τ=.9, with intercept and an L2 penalty of .001 on standardized coefficients, to absolute score error. Predictors are retained fraction, log condition number of the regularized solve matrix, leverage per coefficient and observed loading energy. Standardize predictors on selection data, fit with pinball loss there, and clip predicted error scales below zero to zero. Preserve separate rank/zero-observed-energy flags; do not describe unsupported coordinates as identified because the ridge matrix is invertible. Calibrate its 90% error envelope on the separate calibration split: for each capture take the maximum of `absolute_error - predicted_scale` over its evaluated views/footprints, take the empirical .9 quantile of those capture residuals, and add that offset to the predicted scale with a nonnegative floor. This is a capture-level envelope, not extra weight for views or simulated masks. Report empirical coverage by source and mask geometry. This is an error envelope relative to a model score, not latent landscape truth or a guarantee for non-random natural masks.
2. **Place predictive variation.** Predict visual-only scores of independently held-out captures using f(s). Use the same fitted/calibrated quantile-error procedure with log(1+independent-group count within the fitted kernel lengths), nearest independent-group distance, available source/season proportions and absolute fitted prediction magnitude; missing metadata receives a missingness indicator. These are uncertainty diagnostics, not inputs to visual score inference. It describes new-capture variation around a place prediction, not uncertainty in an invisible objective landscape mean.
3. **Model stability.** Two decisive refits on spatial/dependence halves, plus a second initialization of the winning model, measure loading/subspace and held-out score stability. Use block resampling of their fixed out-of-fold residuals for error intervals; do not claim a bootstrap of fixed scores is a full model-refit posterior.

For paired model comparisons, aggregate losses with the capture weights first and use identical resampling weights for both models. Bootstrap verified dependence groups as indivisible units, assigning each group to the square LV95 block containing its coordinate median. Use block side `max(10 km, 2*estimated buffer)` and 1,000 deterministic resamples of occupied blocks; include all captures of a sampled group wherever its route extends. Repeat the fixed-residual calculation at half/double side. This is a block-bootstrap approximation with route/centroid limitations, not proof of complete independence. Publish effective block/group counts and decline confidence-based promotion when the bootstrap is degenerate. One-sided confirmation p-values use the centered bootstrap distribution of the paired mean improvement; model-selection intervals remain descriptive until final confirmation.

The 90% level is a declared reporting convention; also tabulate empirical 50/80/95% coverage. For model comparison use 95% paired block-bootstrap intervals. Spatial blocks and non-independence limit any coverage guarantee; this is empirical calibration, not an assertion of exchangeable conformal coverage. If calibration does not transfer to a mask/source, mark that stratum uncalibrated and keep its score with the limitation. Do not remove it from the population silently.

## 6. Splits and the measurements that decide

Freeze hashes and identities before any new fit. The old 512-photo panel and all related known parents/duplicates are development-only. Backbone and dictionary reuse makes all new tests **conditional on those frozen representations**, not unseen end-to-end validation.

Use two separate evaluation tracks; do not force long sequences into an allegedly spatially independent single partition:

- **Capture transfer:** deterministic hash of the union of verified parent/duplicate/sequence relations assigns groups to 70% fit, 10% selection, 10% calibration and 10% final test. All canonical views follow their capture. Unknown sequence identity weakens the claim and is reported separately. Selection/calibration/test observations never enter a training geographic head or aggregate. The primary result uses verified independent groups; weaker-identity results are a separate stratum, not discarded corpus observations.
- **Geographic transfer:** reuse those groups, and build an additional blocked challenge from 10-km LV95 tiles, with hashed 20% validation and a separate 20% final geographic challenge. Remove whole crossing dependence groups from the relevant fit. Estimate an exclusion buffer from training residual score correlations: the largest distance at which the upper 95% block-bootstrap bound remains above 0.1 across all individually stable training scene axes and the trace-normalized score covariance of each stable family. Check half/double the resulting buffer on the frozen winner. If it cannot be estimated or exceeds the study domain, report spatial independence unresolved rather than assign an invented range. Use only capture-track fit groups in geographically eligible fit tiles for those fits; geographic selection uses capture-track selection groups in validation tiles, calibration uses calibration groups in validation tiles, and the final challenge uses test groups in test tiles. Exclude fit captures within the buffer of every validation/test tile. Only the decisive model and its immediate simpler comparator receive these geographic refits.

If no buffer estimate is possible, use 10-km blocks for a descriptive interval and withhold the claim of independently calibrated geographic transfer. The 10-km blocking scaffold and 0.1 correlation convention organize an evaluation, not landscape regions. Capture-transfer fitting can see other locations in a geographic challenge; therefore **its fit is not reused and called geographically held-out**. Geographic challenge fits exclude the challenge as specified. Test IDs/outcomes never select names, ranks, penalties, landmarks or buffers. Source transfer uses the same frozen procedure with a source omitted; run only for sources with geographic/support overlap and sufficient comparison data, otherwise state the gap.

Primary metrics, always capture-weighted with task denominators:

| Symbol | Operation | Interpretation |
|---|---|---|
| T | Fit frozen W to all observed tokens of a held-out view; evaluate `xhat_token` | Out-of-sample compression and full-atom variance retention |
| S | Withhold 25% of admitted nonzero cells by deterministic hash; infer from the rest with f=0; predict query cells with r=0 | Stored-token scene completion, not unseen-pixel prediction |
| G | Predict an excluded capture's observed token field using f(s), with no target tokens, against μ_c and frozen-basis geography controls | Transferable geographic recurrence |
| I | Compare independent capture scores and out-of-support geographic scores | Whether apparent recurrence generalizes, not merely smoothness |

For S, views with fewer than two usable cells have no context/query task; report their weight separately and still include them in T and corpus scoring. Compare the same eligible cells across models. Additional random 50% and real-footprint withholding are final-winner robustness checks, not another architecture search. Transformer tokens are contextualized; withholding stored outputs does not conceal their original pixels from the backbone. Existing input-level context checks remain the distinct evidence on that issue.

## 7. Capacity, tuning and exact promotion rules

All numeric settings here have purposes; none is a discovered axis count or landscape threshold. Freeze the resolved search ledger before reading final tests. Claude must implement this procedure, not choose a preferred family after inspecting attractive maps.

**Fit stream and numerical budget.** Development comparisons begin on a deterministic uniform sample of 65,536 training captures, retaining all their usable canonical views/cells. If independent-capture geographic validation has inadequate overlap, add a metadata-selected geographic replication panel with recorded inclusion weights for fitting and separate reporting. The full training partition is the production fitting stream; the development panel is not the corpus definition. Benchmark this stream before queueing. Set the first comparison batch to a recorded 12 GPU-hour compute budget; finish/checkpoint an active fit at the boundary and report any unsearched capacities. This is an initial scheduling budget, not a stop to the scientific programme or a dimension claim. Subsequent production and continuation stages remain resumable.

**Parameter schedule:**

```text
H: 64 initially; append full-space residual directions, doubling H
Q: 0, then 4, 8, 16, ... independently of H
α: 0, 0.25, 0.5, 1
λ_a, λ_q: 10^-4, 10^-3, 10^-2, 10^-1, 1
λ_B: 0, 10^-3, 10^-2, 10^-1
λ_f: 10^-4, 10^-3, 10^-2, 10^-1, 1, 10
optimizer: alternating exact coefficient/head solves and constrained descent
convergence: relative J improvement <10^-5 for 3 complete passes;
             maximum 30 passes per trial, recorded as unconverged if reached
```

J terms use exactly the normalizations in §4, making these ranges reproducible. Search penalties by coordinate descent from `λ_a=λ_q=.01`, `λ_B=.01`; optimize a complete coordinate once, then repeat one full cycle. No Cartesian grid. If a best penalty remains at an edge, extend that edge by a factor of ten once; a continuing edge is reported unresolved. Zero geography is always included. At Q=0 omit q/λ_q/λ_B. One factor-of-two interpolation around the winning α/Q/penalty neighborhood is the final numerical sensitivity, not open-ended optimization. Ridge zero is tested for the pure content/PCA scoring control with a pseudoinverse and explicit unidentified coordinates.

**Order:** (1) train capture-weighted PCA and content-only scene controls; (2) add Q at fixed H; (3) grow H and retest the incumbent Q against Q=0; (4) select geographic heads cheaply on frozen visual coefficients, then fit joint α alternatives; (5) one higher-H and next-Q challenger around the winner, so geography/configuration are not compared only against an undersized content model. Restarting full configuration per-cell decoders is outside scope.

**Deterministic selection, using selection data only:**

1. Exclude numerically failed trials from scientific comparison, but report them. Define T-compatible candidates as those whose T is no more than **one paired block standard error** above the lowest T at the same H. This protects token preservation while allowing a limited measured tradeoff. Report the actual coverage cost; repeat with zero/two standard errors as a sensitivity on saved results.
2. Within T-compatible candidates, minimize S. Apply the one-standard-error rule: among models within one paired block standard error of the minimum S, choose the fewest fitted decoder/field/head parameters; break ties with lower Q, fewer geographic heads, lower α, then the resolved configuration hash. Publish the entire tradeoff table, including candidates outside the envelope.
3. A **configuration increment** is called supported only if its paired 95% interval for S improvement over the adequately capacitated Q=0 control is above zero and its arrangement effect repeats in the two decisive refits. Otherwise keep Q=0 primary; any interesting configuration remains an exploratory residual finding, not an asserted improvement.
4. **Joint geography** additionally requires positive paired 95% intervals for G improvement over both μ_c and the frozen-basis geographic control on independent-capture selection. It must remain within the T/S envelopes. Otherwise retain visual discovery and geographic estimation as separate supported outputs; do not call post-hoc smoothing joint discovery. A negative geographic-extrapolation finding limits transfer, even if interpolation works.
5. Adding a geographic length bank requires a positive paired 95% G-improvement interval over the current bank set within the same T/S envelopes. Stop at the first complete pass over remaining lengths without such an increment.
6. H growth serves **representation coverage**, not just S. Continue until held-out T retention reaches 95% of full atom variance or the numerical budget is reached; do not require a new pair of full model refits at every rank rung. The 95% is an explicit numerical-fidelity target, not the number of meaningful axes; retain the 90% crossing as its cheaper sensitivity. At the decisive final capacity, a reproducible added family requires positive held-out compression gain in each of the two training-half fits after span alignment. At a resource boundary, report the measured full-space residual and unfinished capacity; never declare dimensionality exhausted.
7. Q growth stops after two consecutive rungs fail the supported-increment rule, or its computational boundary. Lower-capacity stable local families remain eligible under §10 even if not promoted globally. Avoid claiming the lack of a global predictive gain proves the absence of configuration.

Selection effects invalidate nominal discovery p-values from this search; only the frozen winner versus its registered comparator is tested once on final tests. Promotion on test requires the corresponding signs/interval rules to repeat. If it fails, report the failure and retain the simpler frozen comparator; do not tune on that test. Most numerical trials do not require seed repetition. Repeat only the winner and comparator that change the conclusion.

## 8. Constructing axes and accounting for coverage

There are two connected mathematical products, with no compulsory separate semantic vocabularies.

**Patch directions.** Diagonalize the capture-weighted training covariance of y inside W, rotate W and every B/a/r/geographic transform together, and order patch directions by their measured eigenvalues. Publish full-atom loadings and remaining full-space trace. These are patch-content directions, not automatically scene axes.

**Mixed scene axes.** Compute visual-only θ for training views and its capture-weighted mean m and full covariance C. Under §4's constraints, the field inner product is:

```text
G_field = Σ_c π_c A_cᵀ WᵀW A_c = I_(H+Q)
C = V diag(d) Vᵀ
z_i = Vᵀ(θ_i-m)
axis_j(c) = W A_c V[:,j]
```

These axes can mix a and q through their covariance. Each has an exact field of atom effects at all original locations. Geography transforms by the same `Vᵀ(f(s)-m)`. The eigenvalues describe variation of the **estimated reference-support scene fields**, not an assumption that every image showed the unobserved part of that field. Ridge and mask dependence are assessed in §5; label this score variance separately from observed-token coverage.

Do not rotate axes to maximize captions, external landscape classes, geography or biome separation. The primary order is visual field variance. If eigenvalues overlap within block-bootstrap uncertainty and individual directions rotate across refits, report a stable family/subspace, not a uniquely determined axis. Alignment uses training observations only; matching signs on test photographs is prohibited. Pin a reproducible algebraic sign (largest absolute field loading positive); human low/high descriptions follow that sign.

Keep these coverage measures separate:

- population-centered full-atom capture-weighted denominator `A[||x-μ_eval||²]` for descriptive coverage; compute the corresponding token-weighted denominator separately;
- predictive error relative to **training** μ and μ_c, never a test-centered predictive reference;
- W projection coverage, including the contribution of μ_c and its removal for a centered-factor report;
- scene-prediction coverage, recomputed on actually observed cells;
- retained named-axis/family **joint** coverage and full unaccounted residual.

For scene axes, form truncated reconstructions in the frozen order and recompute observed-cell losses. Report successive deltas, their order and any negative delta. Missing footprints and correlated scores can prevent additive per-axis percentages. Never add patch, scene and geographic coverage as if they explain different photographs. Naming does not create explained variance. If a compact named set fails to cover most variation, say so and publish its measured coverage and unnamed residual.

## 9. Whole-scene CLS and patch-feature complements

Whole-scene content already enters through all retained tokens and their configuration. Original CLS is an **optional auxiliary prediction target**, never an additional independent capture or a required scoring input. Restrict its first comparison to the existing reviewed wholly admissible population with exact identity-aligned CLS. All-64 retained alone is not independent proof that an image is confound-free. If reviewed intact support is inadequate, this branch is unavailable; it does not delay the main model.

Use training-centered, L2-normalized full CLS, not the old 30 PCA columns. Fit a ridge head `c_hat = D θ_visual` with its own intercept; select its ridge from the λ_f grid in §7 on selection data with W/B initially frozen. Add `γ C_qualified[||c-c_hat||²]`, normalized by training CLS variance, to the primary J. Try `γ=0,.01,.1,1` after the visual model is selected; the main capture loss and qualified auxiliary population remain explicitly different. Select γ by S on the **matched qualified population**, require repeatable improvement within the T envelope, then require no S degradation beyond one paired standard error on the broader masked population. Always infer production θ from tokens alone. Thus intact and partial scenes use one inference function; contaminated original CLS never leaks into a partial-image score.

Store CLS-private residuals for diagnosis, not new named landscape axes. Do not claim this linear auxiliary target proves independence or retrieves information absent from the tokens. If it fails, γ=0 is the completed decision. Reuse the existing aligned-input/decoder-residual pilot as a matched representation check; no new full-corpus native feature extraction or feature concatenation is part of this build. Cross-backbone characterization remains a separately labelled replication, never a veto on DINO-specific axes.

## 10. Local explanation and linguistic convergence

**Local extensions:** use the existing registered visual-community and geographic-context memberships as analysis domains, with their generation/overlap recorded. They do not supervise global axes. First fit local PCA to **full-atom residuals outside W**, capture-weighted within context, with training-only loadings. Then test local configuration of the residual scene field `y-Aθ` at all original cells, using the same B/score method and no new geography-induced grouping. Both routes are needed: new content outside W and local arrangements of globally known content are different omissions.

Use ranks 1,2,4,... and the same held-out gain/stability rules, comparing each local addition to both the frozen global model and its next global-capacity rung. Stop after two unsupported rungs or a declared resource boundary. Test local families jointly with Benjamini-Hochberg FDR 0.05 over the registered context/family tests; show effect sizes and confidence intervals. A context with inadequate independent fit/validation support remains unresolved; do not invent a different membership or fixed minimum count to make it pass. Overlapping contexts receive conditional/local coverage, never summed national percentages. For a national union claim, fit the selected local fields together as a gated residual dictionary using frozen context memberships and remeasure held-out reconstruction once. Until that happens, no additive union claim.

**Language:** use the existing concept atlas, measured caption phrases, region-caption links and external-source terminology registry. Keep verbatim phrases, language, source span, view/region identity and mask/caption support. Whole-image captions with excluded content may nominate words but cannot establish retained-cell associations. DINO.txt ranks remain candidate evidence only. STL, LABES, biogeographic and other external terminology supply a concept crosswalk, not truth about photographs or axis-supervision targets.

The primary axis fit, signs and order freeze **before naming**. On the training/selection captioned subset, estimate each term's association with continuous visual-only axis scores using ridge logistic regression with source, season, caption campaign and observed-support covariates; retain explicit missing categories. Choose ridge from the same development splits. Report unadjusted and adjusted associations, caption-subset coverage, and source/block resampling. Use calibration data to choose among synonymous **already documented** phrases and freeze a candidate low/high term pair; do not use the final test to choose the most flattering words.

On final held-out captioned captures, compare the frozen association head against its nuisance-only counterpart. Report out-of-sample log-loss improvement, signed coefficient stability and block intervals; control FDR 0.05 across axis/term confirmation tests. Lack of caption/geographic overlap means unresolved language transfer, not proof of a false visual axis. Do not extrapolate caption-subset percentages to the whole corpus.

Produce deterministic photographic cards at low/middle/high score quantiles, with retained-cell contribution maps, capture neighborhoods, source/season support and counterexamples. Initial rendering uses 20 independent capture groups per band selected by score-quantile distance with geographic-group diversity; it is an illustration batch, not a discovery sample or a scientific threshold. Unavailable photographs stay in the selection ledger with the next deterministic candidate shown. External category agreement is reported after the visual result, not used to select attractive examples.

Three naming statuses are mandatory: **uncharacterized**, **caption-supported candidate**, **photographically reviewed**. Promotion to the last requires a blinded review with pole/source/geodata labels hidden: two reviewers code visible evidence for the candidate phrase, excluded-only evidence, ambiguity and contradiction. A reviewed label requires positive high-versus-low visible-evidence contrasts in both reviewers' records with a paired 95% block interval above zero, no sign reversal on the middle band, and no reliance solely on excluded content; a disputed or underpowered contrast remains a candidate. This conventional confirmation rule supports the displayed photographic sample, not universal semantic validity. Start with the 20 per-band panel, show agreement and binomial/block uncertainty; expand only if it would resolve a disputed naming claim. No automatic adjective or numerical pass rate constitutes scientific truth. If reviewers or independent review are unavailable, finish the automated work and leave the name at candidate status. Claude must not claim it performed human validation. Preserve neutral axis IDs and families where a name is uncertain.

## 11. Corpus products, field locations and consumers

Fit the selected configuration on the full **training partition** stream, using selection data for the already frozen stopping rule, then evaluate once on untouched calibration/test partitions. Score **every supported corpus record**, including held-out records, with the frozen instrument. Report fit coverage and score coverage separately. A later full-data descriptive refit would be another generation; it must not inherit the current checkpoint's held-out performance claim. Do not quietly train through reserved tests just to say “full corpus.” Full-corpus native geometry/topology remains its existing separate apparatus.

Write view and capture visual scores; optional geographically informed view scores; place estimates; support and uncertainty status; patch/field loadings; scene rotations; residual/coverage curves; naming evidence and model/split/source hashes. Retain efficient on-demand patch scores, not a dense billion-token latent cache. Separate model-dependent estimates from observed-score maps.

Refresh the neighborhood/site atlas using the new visual-only axes. For each axis report extreme and median places using other independent captures as corroboration; also compute continuous cross-axis conditional distributions and shared/opposed extremes. Freeze quantile/location selections before viewing pictures, retain ties/missing-image substitutions, and show uncertainty and season/viewpoint disagreement. Historical panoramas identify places for new imagery/audio/LiDAR collection. They do not supply future physiological responses, nor guarantee future recaptured scores.

Regionalization and graph changes are subsequent **generation comparisons**, not automatic consequences of a new named axis list. Preserve the direct token-field kernel and accepted maps until such a comparison. All image parts, scenes and places remain linked by original identities.

## 12. Engineering acceptance and handoff

Extend the existing multilevel module; preserve prior outputs. Implement resumable stages:

```text
inventory → partitions → moments → benchmark → development_fit
→ select → production_fit → calibrate → final_test → freeze
→ corpus_score → place_estimates → local_extensions → characterize → report
```

Only numerical batch sizes, device assignment, shard sizes and implementation of mathematically equivalent solvers are Claude's choices. They must not change the estimand, input space, score rule, selection gates, scientific tests or naming status. A genuine infeasibility is reported with measured resource requirements and the exact uncompleted output, not silently replaced with pooled/binned geometry or a different method.

Run one small known-answer check for identity, half-float sparse values, sparse-vs-dense loss, retained-support normalization, token-order invariance with attached positions, masked-cell invariance, kernel whitening, capture mass, zero-geography inference and no target-group leakage. Check the field rotation preserves reconstructed observed values and full covariance. Reuse existing checks; do not rerun the historical mask campaign. GPU benchmark plus one numerical approximation check is sufficient before the integrated run.

The Matérn approximation check doubles landmarks at the selected length(s) with W/B frozen. Keep the smaller approximation only when the resulting validation prediction change is below one block standard error of G and no candidate promotion changes. Otherwise retain the larger and flag any remaining boundary. This is numerical accuracy evidence, not a test of landscape structure.

Use conda `baukultur_vpr`. Enter heavy jobs through `_gated_run.sh` and an explicit GPU ownership dependency; preserve Claude's Biel and other active jobs. Record actual service IDs, progress, throughput, peak memory, dependency and resume command. Do not label a prepared script a running fit. Resource scheduling does not change corpus inclusion or learned dimensionality.

**Completed when implemented:** the equations and selection rules above run on verified sparse inputs; the frozen winner/comparator have evaluation receipts; all supported corpus records can be scored resumably; the report distinguishes measured structure, inferred place variation, provisional language and unresolved residuals. This design is complete. The scientific model's success, useful rank and defensible names remain empirical results to be obtained, not conclusions implied by this specification.
