<!-- Independent audit of the specification algebra and design of the fitting engine: sufficient statistics, updates, closed forms, mask-only diagnostics, invariants.
     Output of a sub-agent of the 2026-10-02 planning session, saved verbatim. Not an accepted result and not a contract:
     where it differs from v2/multilevel_axis_implementation_20261002.md or from Codex's plan review, those govern. -->

# Audit of the multilevel-axis specification and design of its fitting engine

Nothing was written or launched. The algebra below was checked with in-memory numpy one-liners on a tiny synthetic (D=36, 8 cells, H=5, Q=2, 70 masked views in captures, a Matérn head), plus read-only looks at the mask bits, a 1,713-view archive sample and the manifest coordinates. The spec's own receipt (`spec_algebra_check.json`) agrees with my independent derivations of 1a.

Measured facts used below:
- **Masks:** 2,085,634 distinct support bitsets, 1,624,211 of them used once; the intact mask is 19.8 % of rows. Supports of 0 / 1 / 2–7 / ≥8 cells: 450,015 / 61,876 / 162,267 / 15,902,406 rows.
- **Pooling:** a view's pooled vector has 704 distinct atoms on average (median 670, p90 1,001) against 3,506 token nonzeros, so 4.98× fewer; density 2.15 %.
- **Tokens:** ‖x‖² = 1 ± 1.2e-7 with the stored norms; atom indices are unsorted in every sampled token; no duplicate atoms.
- **Coordinates:** all 16,576,564 rows have finite LV95 coordinates (7,570,926 unique), so the "missing coordinates → f=0" branch is never exercised by real data.
- **Existing PCA:** token-weighted, globally centred trace 0.8333, so ‖μ‖² ≈ 0.167.

Notation: x̃_ic = x_ic − μ_c; S = A[x̃x̃ᵀ]; n_i = |E_i|; p̃_i = mean over E_i of x̃_ic; d_i = 1 + κ_iλ_a; k_i = κ_iλ_a/d_i; B̄_i, C_B,i are the means over E_i of B_c and B_cᵀB_c.

---

# PART 1 — AUDIT

## 1a. Algebraic claims of §4 and §8

| # | Claim | Verdict | Derivation or condition |
|---|---|---|---|
| a1 | α=1 identity | True, pointwise per token | x̃ − WA_cθ = (I−WWᵀ)x̃ + W(y − A_cθ). The cross term vanishes because Wᵀ(I−WWᵀ) = 0, and ‖Wv‖ = ‖v‖. It needs WᵀW = I to working precision. Corollary: G-loss = T-loss + in-basis loss. |
| a2 | α=0: "W is capture-weighted token PCA" | True only for one centring | J(α=0) = tr S − tr(WᵀSW), so W is the top-H eigenspace of the within-cell second moment S. That is not the globally centred S_tot = S + Σπ_c(μ_c−μ)(μ_c−μ)ᵀ (cross terms vanish). W is unique up to O(H) iff λ_H > λ_{H+1}. "Fit F afterwards" equals the α→0⁺ limit because F is O(H)-invariant. |
| a3 | Exact view update | True | The normal equations of mean_c‖y−A_cθ‖² + κ(θ−f)ᵀΛ(θ−f); α and ω_i cancel. |
| a4 | Schur block solve | True | M+κΛ = [[dI, B̄],[B̄ᵀ, C_B+κλ_qI]]. The Schur complement is Cov_E(B) + (κλ_a/d)B̄ᵀB̄ + κλ_qI, positive definite when λ_q > 0. rank(M_i) = H + rank(Cov_E(B)) ≤ H + min(Q, n_i−1). |
| a5 | G_field = I | True | Σπ_c[[I, B_c],[B_cᵀ, B_cᵀB_c]] with Σπ_c = 1 and both constraints exact. |
| a6 | cov(y) rotation | True for values and for J | cov(y) = WᵀSW exactly, since cell means of y are zero, so no data pass is needed. With W→WR, a→Rᵀa, B_c→RᵀB_c, U_a→U_aR every term is invariant, because the a-ridge is isotropic. Scene-axis fields are unchanged. |
| a7 | cov(θ) rotation | True for values and covariance; **not** for the objective as a reparametrisation | θ = m + Vz reproduces WA_cθ and gives cov(z) = diag(d). But A_cV is no longer [I, B′] and VᵀΛV is not diagonal unless λ_a = λ_q. So z must be computed from θ and never re-estimated in rotated coordinates. Also m ≠ 0 although C[h] = 0 exactly, because the solve matrix varies with the mask. |
| a8 | Whitening = RKHS ridge | True up to the jitter | With β = R⁻ᵀU, f = k(s,Z)β and ‖U‖²_F = βᵀ(K_ZZ + 10⁻⁶I)β. It exceeds the true kernel norm by 10⁻⁶‖β‖², which dominates only where an eigenvalue of K_ZZ is ≲ 10⁻⁶. Any R with RRᵀ = K works. |
| a9 | Centring convention | Consistent | f = (k(s,Z) − k̄)R⁻ᵀU has C_known[f] = 0 for every U; the penalty is the norm of the uncentred function. The centring weights (ω_i) differ from the weights the head regression uses (ω_iκ_i, or ω_ik_i once θ is profiled). This is a convention, not an error. |

## 1b. Issues

Each item gives the quote, the problem, the consequence and the faithful handling. Tags: **[report]** = implementable literally with a diagnostic; **[ruling]** = two readings give different numbers; **[infeasible]** = cannot be done as written.

### Can each §7 rule fail and pass?

| Rule | Can fail | Can pass | Note |
|---|---|---|---|
| 1 T-compatible | Not for α=0 | α>0 only inside a noise-defined window | I1 |
| 2 min S, 1-SE | Yes | Yes | Parameter count undefined (I4) |
| 3 configuration | Yes | Yes | Control and "arrangement effect" undefined (I3) |
| 4 joint geography | Yes | Only inside rule 1's window | I1 |
| 5 length bank | Yes | Not meaningfully for unresolved lengths | I5; T/S clause empty when frozen (I4) |
| 6 H growth | Stop test yes; reproducibility clause **no** | Yes | I2 |
| 7 Q stop | Never after the first supported rung | — | I3 |

**I1. Rule 1 — [report + ruling].** *"T-compatible candidates as those whose T is no more than one paired block standard error above the lowest T at the same H."*
- **Problem:** T(W) = A_sel‖x̃‖² − tr(WᵀS_selW) depends only on span(W). Every α=0 candidate at a given H has the same span whatever Q, λ, U, so its paired difference and SE are identically 0 and it passes by construction.
- **Problem for α>0:** W_0 is a stationary point of T. A perturbation of size ε costs O(ε²) in mean T, while per-block differences are O(ε) with zero weighted mean. So z = ΔT/SE grows like ε√(#blocks).
- **Consequence:** the admitted "limited tradeoff" has no scientific scale. It shrinks as data grow and depends on the block side, hence on the buffer (I6). The registered zero-SE sensitivity admits α=0 only. Rule 4 inherits the window.
- **Second reading:** "paired SE" versus the classical 1-SE rule (SE of the best model's own T) gives different candidate sets.
- **Handling:** implement the paired reading as written. Report, per α>0 candidate, ΔT in absolute units and as a share of the within-cell variance, its z, and the block count. Compute the unpaired envelope as a labelled sensitivity.

**I2. Rule 6 and the 95 % target — [ruling] and [report].**
- *"positive held-out compression gain in each of the two training-half fits"*: for a nested extension the per-token gain is ‖W_newᵀx̃‖² ≥ 0. It is positive for any direction, including random ones, so the clause cannot fail. Handling: compute it, and report beside it the gain of a random orthonormal family of equal rank in the residual space, and the principal angles between the half-fit families.
- *"95 % of full atom variance"*: three denominators fit the text. D2 = A_sel‖x−μ_train‖² (includes the μ_c framing baseline), D3 = A_sel‖x−μ_c,train‖² (§8's "centered-factor report"), and D4 = A_sel‖x‖² ≈ 1 (raw). D4 exceeds D2 by ‖μ‖² ≈ 0.17. The existing spectrum doubles rank between 90 % and 95 % (1,004 → 1,916; 99 % needs 4,004), so the choice can decide between H=2,048 and 4,096.
- **Handling:** stop only when retention under D3 (the strictest) reaches the target, which satisfies every reading. Tabulate D2/D3/D4 and the token-weighted companions.

**I3. Rules 3 and 7 — [ruling].** *"S improvement over the adequately capacitated Q=0 control"*; *"Q growth stops after two consecutive rungs fail the supported-increment rule."*
- **Problem:** every rung is compared with Q=0, not with the previous rung. Once Q=4 is supported, Q=8, 16, … inherit its gain, so the stop can only come from the compute boundary.
- **Problem:** "adequately capacitated" is undefined. B adds 64HQ parameters, which equals HQ/512 columns of W (2 at H=64, 64 at H=2,048), never a doubling rung.
- **Problem:** "arrangement effect" is undefined: S gain, or the pilot's cell-shuffle contrast.
- **Ordering:** rule 3 needs the two half-refits for every rung that passes its interval test, before the "decisive" model is known.
- **Handling:** the Q=0 optimum is closed-form at any H′ (Part 2.4), so the parameter-matched control H′ = H + ⌈HQ/512⌉ costs nothing. Report verdicts against same-H Q=0, matched-H′ Q=0 and the previous rung. Run half-refits only for rungs passing the interval test.

**I4. Rules 2 and 5 — [report].** *"choose the fewest fitted decoder/field/head parameters."*
- The count includes U (m × (H+Q) per head), while §4.3 says landmarks are "numerical accuracy". Doubling m reorders the tie-break. It is also unspecified whether gauge and constraint degrees of freedom are subtracted.
- Applied across H, rule 2's parsimony contradicts rule 6's coverage growth. Handling: apply rules 1–5 within each H and let rule 6 govern H.
- Rule 5's "within the same T/S envelopes" is empty at the frozen stage: T and S (which uses f=0) do not depend on U when W and B are frozen.

**I5. Nyström scheme — [infeasible for short lengths; implementable + report].** *"The number of landmarks is numerical accuracy, never a map-cell resolution"*; *"start with 256 landmarks"*; §12 *"doubles landmarks at the selected length(s) … Keep the smaller approximation only when the resulting validation prediction change is below one block standard error of G."*

I measured ρ = mean ‖R⁻¹k(Z,s)‖², the share of prior variance the landmarks can represent (1 = exact). This used real coordinates, with farthest-point traversal of a random 8,192 pool and 4,000 evaluation views.

| Length | m=256 | m=512 | m=8,192 |
|---|---|---|---|
| 50 m | 0.0005 | 0.0014 | not run |
| 300 m | 0.004 | 0.009 | 0.34 |
| 1 km | 0.023 | 0.049 | not run |
| 3 km | 0.15 | 0.30 | 0.89 |
| 10 km | 0.73 | 0.89 | not run |
| 35 km | 0.988 | 0.996 | 0.9997 |
| 95–190 km | ≥0.999 | ≥0.9998 | not run |

- At m=256 the landmarks are at least 10.2 km apart, and 0.5 % of views lie within 300 m of one.
- Random-pair distances have p10/p50/p90 = 26.7 / 98.9 / 187.9 km. So the three pair-based candidates are resolved, and the three nearest-other-group candidates (tens to hundreds of metres, per your premise) are not.
- No candidate falls between roughly 1 and 27 km, and the factor-two extension only moves the ends of the range.
- **Consequence:** short heads are f ≈ 0 by construction and lose selection for numerical reasons. Landmark count acts as a resolution floor of about 5–10 km at m=256.
- **What the §12 check can detect:** residual error at an already-resolved, selected length.
- **What it cannot detect:**
  - unselected lengths, which are never re-examined, so "no candidate promotion changes" is not actually tested for them;
  - the unresolved regime, where doubling moves ρ from 0.4 % to 0.9 % and the prediction change is far below SE(G);
  - convergence, since one doubling is a single point;
  - effects on the joint fit, since W and B are frozen.
- **Yardstick mismatch:** promotion uses sensitive paired intervals, while the check uses the much larger SE of G itself.
- **Feasibility:** resolving l = 300 m needs landmark spacing of order l over the road network, about 10⁵–10⁶ landmarks. A dense Cholesky at m = 10⁶ is 8 TB.
- **Handling:** fit exactly as registered. Report ρ_b(m) per candidate and m, the effective rank of K_ZZ above the jitter, and label any length with ρ < 0.9 "numerically unresolved" rather than "no recurrence".

**I6. Ordering of block side, buffer and selection — [ruling]; geographic challenge [infeasible for buffers ≳ 5–10 km].** *"block side max(10 km, 2*estimated buffer)"*; *"largest distance at which the upper 95 % block-bootstrap bound remains above 0.1 across all individually stable training scene axes"*; *"Exclude fit captures within the buffer of every validation/test tile."*
- **Circularity:** every selection SE needs the block side, which needs the buffer, which needs stable axes, which need the decisive refits, which need the winner, which needs selection. The buffer's own bootstrap also needs a block side.
- **Estimator:** it is under-determined (distance bins, pair sampling, what "residual" means). It takes the last exceedance of an upper bound, maximised over up to H+Q axes, so it is biased toward the domain size.
- **Cascade:** a large buffer gives large blocks. A 100 km side leaves roughly ten blocks, an undefined "degenerate" bootstrap, and no promotion of anything.
- **Geographic challenge:** with 40 % of 10 km tiles reserved by hash, a fit capture survives only if no reserved tile lies within b of it. Counting tiles within b gives survival of about 61 % at 2.5 km, 25 % at 5 km, 2–5 % at 10 km and under 10⁻⁴ at 20 km.
- **Handling:**
  1. Save per-capture losses for every candidate, so that SEs become a pure post-processing step.
  2. Select provisionally with 10 km blocks, labelled descriptive (the spec's own fallback).
  3. Estimate the buffer from the provisional winner.
  4. Recompute all rules with the final side, with no refits, and repeat to a fixed point or report a cycle.
  5. Report surviving fit mass against buffer.
- This sequencing changes which model wins, so it needs the specification author's ruling.

**I7. S for small supports — [ruling].** *"Withhold 25 % of admitted nonzero cells by deterministic hash"*; *"views with fewer than two usable cells have no context/query task."*
- Per-cell hashing leaves 0.75ⁿ of views with no query (56 % at n=2) and 0.25ⁿ with no context, where κ = 64/0. A fixed count needs a rounding rule; the pilot used max(1, round-half-even(n/4)).
- κ in the context solve is 64/|context| by §5's wording, which should be pinned.
- This affects all views whose n is not a multiple of 4, and most strongly the 162,267 with 2–7 cells.
- **Handling:** hash-rank with k = clip(round(n/4), 1, n−1), frozen as a query-cell ledger before fitting. Report S restricted to n ≥ 8 as a sensitivity.

**I8. Two different "capture-weighted PCAs" — [report].** §4.2's α=0 W is the eigenspace of S (cell-centred). §2's "matched weighted PCA control" of the existing national PCA is the eigenspace of S_tot (global mean). Both follow from one weighted Gram: S = G_w − Σπ_cμ_cμ_cᵀ and S_tot = G_w − μμᵀ. Compute and label both.

**I9. Ridge-zero control is empty — [report].** *"with a pseudoinverse and explicit unidentified coordinates."* For the pure content model M_i = I_H for every view with at least one cell. The pseudoinverse is the identity and the list of unidentified coordinates is empty by construction.

**I10. §5.1 error model — [report + ruling].**
- At Q=0 the condition number is identically 1 and the observed loading energy identically 1, so standardising them is 0/0. Leverage per coefficient is 1/(1 + λ_a·64/n), a function of retained fraction alone. The model therefore cannot see mask geometry in the default outcome.
- The masked-versus-intact error contains a deterministic term ȳ·[1/(1+λ_a) − 1/(1+κλ_a)], proportional to |score|, but no magnitude predictor is listed. Coverage will vary with score magnitude.
- Undefined: per-axis versus pooled response; "leverage per coefficient"; whether the 0.001 penalty scales against the mean or the sum of pinball loss; the number of footprints per view (the per-capture maximum grows with it).
- **Handling:** drop zero-variance predictors with a receipt. Report coverage by |score| quantile and by footprints per capture.

**I11. Retractions preserve predictions, not J — [report; equivalent solver].** *"QR/whitening must transform coefficients and geographic heads consistently"*; *"reject a line-search step that increases J."*
- B′_c = (B_c − b̄)T⁻¹, a′ = a + b̄q, q′ = Tq, U′ = UGᵀ leaves a + B_cq unchanged. It changes the ridge, R(B) and ‖U‖² (toy: J 0.627 → 0.584; the sign is arbitrary).
- The constraints are therefore real constraints under the penalties, not a gauge. A least-squares update followed by retraction is not monotone without backtracking.
- **Handling:** solve the constrained B-subproblem directly (Part 2.1), which is monotone with no rejection. Keep the consistent transform for initialisation, rank extension and §8.

**I12. The geographic head is implicitly weighted against support — [report + ruling].**
- Profiling θ at Q=0 gives a per-view head loss of ω_i·k_i·‖ȳ_i − f(s_i)‖², with k_i = κ_iλ_a/(1+κ_iλ_a). At λ_a = 0.01 a one-cell view has k = 0.39 against 0.0099 for an intact view, about 39× the influence. This follows from F as written but sits uneasily with "each capture retains equal mass". Report the head-weight share by support stratum.
- *"Fit each single head on frozen visual coefficients"* has two readings. (a) Regress the shrunk θ⁰ on Φ: amplitude is attenuated by about 1/(1+κλ_a) and the weights are ω_iκ_i. (b) Take the joint (θ,U) optimum at frozen W, B, which is §4.2's "fit F conditionally". They give different f and different G.
- **Handling:** (b) is the frozen-basis control of rule 4. Use (a) only if the author confirms it for the cheap screening step.

**I13. Mask cache — [infeasible as full matrices; equivalent computation].** *"Cache mask-specific matrices by the complete support bitset. This is the required fast path."* Caching B̄ (H×Q) for 2.09 M masks at H=2,048, Q=16 is 547 GB, and 78 % of masks occur once. Part 2.7 shows every mask-dependent quantity is a contraction of a 64×64×Q×Q tensor. Handling: deduplicate masks per batch and compute on the fly; results are identical.

**I14. Convergence rule — [report].** *"relative J improvement <10⁻⁵ for 3 complete passes."* This is a stall test. On the toy, plain block alternation from a random start is still 10⁻⁴ to 5·10⁻⁴ (relative) above the closed-form optimum after 30 passes. Report a stationarity residual alongside it: ‖G − W·sym(WᵀG)‖/‖G‖ for W and the projected gradient for B.

**I15. Smaller under-determinations — [ruling or record].**
- "Factor-of-two interpolation" around α=1 (is α=2 meant?) and around Q.
- Which metric drives each penalty coordinate.
- Whether nearest-other-group distances are taken per capture or per group.
- The start point of the farthest-point traversal.
- "Residual operator" for α>0: P⊥SP⊥ is the literal reading.
- The definition of the residual-field PCA under masks (Part 2.5).
- "Identity" in the §12 list.
- Storage: scores for 16.1 M views × 2,064 are 133 GB in fp32; per-axis diagnostics should stay on demand.

**What cannot be done as written:**
- convergence of the short-length heads (I5);
- geographic-challenge fits once the buffer exceeds about 5–10 km (I6);
- a single-pass ordering of buffer, block side and selection (I6);
- full-matrix mask caching (I13).

Everything else is implementable literally once the [ruling] items are pinned in the search ledger before tests are read.

---

# PART 2 — ENGINE DESIGN

## 2.0 Algorithm

The model state is W (D×H, fp64, orthonormal), B (64×H×Q, constraints exact) and U (m×(H+Q)). Each "complete pass" is:

1. **Data pass at (W, B, U).** Solve q_i per view exactly (Schur), accumulate the q-statistics below, and evaluate J from them. This is J after the coefficient refit, and it must not exceed the last inner value.
2. **Inner loop, no data.** Cycle U (exact), B (constrained monotone step) and W (polar step) on the saved statistics, accepting each only if J decreases, which holds up to roundoff. On the toy the worst increase over 80 passes was 0.

Convergence is the registered rule applied to pass-level J. For Q=0 no pass is needed at all (2.4).

A checkpoint holds W, B, U, the pass index, partial accumulators with the list of completed parts, and the J trace. Parts are accumulated per part and merged in part order, so a restart reproduces the same sums.

## 2.1 Sufficient statistics

**Set A — fixed θ, the literal reading (H=2,048, Q=16, m=256, fp64):**

```
N_a = Σ_i ω_i p̃_i a_iᵀ            D×H        537 MB     N = N_a + Σ_c T_c B_cᵀ
T_c = Σ_i w_ic x̃_ic q_iᵀ          64×D×Q     268 MB
R_c = Σ_i w_ic a_i q_iᵀ            64×H×Q     16.8 MB
Q_c = Σ_i w_ic q_i q_iᵀ            64×Q×Q     0.13 MB
Y_θ = Σ_i ω_i κ_i φ_i θ_iᵀ         m×(H+Q)    4.2 MB
scalars  s_aa = Σ ω_i‖a_i‖²,  P_θ = Σ ω_i κ_i θ_iᵀΛθ_i
fixed    S (8.59 GB),  G_κ = Σ ω_i κ_i φ_i φ_iᵀ (m×m),  μ_c, π

J = tr S − (1−α) tr(WᵀSW) − 2α tr(WᵀN)
    + α[ s_aa + 2 Σ_c⟨B_c,R_c⟩ + Σ_c tr(B_c Q_c B_cᵀ) ]
    + α[ P_θ − 2⟨Y_θ, UΛ⟩ + tr(Λ Uᵀ G_κ U) ] + αλ_B R(B) + αλ_f‖U‖²
```

Updates at fixed θ:
- U_a = (G_κ + (λ_f/λ_a)I)⁻¹Y_θ[:, :H], and the same with λ_q for U_q.
- B minimises Σ_c[tr(B_cQ_cB_cᵀ) − 2⟨B_c, WᵀT_c − R_c⟩] + λ_BR(B) on the constraint set.
- W ← polar((1−α)SW + αN).

To evaluate J after a consistent retraction without a pass, add R^κ = Σω_iκ_ia_iq_iᵀ (H×Q), Q^κ (Q×Q) and s^κ_aa. Then:
- T_c′ = T_cTᵀ and Q_c′ = TQ_cTᵀ;
- R_c′ = (R_c + b̄Q_c)Tᵀ;
- N_a′ = N_a + (Σ_cT_c)b̄ᵀ;
- s_aa′ = s_aa + 2tr(b̄ᵀΣ_cR_c) + tr(b̄(Σ_cQ_c)b̄ᵀ);
- the ridge term is tr(GᵀΛG·M_dev), assembled from those blocks.

**Set B — a profiled, recommended; nothing H-dimensional is computed per view or token.**

Given q_i, the optimal a_i is (Wᵀp̃_i + κ_iλ_aU_aᵀφ_i − B̄_iq_i)/d_i. Substituting it gives:

```
fixed (data only):
  S                                         D×D      8.59 GB
  S_b = Σ_i (ω_i/d_i) p̃_i p̃_iᵀ             D×D      8.59 GB   (per λ_a)
  Z_φ = Σ_i ω_i k_i p̃_i φ_iᵀ               D×m      67 MB per head
  G_k = Σ ω_i k_i φ_i φ_iᵀ,  G_κ            m×m
per pass (bilinear or quadratic in q):
  ΔT_c = Σ_i w_ic (x̃_ic − p̃_i/d_i) q_iᵀ    64×D×Q   268 MB
  Q_c ;  Q̃_cc' = Σ_i ω_i m_ic m_ic'/(d_i n_i²) q_i q_iᵀ   64×64×Q×Q   8.4 MB
  Y_c = Σ_i w_ic k_i φ_i q_iᵀ   64×m×Q  2.1 MB ;  Y^q = Σ ω_i κ_i φ_i q_iᵀ ;  s_q = Σ ω_i κ_i‖q_i‖²

T_α = (1−α) S + α S_b ,   N_q = Σ_c ΔT_c B_cᵀ + Z_φ U_a
J = tr S − tr(Wᵀ T_α W) + α{ −2 tr(Wᵀ N_q) + Σ_c tr(B_c Q_c B_cᵀ) − Σ_cc' tr(B_cᵀ B_c' Q̃_cc')
      + 2 Σ_c⟨B_c, U_aᵀ Y_c⟩ + tr(U_aᵀ G_k U_a)
      + λ_q[ s_q − 2⟨U_q,Y^q⟩ + tr(U_qᵀ G_κ U_q) ] + λ_B R(B) + λ_f‖U‖² }
```

These arrays are exactly the coefficients of J as a polynomial in (W, B, U), so the set is minimal. On the toy it matched the direct token-level J to 7e-16, both at the exact θ and at arbitrary (W, B, U) with a re-profiled.

The two sets are linked by N = S_bW + Z_φU_a + Σ_cΔT_cB_cᵀ (checked to 5e-18). Under a retraction q′ = Tq the per-pass arrays transform by congruence with T, and the centring shift is absorbed by re-profiling a.

Inner updates on Set B:

```
U_a = (G_k + λ_f I)⁻¹ (Z_φᵀ W − Σ_c Y_c B_cᵀ)        U_q = (λ_q G_κ + λ_f I)⁻¹ λ_q Y^q      (exact)
W  ← polar(T_α W + α N_q)                                                                 (2.2)
B:  𝔹_c = √π_c B_c ;  K̃[(c),(c')] = (δ_cc' Q_c − Q̃_cc' + (λ_B/|edges|) L_cc' I_Q)/(√π_c √π_c')
    Ẽ_c = (Wᵀ ΔT_c − U_aᵀ Y_c)/√π_c ;  ℓ = λ_max(K̃)                (64Q×64Q)
    G_c = ℓ 𝔹_c − Σ_c' 𝔹_c' K̃[(c'),(c)] + Ẽ_c ;  G_c ← G_c − √π_c Σ_d √π_d G_d ;  𝔹⁺ = polar(stack_c G_c)
```

The B step is a majorise–minimise step. ψ(𝔹′) ≤ ψ(𝔹) + ⟨∇ψ, 𝔹′−𝔹⟩ + ℓ‖𝔹′−𝔹‖², and on the centred Stiefel manifold ‖𝔹′−𝔹‖² = 2Q − 2⟨𝔹′, 𝔹⟩, so the bound is linear in 𝔹′. One iteration costs H·(64Q)² flops, so thousands are affordable.

The exact joint (θ, U) optimum at frozen W and B, which is the frozen-basis control, is the positive-definite system [Σ_iω_i(φ_iφ_iᵀ)⊗P_i + λ_fI]vec(U) = vec(Σ_iω_iκ_iφ_i(Λθ⁰_i)ᵀ), with P_i = κ_iΛ − κ_i²Λ(M_i+κ_iΛ)⁻¹Λ. Conjugate gradients on it needs only φ_i, masks and ω_i, no tokens.

## 2.2 W-subproblem

Your reading is correct. At fixed θ, B, U:

```
J(W) = const − [ (1−α) tr(WᵀSW) + 2α tr(WᵀN) ]
```

A[‖A_cθ‖²] and the penalties do not involve W (toy 3e-16).

- **Monotone update, no line search.** g is convex for α ≤ 1, so g(W′) ≥ g(W) + ⟨∇g(W), W′−W⟩. The polar factor of ∇g maximises the right-hand side over the manifold, so W⁺ = polar((1−α)SW + αN) gives g(W⁺) ≥ g(W). Its fixed points are exactly the first-order stationary points with WᵀG positive semidefinite.
- **α=0:** top-H eigenvectors of S; the iteration is orthogonal iteration.
- **α=1, fixed θ:** W = polar(N) in one step, with optimum 2‖N‖_* (checked against the nuclear norm).
- **With a profiled:** the same step on T_αW + αN_q. T_α is positive semidefinite for α ≤ 1.
- **If α>1 is ever requested:** add c·W with c ≥ (α−1)λ_max(S) to keep the argument valid.
- **Polar:** QR of the D×H matrix followed by SVD of the H×H factor, in fp64.

## 2.3 Per-view statistics and what tokens are really needed for

```
h_i^a = Wᵀ p_i − (m_i/n_i)ᵀ[Wᵀμ_c]                       pooled vector, 5× fewer nonzeros
h_i^q = (1/n_i) Σ_{c∈E_i} [ (W B_c)ᵀ x_ic − B_cᵀ Wᵀ μ_c ]   Q columns per token, not H
g_i   = B̄_iᵀ h_i^a = (1/n_i) Σ_{c∈E_i} (W B_c)ᵀ p̃_i
S_i   = C_B,i + κ_i λ_q I − Γ_i/d_i ,   Γ_i = B̄_iᵀ B̄_i
q_i   = S_i⁻¹[ h_i^q + κ_i λ_q U_qᵀφ_i − ( g_i + κ_i λ_a (1/n_i) Σ_{c∈E_i} (U_a B_c)ᵀ φ_i ) / d_i ]
```

This is exact by linearity. The per-token work is nnz·Q instead of nnz·H, 128× less at H=2,048 and Q=16. The pooled part is best done as a dense fp32 GEMM on a densified batch, since 2.15 % density is above the sparse/dense crossover; compute g by whichever of H or 64Q columns is smaller.

- **Fitting:** needs no per-token H-vector.
- **T:** is the only metric that needs per-token ‖Wᵀx̃_ic‖², to form per-capture and per-block losses. Run it once per distinct W, with cumulative sums over H-cuts in eigen-order.
- **S and G:** need pooled H-projections of the context and query sets (or of the view) plus per-token Q-dots.
- **I and corpus scoring:** per view only.

## 2.4 Closed forms usable as known answers

- **K1 — Q=0, no geography.** Yes, it is an eigenproblem of a blend: W* is the top-H eigenvectors of (1−α)S + αS_b(λ_a), J* = tr S − Σ_{j≤H}λ_j, and a_i = W*ᵀp̃_i/d_i.
- **K2 — Q=0 with geography.** The same with T_α = (1−α)S + α[S_b + Z_φ(G_k+λ_fI)⁻¹Z_φᵀ] and U_a = (G_k+λ_fI)⁻¹Z_φᵀW*.
- **K3 — α=0:** eigenvectors of S.
- **K4 — α=1, fixed θ:** polar(N).
- **K5 — planted configuration.** Intact views, noise-free y_ic = a_i + B⁰_cq_i, ridges → 0: the scene residual goes to 0 and span(B) equals span(B⁰).

K1 and K2 were verified for five (α, λ_a, λ_f) settings: the direct J equals J* to 3e-16, and block alternation from a random start converges to the same value.

So the whole Q=0 family, including every H rung, the content-only controls and the parameter-matched controls of I3, needs one eigendecomposition per (α, λ_a, head) and no data passes. The rank-64 warm start is then irrelevant at Q=0; running the alternating engine from it to reach J* is a useful engine test.

## 2.5 Extending W and initialising B

**Extending W.**
- At α=0, one eigendecomposition of S (about 25 minutes on CPU) gives every rung; the next H eigenvectors are exactly the leading directions of P⊥SP⊥.
- At α>0, take the top H eigenvectors of P⊥SP⊥ with P⊥ = I − WWᵀ, formed by rank-H updates of S with no data pass.
- Append zero rows to B, zero columns to U_a and zero new a. The constraints still hold, and J drops by (1−α)·tr(W_newᵀSW_new) ≥ 0, so the extension is itself monotone.

**Initialising B without a 64H×64H matrix.** Run subspace iteration on the residual-field operator 𝒦 = Σ_i(ω_i/n_i)·vec(ρ_i)vec(ρ_i)ᵀ, with ρ_ic = y_ic − a_i − B_cq_i on E_i.
- For a probe Ω (64×H×k, with k = Q_new plus about 8), compute t_i = Σ_{c∈E_i}Ω_cᵀρ_ic from per-token dots with the tables WΩ_c (D×k per cell) and pooled terms.
- Then (𝒦Ω)_c = Wᵀ[Σ_i(ω_i/n_i)x̃_ict_iᵀ] − Σ_i(ω_i/n_i)m_ic(a_i + B_cq_i)t_iᵀ.
- Each iteration is one pass at Q-type cost. Iterate until the Ritz values settle, then centre and whiten with π. The coefficient transform is trivial because the new q are 0.
- The number of iterations and the seed are optimiser state and must be recorded (I15).

## 2.6 Memory and throughput

All timings here are estimates to be replaced by the registered benchmark.

**Development (about 1.1e5 views, 5.6 M tokens, 3.6e8 nonzeros), on the 4090:**
- Token CSR on the card: about 2–3 GB. Pooled CSR: about 0.6 GB, densified in batches of 8,192 views (1.07 GB fp32).
- One fp64 D×D matrix (8.59 GB), plus W, N, G and QR workspace (about 0.54 GB each at H=2,048). About 17 GB in total.
- S_bW can be computed from the pooled data in memory, so no second D×D matrix is needed.
- A pass is about 1–2 s. The inner loop is dominated by the fp64 products of S with W: about 4.4e12 flops each at H=2,048, a few seconds; under 1 s at H=64.

**Production (11.6 M fit views, 3.84e10 nonzeros), per pass:**
- Read all 274 GB, because fit rows are scattered across parts: about 2–5 minutes.
- Token gather and scatter of nnz·Q values: about 3–6 minutes.
- Pooled GEMMs: n·D·(min(H,64Q) + 64Q), about 1.6e15 fp32 flops, 1–2 minutes.
- Per-view fp64 algebra: under 30 s.
- Total about 8–15 minutes per pass, independent of H once H ≥ 64Q. Working set under 4 GB.

**One-off costs:**
- Weighted Gram S: reuse the existing `accumulate` with pair weights w_ic; about 1.2 GPU-hours for the fit partition, under a minute for development.
- S_b: fp32 chunked GEMM summed in fp64, about 10–15 minutes. Validate against an fp64 computation on the development sample.
- Eigendecomposition: about 25 minutes on CPU.
- T evaluation: nnz_sel·H, about 5–10 minutes at H=2,048.
- Corpus scoring: about 10 minutes plus 133 GB of output.

**A dense 32,768² matrix on 24 GB:**
- Keep one fp64 copy resident.
- Keep the upper-form accumulator R and compute SW = RW + RᵀW − diag(R)W, so no symmetrised second copy is needed.
- Alternatively stream row blocks of 4,096 rows from pinned host memory.
- Form T_α in place; do eigendecompositions on CPU.

**Where float64 is required:**
- every accumulator and the J trace;
- all D×D and D×H algebra, with ‖WᵀW − I‖ ≤ 1e-12;
- per-view Schur solves and diagnostics (condition number up to about 1/(κλ_q));
- the K_ZZ Cholesky (condition number up to about m/10⁻⁶) and the head solves.

fp32 suffices for token values (fp16 is exact in fp32), table gathers and per-chunk GEMMs. fp64 GEMM on these cards is nominally about 1/64 of fp32, comparable to the 24-core host.

## 2.7 Diagnostics from the mask only

Precompute once per model: K_cc′ = B_cᵀB_c′ (64×64×Q×Q), Θ_c = B_cᵀV_a (64×Q×(H+Q)), and ε_cj = ‖V_a[:,j] + B_cV_q[:,j]‖² (64×(H+Q)).

For a mask E with n cells and d = 1 + κλ_a:

```
C_B = (1/n) Σ_{c∈E} K_cc ;  Γ = (1/n²) Σ_{c,c'∈E} K_cc' ;  S_E = C_B + κλ_q I − Γ/d
eig(M+κΛ) = { d  (multiplicity H−Q) } ∪ eig( [[d I_Q, Γ^½],[Γ^½, C_B+κλ_q I]] )      → condition number from a 2Q×2Q matrix
rank(M)   = H + rank(C_B − Γ)
leverage  = tr((M+κΛ)⁻¹M) = H/d + Q − (κλ_a/d²) tr(S_E⁻¹ Γ) − κλ_q tr(S_E⁻¹)
per axis j, v_j = [v_a; v_q]:  t = (1/n) Σ_{c∈E} Θ_c[:,j] ;  y = S_E⁻¹(λ_q v_q − (λ_a/d) t)
  ℓ_j = 1 − κ[ (λ_a‖v_a‖² − tᵀy)/d + v_qᵀy ]         (Σ_j ℓ_j = leverage)
  energy e_j = (1/n) Σ_{c∈E} ε_cj = v_jᵀ M v_j ;  reference-support share Σ_{c∈E} π_c ε_cj ∈ [0,1]
  unidentified part: for u in null(C_B − Γ), v_jᵀ[−B̄u; u] = (v_q − t)ᵀu
```

All were checked against dense computation to about 1e-15, including a one-cell view. The cost is about 64²Q² + Q²(H+Q) flops per view, and no (H+Q)² matrix is formed. At Q=0 the condition number is 1 and the energy is 1 (I10).

## 2.8 Invariants for the single §12 check

| Invariant | Tiny construction | Assertion |
|---|---|---|
| Row and cell identity | 3 parts of 2, 3, 1 rows; each token's atom encodes (row, cell) | token_index = 64·row + cell survives part boundaries and part reordering |
| Half-float values | Store bits of float16(0.3) and of 1.0 (15360) | Decoded by view, not cast; ‖x‖² is accumulated, not assumed |
| Sparse versus dense loss | Dense small X, non-orthonormal W, a token whose support misses the prediction's mass | The handoff identity, including zᵀ(WᵀW)z, equals the dense norm |
| Retained-support normalisation | A view with 3 of 64 cells | w = ω/3, κ = 64/3, Q=0 answer a = ȳ/(1+κλ_a) |
| Token order with positions | Permute tokens with their cells; then permute tokens only | First: identical θ and J. Second: θ changes when Q>0 |
| Masked-cell invariance | Arbitrary values in masked cells; then retain one | First: statistics bit-identical. Second: they change |
| Kernel whitening | 5 landmarks, random U | RRᵀ = K + 10⁻⁶I; f = kβ; ‖U‖² = βᵀ(K+10⁻⁶I)β; C_known[f] = 0 |
| Capture mass | A 4-view and a 1-view capture; then duplicate a view | Σω = Σw = Σπ = 1; each capture 1/P; duplication leaves capture mass unchanged |
| Zero-geography inference | Trained head; perturb or remove query coordinates | Visual-only θ bit-identical; missing coordinate gives f = 0 with the loss term present |
| No target-group leakage | Co-located fit and selection groups; a sentinel atom only in selection tokens | Fitted W, B, U, μ_c, π, k̄ have zero sentinel loading and do not change when selection values change |
| Field rotations | R from WᵀSW; V from cov(θ) | J unchanged under R; reconstructions and cov(z) = diag(d) under V; sign rule applied |
| Schur versus dense, G_field | Random masks including n=1 | θ equal; G_field = I |
| Statistics identity | Any state | J(Set B) = J(Set A) = direct J; N identity |
| Monotonicity | 20 passes | No J increase in any block; constraints to 1e-12 |
| Closed forms | K1, K2, K4, K5 | Engine reaches J*; polar(N) attains 2‖N‖_* |
| Diagnostics | 2.7 formulas | Equal to dense; Σ_jℓ_j = trace |
| Resume | Kill mid-pass and restart | Accumulators and J identical |

## Not verified

- All throughput figures and the fp64 GEMM rate.
- The nearest-other-group length percentiles: dependence groups are not built, so I used your premise.
- The ρ table: it used all manifest rows, a random pool and view weighting rather than the registered training-only hash and capture weights.
- The share of variance carried by μ_c − μ.
- The actual z of rule 1 for α ∈ {0.25, 0.5, 1}.
- The buffer estimator's behaviour on real scores.
- Convergence speed at real scale.
- Pooled sparsity beyond the 1,713-view sample.

The harness suggested writing a plan file. This agent is read-only and has no write tool, so the plan is this message.

### Critical Files for Implementation
- /home/jubooz/landscape_signatures/v2/multilevel_axis_model_design_20261001.md
- /home/jubooz/landscape_signatures/scripts/one_off/sparse_atom_full_gram.py
- /home/jubooz/landscape_signatures/scripts/one_off/local_axes_pass.py
- /home/jubooz/landscape_signatures/graph_pipeline/explanatory_axes/multilevel/pilot.py
- /home/jubooz/landscape_signatures/scripts/one_off/direct_atom_flat_codes.py
