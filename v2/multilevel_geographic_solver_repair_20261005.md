# Geographic-head solver repair — 2026-10-05

Status: Codex's implementation specification for Claude; not an implemented or certified repair. Geography remains paused. The October 2 scientific amendment governs. This note implements its existing permission for an equivalent small dense solve (§1.2), without changing the objective, population, features, ridge grid, rank selection or confirmation gates.

## Decision and diagnosis

Use a float64 direct solve for the small **reduced L system at fixed D**. Preserve the current `1e-10` relative-residual target for this repair. Do not delete weak ridges, add unregistered regularization, accept stagnation as convergence, or lower scientific capacities to make the chain run.

The reported stalled system has 1,024 reduced unknowns. Its dense matrix occupies 8 MiB, although assembling it over the corpus has a real cost. The existing `geo_heads.solve_dense()` instead builds the unrestricted `m*(H+Q)` system: it is not the production replacement. Both L calls in `fit_rank()` and `RankProblem.solve_L()` must dispatch through the repaired reduced solver, including the final L refresh after changing D. Preliminary and formal geography must use the same implementation.

The plateau does not prove that the system is nearly singular or that `1e-10` is unattainable. CG's n-iteration bound assumes exact arithmetic; its Euclidean residual need not decrease monotonically. The present code reports a recursively updated residual, not a fresh residual at completion. Measure the actual system before diagnosing the cause. A direct solve is numerical too, not exact arithmetic.

## Exact system and reusable sufficient statistics

Use the existing centered, whitened feature coordinates `phi_ib`, unchanged footprint matrices `M_i`, and data weights `g_i = omega_i * delta_i`. At fixed orthonormal `D_b`, `U_b = L_b D_b^T`. Flatten L by `(head b, feature j, rank coordinate a)`:

```
A[(b,j,a),(e,k,d)] = sum_i g_i phi_ibj phi_iek (D_b^T M_i D_e)[a,d]
                     + lambda_f * identity[(b,j,a),(e,k,d)]
rhs[(b,j,a)]        = sum_i g_i phi_ibj (D_b^T h_i)[a]
```

Include cross-head and cross-window blocks. Do not solve overlapping heads independently. With nonnegative data weights, positive ridge and the registered footprint algebra, A is mathematically positive definite.

Avoid assembling A by 1,024 separate corpus-wide operator calls. For bounded small feature sets, concatenate the features and accumulate, in float64, the exact statistics

```
G_c = sum_i g_i cells_ic phi_i phi_i^T,  c = 0,...,63
C   = sum_i g_i phi_i h_i^T
```

Here `cells_ic` is the normalized footprint already carried by the cache, including its capture-level averaging. Since `M_i = sum_c cells_ic A_c^T A_c`, contract each `(b,e)` feature block of `G_c` with `D_b^T A_c^T A_c D_e` to obtain the reduced normal matrix. Project C into D for the RHS. Equivalent contraction through `RankProblem.N0` and `KD` is allowed: for that route also accumulate `G_0 = sum_i g_i phi_i phi_i^T` directly, rather than assuming stored footprint weights sum to exactly one in floating point. These statistics are independent of D and ridge and can be reused across alternating cycles and ridge fits at the same features, W/B and training cache. They must be recomputed or rebound when those inputs change. Do not construct an N-by-N identity to materialize features; obtain the actual feature rows through the existing whitening/centering transforms.

Choose the dense route using a logged memory and work estimate: reduced matrix, factorization workspace, 64 feature Grams, C and temporary chunks. This is an engineering routing decision, not a maximum geographic rank or number of eligible features. Large local systems retain the matrix-free path. No corpus N-by-N matrix or unbounded local feature Gram is permitted.

## Accuracy and failure behavior

1. Check finite values and symmetry before factorization. Solve by float64 Cholesky; equivalent diagonal equilibration and bounded iterative refinement are allowed. Do not silently increase ridge, add jitter, clip eigenvalues or substitute a truncated pseudoinverse. Existing registered Nyström jitter remains unchanged.
2. Evaluate `||rhs - RankProblem.operator(L, lambda_f)|| / ||rhs||` freshly, using both the existing streamed operator and independently recomputed `RankProblem.rhs()` on the same fixed D, before declaring a solve converged. Retain the `1e-10` target, handling an exactly zero RHS explicitly. Dense-system residual alone is insufficient to catch an assembly error. Apply the same true-residual check to CG and cached solutions.
3. Record factorization status, symmetry error, condition estimate, dense residual, streamed residual, direct objective and timing. Check the original objective against the valid incumbent at the same D. Ill conditioning also limits coefficient accuracy; residual size alone is not a forward-error guarantee. Do not confuse solver accuracy on cached h with precision relative to original tokens if that cache uses float32.
4. If refinement cannot meet the target, preserve the diagnostics and mark that candidate numerically incomplete. A stagnation or time boundary permits an equivalent solver switch or checkpoint, never a successful-fit claim. Do not interpret numerical incompleteness as evidence against geographic structure. A change to acceptance criteria would require a separate, explicit numerical-error argument against the measured prediction/objective differences.

Float64 Cholesky, condition estimation and iterative refinement are standard tools for this situation; see the primary [LAPACK DPOSVX specification](https://www.netlib.org/lapack/explore-html/d6/d44/group__posvx_gae23dac18e7ec69c36fd2a2648a470dc3.html). Its error diagnostics do not replace checking equivalence with our streamed operator.

## Checkpoint correctness — fix before resuming

`scripts/one_off/mlaxes_cgmemo_20261004.py` currently identifies candidate saves by shapes/settings and rounded RHS/x0 norms, accepts RHS agreement at `1e-6`, and returns a finished result without evaluating the current operator. It does not bind D, ridge, feature identity or the operator. That cannot certify a `1e-10` solution. The existing self-test explicitly accepts reuse for a perturbed RHS and therefore does not establish the required accuracy.

Disable unverified finished-result reuse. A prior x can be a **warm start**, with a newly computed residual and convergence measured against the current system. For reusable completed results, bind the exact model/cache, feature centering and whitening, D, ridge, ranks, dtype and solver version, and still check the current true residual before accepting. Approximate RHS agreement is a lookup aid only. Never restore residual/search-direction state from a different operator. Preserve legacy files for diagnosis; do not certify them by renaming or copying an old convergence flag.

A tiny CPU-only reproduction on October 5 confirmed this defect (memo source SHA256 `55fc814c53d9568b60e69c636622a4303ef70419f427ceff3c45ae7533e44337`). First solve `A=diag(1,2)`, RHS `(1,2)` at tolerance `1e-10`; then reuse with `A=diag(2,4)` and the same RHS. The memo returns `converged=True` and its old reported residual `4.475e-17`, but the fresh relative residual is **1.0**. In a separate temporary memo, perturbing the original RHS by `(1e-7,0)` instead gives a fresh residual **4.472e-8** while returning the same old convergence flag. This establishes the cache defect, not that any production output was affected.

## Effective budget and recovery

Pass one shared deadline/accounting context through feature/statistic assembly, L solves, D updates, final L solves and selection evaluation. Check it at bounded chunk/iteration boundaries, not only between fits. Persist cumulative work periodically and at interruption, including failed attempts; avoid double charging nested stages and resetting the allowance on process restart. Checkpoint sufficient statistics with the completed row range, and fit state with D/L/cycle and full identities. Return a resumable `budget_interrupted`/numerically incomplete status, keeping unfinished scales and ridges in the ledger.

Measure the full repaired fit, including statistics, D updates and selection evaluation, before projecting an ETA for the 200-fit screen. A quick 1,024-variable factorization alone is not an end-to-end benchmark and does not establish feasibility for the much larger short-scale systems.

## Minimal acceptance and handoff

Run only the focused checks needed for this change:

- A tiny known-answer case with mixed footprints, missing coordinates, unequal view counts per capture and two overlapping heads: assembled products/RHS and solution agree with the existing operator and objective. Include Q=0 and Q>0.
- A memo regression using identical RHS but different SPD operators, and a slightly perturbed RHS: a stale completed result must not be accepted; interruption/resume must produce a freshly verified solution.
- One check of budget interruption/resume, ensuring it cannot be marked converged or lose accounting.
- The small numerical case on the 5090, then one measured actual stalled-system solve with unchanged inputs/ridge/rank and the fresh residual/objective diagnostics. Complete the existing required certification checks for changed hash-bound modules; do not expand this into another full-pipeline test campaign.

Claude's task: implement this solver dispatch, reusable small-system statistics, safe memo behavior and cooperative budget checks; certify only the changed path under the existing gates; preserve active visual fits and valid input caches. Changes to hash-bound code must be coordinated with running processes and certification bindings, never made invisible by preserving stale hashes. After the repaired path passes, geography can be resumed through the existing scheduler on its assigned card under the user's execution authorization. This document itself launches nothing and does not alter the pause.

The governing amendment is itself hash-bound by `config.amendment_sha256()` and geography certificates. Keep this implementation clarification in this separate file; do not insert a documentation-only link into the amendment during active production.
