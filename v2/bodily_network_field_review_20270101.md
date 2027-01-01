# National bodily-field review and implementation evidence

**1 January 2027 · spatial lane · actual Claude Fable review; no trained landscape result.**

The [execution contract](national_bodily_field_execution_20270101.md) incorporates the user's two corrections: the national graph field is mandatory, and walking legality is not the bodily-navigation proxy's eligibility rule. This review resumes the existing spatial-model Fable session, after checking actual agent status; no duplicate Claude worker was started.

## Actual Fable response to the corrected national target

**Verdict.** Build a linear, globally coupled sparse field with streamed output columns. The graph neural head is not the default: it cannot attain the exact optimum of your quadratic objective, and it either has too little capacity to store location-specific values or needs node embeddings, which restores the storage problem.

## 1. Consequences of the proxy assumption

- **One symmetric operator over all highway edges.** Access class and vehicle direction become edge attributes available for stratified reporting. My earlier mutual-access core, policy choice and one-way sensitivity are withdrawn.
- **Attachment enters the loss, not the eligibility rule.** For capture *i* with candidate positions *s_ik* and metadata-only weights *p_ik*, use Σ_k p_ik·L_i(v(s_ik)). This stays exactly quadratic. Averaging the prediction first is a different, blurrier model; don't mix the two silently.
- **Candidates must span all layers within tolerance.** A bridge and the road beneath are both candidates. Weights never use visual outcomes.
- **Represented is not the same as fitted.** All 9.57M locations get predictions; only the cached fit captures contribute loss. Publish posterior support alongside.
- **Claim wording changes.** This is a network-relational field at body scale. Structure along a motorway is network structure, not walkability.
- **Discordant strata shrink** to grade separation, unlinked parallel carriageways and genuine gaps. The J₀ placebo contrast is evaluated there.

## 2. National architecture

**Field.** Broad planar background as a small dense column block, plus an α=2 finite-element field on the degree-2-compressed metric graph with true edge lengths. Start with one operator, hyperparameters shared within H and within Q. Each further scale multiplies the unknowns.

**Exploit the identity block.** Because M_i = [I, B̄; B̄ᵀ, C̄], the objective splits exactly:

- **H given Q:** 2048 independent scalar problems sharing one sparse SPD matrix A = ΦᵀΩΦ + K, with targets h_H,i − B̄_i·v_Q(s_i).
- **Q given H:** one coupled n×64 system with per-capture 64×64 blocks. At full node resolution a vector is about 4.4 GiB float32.

Alternate the two, or run block CG across them. The converged result is the exact joint minimiser for that basis. Sweep count depends on coupling strength through B̄, which is unmeasured.

**Storage.** H columns are solved in GPU batches and streamed to disk. The 135 GiB float32 field fits the 342 GiB free only as a single copy with no optimiser state, so the column-wise structure is a requirement. Compression lowers n by an amount the sidecar must measure.

**Solver risk.** The α=2 operator's conditioning worsens steeply with mesh refinement, so the 512×256 fixture says nothing about national convergence. Two candidates, both unmeasured:

- sparse Cholesky of A, reused for all 2048 columns; road networks have small separators, but fill is unknown;
- CG preconditioned by overlapping domain decomposition with a coarse level.

Partitions are preconditioner only. Verify by agreement between two different partitionings.

**Fallbacks, labelled approximate.**

- **Low-rank output factorisation:** node embeddings n×r with a shared 2112×r decoder, roughly 9 GiB at r=128. It is non-convex and rank-limited.
- **Graph neural interpolator:** only if the linear field shows a specific measured failure such as transition blurring. Subdivision invariance would then need proof.

## 3. First national computation and checkpoint

**Computation A (metadata and cache only).** From the sidecar, assemble the compressed graph, the FE mass and stiffness matrices, and the attachment-mixture Φ. Record unknown count, nonzeros, connected components, and captures per component. Run the symbolic factorisation to measure fill.

**Computation B (solver qualification at national scale).** Solve H-given-Q=0 for a small fixed set of real H columns plus one planted synthetic column on the real support and weights. Measure iterations, peak memory, seconds per column, and float32 against float64. Total cost is seconds per column × 2048 × sweeps; nothing before this supports a runtime figure.

**Checkpoint 1 (first real training state).** One full sweep: all H columns with Q=0, then the Q solve. Record:

- exact weighted objective on fit captures and on the 0.965M selection captures;
- relative residuals and the objective change from a second sweep;
- partition independence.

Select κ and τ on selection captures using a declared column subset, stated as an approximation.

**Controls afterwards, same solver.** P* is the planar block alone at matched capacity. J₀ replaces only the stiffness matrix. Each bounds what may be claimed; neither gates the deliverable. Protected test identities stay sealed. Earlier structural tests (three-state bands, planted recovery, topology null) apply from checkpoint 1.

## Coordinator dispositions

- Adopt a nationally coupled linear field as the first implementation route, retaining the exact original sufficient-statistic objective and all 2,112 output coordinates. Keep the neural/rank-limited alternatives as alternatives, not new prerequisites.
- Treat attachment uncertainty through explicitly registered metadata-only candidate weights. Expected loss over possible attachments and loss at an averaged prediction are different estimands; do not silently substitute one for the other. Preserve locations with unresolved connection support.
- H-conditional scalar solves and the coupled 64-dimensional Q block are computational decompositions of the same objective. A single H-then-Q sweep is a training checkpoint, not the joint optimum. Stop/convergence decisions require the coupled residual and objective.
- Exact consistent-mass alpha-2 precision has an inverse mass action; its matrix is not generally sparse. The proposed symbolic sparse factorization requires an explicitly bound representation (mixed formulation or qualified mass-lumping approximation). Do not assume that a mathematically sparse graph makes a national factorization safe.
- Degree-two graph compression preserves metric topology only when edge length, all observations and needed attributes/branch identities are preserved. A finite-element mesh/basis on the compressed graph is still an approximation needing numerical resolution checks; topological compression alone does not certify equal field estimates.
- Do not adopt float32 field storage merely because its 135 GiB estimate fits. Measure compressed unknown count, solver residual and source precision before the storage decision. The user prioritizes quality and precision; original data remain unchanged.
- The loss is a normalized empirical quadratic, not automatically a calibrated probabilistic likelihood. Replace the review's unqualified “posterior support” with explicitly defined support/calibrated uncertainty unless a noise model is bound.
- Controls follow the national estimator and qualify claims; they cannot gate whether the network belongs. Disconnected or unobserved components remain visibly unresolved even if a broad coordinate background supplies a prediction.

## What is already implemented

Retained W prefix and B hashes match the fit/selection caches. Independent small algebra checks support the coupled H/Q normal operator and metric-edge finite-element action. A GPU solver preserves H/Q coupling and normalizes training risk by total observation weight; synthetic dense-oracle tests pass. The generic mesh builder preserves parallel paths by inserting distinct interior vertices; it never joins geometrically coincident but topologically distinct nodes. These are numerical implementation findings, not evidence for learned Swiss landscape patterns.

The original public-only regional census and sixteen mesh fixtures are retained as historical implementation evidence. No real regional h/d1 outcomes were fitted before the user changed the scope. The new all-road domain step targets all 9,570,939 original capture locations, with representation-specific eligibility kept separate.

## Review cost, scope and execution deviations

Fable model `claude-fable-5-2`, medium effort, Standard service, saved session `69e5ffa9-bb14-4db9-89ac-98e13e635bc1`. This national review took 62.002 seconds, one turn and no retry. Its response had 728 whitespace-delimited words against the coordinator's requested maximum of 650; record this output-limit overrun separately from the review's validity. The earlier constitutive-domain follow-up had 702 words against the same 650-word request. No tools or delegated work were enabled for either Fable review.

The tool's cumulative session list-price estimate rose from 0.6154338 to 0.8896078 USD for this call (increment 0.2741740 USD). These are provider-reported estimates, not verified account charges or a user-set spending cap. Exact usage is retained in the response JSON.

Earlier input/operator workers recorded two source-read allowance breaches and one uncertain metadata-read allowance; the receipts preserve these separately from numerical correctness. The census needed two diagnosed corrections, with the third run specifically admitted by the coordinator. Generic operator, objective, solver and independent-review retries are recorded in their own receipts. This record does not relabel those attempts as fully compliant first runs.

The actual prompts, responses, status checks and process receipts live under the execution root. The code, protocol and checkpoint are published; large data and private CLI/session artifacts stay on the mounted data disk.
