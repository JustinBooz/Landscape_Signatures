# Claude implementation handoff: multilevel landscape axes

> **CURRENT ENTRY POINT (2026-10-02):** Implement [the final scientific amendment](multilevel_axis_amendment_20261002.md) before following the older prompt below. It resolves all four scientific blockers and supersedes conflicting equations and gates. Preserve the running preparation and its bound code. Build the missing fit/evaluation/search modules, start the amended visual path once certified, and build the local geographic and downstream paths alongside it. The [session handoff](multilevel_axis_session_handoff_20261002.md) contains the current continuation prompt.

**2026-10-01 · IMPLEMENT THE FINISHED DESIGN.** The scientific contract is [multilevel_axis_model_design_20261001.md](multilevel_axis_model_design_20261001.md). This replaces the earlier premature build/queue draft. Codex has selected the model, objective, inference, comparisons, capacity procedure, axis construction and naming rules. Claude's assignment is implementation and execution of those choices, not another architecture/design exercise. Preparing this handoff has not launched a fit.

## Prompt to give Claude

Implement and queue the analysis specified in `v2/multilevel_axis_model_design_20261001.md`, using the provenance and engineering details below. Read `v2/README.md`, `v2/CAMPAIGN_STATUS.md`, the latest relevant `v2/DECISIONS.md` entries, and the complete specification before coding.

Build a capture-weighted shared-subspace model directly in all 32,768 sparse atom coordinates, preserving each retained token's original 8×8 position. Use a common atom basis W, separately sized content/configuration coefficients, a loading field B at every original cell, and the specified Matérn kernel geographic predictor. The exact risk, constraints and closed-form scoring equations are in §4. The patch residual is an observed projection residual, not a free latent capable of memorizing withheld cells. Geography must influence W/B through the registered joint criterion to be called joint discovery; the frozen-basis geographic model is its mandatory control.

Equal weight per recorded capture is settled: average retained cells within a canonical view, then views within a capture, then captures. Duplicate exports/caption crops add no mass. Sources are not equalized. Treat unknown provenance explicitly. Full-token-frequency coverage is a companion metric, not the fitting target. Keep low-support records with measured uncertainty/identifiability and account for unsupported records.

Implement the specification's separate visual-only and geographic inference functions. Visual-only inference uses no query coordinates, source, caption or neighboring observations. Intact and partially masked images use that same function. Preserve all observed-token variation and full-space residuals. Do not substitute pooled means, hard bins, old projected scores, fixed reporting counts or full-image CLS for the primary token field.

Use the exact Schur-complement scoring solver, sparse full-atom loss identities, capture-uniform streaming and resumable stages. Reuse the completed atom qualification and stronger content checkpoint; do not reopen masks, repeat the qualification campaign or treat rank 64 as a discovered dimension. Run the single small invariant check and resource benchmark specified in §12, then the registered development/production sequence. Follow the adaptive H/Q, penalty search, numerical-fidelity/budget accounting and model-promotion rules in §7 rather than choosing counts from convenience or appearance. No dense corpus all-pairs matrices.

Freeze fresh dependence-aware fit/selection/calibration/test assignments. Keep capture transfer and geographic transfer as distinct experiments. The old 512-photo pilot is development evidence. Final tests are read once after selection; a failed increment stays failed rather than being tuned until it passes. Calibrate missing-support error and place predictive variation empirically. Do not present a ridge inverse, an approximate Bayesian posterior or smooth maps as calibrated landscape certainty.

Construct patch axes and mixed content/configuration scene axes using §8, preserving the exact transformations of fields, scores and covariance. Name only after fitting, using measured caption phrases and the specified association tests and photographic-review statuses. Geography/external typologies must not supervise names or visual directions. Use the existing linguistic registry and photograph/region evidence. Local residual axes follow §10. Original CLS is only the optional auxiliary target in §9 and must not delay the core result or become a required production input.

Produce the complete evaluation receipt, capacity/coverage/tradeoff tables, field/patch visualizations, uncertainty diagnostics, candidate names and local extensions. Score the entire supported corpus with the frozen model, clearly distinguishing the full training partition from the scored corpus. Refresh the neighborhood/site evidence with analytically selected contrasts and intersections; preserve existing native geometry and public maps until a separately reported consumer comparison. Photographic names requiring human review remain candidates until that review occurs.

Implement the dependency queue and report actual jobs, stages, resource measurements and resume commands. Preserve active Biel and other campaigns. Mathematical equivalents, batching and device placement are engineering choices; changes to the scientific contract are not. If an operation is infeasible, provide the measured limitation and the exact incomplete output rather than silently substituting another method. Do not ask the user to choose equations, scientific weights, ranks or evaluation rules already resolved in the specification.

## Input bindings

Paths are relative to `/home/jubooz/landscape_signatures` unless absolute.

```text
BASE   = graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
DESIGN = BASE/field_location_neighborhood_atlas_20261001/multilevel_design
```

| Input | Binding |
|---|---|
| Working checkpoint receipt | `DESIGN/continuation/working_baseline.json` |
| Warm start | `DESIGN/content_configuration_pilot/confidence/production_sparse_atoms_content_r64.npz` |
| Checkpoint SHA256 | `e0169467caa99f9f9642f95b7fa3a1dae9a185cc856fe46d6dde54f3d5d6c3d6` |
| Pilot-only development scores | `DESIGN/continuation/development_visual_scores.parquet`; 512 photographs, not corpus scores or original withheld-query predictions |
| Pilot measurements | `DESIGN/content_configuration_pilot/summary.json` and `confidence/summary.json` |
| Production sparse archive | `/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/` |
| Archive files | `layout.json`, `complete.json`, `indptr.npy`, `indices_uint16.mmap`, `values_uint16.mmap`, `token_l2.npy` |
| Accepted exterior mask | `graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy` and its contract/completion receipts |
| Dictionary | `graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/`; historical comparators `s1_conv`, `s2_conv` |
| Metadata | `graph_pipeline/outputs_v2_vitl/manifest.parquet` |
| Legacy compact crosswalk | `graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy`; do not inherit its minimum-eight-cell eligibility |
| Matched aligned features | `graph_pipeline/outputs_v2_vitl/region_axes/gather/{frames.parquet,fit8_aligned.npy}`; limited matched population |
| Existing concepts/evidence | `BASE/{concept_atlas,release_terms,external_evidence,release_20260927}/` |

The flat values file contains **float16 bits stored as uint16**. View those bits as float16, not a numeric cast. Use logical lengths in `layout.json`, not padded file sizes. `token_index = 64*original_global_row + cell`, `cell=8*row+column`; a mask bit of one means retained. Verify original identities against source `.global_index.npy` at shard boundaries and a deterministic handful of rows, reusing prior receipts. Do not start a new corpus audit absent a detected discrepancy.

Reuse readers from `scripts/one_off/direct_atom_flat_codes.py`, `sparse_atom_full_gram.py`, and `sparse_atom_token_scores.py`. Do not reuse obsolete selectors/axis limits. The raw unaligned 8×8 gather is absent; `fit8_aligned.npy` is not native unaligned input, and 4×4 features are not a substitute. Old `cls00...29` metadata columns are not full CLS. Optional missing modalities never restrict the atom population.

## Implementation contract

Extend `graph_pipeline/explanatory_axes/multilevel/`. Existing pilot modules are executed prototypes, not a completed production engine. Implement a declarative configuration resolving every specification parameter and a resumable CLI:

```text
inventory → partitions → moments → benchmark → development_fit
→ select → production_fit → calibrate → final_test → freeze
→ corpus_score → place_estimates → local_extensions → characterize → report
```

Use separate output generations; never overwrite pilot checkpoints. Pin original-row manifests, capture/group identities, masks, dictionary/flat-archive receipts, splits, source revision, environment and checkpoint hashes. A success marker is reusable only when its upstream bindings match. Partial stages resume by shard/epoch with recorded RNG and optimizer state.

The exact sparse loss must include inactive atom coordinates through the dense prediction norm. For an observed sparse x and dense decoder prediction `μ+Wz`:

```text
||x-μ-Wz||² = ||x||² - 2 x·μ - 2(xW)·z
             + ||μ||² + 2(μW)·z + zᵀ(WᵀW)z
```

Do not materialize dense token×32,768 inputs. All 64 positions remain individually addressed. Use on-demand token scores and mask-specific Schur matrices; never allocate corpus×factor×factor uncertainty or a billion-token latent cache by default. Cache the transformed Nyström head so whitening is not a per-capture matrix inverse. The geographic landmark matrix is bounded numerical linear algebra, not a corpus all-pairs matrix.

Save stage progress JSON with state, done/total unit, throughput, elapsed time, PID/service ID, log, checkpoint and dependency. Required results are split/identity and sampling receipts; exact weights/denominators; fit/convergence records; selected/final comparator configs; all promotion failures; empirical calibration and unresolved strata; coverage with full-space residuals; field rotations; view/capture/place scores; local and naming evidence; internal HTML with maps, images, cell maps and limitations.

The specification selects the statistical method. If an exact solver is too expensive, implement a mathematically equivalent iterative solve with measured residual tolerance. Do not introduce a different likelihood, a lower-dimensional observed representation, unregistered image selection, hard spatial bins or a different target to obtain a faster success marker.

## Queue and completion

Use `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`. Do not use the repository `.venv`. Inspect current resources and service ownership. Inventory, identity joins and report preparation can proceed independently of GPU availability. Fit only in an available declared GPU slot; do not interrupt Claude's Biel work or other owners' jobs.

Every heavy job enters `scripts/one_off/_gated_run.sh <measured_RAM_GB_plus_headroom> <name> <command...>`. The gate controls RAM, not GPU ownership; add a GPU dependency/lock. Use persistent user-service conventions with unique generation-specific units, working directory, logs and propagated exit status. Verify both service exit and matching completion receipt. Do not depend on an untracked background shell.

After the benchmark, report real throughput, peak RAM/VRAM, storage and the queue's measured ETA. The first comparison budget is the numerical budget in §7; if it is reached, finish the current checkpoint and report measured coverage and unfinished search. A budget boundary is not scientific convergence. Do not turn a built script into a claim that the analysis is running.

Completion means the selected method and comparator have frozen receipts, corpus scoring is resumable and accounted for, the linked report distinguishes patch coverage/scene prediction/place recurrence, and linguistic statuses are honest. Report geographic or configuration failure as a result while releasing supported visual outputs. Optional CLS, unavailable human review and an unresolved rare local contrast do not hold those outputs hostage.

Update DECISIONS only for user rulings, RESULTS only for measured accepted evidence, CAMPAIGN_STATUS for live lane state, README for the plain overview, and FUTURE_WORK for work outside this registered implementation. The public website and accepted national instrument remain unchanged until their separate adoption/release decision.
