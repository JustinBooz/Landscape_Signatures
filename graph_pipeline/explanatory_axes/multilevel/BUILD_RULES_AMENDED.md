# Build rules and tasks after the amendment of 2026-10-02

Written 2026-10-02 15:55 by the implementing session. Supersedes `BUILD_RULES_LATER.md` wherever they differ (that file's
later-stage task texts remain the starting point for production / calibrate / final_test / freeze / score / place / local /
naming / report, to be re-read against the amendment when those are built).

## Governing documents (read in this order, completely)

1. `v2/multilevel_axis_amendment_20261002.md` (Codex, final): **governs wherever documents conflict**. Its numerical
   conventions are declared design choices; implement them exactly, redesign nothing.
2. `v2/multilevel_axis_implementation_20261002.md` (execution contract: corrections applied, readings kept, stages,
   verification, and the reading ledger R01..R77; the header note by Codex and the supersession table).
3. `v2/multilevel_axis_plan_review_20261002.md`, `v2/multilevel_axis_model_design_20261001.md` (spec; amended where the
   amendment says so), `v2/multilevel_axis_build_handoff_20261001.md`.
4. In the package `graph_pipeline/explanatory_axes/multilevel/`: `INTERFACES.md` (core APIs; its "As built" section
   governs), `config.py` (CONTRACT incl. the amendment's parameters, READINGS R01..R77, PENDING with `design` and
   `certified`, `require_amendment`), `store.py`, `schema.py`, `hashing.py`, `cli.py`, and the core code you call
   (`model.py`, `geo.py`, `archive.py`, `identity.py`, `moments.py`, `benchmark.py` as a worked example of the engine on
   real smoke batches). Design notes under `design_notes_20261002/` (`solver_engine_review.md`,
   `identity_partition_selection_design.md`) are background; where they differ from the amendment or contract, those govern.
5. Codex's tiny algebra check of the amended equations: `v2_data/logs/check_multilevel_amendment_design_20261002.py`
   (Schur solve, head normal operator, W tangent and B gradients, footprint-matched score, localization probe). Use it as
   the reference for signs and factors.

## Situation (2026-10-02 afternoon)

- Production preparation is done and verified: inventory, capture-track partitions, subset archives (dev sample and
  selection stream). The unit `mlaxes-20261002-moments` is RUNNING: moments accumulation on GPU card 1 (resumed from a
  checkpoint after a segmentation fault), then the eigendecompositions on CPU.
- That first segmentation fault (rc 139) came three minutes after a multi-threaded CPU job was started beside the GPU job.
  This machine has a recorded history of native segfaults under concurrent BLAS-heavy processes. Hence the CPU rules below.
- The amendment's design is recorded in `config.PENDING[...]['design']`; nothing is certified. Production refuses every
  amended path until its implementation passes the amended checks (amendment §6) on CPU and on the target card.
- First runnable path (amendment §5, §7): baseline / visual fit (beta = 0) -> evaluation -> selection. Local geographic
  heads and downstream products are built alongside; the visual path does not wait for them.

## Hard rules (every builder)

- NEVER use the production generation (`mlaxes_20261002`) or `mlaxes_smoke_card` in any command or Store; never write
  under `graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/`, `outputs_v2_vitl_multilevel_axes_smoke_card/`,
  `/media/jubooz/DISK_2/v2_multilevel_axes_20261002/`, `/media/jubooz/Data_1/`, `v2_data/gpu_locks/`. Never start, stop or
  signal systemd units or other processes. No `pkill` / `pgrep -f`. No commits. No sub-agents: do the work yourself.
- DO NOT EDIT (bound by receipts of the running production stages or owned by the orchestrating session): `schema.py`,
  `hashing.py`, `archive.py`, `identity.py`, `moments.py`, `scripts/one_off/sparse_atom_full_gram.py`, `config.py`,
  `store.py`, `cli.py`, `checks.py`, `benchmark.py`, `geo_facts.py`, every `*.md` of the package, `__init__.py`, the pilot
  files, design notes, anything under `v2/` or `scripts/`, any top-level `graph_pipeline/explanatory_axes/*.py`. Write ONLY
  the files your task lists. If you need a change elsewhere, put the exact change (file, old, new, why) in your report's
  change requests and work around it in your own module.
- Files of another builder may change while you work (the geographic-engine builder edits `model.py`, `geo.py`,
  `synth_engine.py` by atomic replacement and keeps the visual API stable). Never "fix" another builder's file; if an import
  of it fails transiently, retry after a minute and report it if it persists.
- CPU ONLY and FENCED: every command starts with `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
  OPENBLAS_NUM_THREADS=3 NUMBA_NUM_THREADS=3 taskset -c <YOUR CORES> timeout <seconds> ...` (your cores are given in your
  task; `torch.set_num_threads(3)` in scripts). At most ONE heavy command at a time, at most 8 GB RAM. Python:
  `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python` (numpy 1.26, pandas 3.0 copy-on-write with pyarrow-backed str,
  pyarrow 23, torch 2.12 nightly, numba 0.64, pytest), run from `/home/jubooz/landscape_signatures/graph_pipeline`.
- Shared smoke generation `mlaxes_smoke` (`graph_pipeline/outputs_v2_vitl_multilevel_axes_smoke/`: 16 archive parts, 2,000
  hash-drawn captures, 4,096 atoms through an atom map, development sample 512 captures, selection about 175 captures, H
  rungs 8/16/32, Q rungs 0/2/4; verified receipts for inventory, partitions, subsets, moments.accumulate, moments.spectra).
  Never rebuild or edit those products. Open it as `Store(C.generation('mlaxes_smoke', placeholder_amendments=True))`: the
  flag lets the smoke run amended items whose implementation is not yet certified (mode 'uncertified' in receipts). Write
  only under the smoke subdirectories your task names. Use your own subdirectory of the scratchpad
  (`/tmp/claude-652631/-home-jubooz-landscape-signatures/7a514271-b86f-4100-86c5-24002973f2bb/scratchpad/<task>/`) and
  delete only what you created.
- SCIENCE BOUNDARY: the design is Codex's (the amendment); you implement it exactly. Do not invent thresholds, rank caps,
  pooled bins or coarse substitutes. Where the text is under-determined, implement the most literal reading, and list it
  in your report (quoted sentence, your reading, the alternative), keeping the alternative computable from saved arrays
  where cheap. A genuine mathematical contradiction or infeasibility is reported precisely, never worked around silently.
- GATES: a stage or function that uses an amended item calls `config.require_amendment(name, store.gen)` before any work
  (production refuses until certified; the smoke runs it uncertified). Items: `fidelity_constraint` (amendment §3:
  fidelity compatibility and decisive capacity, used at selection), `geographic_holdout_dependence` (§4: block scheme,
  intervals, territories), `local_geographic_representation` (§2) and `shrinkage_vs_geographic_weight` (§1: any head,
  F_geo, joint beta > 0 fit). Beta = 0 visual fitting and the saving of per-view / per-capture losses need none of them.
- CHARACTERIZE, DO NOT GATE: every trial, rung, axis, claim and stratum stays in the saved tables with its tests as
  columns; decisions are functions over saved per-capture losses, re-applicable without a model pass; failed and
  unsupported items are reported, never dropped. All supported captures are primary for T, S and coverage (amendment
  §4.1); unresolved inference is reported as unresolved, never as a negative finding.
- EVALUATION GUARDS: untrained, constant and permuted-position controls are scored before any metric is read; nothing
  fitted or selected sees selection / calibration / test rows beyond its registered role; test rows only through
  `store.open_test_block` / `identity.load_views` guards after the claims freeze.
- DETERMINISM: no numpy / torch RNG for anything that defines a sample, split, pair panel, permutation, resample or an
  initialisation results depend on: use `store.hkeys` / `store.hunit` / `store.stream` (hashing.py); record purposes.
- ENGINEERING: float64 for accumulators, objectives and D x D / D x H algebra; float32 only for token values and batch
  GEMMs; device-agnostic torch (functions take `device`; CPU and CUDA must agree); checkpoint and resume per unit of work
  with products counted and opened against their manifests on resume; `store.progress`, `store.require_space`, atomic
  writes (`store.atomic_json / atomic_npy / atomic_npz`; parquet to `.tmp` then `os.replace`); stages finish with
  `store.write_receipt(stage, products, counts=..., split_sha256=..., extra=...)`. State production-scale memory, time
  and storage of each function in your report (16.0 M supported views, 9.57 M supported captures, 11.2 M fit views,
  D = 32,768, H up to 4,096) and never write something that cannot run at that scale without saying so.
- TESTS: pytest files `tests/test_<module>.py` (tmp_path stores, synthetic data via `synth_engine` / `synth_data` or small
  ViewBatch constructions; under 3 minutes). Include, for each stage function you write, a test that a NON-smoke generation
  object pointed at tmp directories refuses with `AmendmentPending` before writing anything, where the stage needs a gate.
- REPORT (your final message, plain text): (1) files written; (2) exact test commands and pass/fail counts; (3) smoke
  commands run, exit codes and key numbers; (4) INTERFACE NOTES: every public function, dataclass and file format as built;
  (5) production-scale resource estimates; (6) open issues: quoted sentence, your reading, the alternative; (7) change
  requests for files you may not edit. Report honestly; never claim a run that did not happen.

## Task V1: visual drivers (`evaluate.py`, `fit.py`, `tests/test_evaluate.py`, `tests/test_fit.py`, `tests/smoke_evalfit.py`)

Cores: `8-11`. Smoke writes: `<smoke out>/trials/` only.

Build the beta = 0 visual fitting and evaluation path of amendment §5 steps 2 and 5 on the existing engine (`model.py`
with `heads=None`: the amended visual core is the engine's visual path; do not change it).

- `fit.py`: `TrialConfig` (frozen dataclass; fields `stream` in {dev, fit, fitA, fitB}, `H`, `Q`, `alpha`, `beta` (0 for the
  visual path), `lambda_a`, `lambda_q`, `lambda_B`, `lambda_f`, `heads` (empty tuple for beta = 0), `init`,
  `reassign_positions`, `seed`, `max_passes`; `hash()` = sha256 of its canonical JSON). Trial directory
  `out/trials/<hash>/`: `config.json`, `checkpoint.pt` (model.save_checkpoint), `trace.json`, `state.pt`, `done.json`,
  `losses/`. `init_state`: `pca` (the stream's capture-weighted PCA basis through `moments.load_basis` / `load_moments`;
  this is W at alpha = 0), `closed_form` (Q = 0 optimum at any alpha through `model.closed_form_q0` from S and
  S_b(lambda_a); content controls and every H rung need no data pass), `warm_r64` (`config.INPUTS['warm_start']`, V
  orthonormalised, as the start of alpha > 0 fits at H = 64; smoke: atom map applied and the leading min(H, 64) columns,
  labelled smoke-only), `extend:<hash>` (`model.extend_rank`, R60), `reinit:<seed>` (hashed random orthonormal start).
  `run_trial(store, cfg, device, resume=True)`: alpha = 0 keeps W = PCA and fits F_visual conditionally (Q = 0 closed
  form; Q > 0 `model.init_B` then `model.run_passes(update_basis=False)`); alpha > 0, beta = 0 is the joint visual fit
  `T + alpha F_visual` (`run_passes` with S_b from `model.accumulate_Sb`, cached per (stream, lambda_a) with its own
  record); checkpoint after every pass and exact resume (the checkpoint is counted and opened against the trace before
  continuing); step acceptance R25, stall rule R61 and stationarity residuals R26 as implemented by the engine; status
  converged | unconverged | failed (NaN / Inf, constraint violation, unrecovered Cholesky failure, rising objective), failed
  trials kept. `reassign_positions` (R23): the same-capacity control whose views have their usable cells reassigned among
  their own usable positions by a hashed permutation, fitted exactly like the model it controls. A trial with `beta > 0`
  or heads calls `require_amendment` for the two geographic items and delegates to `joint.run_joint_trial` (another
  builder's module; import lazily and raise a clear error naming the missing module if it is absent). GPU-seconds meter
  per trial (wall seconds of fit and evaluation on the device; R15).
- `evaluate.py`: `view_losses(store, state, stream, ...)` from the stream's subset archive (or `archive.flat_batches` for
  streams without one), with `model.token_T_losses` (H-cuts in eigen-order, so one pass serves every rung) and
  `model.S_task_losses` on the frozen `s25_query_bits`; per view keyed by `global_index` with task denominators;
  `capture_losses` (equal-view-weight mean over a capture's task-eligible views; mass 1/P over eligible captures; mass
  without a task disclosed). Controls scored BEFORE any metric is read and stored beside every trial: untrained (hashed
  random orthonormal W of the same H, B = 0), constant (mu_c only), permuted-position (the fitted state with positions
  reassigned at inference). **Fidelity (amendment §3):** `D_eval = A_eval||x - mu_eval||^2` with the evaluated
  population's own capture-weighted global mean (tokens are unit vectors, so it is the capture-weighted mean of ||x||^2
  minus ||mu_eval||^2; accumulate mu_eval in float64 during the pass; never a scoring input); `R_T = 1 - T_eval / D_eval`;
  the framing baseline `1 - A_eval||x - mu_c,train||^2 / D_eval` disclosed apart from the projection gain of W; cell-centred
  retention and token-weighted retention with their own means and denominators; an undefined ratio (D_eval zero within
  tolerance) reported as undefined; functions `fidelity_compatible` (R_T >= .95 itself) and `partial_winner_ok`
  ((T - T_best)/D_eval <= .01, sensitivities 0 and .005) as pure functions over saved numbers, invariant when identical
  evaluation observations are replicated (test this). **Blocks and intervals (amendment §4.3):** `block_design(store)` reads
  the frozen `b`, `B` and status from the dependence receipt `out/dependence/dependence.json` through
  `require_amendment('geographic_holdout_dependence')` (absent or unresolved: B = 10 km as a descriptive scaffold and
  `inference_status = unresolved`); group-to-block assignment by the group median coordinate at sides B/2, B, 2B (lower
  bound 5 km) and the four LV95 origins (0,0), (B'/2,0), (0,B'/2), (B'/2,B'/2); `paired_bootstrap(...)`: capture-weighted
  ratio block bootstrap (per block the paired loss-difference sum S_j and the eligible capture mass N_j; replicate
  `sum c_j S_j / sum c_j N_j`), 1,000 shared deterministic resample vectors for both models (`store.stream`), per origin SE
  and 95 % percentile interval, the PRIMARY interval = envelope (minimum lower, maximum upper) over the four B origins,
  the S one-SE rule's SE = the largest across B origins, one-sided p from the centred bootstrap (largest across admissible
  primary origins); eligibility (resolved range, at least 30 occupied blocks, K_eff >= 30 at each primary origin, no block
  above 10 % of eligible mass, nondegenerate resampling); statuses `eligible`, `unresolved`, and `supported only at the
  registered block scale; broader-scale inference unresolved` when a B/2 or 2B sensitivity lacks blocks; leverage
  diagnostics omitting the largest block and the largest recorded creator. Stratum splits (identity strata, sources,
  support bands) as functions of saved arrays; `arrangement_effect` (R23).
- `tests/smoke_evalfit.py` (a runnable script): on the shared smoke store fit and evaluate dev -> selection: content
  controls at every smoke H rung (closed form), one iterative trial (H = 16, Q = 2) with resume exercised (interrupt after
  pass 2, resume, identical trace), its position-reassigned control, the fidelity table of each, and a paired bootstrap of
  S between two trials on the descriptive scaffold. Run it and report its numbers.

## Task D: dependence pilot and block freeze (`dependence.py`, `tests/test_dependence.py`)

Cores: `18-21`. Smoke writes: `<smoke out>/dependence/` only (through the CLI stage `dependence`).

Implement amendment §4.2 exactly, as stage `dependence` (`run(store, args)`; it starts with
`require_amendment('geographic_holdout_dependence')`; upstream `moments.spectra`).

- Half models: the Q = 0 PCA model of each existing half (fitA, fitB), i.e. the top eigenvectors of that half's cell-centred
  second moment from `moments.load_moments(store, 'fitA' | 'fitB')`, at "the smallest rank reaching .95 on that half's
  training spectrum (largest completed rank if not reached)"; record rank and completeness. Resumable per
  eigendecomposition (reuse the eigensolver of `moments.py` read-only; at D = 32,768 each takes tens of minutes on 10
  cores, so write each basis with its own record). lambda_a = .01 and the frozen 25 % S query mask.
- Panel: the development sample (65,536 fit captures in production, all canonical views). Each capture is scored by the
  model of the OPPOSITE half: capture T and S losses (`model.token_T_losses`, `model.S_task_losses`; one-cell captures
  give T and the available residual diagnostics, never a fabricated S), and the signed full-atom pooled query residual,
  expressed in the common full-fit PCA coordinate system (`moments.load_basis(store, 'fit', ...)`) for diagnostics only,
  with the residual norm outside that basis kept as a separate scalar. The common coordinates never make a held-out
  prediction.
- Geographic residual: within the opposite-half donor panel predict a capture's fixed common-basis Q = 0 visual score by
  the inverse-distance mean of its nearest 128 donor captures (weights `1 / max(distance, 1 metre)`, normalised; the whole
  own dependence group excluded; coincident distinct captures kept); repeat at 64 and 256 donors from the same neighbour
  query; donor insufficiency reported, never filled with query information.
- Correlograms on pairs from different dependence groups, for each scalar loss, the trace-normalised signed-residual
  vector and the trace-normalised geographic-residual vector: two pair designs kept separate (100,000 deterministic uniform
  ordered panel-capture pairs; at most 100,000 hash-selected directed nearest-neighbour edges, up to 64 neighbours per
  anchor, expanded only to exclude the own group); octave distance annuli from the positive nearest-group-distance
  endpoint through the domain diameter, adjacent annuli merged until they hold 200 distinct groups at each endpoint or
  labelled unresolved; Pearson correlation for scalars; centred cross-dot-product correlation divided by the geometric mean
  endpoint residual energy for vectors; no standardising away of source, season or mask effects; zero-variance
  diagnostics reported as such.
- Range per diagnostic: the upper edge of the last resolved annulus with |correlation| > .1, provided at least three
  subsequent resolved annuli stay <= .1; if all resolved annuli are below .1, the first resolved annulus's upper edge;
  otherwise unresolved. `b` = the largest closed range over diagnostics, donor counts and both pair designs;
  `B = max(10 km, 2 b)`. If any nonconstant diagnostic lacks a closed, adequately supported range: B = 10 km as a
  descriptive scaffold, dependence unresolved, independence-based promotion withheld (fitting and reporting continue).
- Products under `out/dependence/`: `dependence.json` (every curve, annulus, count, range, `b`, `B`, status), the panel
  table (per capture: half, losses, residual norm, donor counts), `blocks.parquet` (for every dependence group: block ids
  at sides B/2, B, 2B, lower bound 5 km, and the four origins, by the group median coordinate; route extents and
  cross-block mass reported), and the stage receipt. Everything frozen here is frozen before any architecture / ridge /
  head selection and is never revisited to make a candidate pass.
- The nearest-other-group endpoint and the random-pair endpoint for production are already measured in
  `<out>/diagnostics/geo_facts.json` (`lengths`); recompute them inside the stage from the ledgers by the same rule (exact
  spatial index, growing neighbour count), do not read that diagnostic file as an input.
- Run the stage on the smoke through the CLI and verify its receipt; report the curves, ranges, `b`, `B` and status, and
  the time per step; estimate the production cost (two eigendecompositions at D = 32,768; one pass over the development
  sample archive per half model; the neighbour queries).

## Task G: amended geographic engine (`model.py`, `geo.py`, `geo_local.py`, `geo_heads.py`, `joint.py`, `synth_engine.py`, `tests/test_model.py`, `tests/test_geo.py`, `tests/test_geo_local.py`, `tests/test_geo_heads.py`, `tests/test_joint.py`)

Cores: `12-15`. No smoke stage of your own (unit tests, plus a timing script reading the smoke subset archives read-only).

Implement amendment §1 and §2. Work in this order; after each step the unit tests of the touched modules pass.

1. **`model.py` surgery, first and fast (other builders depend on the visual API).** Edit a copy, test it, then replace the
   file in ONE `os.replace` so it is always importable. Keep every visual signature exactly as it is (`as_torch`,
   `view_solve`, `view_solve_dense`, `pass_stats(..., fixed=...)` without heads, `data_stats`, `accumulate_Sb`,
   `fixed_dense`, `objective`, `update_B`, `update_W`, `run_passes`, `closed_form_q0(S, S_b, alpha, H)`, `init_B`,
   `extend_rank`, `patch_rotation`, `rotate_patch`, `scene_rotation`, `SceneMoments`, `scene_scores`, `axis_fields`,
   `mask_diagnostics`, `token_T_losses`, `S_task_losses`, `view_pred_sqerr`, `G_inputs`, `G_losses`, `state_dict`,
   `save_checkpoint`, `load_checkpoint`, `State`, `Penalties`, `Convergence`). Remove the superseded kappa-profiled
   geographic coupling (amendment §1.2: "The old kappa-profiled geographic sufficient statistics, old geographic head
   solve, and geographic Q=0 eigenproblem no longer apply"): the head terms of the Set B statistics and objective,
   `update_heads`, `head_solve_profiled`, the geography argument of `closed_form_q0`, and the use of head predictions in
   the training view solve (the scene update is `theta_i = (M_i + kappa_i Lambda)^-1 h_i`, no query GPS). Add
   `Penalties.beta` (default 0.0; existing constructors keep working). Keep `view_solve(..., f=...)` only as the optional
   geographically conditioned fusion product of amendment §1.3 item 3, labelled as such.
2. **`geo_local.py`: local Nystrom window features (amendment §2.2-2.3).** Lattice spacing `L = 16 l` anchored at (0, 0);
   `h_b`, `v_b` (at most four active windows, `sum_b v_b^2 = 1`); per-window landmark hierarchies from the unique fit
   coordinates where `h_b > 0` (32 farthest-point landmarks or all if fewer; traversal starts at the smallest coordinate
   hash, ties lexicographic; pools of 8,192 coordinate hashes per window, doubled when needed); `R_b R_b^T = k_l(Z_b, Z_b)
   + 1e-6 I`; `phi_b,raw(s) = v_b(s) k_l(s, Z_b) R_b^-T`; concatenation over active windows as sparse rows; centring by the
   known-coordinate training capture/view mean kept as sparse part plus implicit centring vector; missing-coordinate rows
   zero after centring; empty windows and support outside training recorded. Omitted local-kernel variance `d_l(s) = 1 -
   sum_b ||phi_b,raw(s)||^2` (tiny negative roundoff recorded apart; materially negative fails); admission on the fit audit
   panel (fit-weighted mean d <= .01 and at least 99 % of fit mass with d <= .05; double landmarks in deficient windows,
   then pools; report when all coordinates are included and the jitter limits); the selection distribution of d published
   separately; diagnostics by source, support band and occupied 10-km tiles. Localization probe (4,096 uniform phases in a
   lattice cell from `store.stream`, displacements .125 ... 8 times l, 16 directions; exact localized kernel `k_l(s,t)
   sum_b v_b(s) v_b(t)` against `k_l`; maximum absolute error <= .01; half-cell origin shift option; double L on failure).
   Length schedule and geographic ridge range of amendment §2.1 as functions of the measured endpoints and P_known. Window
   shards on disk; nothing dense in `features x (H+Q)` or `D x features`.
3. **`geo_heads.py`: matrix-free heads (amendment §1.2, §2.4).** The unrestricted head normal equation
   `sum_i omega_i delta_i phi_i phi_i^T U M_i + lambda_f U = sum_i omega_i delta_i phi_i h_i^T` solved by matrix-free
   conjugate gradients (and a small dense solve for tiny cases), several heads concatenated and fitted jointly, weights
   exactly `omega_i delta_i`; the per-view inputs `h_i`, support bits (for `M_i` through the engine's mask contractions) and
   coordinates come from a cache built in one pass at fixed W / B over the fitting population (full capture-track fit
   population in production: design the cache for that scale, state its bytes, use float32 or float64 memmaps on the cold
   store when it exceeds memory, never float16 for training statistics), reused for all lengths, ranks and ridges at that
   W / B. Output-rank model `U_b = L_b D_b^T`, `D_b^T D_b = I_r` (r = min(8, H+Q), then 16, 32, ... up to H+Q): L solved by
   the same normal equation with `D^T M_i D` and `D^T h_i` including the residual contributions of other heads; D updated
   on its Stiefel constraint with gradient `2 sum omega delta (M_i f_i - h_i)(L_b^T phi_b,i)^T` and direct-objective
   acceptance; D initialised from the leading right singular vectors of the streamed cross-moment `sum omega delta phi_b,i
   h_i^T` (matrix-free randomized SVD, hashed seed recorded, residual error recorded), grown from its residual outside the
   incumbent D; at r = H+Q it reproduces the unrestricted optimum to solver tolerance. The identical raw lambda_f is kept
   when landmarks are doubled. Landmark-doubling check quantities (`|dG| / D_G`, prediction-change energy `/ D_G`, `D_G =
   C_eligible[mean_E ||x - mu_c,train||^2]`). Footprint-matched products of amendment §1.3: `R_E f` by solves (`R_E =
   (M_E + kappa_E Lambda)^-1 M_E`), the view prediction `V^T (R_E f - m)`, the place score `V^T (R_64 f - m)` with
   reference-support extrapolation flagged, and the fusion coefficient.
4. **`joint.py`: joint fits (alpha > 0, beta > 0) under `J = T + alpha (F_visual + beta F_geo)`.** Streamed statistics of
   `F_geo = C[delta_i L_i(f(s_i))] + lambda_f sum_b ||U_b||^2` and of its derivatives (`dL/df = 2 (M_i f - h_i)`, `dL/dy_ic
   = 2 (y_ic - A_c f) / n_i`, `dL/dB_c = -2 (y_ic - A_c f) f_q^T / n_i` on retained cells, times omega delta and alpha
   beta, including the dependence of y on W); W and B updates on their constraints against THIS J, each accepted only if
   the directly evaluated J does not rise (the W step must stay valid when alpha (1 + beta) > 1; do not reuse a step merely
   because its own surrogate decreases); heads re-solved jointly; scene coefficients always from the visual solve; the
   alpha = 0 post-hoc control freezes BOTH W and B before fitting heads. `run_joint_trial(store, cfg, device, resume)`
   with the same trial directory, checkpoint and trace conventions as `fit.py` (read it when it exists; until then follow
   `INTERFACES_LATER.md` "Shared formats").
5. **Known answers (amendment §6) in `synth_engine.py`** (keep `KNOWN_ANSWERS` and `run_known_answers(device, names)`;
   replace the known answers of the superseded coupling): dense versus sparse / operator new F and J, coefficient solve and
   head normal equation, finite-difference W, B and head derivatives, accepted updates decrease the same objective; Q = 0
   geographic weights do not increase when the retained count falls with identical pooled content, whole-capture mass
   stays one before population normalisation, missing coordinates keep their visual loss; visual inference invariant to
   supplied GPS and head predictions, `R_E f` equals scoring synthetic observations `y = A f` under the same footprint,
   rotations preserve that identity; local feature PSD / whitening, unit-diagonal omitted-energy identity,
   overlapping-window continuity, matrix-free operator agreement, r = H+Q equals the unrestricted ridge. Each known answer
   runs on the device it is given. List their names and one-line meanings in your report (the orchestrator maps them
   into `checks.py`).
6. A timing script (`tests/time_geo.py`) on the smoke development archive: cache build, one head solve per octave length
   with its admission diagnostics, one output-rank fit; report seconds and the production-scale projection with its
   assumptions.

## Task V2 (after V1): `search.py` (`development_fit`, `select`), `tests/test_search.py`

To be briefed when V1 has reported (amendment §3, §5; `BUILD_RULES_LATER.md` section "search" re-read against the
amendment: fidelity rule instead of the one-SE T envelope; beta in the joint grid; head screening on the full fit
population; partial instrument rule; inference eligibility).
