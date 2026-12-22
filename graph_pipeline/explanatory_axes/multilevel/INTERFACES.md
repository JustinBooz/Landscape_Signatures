# Module interfaces (generation mlaxes_20261002)

Pinned so the modules can be built in parallel. Foundation (do not edit without the orchestrating session):
`config.py` (CONTRACT / READINGS / PENDING / NUMERICS, generations), `store.py` (receipts, verify, progress, locks,
test-access guard, hashing `hkey/hkeys/hunit/splitmix64/stream`), `schema.py` (ledger columns and codes, `ViewBatch`,
bit helpers), `cli.py` (dispatch: stage -> `module.function(store, args)`).

Governing documents, in order: `v2/multilevel_axis_implementation_20261002.md` (contract + supersession table + reading
ledger) > `v2/multilevel_axis_plan_review_20261002.md` (review) > `v2/multilevel_axis_model_design_20261001.md` (spec).
Formulas: `design_notes_20261002/solver_engine_review.md`; identity/partition/metric design:
`design_notes_20261002/identity_partition_selection_design.md` (where it differs from the contract, the contract governs).

## Conventions (all modules)

- Environment: conda `baukultur_vpr` (`/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`), run from `graph_pipeline/`.
  numpy 1.26, pandas 3.0 (copy-on-write; string columns default to the pyarrow-backed `str` dtype), pyarrow 23,
  torch 2.12 nightly (cu128), numba 0.64.
- Imports inside the package are relative (`from . import config as C`). Reused one-off modules are imported lazily
  inside functions with `scripts/one_off` and `graph_pipeline` on `sys.path` (`sparse_atom_full_gram` pulls a chain).
- Precision: float64 for every accumulator, objective term, D x D and D x H algebra, Schur and kernel solves; float32 for
  token values and batch GEMMs (fp16 is exact in fp32). `||W^T W - I|| <= 1e-12`.
- Device: torch code takes `device`; the CPU path must give the same numbers (to tolerance) as the GPU path. Never
  hard-code `cuda`. Card selection is external (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N`).
- Every stage: `with store.progress(stage, total, unit, checkpoint=..., dependency=...) as pg:`; checks space with
  `store.require_space(kind, bytes)` before writing; writes products atomically (`atomic_json/npy/npz`, parquet to a
  `.tmp` then `os.replace`); finishes with `store.write_receipt(stage, products, counts=..., split_sha256=...)`.
  Resumable units (parts, shards, passes) keep per-unit receipts and are re-verified on resume (count and open them;
  never trust a marker alone).
- Hashing (R51): `store.hkeys(purpose, keys)` / `store.hunit` for assignments, `store.stream(purpose, counters)` for
  per-cell draws. Never numpy RNG for anything that defines a split, sample or task.
- No dense corpus N x N matrices; no dense token x 32,768 inputs except per-batch densified pooled vectors.
- Tests: `graph_pipeline/explanatory_axes/multilevel/tests/test_<module>.py` (pytest, CPU only, < 2 min, < 8 GB RAM,
  `CUDA_VISIBLE_DEVICES=""`). Real-data tests may read at most a few archive parts.

## Streams and weights

A stream is a set of captures (fit, fit half A/B, development sample, selection, calibration, test, smoke). For a stream
with P supported captures, view mass `omega_i = 1/(P |V_p|)` (|V_p| = supported canonical views of the capture), token
weight `w_ic = omega_i / n_i` (n_i = |E_i| usable cells). Sums: `sum omega = sum w = sum pi = 1`. Task streams (S)
renormalise within their eligible views and captures (`omega^S_i = 1/(P_S |V_p^S|)`) and disclose the denominator.

## identity.py

```python
run_inventory(store, args)      # rows.parquet, captures.parquet, groups.parquet, inventory_summary.json, inputs.json
run_partitions(store, args)     # captures_partition.parquet, groups_partition.parquet, views.parquet, footprints.parquet,
                                # partitions_summary.json; split_sha256 = sha256 of views.parquet + captures_partition
load_views(store, stream, stage=None, block=None, columns=None, verify=True)
                                # DataFrame of views.parquet rows of a stream with an `omega` column for that stream
                                # stream in {'fit','fitA','fitB','dev','selection','calibration','test','all'}; the
                                # partitions receipt is verified first; 'test' needs stage + an opened confirmation block;
                                # 'all' is open only after the claims freeze
```
captures.parquet carries placeholder partition columns (capture_track -1, dev_sample_rank -1, half -1, development_only =
panel); the assigned values are in captures_partition.parquet (adds population, dev_sample, track_hash);
groups_partition.parquet adds track_hash, development_only, population and block{5,10,20}_x/y. Code lists for the int8
ledger columns are in schema.py (DATE_RESOLUTION, DATE_BASIS, LEGACY_SPLIT, ...).
`views.parquet` columns: `schema.VIEW_COLUMNS` (+ `half`, `capture_e`, `capture_n`, `source_code`, `identity_stratum`).
Rows sorted by `global_index`. The test partition is returned only through `store.assert_partition_access`.

## archive.py

```python
open_flat() -> FlatArchive              # memmaps of the flat archive + primary/invalid mask bits; parts table
FlatArchive.read_rows(rows, usable_bits, atom_map=None) -> TokenBlock
    # rows: sorted unique int64 global rows; usable_bits: uint64 per row. Returns only usable cells:
    # tok_row int64 (T,), tok_cell int8 (T,), indptr int64 (T+1,), idx int32 (nnz,), val float32 (nnz,) = fp16 bits
    # viewed as float16, divided by the stored token L2 (unit tokens). atom_map (int32 array, -1 = drop) remaps atoms.
SubsetArchive.build(store, name, views_df, flat, atom_map=None)   # compact archive under gen.fast/<name>/
SubsetArchive(path).views -> DataFrame ; .batches(batch_views, omega) -> Iterator[schema.ViewBatch]
flat_batches(flat, views_df, omega, batch_views, atom_map=None) -> Iterator[schema.ViewBatch]   # straight from the flat archive
to_torch(batch, device) -> TorchBatch  # dataclass of tensors: idx int64, val float32, tok_view int64, tok_cell int64,
                                       # indptr int64, omega float64, n_cells float64, bits int64, coords float64|None
pooled_dense(tb, dim) -> Tensor (V, dim) float32     # p_i = mean over usable cells of x_ic (no centring)
cell_sums(tb, dim) -> Tensor (64, dim) float64        # sum_i w_ic x_ic per cell (for mu_c)
spot_check_identity(flat, parts=None) -> dict         # .global_index.npy == arange(row_start,row_end); refuses on mismatch
flat_part_batches(flat, views_df, omega, batch_views, atom_map=None, parts=None) -> Iterator[(part, ViewBatch)]
open_subset(store, name, verify=False) -> SubsetArchive ; load_atom_map(store) -> int32 array | None (None in production)
pooled_dense / cell_sums(..., deterministic=False)    # deterministic=True: order-fixed sums for resume checks on CUDA
cell_mass(tb) -> Tensor (64,) float64                 # sum_i w_ic per cell (pi_c of the batch)
run_subsets(store, args)
```

## model.py (torch; the engine)

State and penalties (all float64):
```python
@dataclass
class Penalties: alpha: float; lambda_a: float; lambda_q: float; lambda_B: float; lambda_f: float
@dataclass
class State:
    W: Tensor        # (D, H) orthonormal
    B: Tensor        # (64, H, Q) with sum_c pi_c B_c = 0 and sum_c pi_c B_c^T B_c = I_Q (Q may be 0)
    mu_c: Tensor     # (64, D) training cell means; cells with pi_c = 0 use mu
    mu: Tensor       # (D,)
    pi: Tensor       # (64,)
    pen: Penalties
    heads: object | None    # geo.HeadBank (U per head, features); None = f = 0
```
Per-view inputs are separate (R32, review §3): `shrink` (multiplier of Lambda in the view solve; literal spec: kappa_i =
64/n_i) and `geo_weight` (weight of the view in the geographic head term; literal spec: omega_i * kappa_i). Production
code obtains both through `config.require_amendment('shrinkage_vs_geographic_weight', gen)` whenever heads are present;
with no heads only `shrink` is used.

```python
view_solve(tb, state, shrink, f=None) -> theta (V, H+Q)            # exact Schur path (spec §4.2; review I-a4)
view_solve_dense(tb, state, shrink, f=None) -> theta              # dense reference (checks only)
pass_stats(batches, state, shrink, geo=None) -> Stats             # one data pass: Set B per-pass arrays (solver 2.1)
data_stats(moments) -> fixed (S, and S_b(lambda_a) when needed)    # from moments products
objective(stats, state) -> dict(total, T, scene, ridge, field, head, ...)     # J from Set B
objective_setA(...) ; objective_direct(batches, state, shrink, f) # references: Set A and token-level J
update_heads / update_B / update_W (state, stats) -> (state, accepted: bool, J_before, J_after)   # accept iff J <= J_before
closed_form_q0(S, S_b, alpha, H, geo=None) -> (W, J_star, eigvals)  # K1/K2; alpha = 0 gives PCA of S (K3)
extend_rank(S, W, k, alpha, ...) -> W'                            # leading eigvecs of P_perp S P_perp (R60)
patch_rotation(W, S) ; scene_rotation(theta, omega) -> V, d, m     # spec §8; sign rule config CONTRACT['sign_rule']
mask_diagnostics(bits, state, shrink) -> dict of per-view arrays  # solver 2.7 (cond, rank, leverage, energy, ...)
token_T_losses(tb, W, mu_c) -> per-view t_i ; S_task_losses(...) ; G_losses(...)   # per-view losses for evaluation
```

## geo.py

```python
class Features: dense or sparse finite feature map phi(s) with centring vector kbar and whitening (R^-T)
matern32(r, length) ; landmarks_fpt(coords_pool, m, start) ; nystrom(Z, length, jitter) -> Features
omitted_energy(features, coords) -> k(s,s) - k(s,Z)(K_ZZ + jI)^-1 k(Z,s)
class HeadBank: list of (Features, U_b); f(coords) -> (V, H+Q) ; penalty() ; solve(...)  # head solves, dense or CG
```
Production use of heads requires `require_amendment('local_geographic_representation', gen)`.

## moments.py

```python
run_accumulate(store, args)   # per stream: pi (64,), cell sums (64,D) f64, Gram G_w (D,D) f64 (capture weights, via
                              # sparse_atom_full_gram.accumulate with sqrt(w) on the values); selection also token-weighted.
                              # Streams: fitA, fitB (flat archive), dev, selection (subset archives). Resumable per part.
run_spectra(store, args)      # S = G_w - sum_c pi_c mu_c mu_c^T ; S_tot = G_w - mu mu^T ; eigh (CPU f64) of S_fit,
                              # S_tot_fit, S_dev; PCA ladders on selection under three denominators; H_cov at 95%/90%;
                              # national token-weighted PCA comparison; random-family compression reference.
load_moments(store, stream) -> dict(pi, mu_c, mu, G=memmap|None, n_captures, n_views, n_tokens)
```

## benchmark.py

```python
run(store, args)   # on the visible card: pass/evaluation time, VRAM, RAM for gen.bench_H x gen.bench_Q on dev batches;
                   # fast path == reference path on a small real batch; production pass projection; storage projection;
                   # measured ETA table -> benchmark.json
```

## checks.py

```python
run(store, args)   # the single known-answer suite (contract "Verification"), CPU or --device cuda; writes check_<device>.json
```

## As built (13:20, after the core build and its review): deltas to the pinned lines above; the code governs

- identity: `load_views(store, stream, stage=None, block=None, columns=None, verify=True)` verifies the partitions
  receipt and the recorded input identities first; 'test' and 'all' pass `guard_test_rows` (a stage at or after
  final_test in store.STAGES and opened confirmation blocks under the current claims freeze; 'all' always needs
  capture_track_test). Also public: `guard_test_rows`, `inputs_unchanged`, `dictionary_identity`,
  `other_panel_sources`, `list_other_panels`. inputs.json keys `archive_complete`, `archive_layout`, `primary_bits`,
  `invalid_bits` (store.fast_identity dicts) are read by `archive.check_inputs`. Partitions also writes
  `other_panels.parquet` (R50, sets in config.OTHER_PANEL_SETS).
- archive: `SubsetArchive.build(store, name, views_df, flat, atom_map=None, chunk_nnz=..., progress=None,
  replace_stale=False, stop_after=None, rebuild=False)`; the plan binds `build_code()`, the views digest, archive and mask
  identity and the atom map; `cli --rebuild` rewrites every chunk. `spot_check_identity(flat, parts=None, codes_dir=None,
  prior=None, rehash_archive=True)` refuses on mismatch.
- model: `pass_stats(batches, state, shrink, geo=None, fixed=None)` refuses a pass whose stream, means, shrink rule or
  lambda_a differ from the fixed arrays'; `data_stats(moments, device=None, Sb=None, lambda_a=None, shrink=None)`;
  `objective(stats, state)` returns total, T, F, F_rest, scene, ridge, scene_ridge, field, head, ...; `run_passes`
  returns (state, log, Convergence) and applies R61 at alpha = 0; tolerances from config.NUMERICS.
- geo: `HeadBank.fit_centring(coords, w)` / `fit_centring_stream(pairs)` return a new bank (copy-on-write);
  `build_bank(rule, pool, lengths, width, coords, weight)` requires coords and weight; `HeadBank.f(None)` is refused.
- moments: `load_moments(store, stream, weighting='capture')` returns pi, mu_c, mu, cs, pi_tok, mu_c_tok, mu_tok, cs_tok,
  G (GramView of the normalised G_w), G_terms (memmaps of the unnormalised sums; fit = fitA + fitB), G_scale, trace,
  observed, counts, atom_map_sha; `weighting='token'` for selection only; `load_basis(store, name, H)`,
  `basis_provenance(store)`.
- store: receipts bind stage values (`config.stage_binding`), code (schema, hashing, stage modules, `STAGE_FILES`),
  inputs.json and each identity in it, `input_files`, upstream receipts and products (full sha256 + sampled blocks).
