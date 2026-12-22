<!-- Map of the existing multilevel module, pilot fits, output tree and atlas builders (read-only exploration).
     Output of a sub-agent of the 2026-10-02 planning session, saved verbatim. Not an accepted result and not a contract:
     where it differs from v2/multilevel_axis_implementation_20261002.md or from Codex's plan review, those govern. -->

I mapped all five areas. Everything below was checked against the files, receipts and gate logs. I only read data headers, sizes and hashes (nothing heavy, no GPU).

**Path shorthand** (all absolute):
- `REPO` = `/home/jubooz/landscape_signatures`
- `ML` = `REPO/graph_pipeline/explanatory_axes/multilevel`
- `ONEOFF` = `REPO/scripts/one_off`
- `ATLAS` = `REPO/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001`
- `DESIGN` = `ATLAS/multilevel_design`

**Facts that affect reuse:**
- **Untracked in git:** the whole `REPO/graph_pipeline/explanatory_axes/` directory, all `ONEOFF/*_20261001.py` scripts and the three `v2/*multilevel*` / pilot docs show as `??`.
- **No package file:** `ML` has no `__init__.py`. Its modules import each other with `from pilot import ...`, so they only work when run by file path.
- **Certificate trap:** `cli.instrument_identity()` (`cli.py:84-86`) hashes `explanatory_axes/*.py`, not subfolders. A new or edited top-level `.py` in `explanatory_axes/` makes the DINO-axes `CERTIFIED.json` stale (`certificate()`, `cli.py:89-94`). Files inside `multilevel/` do not.
- **Weighting differs from the handoff:** the pilot gives each *image* a total mass of one (`pilot.py:76`). The handoff requires averaging cells within a view, views within a capture, then captures.
- **The reader scripts are not used by the module.** None of the `multilevel` modules import `direct_atom_flat_codes.py`, `sparse_atom_full_gram.py` or `sparse_atom_token_scores.py`.
- **Driver hash drift:** two atlas drivers no longer match the hashes stamped in their receipts (details in section 4). The four `multilevel` modules all still match theirs.

---

## 1. `graph_pipeline/explanatory_axes/` inventory

| bytes | lines | file |
|---:|---:|---|
| 5832 | 84 | `README.md` (documents the DINO explanatory-axes instrument) |
| 82 | 1 | `__init__.py` (docstring only) |
| 16251 | 205 | `battery.py` |
| 29090 | 484 | `cli.py` |
| 10497 | 226 | `core.py` |
| 2765 | 31 | `multilevel/freeze_content_baseline.py` |
| 13017 | 184 | `multilevel/pilot.py` |
| 7124 | 75 | `multilevel/pilot_confidence.py` |
| 8466 | 46 | `multilevel/pilot_report.py` |

**Parent package (not multilevel)**
- `core.py` functions: `require` L7, `Moments` L12, `canonicalize` L61, `eigensystem` L68, `coverage_curve` L76, `ranks_at` L86, `block_split(xy, seed=20260923, block_m=5000.)` L91, `group_weights` L106, `term_loadings` L111, `varimax` L126, `score_correlation` L147, `pole_reading` L153, `weighted_quantile` L174, `GroupMoments` L182, `uid_join` L200, `ridge_peer` L206.
- `sparse_atom_full_gram.py:32` imports `explanatory_axes.core.block_split`, so the gram reader depends on `core.py`.
- `cli.py` stages: battery, prepare, benchmark, stats, fit, snapshot, semantic, scales, peer, status (L459). Run as `python -m explanatory_axes.cli` from `graph_pipeline`, via the wrapper `ONEOFF/_run_dino_explanatory_axes.sh`.
- `battery.py` writes `REPO/graph_pipeline/outputs_synthetic/dino_explanatory_axes/CERTIFIED.json` (currently passed=True, 51 checks).

**`ML/pilot.py`** — direct full-feature masked content/configuration pilot.
- Constants (L15-17): `BASE = DESIGN`, `INPUT = DESIGN/retained_qualification`, `OUT = DESIGN/content_configuration_pilot`.
- Helpers:
  - `digest(p)` L19: sha256 of the whole file read into memory.
  - `save(p, d)` L20-21: atomic JSON (`.tmp` then replace).
  - `dense` L22, `norms` L23 (row squared norms), `unit` L24-26 (row L2 normalization; keeps CSR sparse).
  - `parent(s, u)` L27-32: turns a UID into a parent-group key.
- Stages:
  - `inventory()` L34-62
  - `representation(name)` L64-73
  - `prepare(x, t, f)` L75-81
  - `infer(x, imgs, cells, mu, V, ridge, nimages, weights=None)` L83-93
  - `errors(x, imgs, cells, mu, V, q)` L95-103
  - `fit(x, t, f, model, k, lam, seed, maxiter=30)` L105-123
  - `evaluate(x, t, f, mu, V, split, shuffle=False)` L125-133
  - `run()` L135-165, `report()` L167-178
- CLI (L180-184): one argparse flag, `--inventory`; otherwise `run()`. Wrapped in `threadpool_limits(4)`.
- Imports: stdlib, numpy, pandas, `scipy.sparse`, `scipy.spatial.cKDTree`, threadpoolctl. `torch` is imported lazily only to load `REPO/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt` (`W_dec`, `b_dec`) for the decoded arms. No other repo modules.

**`ML/pilot_confidence.py`** — frozen-choice replication and support sensitivity.
- `from pilot import OUT,INPUT,save,representation,fit,evaluate,infer,errors,digest` (L6). `run()` L8-73. No argparse; `__main__` runs `run()` under `threadpool_limits(4)` (L74-75).

**`ML/pilot_report.py`** — renders the pilot report.
- `from pilot import OUT,BASE` (L2); matplotlib with the Agg backend.
- `run()` L10-45 writes `partitions.png`, `capacity.png` and `index.html`, and injects the verdict and decision notices (L39-43). No CLI flags.

**`ML/freeze_content_baseline.py`** — freezes the working content baseline.
- `from pilot import OUT,BASE,representation,infer,save` (L8).
- `sha(p)` L10-14 (streaming, 4 MiB chunks); `run()` L16-29. No CLI flags; `threadpool_limits(4)`.

**Tests and checks**
- No test files, and no `selftest`, `known_answer` or `battery` code anywhere in `ML`.
- The only checks are assertions:
  - `pilot.py:48`: no parent group shared between train and non-train.
  - `pilot.py:50`: each split has more than 20 images.
  - `pilot.py:137`: `cfg['script_sha256']==digest(__file__)`, failing with "Driver changed; use new generation".
- `v2/content_configuration_pilot_20261001.md:65-66` says a known-answer check verified sparse loss against dense arithmetic and token-order invariance. No code for it exists in the repo.
- `DESIGN/spec_algebra_check.json` (a synthetic algebra identity check) also has no writer in the repo.

**How the pilot was invoked**
- Gate log `REPO/v2_data/logs/gated_queue.log` L3222-3228:
  - `multilevel_content_configuration`, 8 GB, 18:07:39 to 18:12:39, rc=0.
  - `multilevel_pilot_confidence`, 4 GB, 18:12:39 to 18:17:39, rc=0.
- Stdout logs: `/tmp/multilevel_content_configuration_20261001.log` and `/tmp/multilevel_pilot_confidence_20261001.log`.
- The freeze and report scripts have no gate entries. The exact command line was not recorded.

**Current hashes:** each module matches the hash stamped in its receipts (`pilot.py` bb9e7ab9…, `pilot_confidence.py` fa88970e…, `freeze_content_baseline.py` d852083a…).

**The three reader scripts (not imported by `ML`)**

`ONEOFF/direct_atom_flat_codes.py` (171 lines)
- `OUT` = `/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925` (L18).
- `flush_slice` L22, `ensure_large_file` L30, `token_norms` (numba) L41-49, `battery()` L52-71, `run()` L73-166.
- CLI: `battery | run` read from `sys.argv` (L169-171).
- Depends on `build_exterior_mask_v1` as M (`save` L27, `sha` L20, `OUT` = mask directory) and `build_region_first_exterior_sensitivity` as B (`sha_bytes` L36; `N, D, M = 16576564, 1024, 32768` at L25).

Flat archive facts:
- `layout.json`: rows 16,576,564; tokens 1,060,900,096; nnz 68,573,431,153; 2028 parts.
- Part keys: `stem`, `row_start/end`, `token_start/end`, `nnz_start/end`, `source_bytes`, `source_mtime_ns`.
- `indptr.npy` is (1,060,900,097,) int64; `token_l2.npy` is (1,060,900,096,) float32.
- `indices_uint16.mmap` and `values_uint16.mmap` are each 137,438,953,472 B (padded; the logical length is nnz).

`ONEOFF/sparse_atom_full_gram.py` (470 lines)
- `sys.path` gets `scripts/one_off` and `graph_pipeline` (L28).
- Functions:
  - `source` L46, `cohorts(layout)` L48
  - `select_fold` (numba) L59-85: builds a CSR of mask-retained, nonzero, L2-normalized float64 tokens for one fold.
  - `duplicate_atoms` L86, `batches` L98, `accumulate` (torch) L107, `symmetrize` L136
  - `read_part(part, ptr, ix, val, norms, bits, fold)` L143-151: views values as float16.
  - `open_archive()` L153-161: returns layout, ptr, ix, val, norms, mask `primary_bits.npy`, and `OUT/row_fold.npy`.
  - `gpu_device(card)` L163-170: asserts `CUDA_DEVICE_ORDER` / `CUDA_VISIBLE_DEVICES`; GPU_NAME is {0:'5090', 1:'4090'}.
- Modes: `battery | prepare | pilot | worker | finalize`, with `--gpu`, `--method`, `--card` (L462-470).

`ONEOFF/sparse_atom_token_scores.py` (221 lines)
- Environment: `TOKEN_SCORES_R` (default 256), `TOKEN_SCORES_OUT`, `TOKEN_SCORES_STORE`, `TOKEN_SCORES_WORKERS`. `N_COMPACT` = 15,902,406.
- Functions: `update` L48, `image_descriptors(Z, rows, cells, n_images)` L64-89, `battery` L91 (6 checks), `prepare(fit)` L107, `worker` L132, `finalize` L184.
- The canonical per-shard CSR build is in `worker` L151-160 (`csr_matrix((v,ai,p))`, mask via `R.unpack`, `X.data /= norms`, `Z = X@V - offset`).
- `reconstruct_exterior_mask_v1.unpack` is at L23-25.
- Modes: `battery | prepare | worker | finalize`, with `--fit`, `--worker`.

---

## 2. How the pilot fit its models

- **Device:** CPU only — numpy/scipy with BLAS limited to 4 threads. No torch training, no cupy, no GPU.
- **Feeding sparse tokens:** the whole panel sits in memory as one unit-normalized scipy CSR of 28,900 × 32,768.
  - It is sliced per cell (`x[j]`) and used only in sparse-times-dense products.
  - It is never densified, and there is no batching or streaming.
  - `mu` is (64, D) and `V` is (nfield, D, k), both dense float32.
- **Models:**
  - `content_global`: global mean tiled to 64 cells, nfield = 1.
  - `content_position`: per-cell training mean, nfield = 1.
  - `configuration`: per-cell mean, nfield = 64 (one loading `V_c` per cell, ridge `lam/64`).
- **Weights:** `w = 1/(number of train retained cells in that image)` (L76).
- **Optimizer:** alternating closed-form ridge solves. `q` starts as N(0,1) from `rng(seed)` and `V` starts at zero. The objective is error plus `.01||q||²` plus `(lam/nfield)||V||²`. It stops when the relative change falls below 1e-4 after iteration 2; maxiter is 30 (100 in the confidence stage).

```python
# fit, pilot.py:112-119
lhs=(qq.T*ww)@qq+(lam/nfield)*np.eye(k); rhs=np.asarray(xt[j].T@(qq*ww[:,None])); rhs-= mu * (qq*ww).sum(0)
V[c]=np.linalg.solve(lhs,rhs.T).T
q,_=infer(xt,imgs,cells,mu,V,.01,len(f),w)
# infer, pilot.py:90-92  (per-image k×k ridge solve; dense (nimages,k,k) gram)
z=np.asarray(x[j]@v)-mu[c]@v; np.add.at(rhs,imgs[j],z*weights[j,None]); np.add.at(gram,imgs[j],weights[j,None,None]*(v.T@v))
gram+=ridge*np.eye(k)[None]; q[:]=np.linalg.solve(gram,rhs[...,None])[...,0]
# errors, pilot.py:101-102  — the sparse-loss identity from the handoff
e = ||x||² + q(VᵀV)q + 2q(Vᵀm) + m·m − 2(x·Vq + x·m)
```

- **Search grid:** ranks [4, 8, 16] × ridge [.01, .1] × 3 models × 4 representations. The representations are `production_sparse_atoms`, `decoded_seed0`, `aligned_input` and `decoder_residual`. Selection is the lowest validation error per representation and model; `selection.json` is written before the test set is read.
- **The 512-photo panel** is chosen in `ONEOFF/atom_retained_qualification_20261001.py` L15-36, not in `ML`:
  - Source frames: gather `REPO/graph_pipeline/outputs_v2_vitl/region_axes/gather/frames.parquet`.
  - Restricted to the historical 5% stopping-validation 5 km blocks (`rng(20260902)`).
  - `global_row` comes from the flat layout parts; `coverage` is the popcount of `primary_bits`; coverage 0 is dropped.
  - 64 frames per source drawn uniformly with `rng(20261002)`: 8 sources × 64 = 512.
  - Each frame is checked against `codes/{stem}.global_index.npy` (L25-27).
  - It reads the flat archive through raw memmaps (L37-41), not the F/G readers.
  - Outputs: 28,900 retained tokens, `aligned_inputs.npy`, `production_codes_s0.npz` (stored float16 codes), and `fresh_codes_s{0,1,2}.npz` (re-encoded with `interrogation.sae.encode_csr`).
  - This is not the same as `atom_spotcheck/`, which is a separate draw of 512 *tokens* from 504 photos.
- **Split logic** (`pilot.inventory` L38-58):
  - `rng(20261003)` shuffles the unique `block5km` values; the first fifth become test, the next fifth validation, the rest train.
  - Parent groups are moved to their most reserved split.
  - A 1 km buffer (cKDTree) marks validation images near test, and train images near validation or test, as `buffer_excluded`.
  - Query cells: about 25% of each image's cells (images with at least 2 cells).
  - Result: train 290, validation 100, test 119, buffer_excluded 3.
  - At evaluation, `q` is inferred from context cells only and error is measured on query cells (image mean, then mean over images). The shuffle variant uses `rng(20261004)`.
  - `report()` runs a paired spatial-block bootstrap with 1000 replicates (`rng(20261005)`).
- **Confidence stage** (`pilot_confidence.py`):
  - Replication (L11-22): `same_dictionary_new_initialization` (init 20261017), `dictionary_seed1`, `dictionary_seed2`, all at the frozen rank/ridge with maxiter 100.
  - Score-family stability (L25-34): least-squares map fitted on training images, R² on test.
  - Context thinning (L35-45): 1, .75, .5, .25 of test context (`rng(20261018)`).
  - Expanded content control (L47-65): `content_position` at ranks 32 and 64 with the previously selected ridge, chosen on validation, then compared against the r16 configuration model on test (bootstrap `rng(20261020)`).
  - Summary (L66-72): bootstrap `rng(20261019)`.
- **Continuation stage** (`freeze_content_baseline.py` L16-29):
  - Loads `confidence/production_sparse_atoms_expanded_selection.json`, which points to tag `production_sparse_atoms_content_r64`.
  - Infers `q` for all 512 images from *all* retained cells (context and query, every split) with ridge .01.
  - Writes `development_visual_scores.parquet` and `working_baseline.json`.

---

## 3. Output tree

**`ATLAS` root**
- Large arrays:
  - `neighborhood_{100,250,500}m.npy`: 616,731,488 B each, (1835510, 84) float32.
  - `parent_features.npy`: 587,363,328 B, (1835510, 80).
  - `minimum_band_occupancy.npy`: 352,418,048 B, (1835510, 16, 3).
  - `density_weights{,_10m,_50m}.npy`: 7,342,168 B each, (1835510,).
- Tables:
  - `parents.parquet`: 84,058,565 B, 1,835,510 rows.
  - `candidate_views.parquet`: 3664 rows. `candidate_parents.parquet` and `locations.parquet`: 917 rows each. `anchor_selections.parquet`: 1785.
  - `cross_axis_combinations.parquet`: 1080. `same_view_joint_evidence.parquet`: 10,188. `selected_neighborhood_sensitivity.parquet`: 176,064. `pair_relationships.parquet`: 120.
  - `all_axis_evidence.parquet`: 1024. `mapillary_sequence_evidence.parquet`: 377.
- HTML: `index.html` (504,134 B), `method.html`, 16 `axis_dNNN.html` (about 110 KB each), 120 `pair_dAAA_dBBB.html` (97–102 KB each).
- Other files: `locations.{json,geojson}`, `field_candidates.gpx`, `configuration.json`, `panels.json`, `intersections.json`, `selection_before_retrieval.json`, `extraction_receipts.json`, `raw_*`, and `*_complete.json` / `*_provenance.json` receipts.
- Subdirectories:
  - `images/` 3664 jpg, 315 MB
  - `overlays/` 1785 jpg, 150 MB
  - `raw/` 88 jpg, 222 MB
  - `receipts/` 3664 json
  - `raw_receipts/` 88 json
  - `token_evidence/` 1785 json
  - `sites/` 917 html
  - `neighborhood_maps/` 1785 svg
  - `archive_metadata/` 1832 json
  - `continuous_relations/` 6 files
  - `axis_derivation_audit/` 2 files
  - `qa/` 1 jpg
  - `maps/` (empty)
  - `multilevel_design/`

**`DESIGN`**
- Top level: `index.html` 54,571 B; `atom_readiness.html`; `render_receipt.json`; `spec_algebra_check.json`.
- `atom_spotcheck/`: `selection.parquet`, `sampled_pairs.npz`, `summary.json`.
- `retained_qualification/`:
  - `frames.parquet` (512 × 42), `tokens.parquet` (28,900 × 5)
  - `aligned_inputs.npy` 118 MB, `production_codes_s0.npz` 7.6 MB, `fresh_codes_s{0,1,2}.npz` about 11.3 MB each
  - `fidelity_s*.parquet`, `comparison_indices.npz`, `summary.json`, `index.html`
- `content_configuration_pilot/`:
  - `configuration.json`, `frames.parquet` (512 × 44, adding `frame`, `global_row`, `coverage`, `parent`, `split`), `tokens.parquet` (28,900 × 8, adding `image`, `query`, `split`)
  - `summary.json` 29,588 B, `completion.json` (its writer is not in the repo), `index.html`, two PNGs
  - One folder per representation, each holding 18 `{model}_r{4,8,16}_l{0.01,0.1}.{json,npz}`, `{model}_test_scores.npz` (scores (512,k) float32, information (512,k,k) float64), `selection.json`, `complete.json`, `test_errors.parquet`. The sparse r16 configuration checkpoints are 142.6 MB each.
  - `confidence/`: arm npz/json/scores files, the `*_content_r{32,64}` files, `*_expanded_selection.json`, `replication_errors.parquet`, `support_sensitivity.json`, `score_family_stability.json`, `expanded_content_control.json`, `summary.json`.
- `continuation/`: `development_visual_scores.parquet` 248,787 B; `working_baseline.json` 1,564 B.

**`continuation/working_baseline.json`** (full)
```json
{"status":"working_content_baseline_frozen",
 "role":"initial content component for the continued multilevel model; not a national instrument or final rank",
 "checkpoint":"/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/content_configuration_pilot/confidence/production_sparse_atoms_content_r64.npz",
 "checkpoint_sha256":"e0169467caa99f9f9642f95b7fa3a1dae9a185cc856fe46d6dde54f3d5d6c3d6",
 "rank":64,"loading_parameters":2097152,
 "target":"normalized complete sparse atom codes with a training position mean and shared full-atom loadings",
 "tokens_retained":true,"positions_retained":true,
 "scoring":"all observed retained cells, no coordinates or neighbors in inference",
 "panel_images":512,"panel_tokens":28900,
 "scores_sha256":"fa9d5c616940f9958ae61cef7ac1a24b618f3f2fe9bb0eb7bb7546fbfee08851",
 "script_sha256":"d852083afe9f308c0fffd21d60ed9b799484dae122ce50ab065d42d7d2ecc812",
 "next":["separate incremental configuration capacity","geographic recurrence and distinct visual/place estimates","conditional CLS","measured naming and corpus consumers"],
 "limitations":["the previous test set is now development evidence","scores are 512 pilot photographs only","these coefficients do not replace the token-field image geometry","support recorded; calibrated posterior uncertainty not yet established","geographic fitting and national scoring have not run"]}
```

**`content_configuration_pilot/summary.json`**
- Top-level keys: `results`, `configuration`, `status` ("bounded pilot complete; no national axis instrument or semantic certification").
- Test set: 119 images in 17 blocks. Gain = content_position error minus configuration error.

| representation | global_mean | position_mean | content_global | content_position | configuration | gain [95% CI] |
|---|---|---|---|---|---|---|
| production_sparse_atoms | .83988 | .66065 | .72402 | .54591 | .52101 | .02490 [.02037, .02977] |
| decoded_seed0 | .74285 | .59846 | .60506 | .46401 | .43499 | .02902 [.02484, .03270] |
| aligned_input | .76236 | .62834 | .63561 | .50416 | .47668 | .02748 [.02387, .03116] |
| decoder_residual | .09531 | .09555 | .09471 | .09496 | .09540 | −.00044 [−.00052, −.00038] |

- Every selected model is rank 16.
- The configuration selections for `decoded_seed0` and `aligned_input` did not converge (30 iterations).
- The sparse configuration model has 33,554,432 loading parameters.

**`confidence/summary.json`** (all values except the objective traces)
- Replication (gain, 95% CI, content_position / configuration errors):
  - seed1: .029693 [.025284, .034739]; .547878 / .518185
  - seed2: .028690 [.023523, .033768]; .538686 / .509996
  - same_dictionary_new_initialization: .024150 [.019568, .028818]; .545928 / .521778
- Support sensitivity (1604 query tokens; context tokens; content_position / configuration error):
  - 100%: 4814 tokens; .545909 / .521013
  - 75%: 3614 tokens; .546324 / .521742
  - 50%: 2407 tokens; .547498 / .523591
  - 25%: 1201 tokens; .549946 / .527842
- Score-family R²: .972576 (same dictionary), .970845 (seed1), .973647 (seed2).
- Expanded content control:
  - Sparse atoms: rank 64 selected (validation .526818 at r16 → .504961 at r32 → .487601 at r64; r64 converged in 35 iterations, 30.3 s). Test error .501153. Configuration gain −.019861 [−.026622, −.011918].
  - Aligned input: rank 64 selected (validation .491852 → .461389 → .434904). Test error .441727. Gain −.034949 [−.041088, −.027973].
- Also contains: `limitations` (4 items) and `script_sha256` fa88970e….

**Warm-start checkpoint `confidence/production_sparse_atoms_content_r64.npz`**
- sha256 `e0169467caa99f9f9642f95b7fa3a1dae9a185cc856fe46d6dde54f3d5d6c3d6` — matches the handoff and `working_baseline.json`.
- Files: `['mu', 'V']`, stored uncompressed.
  - `mu`: (64, 32768) float32 — per-cell training means.
  - `V`: (1, 32768, 64) float32 — one shared loading; there is no per-cell configuration field.
- No scores are stored in it. Its sidecar receipt is `production_sparse_atoms_content_r64.json`.

**`continuation/development_visual_scores.parquet`**
- 512 rows × 75 columns. sha256 fa9d5c61… matches `scores_sha256`.
- Columns: `frame` int64, `global_row` int64, `uid` large_string, `source` large_string, `parent` large_string, `block5km` int64, `lv95_easting` double, `lv95_northing` double, `coverage` int64, `split` large_string, `observed_token_count` int64, then `content_000` … `content_063` float32.
- Splits: train 290, validation 100, test 119, buffer_excluded 3. 64 images per source.
- Tokens per image: minimum 3, median 60, maximum 64.

---

## 4. What builds the neighborhood atlas

The atlas was built in this order (times from the gate log):

1. **`ONEOFF/field_location_atlas_20261001.py`** (501 lines) is the base library. By default it writes the *original* photo-based atlas `BASE/field_location_atlas_20261001` ("OLD"), not `ATLAS`.
   - Stages `select | evidence | extract | report | all` (L492-499); flags `--out`, `--axes`, `--seed 20261001`, `--pole-count 12`, `--middle-count 6`, `--workers 4`.
   - Functions: `save` L36, `sha` L42, `parent_keys` L48, `select` L62-147, `evidence` L149, `extract` L207, `extract_raw` L248, `localize` L317-345, `page` L358, `report` L361-490.
   - Score inputs:
     - `SCORE` = `/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925/mean.npy`, (15902406, 1024) float16. These are image-mean scores on the old exact token PCA axes.
     - Band quantiles from `BASE/direction_atlas_r1024/directions.parquet`.
     - `BASE/token_scores_r1024/{contract.json, axes_f32.npy (32768×1024), offset_f32.npy}`.
     - The flat archive plus mask, used in `localize` to recompute per-cell token evidence and assert it matches the stored score.
   - It produces `OLD/panoramic_view_frame.parquet`: 7,302,900 views with columns `d1…d10, d13, d16, d21, d22, d24, d41`.
2. **`ONEOFF/field_neighborhood_support_20261001.py`** (69 lines) writes into OLD only (16:22).
3. **`ONEOFF/field_neighborhood_reselect_20261001.py`** (144 lines; `O = ATLAS` at L12; gate 20 GB, 16:32-16:38).
   - A numba exact-ball summation over a kd-tree, `balls()` L18-37.
   - `prepare()` L51-84 builds `parents.parquet`, `parent_features.npy` (5 features per axis), `density_weights.npy` (25 m) and `neighborhood_*m.npy` (own parent excluded).
   - `select()` L86-136 picks sites and writes `selection_complete.json`.
   - It then reuses the base library's `evidence`, `extract` and `localize`. No CLI flags.
4. **`ONEOFF/field_neighborhood_reselect_report_20261001.py`** (144 lines; gate 16:43-16:48).
   - Writes the sensitivity and joint-evidence parquets, then calls `atlas.report` (L52).
   - Rewrites `index.html`, `method.html`, the 16 axis pages and 120 pair pages, `pair_relationships.parquet`, `neighborhood_maps/*.svg` and the support tables in `sites/*.html`.
   - Writes `neighborhood_atlas_complete.json`.
5. **`ONEOFF/neighborhood_continuous_relations_20261001.py`** (64 lines) writes `continuous_relations/` (16:58).
6. **`ONEOFF/write_axis_derivation_audit_20261001.py`** (41 lines) writes `axis_derivation_audit/`. It also rewrites the *source* of script 5 in place (L36, `p.write_text(s)`).
7. **`ONEOFF/render_multilevel_axis_design_20261001.py`** (102 lines) writes the three `DESIGN` top-level files and injects a `multilevel-design-link` into `ATLAS/index.html` (L79-85).

**Output form:** static HTML pages and SVGs, JPG images and overlays, JSON receipts, parquet tables, npy arrays, GPX/GeoJSON. There is no server.

**Hard-wiring to the old axes:**
- The axis list in `configuration.json` is `[1..10, 13, 16, 21, 22, 24, 41]`.
- The code reads `d{a}` columns plus q10/q25/q75/q90 from `all_axis_evidence.parquet` (reselect L57-60 and L126-129; report L37-41), and `SCORE[:, axes-1]` (base atlas L103).

**Hash drift:**
- `field_neighborhood_reselect_report_20261001.py`: current ac337d81… vs recorded ffd473a9…
- `neighborhood_continuous_relations_20261001.py`: current 8ed02d8b… vs recorded fd3a6cee… (caused by the in-place rewrite in step 6).
- All other drivers match.

---

## 5. Progress, receipt and marker conventions

**Inside `ML`**
- Atomic JSON `save()` (`pilot.py:20-21`): no fsync, no numpy-type cleaning.
- Driver-hash generation guard (`pilot.py:60` and `:137`). The recorded `input_summary_sha256` is never re-checked.
- Per-fit resume markers `{rep}/{tag}.json` + `.npz`: a fit is skipped if its JSON exists, without verifying the hash (`pilot.py:143-148`). The confidence stage skips if the npz exists (`pilot_confidence.py:15`, `:52`).
- Freeze-before-test files: `selection.json` (`pilot.py:151`) and `*_expanded_selection.json`.
- Completion receipts: `{rep}/complete.json` = {selection, script_sha256}, plus `summary.json`.
- `working_baseline.json` is the stamped binding receipt shown above.
- **Not present:** `progress.json`, `*.marker` files, locks, runtime/environment identity, upstream receipt chains, saved RNG or optimizer state, PID/service records. "Bindings" exists only as wording in the handoff.

**Elsewhere, ready to reuse**
- `explanatory_axes/cli.py`:
  - `atomic_json/npz/npy` with fsync (L51-69), `identity(path, full)` (L72-76), `runtime_identity()` (L79-81), `instrument_identity()` (L84-86).
  - `certificate()` (L89-94); `output_lock()`, an fcntl lock on `out/.lock` (L97-103).
  - `receipt(out, stage, key, products)` (L106-122) writes `{stage}.done.json` = {key, instrument, bundle identity, parents (sha256 of parent receipts), products (identity), completed}.
  - `require_stage()` re-checks the receipt chain recursively (L125-135).
  - The battery deletes any old `CERTIFIED.json` first and rewrites it only if every check passes (`battery.py:24-26`, `202-203`).
- Flat archive (`direct_atom_flat_codes.py`):
  - `battery.json` = {complete, checks, inputs: {path: sha}}.
  - Per-shard `parts/{stem}.json` = {nnz/token ranges, source_sha256, output_sha256 = `B.sha_bytes(slices)`}, re-verified on resume (L123-152).
  - `progress.json` every 25 shards, e.g. `{"shards": 2025, "nnz_end": 68548460302}`; `self_progress.json` is `{"rows": 16100000, "total": 16576564}`.
  - `complete.json` = {layout_sha256, products: {path: sha}}.
- Token scores (`sparse_atom_token_scores.py`): `contract.json` must match exactly on re-prepare (L107-127); per-part receipts with `output_sha256` are re-verified (L141-147).
- Field atlas: per-stage `*_complete.json`; `driver_provenance.json` = {path, sha256, command, resume}; it refuses changed settings with "Use a new output generation" (base atlas L64-69, L86-89).
- Gate: `ONEOFF/_gated_run.sh <need_gb> <name> <cmd…>` logs to `REPO/v2_data/logs/gated_queue.log`, settles 300 s before admitting the next job, and passes the job's exit code through.
- Services: launched with `systemd-run --user --unit=<name> -p ManagedOOMPreference=avoid --working-directory=$REPO …` (e.g. `ONEOFF/_run_atom_screen_fixedness_20260923.sh:5`). The current `biel-*` units wrap `_gated_run.sh`.
- Marker files: `REPO/v2/partition/UNITS_BATTERY_CERTIFIED.marker`; the battery fixture writes `V2_ALIGNMENT_ATTESTED.marker` (`battery.py:173`).
