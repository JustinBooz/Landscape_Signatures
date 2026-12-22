# Session handoff: multilevel landscape axes, planning session → Opus 5.5 (ultracode)

## Current continuation prompt: scientific amendments finished, 2026-10-02

**Launch review, 17:36:** Read [the current launch review](multilevel_axis_launch_review_20261002.md) before executing the adaptive search. The moments recovery and GPU benchmark have now completed; CPU spectra are still running and both visual workers are armed. The review identifies the precise search-readiness, fidelity, memory and scheduling corrections, and distinguishes useful first visual fits from the unfinished joint model. It supersedes the stopped-job snapshot in the prompt below. Preserve live jobs and verified preparation.

```text
Continue the multilevel-axis implementation. Codex has completed all four scientific amendments in
v2/multilevel_axis_amendment_20261002.md. Read that document in full first; it governs the approved execution contract,
October 1 specification and existing interface notes wherever they conflict. Do not redesign the model or ask the user
to choose equations or statistical rules resolved there.

Preserve the completed inventory, capture partitions, subset archives and existing halves. The moments/benchmark
segment stopped at 15:35 with a segmentation fault (exit 139), after the on-card checks passed. Inspect its live state,
error and last valid checkpoint; preserve partial outputs and recover resumably. Do not edit hash-bound code while a
resumed segment uses it. Stage amended code separately or apply changes between verified segments. Implement the new objective, score-scale
correction, fidelity rules and frozen validation protocol, plus the missing fit.py, evaluate.py and search.py drivers.
Run the small amended-algebra/GPU checks and measure the amended path; then begin beta=0 visual development fits.
Do not wait for every geographic or reporting module before starting that supported path.

Implement the specified overlapping local geographic features, matrix-free reduced-rank heads and full-fit geographic
screening, followed by joint training and the frozen-visual comparator. A failed or unfinished local approximation is
reported as incomplete, not absence of neighborhood structure. Preserve all original tokens/positions and equal mass
per recorded capture. Do not clear config.PENDING merely because the specification now exists: each affected path must
implement it and carry its amendment hash and certification.

Freeze axes/fallbacks before calibration; implement footprint-matched place prediction and uncertainty. Build corpus
scoring, naming, local extensions, neighborhood/location products and internal reporting while fitting proceeds.
Geographic-territory confirmation is a separate experiment and cannot delay the first capture-track instrument.
Keep every result conditional on its actual support, evaluation scope and completion status. Follow the existing GPU
ownership and memory-gated queue rules, record actual stage progress/ETA, and distinguish designed, built, running and
finished. No new atom/mask campaign or arbitrary rank/resolution cap is authorized by this continuation.
```

The remainder records the **historical 11:35 handoff**, not current build or queue status. Use CAMPAIGN_STATUS and actual receipts for live state.

**2026-10-02 11:35 · user: "I want you to hand this off to an opus5.5-ultracode session so i can save fable credits."**
The planning session (Fable) stops here. For this lane nothing is built, fitted or launched; no unit, lock, output
directory or GPU claim exists.

## Prompt to paste into the Opus 5.5 session

```text
ultracode

Continue the multilevel landscape-axes lane (generation mlaxes_20261002) in /home/jubooz/landscape_signatures from the
planning session's handoff. Read v2/multilevel_axis_session_handoff_20261002.md first, then everything it lists.

Implement the approved execution contract v2/multilevel_axis_implementation_20261002.md. Do the work it marks "Now":
records, core modules, the known-answer check, inventory, capture-track partitions, moments, benchmark, and a CPU
smoke of every built stage. Build the later stages against the smoke generation without arming them. Do not run any
fit or gate marked "waits" until Codex's amended specification is recorded, and do not design those amendments
yourself: the scientific design is Codex's, the implementation is yours.

Preserve Biel work and follow the GPU arrangement in the handoff. Report the inventory receipts, the benchmark
numbers and the measured ETA as they land, and keep DECISIONS, CAMPAIGN_STATUS and RESULTS current in their roles.
```

## Read, in this order

1. `v2/README.md`, the top of `v2/CAMPAIGN_STATUS.md`, the top entries of `v2/DECISIONS.md` (2026-10-01 and 10-02).
2. `v2/multilevel_axis_model_design_20261001.md` (specification, sha256 88df9fdc… at handoff) and
   `v2/multilevel_axis_build_handoff_20261001.md` (input bindings, engineering contract).
3. `v2/multilevel_axis_plan_review_20261002.md` (Codex's review: what is corrected, what is pending).
4. `v2/multilevel_axis_implementation_20261002.md` (**the approved plan and the supersession table; this governs**).
5. `graph_pipeline/explanatory_axes/multilevel/design_notes_20261002/`: `solver_engine_review.md` (formulas for the
   engine and the invariants of the check), `identity_partition_selection_design.md` (ledger columns, hashing,
   estimators, 38 ambiguities), `data_contracts.md`, `module_and_pilot_map.md`, `queue_and_machine_state.md`.

## State at 11:35

- **Done:** exploration, measurements, plan, Codex's review folded in, user approval (11:32); the execution contract,
  the design notes and this file written; one DECISIONS entry and one CAMPAIGN_STATUS paragraph for today.
- **Not done:** everything under "Order of work" in the contract, starting with the consolidated reading ledger,
  `config.py` / `store.py`, `identity.py`, the known-answer check and the `prep` segment.
- **Pending from Codex** (blocks the stages marked "waits"): local geographic representation; fidelity constraint
  replacing §7 rule 1; objective separating support shrinkage from geographic evidence weight; geographic holdout
  and dependence protocol. Watch the top of DECISIONS, the specification's hash and new `v2/multilevel_axis_*` files.
- **GPUs:** `biel-s1` (started 10:08) runs arm D on card 0 (5090) and arms B, C, A in sequence on card 1 (4090); arm B
  had finished by 10:43. RC files: `graph_pipeline/outputs_v2_vitl/attention_lane/place_model/s1_biel_{A,B,C,D}_20261002/S1_RC`.
  User ruling 10:42: both cards go to this lane after S1, Biel's S2 / S3 wait until the production fits are done.
  Approved application while fitting waits: take **one** card only for `moments` + `benchmark` (≈ 2–3 GPU-hours) once
  that card's S1 arms have written `S1_RC` and it has been idle ten minutes, then release it; the ruling applies
  again when the fitting sequence is armed. No GPU lock convention exists yet; `_gpu_slot.sh` creates it.
- **Machine at 10:45:** RAM 125 GB with 42 GB available beside Biel, load 19 of 24 cores; `/` 104 GB free, DISK_2
  84 GB, Data_1 755 GB (exFAT HDD), DISK_1 122 GB (ntfs3, holds the 274 GB archive, reads at 2.3–3.6 GB/s).

## What cost time to learn

- Token values are fp16 **bits** in uint16 (`.view(np.float16)`), not normalised: divide by `token_l2`. Atom indices
  within a token are unsorted; `torch.sparse.mm` on CSR, `embedding_bag` and `index_add_` all accept that (checked).
  Open the padded `.mmap` files with `shape=(nnz,)`. Mask bit c of the little-endian uint64 = cell c, 1 = retained.
  Every retained cell has a nonzero code today; 80,294 rows have no patch data.
- `scripts/one_off/sparse_atom_full_gram.py` gives `open_archive()`, `read_part()`, `accumulate()` (GPU scatter Gram,
  ≈ 1.7 GPU-hours for all tokens), `symmetrize()`, `gpu_device()`. Importing it pulls a chain of one-off modules;
  import it lazily with `scripts/one_off` and `graph_pipeline` on `sys.path`.
- `multilevel/` has no `__init__.py` and its four pilot files are hash-stamped by their receipts: do not edit them.
  Adding or editing any top-level `explanatory_axes/*.py` stales the DINO-axes certificate; subfolders do not.
- `S` and `G` never need per-token H-projections (‖x̃ − WAθ‖² = ‖x̃‖² − 2yᵀAθ + ‖Aθ‖²); only `T` does, once per
  distinct basis. Fitting needs the pooled view vector (≈ 700 atoms) and per-token dots with W·B_c.
- With Q = 0 the optimum is an eigenproblem of (1 − α)·S + α·S_b; a CPU `eigh` of a 32,768² matrix takes ≈ 25 min.
- The capture key that reproduces the planning counts: panorama sources → `family:pano_id` (both Mapillary pano
  cohorts → `mapillary`); `mapillary_sequence` and `mapillary_expansion` → `mapillary:mapillary_image_id`; Flickr and
  Commons → `source:pano_id`. Sequence ids by exact integer join to `census_enriched.parquet` (`id`, `sequence_id`).
- The Biel session and Codex edit `v2/DECISIONS.md` and `v2/CAMPAIGN_STATUS.md` too: re-read before each edit, keep
  edits small and anchored. Ruling times come from `date`.
- A foreground wait loop without `sleep` spins a core; use `sleep` in the loop or a background `until`.

## Suggested split for the multi-agent build

1. One agent first, alone: package skeleton, `config.py`, `store.py`, the shared data structures (row / capture /
   group ledger schema, view-batch layout, receipt and progress formats), and the consolidated reading ledger.
2. Then in parallel, each with its own tests: `identity.py` (inventory, capture-track partitions); `archive.py`
   (readers, pooled vectors, subset archives); `model.py` + `geo.py` (reference statistics, fast statistics, closed
   forms, feature interface); `moments.py` + `benchmark.py`; the drivers (`_gpu_slot.sh`, `prep`, `bench`).
3. Then independent review of each module against the specification, the review and the contract; `checks.py` as
   the single known-answer suite; the CPU smoke generation end to end.
4. Launch `prep` (CPU, through `_gated_run.sh`, threads capped, monitor armed in the same turn); arm `bench` behind
   the GPU slot; keep building the later stages against the smoke generation.
